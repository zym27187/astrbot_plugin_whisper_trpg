"""编排器回合与战斗结算模块：低语收集、倒计时触发、先攻战斗结算、状态持续效果与场景播报。"""

from __future__ import annotations

import asyncio
import logging
import re
import time

from ..core.abilities import (
    check_and_unlock_advanced_abilities,
    clear_combat_temp_buffs,
    detect_unknown_ability_cast,
    effective_san_restore_cap,
    ensure_character_abilities,
    extract_ability_cast_from_text,
    find_character_ability,
    reset_ability_cooldowns,
    rule_supports_abilities,
    tick_ability_cooldowns,
)
from ..core.dice import (
    format_combat_panel,
    format_dice_broadcast,
    initialize_combat_state,
    perform_check,
    resolve_combat_round,
    roll_damage,
    sync_combat_initiative,
)
from ..core.models import (
    CampaignPhase,
    CampaignState,
    CharacterSheet,
    CharacterStatus,
    CheckOutcome,
    CheckRequest,
    CombatActionSpec,
    DiceResult,
    PartyMemberStatus,
    RuleSystem,
    StatePatch,
    TurnRecord,
    WhisperMessage,
)
from ..core.rules import (
    apply_state_patch,
    apply_turn_condition_effects,
    calculate_dnd_combat_xp,
    gm_full_label,
    gm_short_label,
    grant_dnd_xp,
    grant_party_dnd_xp,
    record_check_growth,
)
from ..core.storage import build_snapshot
from ..llm import format_llm_error, is_safety_error
from ..render.image_gen import evaluate_key_moment
from .types import ForwardSegment, ReplyPayload

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)


_CAST_MARKER_RE = re.compile(r"【主动释放技能：([^｜】]+)")
_WHISPER_RETRACT_KEYWORDS: frozenset[str] = frozenset(
    {"撤回", "取消", "撤销", "cancel", "undo"}
)


class TurnMixin:
    """群友低语收集、回合编排、半战术先攻战斗与多段场景播报能力。"""

    async def _refresh_pov_proposals(
        self,
        *,
        group_umo: str,
        character: CharacterSheet,
        campaign: CampaignState,
        scene_narration: str,
        recent_turns: list[TurnRecord],
        companions: list[CharacterSheet] | None = None,
    ) -> str:
        """在双引擎模式下由主视角 LLM 为当前场景生成预设行动，并返回主角即时内心反应。"""
        if self._config.pov_mode != "dual_llm":
            return ""
        try:
            proposal = await self._llm.propose_pov_actions(
                umo=group_umo,
                character=character,
                campaign=campaign,
                scene_narration=scene_narration,
                recent_turns=recent_turns,
                companions=companions,
            )
            if proposal.proposed_actions:
                campaign.world_state.suggested_actions = proposal.proposed_actions
            return proposal.reaction
        except Exception as exc:
            logger.warning("主视角预设行动生成失败（%s），沿用默认方向建议", format_llm_error(exc))
            return ""

    async def submit_whisper(
        self,
        group_umo: str,
        user_id: str,
        user_name: str,
        content: str,
        *,
        auto_resume_from_pause: bool = False,
    ) -> ReplyPayload | None:
        """记录一条群友的脑内低语（或队友配合行动），首条自动激活倒计时。"""
        cleaned = content.strip()
        if not cleaned:
            return ReplyPayload(text="💬 请在低语后附上你的指挥建议，例如：`/w 先躲在柱子后观察门缝`")

        if cleaned.lower() in _WHISPER_RETRACT_KEYWORDS:
            return await self.retract_whisper(group_umo, user_id=user_id)

        trigger_now = False
        reply: ReplyPayload | None = None
        woke_from_pause = False

        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is None:
                return ReplyPayload(text="ℹ️ 当前群聊没有进行中的跑团，请先 `/trpg 开团`。")
            if campaign.phase == CampaignPhase.PAUSED:
                if not auto_resume_from_pause:
                    return ReplyPayload(text="⏸️ 当前跑团已休眠暂停，发送 `/trpg 继续` 或 `/w <建议>` 即可唤醒续跑。")
                campaign.phase = CampaignPhase.WAITING_WHISPERS
                await self._storage.save_campaign(campaign)
                woke_from_pause = True
            if campaign.phase == CampaignPhase.RESOLVING:
                return ReplyPayload(
                    text=f"⏳ 主角正在执行上一轮行动，{gm_short_label(campaign.rule_system)} 结算完毕后即可继续低语。"
                )

            # 收到群友干预：取消无人自动推进倒计时，重置连续自动熔断计数
            self._cancel_idle_task(group_umo)
            self._consecutive_auto_turns[group_umo] = 0

            bucket = self._pending_whispers.setdefault(group_umo, {})
            is_update = user_id in bucket
            was_empty = len(bucket) == 0

            # 若群友直接回复数字 1/2/3 或 选1/选2/选3，展开为对应的主角预设行动
            expanded = cleaned
            choice_key = cleaned[1:].strip() if cleaned.startswith(("选", "#")) else cleaned
            if choice_key in ("1", "2", "3"):
                idx = int(choice_key) - 1
                if 0 <= idx < len(campaign.world_state.suggested_actions):
                    expanded = f"选择预设行动 {choice_key}：{campaign.world_state.suggested_actions[idx]}"

            # 识别发言者是否为本局在队群友队友
            active_party = await self._storage.list_party_members(
                group_umo,
                campaign_id=int(campaign.id or 0),
                statuses=(PartyMemberStatus.ACTIVE,),
                with_characters=True,
            )
            matched_member = next(
                (m for m in active_party if m.owner_user_id == user_id and m.character is not None),
                None,
            )
            is_companion = matched_member is not None
            comp_char_name = (
                matched_member.character.name
                if matched_member is not None and matched_member.character is not None
                else ""
            )

            # 识别并前置校验主动释放职业技能（如 `/w 用 疗伤圣言 救队友` 或直接点名技能）
            caster_char: CharacterSheet | None = (
                matched_member.character
                if matched_member is not None and matched_member.character is not None
                else await self._storage.get_character_by_id(campaign.character_id)
            )
            cast_banner = ""
            if caster_char is not None and rule_supports_abilities(caster_char.rule_system):
                ensure_character_abilities(caster_char)
                matched_ab, is_explicit_cast, cast_tail = extract_ability_cast_from_text(
                    caster_char, expanded
                )
                if matched_ab is not None:
                    is_coc_caster = caster_char.rule_system == RuleSystem.COC7_LITE
                    if not matched_ab.unlocked:
                        if is_explicit_cast:
                            if is_coc_caster:
                                return ReplyPayload(
                                    text=(
                                        f"🔒 {caster_char.name} 的压箱底绝活【{matched_ab.name}】尚未领悟解锁！\n"
                                        f"领悟条件：{matched_ab.unlock_hint}\n"
                                        "发送 `/trpg 技能` 查看当前已就绪的职业主动技。"
                                    )
                                )
                            return ReplyPayload(
                                text=(
                                    f"🔒 {caster_char.name} 的高阶技能【{matched_ab.name}】尚未觉醒解锁！\n"
                                    f"觉醒条件：{matched_ab.unlock_hint}\n"
                                    "发送 `/trpg 技能` 查看当前已就绪的职业主动技。"
                                )
                            )
                    elif matched_ab.cd_left > 0:
                        if is_explicit_cast:
                            return ReplyPayload(
                                text=(
                                    f"⏳ {caster_char.name} 的【{matched_ab.name}】正在冷却中"
                                    f"（剩余 {matched_ab.cd_left} 轮），请改用其他行动或技能。"
                                )
                            )
                    elif caster_char.mp < matched_ab.mp_cost:
                        if is_explicit_cast:
                            mp_word = "精力/MP" if is_coc_caster else "MP"
                            return ReplyPayload(
                                text=(
                                    f"⚠️ {caster_char.name} 当前 {mp_word} 不足（{caster_char.mp}/{matched_ab.mp_cost}），"
                                    f"无法释放【{matched_ab.name}】！可先普通行动或非战斗时 `/trpg 休整` 恢复。"
                                )
                            )
                    elif matched_ab.san_cost > 0 and caster_char.san < matched_ab.san_cost:
                        if is_explicit_cast:
                            san_word = "理智(SAN)" if is_coc_caster else "精神"
                            return ReplyPayload(
                                text=(
                                    f"🧠 {caster_char.name} 当前 {san_word} 不足（{caster_char.san}/{matched_ab.san_cost}），"
                                    f"强行发动禁忌技【{matched_ab.name}】将立刻崩溃！请先稳住心神或改用其他手段。"
                                )
                            )
                    else:
                        spec_bits = [matched_ab.kind_label_zh, f"MP:{matched_ab.mp_cost}"]
                        if matched_ab.san_cost > 0:
                            spec_bits.append(f"代价:-{matched_ab.san_cost}SAN")
                        if matched_ab.damage_expr:
                            spec_bits.append(matched_ab.damage_expr)
                        if matched_ab.apply_condition:
                            spec_bits.append(f"+{matched_ab.apply_condition}")
                        if matched_ab.san_restore > 0:
                            spec_bits.append(f"稳心+{matched_ab.san_restore}")
                        tail_note = f" {cast_tail}" if (is_explicit_cast and cast_tail) else ("" if is_explicit_cast else f"（{expanded}）")
                        expanded = f"【主动释放技能：{matched_ab.name}｜{'/'.join(spec_bits)}】{tail_note}".strip()
                        cast_banner = f"\n⚡ 已锁定主动技能【{matched_ab.name}】（{' · '.join(spec_bits)}）"
                else:
                    unknown_skill = detect_unknown_ability_cast(
                        caster_char,
                        expanded,
                        clues=campaign.world_state.clues,
                    )
                    if unknown_skill:
                        ready_names = [
                            f"【{a.name}】({a.kind_label_zh}/{a.mp_cost}MP)"
                            for a in caster_char.abilities
                            if a.unlocked
                        ]
                        ready_hint = "、".join(ready_names) if ready_names else "暂无已解锁主动技"
                        return ReplyPayload(
                            text=(
                                f"🚫 {caster_char.name} 并未习得技能【{unknown_skill}】"
                                "（也不在随身背包或已习得线索法术中）！\n"
                                f"当前可用主动技：{ready_hint}\n"
                                "发送 `/trpg 技能` 查看完整技能栏，或改用普通动作 / 随身装备。"
                            )
                        )

            bucket[user_id] = WhisperMessage(
                user_id=user_id,
                user_name=user_name or user_id,
                content=expanded[:200],
                is_companion=is_companion,
                character_name=comp_char_name,
            )
            count = len(bucket)
            speaker_tag = (
                f"随行队友【{comp_char_name}】({user_name})" if is_companion else f"[{user_name}]"
            )

            need_start_collect = (
                was_empty
                or campaign.phase != CampaignPhase.COLLECTING
                or self._remaining_collect_seconds(group_umo) is None
            )

            if need_start_collect:
                campaign.phase = CampaignPhase.COLLECTING
                await self._storage.save_campaign(campaign)
                wake_prefix = "🔥 已从休眠存档唤醒跑团！\n" if woke_from_pause else ""
                if count >= self._config.max_whispers_per_turn:
                    self._cancel_collect_task(group_umo)
                    trigger_now = True
                    reply = ReplyPayload(
                        text=f"{wake_prefix}🌀 收到 {speaker_tag} 的行动指令{cast_banner}，小队立刻行动……"
                    )
                else:
                    self._start_collect_timer(group_umo)
                    lead = (
                        f"🤝 {speaker_tag} 率先采取了配合行动！"
                        if is_companion
                        else f"🌀 脑海里响起了 {speaker_tag} 的低语！"
                    )
                    at_hint = (
                        "或 `@我` " if self._config.whisper_capture_mode == "command_and_at" else ""
                    )
                    reply = ReplyPayload(
                        text=(
                            f"{wake_prefix}{lead}{cast_banner}\n"
                            f"⏳ 将在 {self._config.whisper_collect_seconds} 秒后汇总小队与低语并行动"
                            f"（其他群友可继续发 `/w` {at_hint}补充/配合，或发 `/trpg 立即行动` 提前结算）。"
                        )
                    )
            else:
                if count >= self._config.max_whispers_per_turn:
                    self._cancel_collect_task(group_umo)
                    trigger_now = True
                    reply = ReplyPayload(
                        text=f"🌀 已集齐 {count} 条队友行动与脑内低语{cast_banner}，立刻推进！"
                    )
                else:
                    action_word = "更新了" if is_update else "加入了"
                    kind_word = "队友配合行动" if is_companion else "脑内低语"
                    rem = self._remaining_collect_seconds(group_umo)
                    rem_tip = f"，约 {rem} 秒后结算" if rem is not None else ""
                    reply = ReplyPayload(
                        text=f"💭 {speaker_tag} {action_word}{kind_word}（当前共 {count} 条声音{rem_tip}）。{cast_banner}"
                    )

            if trigger_now:
                await self._resolve_turn_with_tracking(group_umo)
        return reply

    async def retract_whisper(self, group_umo: str, *, user_id: str) -> ReplyPayload:
        """撤回发言者本人当前尚未结算的待提交低语。"""
        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is None:
                return ReplyPayload(text="ℹ️ 当前群聊没有进行中的跑团。")
            if campaign.phase == CampaignPhase.RESOLVING:
                return ReplyPayload(text="⏳ 当前回合已在结算中，无法撤回本轮低语。")

            bucket = self._pending_whispers.get(group_umo)
            if not bucket or user_id not in bucket:
                return ReplyPayload(text="ℹ️ 你本回合尚未发送待结算的低语，无需撤回。")

            bucket.pop(user_id, None)
            remaining = len(bucket)
            if remaining == 0:
                self._cancel_collect_task(group_umo)
                if campaign.phase == CampaignPhase.COLLECTING:
                    campaign.phase = CampaignPhase.WAITING_WHISPERS
                    await self._storage.save_campaign(campaign)
                if campaign.phase == CampaignPhase.WAITING_WHISPERS:
                    self._maybe_schedule_idle_advance(group_umo)
                return ReplyPayload(
                    text="↩️ 已撤回你本回合的待结算低语（待结算队列已空，已恢复等待低语状态）。"
                )
            return ReplyPayload(
                text=f"↩️ 已撤回你本回合的待结算低语（当前还剩 {remaining} 条声音待结算）。"
            )

    async def clear_pending_whispers(self, group_umo: str) -> ReplyPayload:
        """清空当前群聊所有待结算低语并恢复等待态（常用于清理异常低语防卡死）。"""
        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is None:
                return ReplyPayload(text="ℹ️ 当前群聊没有进行中的跑团。")
            if campaign.phase == CampaignPhase.RESOLVING:
                return ReplyPayload(text="⏳ 当前回合正在结算中，请稍候再试。")

            bucket = self._pending_whispers.get(group_umo) or {}
            cleared_count = len(bucket)
            self._pending_whispers[group_umo] = {}
            self._cancel_collect_task(group_umo)
            if campaign.phase == CampaignPhase.COLLECTING:
                campaign.phase = CampaignPhase.WAITING_WHISPERS
                await self._storage.save_campaign(campaign)
            if campaign.phase == CampaignPhase.WAITING_WHISPERS:
                self._maybe_schedule_idle_advance(group_umo)

            if cleared_count == 0:
                return ReplyPayload(text="ℹ️ 当前没有待结算的低语，队列本来就是空的。")
            return ReplyPayload(
                text=(
                    f"🧹 已清空当前待结算的 {cleared_count} 条低语，"
                    "团状态已恢复等待低语，大家可重新发送 `/w`。"
                )
            )

    def _start_collect_timer(self, group_umo: str) -> None:
        self._cancel_collect_task(group_umo)
        if self._closing:
            return

        async def _timer_worker() -> None:
            try:
                await asyncio.sleep(self._config.whisper_collect_seconds)
                self._collect_deadlines.pop(group_umo, None)
                if self._closing:
                    return
                await self.resolve_turn(group_umo)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.exception("低语倒计时结算任务异常: %s", exc)

        self._collect_deadlines[group_umo] = (
            time.monotonic() + self._config.whisper_collect_seconds
        )
        self._collect_tasks[group_umo] = asyncio.create_task(_timer_worker())

    async def trigger_resolve_now(
        self,
        group_umo: str,
        *,
        operator_id: str = "",
        is_admin: bool = True,
    ) -> ReplyPayload | None:
        """提前结束收集窗口并立即结算当前回合；若无人低语则让主角立即自主抉择。"""
        autonomous = False
        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is None:
                return ReplyPayload(text="ℹ️ 当前没有进行中的跑团。")
            if campaign.phase == CampaignPhase.RESOLVING:
                return ReplyPayload(text="⏳ 当前回合已在结算中，请稍候。")
            if campaign.phase == CampaignPhase.PAUSED:
                return ReplyPayload(text="⏸️ 当前跑团已暂停，请先 `/trpg 继续`。")

            bucket = self._pending_whispers.get(group_umo) or {}
            if (
                self._config.restrict_sensitive_commands
                and operator_id
                and not is_admin
            ):
                active_members = await self._storage.list_party_members(
                    group_umo,
                    campaign_id=int(campaign.id or 0),
                    statuses=(PartyMemberStatus.ACTIVE,),
                    with_characters=False,
                )
                is_party_member = any(m.owner_user_id == operator_id for m in active_members)
                if bucket:
                    if operator_id not in bucket and not is_party_member:
                        return ReplyPayload(
                            text="⚠️ 为防大群误触，低语收集期间仅管理员、在队队友或本回合已发言群友可执行 `/trpg 立即行动`。"
                        )
                elif not is_party_member:
                    return ReplyPayload(
                        text="⚠️ 为防大群误触，无人低语时仅管理员或在队队友可执行 `/trpg 立即行动`（你可直接发 `/w <建议>` 参与本回合）。"
                    )

            if not bucket:
                autonomous = True
            self._cancel_all_timers(group_umo)
            await self._resolve_turn_with_tracking(group_umo, autonomous=autonomous)
        return None

    async def _resolve_turn_with_tracking(
        self,
        group_umo: str,
        *,
        autonomous: bool = False,
        scheduled_wake: bool = False,
    ) -> None:
        """在已持有群锁的情况下追踪活跃结算任务并执行回合结算。"""
        if self._closing or not self._storage.is_initialized:
            return
        if scheduled_wake:
            autonomous = True
        current_task = asyncio.current_task()
        if current_task is not None:
            self._active_resolve_tasks.add(current_task)
        try:
            await self._resolve_turn_locked(
                group_umo,
                autonomous=autonomous,
                scheduled_wake=scheduled_wake,
            )
        finally:
            if current_task is not None:
                self._active_resolve_tasks.discard(current_task)

    async def resolve_turn(
        self,
        group_umo: str,
        *,
        autonomous: bool = False,
        scheduled_wake: bool = False,
    ) -> None:
        """执行完整回合结算（POV 整合或自主抉择 -> DM 裁定 -> 真随机检定 -> DM 演绎 -> 生成下轮预设 -> 定时推进）。"""
        if self._closing or not self._storage.is_initialized:
            return
        async with self._get_lock(group_umo):
            await self._resolve_turn_with_tracking(
                group_umo,
                autonomous=autonomous,
                scheduled_wake=scheduled_wake,
            )

    async def _resolve_turn_locked(
        self,
        group_umo: str,
        *,
        autonomous: bool = False,
        scheduled_wake: bool = False,
    ) -> None:
        if True:
            if self._closing or not self._storage.is_initialized:
                return
            if not await self._storage.is_group_bound(group_umo):
                return
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is None:
                return

            bucket = self._pending_whispers.get(group_umo) or {}
            if scheduled_wake:
                # 工作日定时推进：仅在团仍处于暂停态且尚未收到群友新低语时执行单次推进
                if campaign.phase != CampaignPhase.PAUSED or bucket:
                    return
            elif autonomous:
                # 若倒计时到期瞬间群友已发来低语或团状态已变，则放弃自动推进，交给低语收集流程
                if campaign.phase != CampaignPhase.WAITING_WHISPERS or bucket:
                    return
            else:
                if campaign.phase not in (
                    CampaignPhase.WAITING_WHISPERS,
                    CampaignPhase.COLLECTING,
                ):
                    return
                if not bucket:
                    campaign.phase = CampaignPhase.WAITING_WHISPERS
                    await self._storage.save_campaign(campaign)
                    return

            character = await self._storage.get_character_by_id(campaign.character_id)
            if character is None:
                return

            all_party_members = await self._storage.list_party_members(
                group_umo,
                campaign_id=int(campaign.id or 0),
                statuses=(
                    PartyMemberStatus.ACTIVE,
                    PartyMemberStatus.PENDING_JOIN,
                    PartyMemberStatus.PENDING_LEAVE,
                ),
                with_characters=True,
            )
            active_members = [m for m in all_party_members if m.status == PartyMemberStatus.ACTIVE]
            pending_join_members = [
                m for m in all_party_members if m.status == PartyMemberStatus.PENDING_JOIN
            ]
            pending_leave_members = [
                m for m in all_party_members if m.status == PartyMemberStatus.PENDING_LEAVE
            ]
            active_companions = [m.character for m in active_members if m.character is not None]
            pending_join_chars = [
                m.character for m in pending_join_members if m.character is not None
            ]
            pending_leave_chars = [
                m.character for m in pending_leave_members if m.character is not None
            ]

            whispers = [] if autonomous else list(bucket.values())
            self._pending_whispers[group_umo] = {}
            self._cancel_all_timers(group_umo)

            pre_snapshot = build_snapshot(character, campaign, all_party_members)
            campaign.world_state.pre_resolve_phase = campaign.phase.value
            campaign.phase = CampaignPhase.RESOLVING
            await self._storage.save_campaign(campaign)

            recent_turns = await self._storage.get_recent_turns(
                int(campaign.id or 0), limit=self._config.recent_turns_window
            )

            committed = False
            try:
                turn_segments: list[ForwardSegment] = []

                # 1. Bot 第一视角抉择（无人干预超时自主选择 / 整合队友动作与群友低语）
                if autonomous:
                    pov = await self._llm.choose_autonomous_pov_action(
                        umo=group_umo,
                        character=character,
                        campaign=campaign,
                        recent_turns=recent_turns,
                        companions=active_companions,
                    )
                    bot_monologue = pov.monologue
                    bot_decision = pov.action
                    if scheduled_wake:
                        sched_time = self._format_workday_schedule_time()
                        turn_segments.append(
                            ForwardSegment(
                                sender=f"☀️ {character.name} · 工作日定时推进",
                                text=(
                                    f"☀️ 【工作日 {sched_time} 定时推进 · {character.name} 自主抉择】\n"
                                    f"「{bot_monologue}」\n"
                                    f"▶ 自主行动：{bot_decision}"
                                ),
                            )
                        )
                    else:
                        turn_segments.append(
                            ForwardSegment(
                                sender=f"⏱️ {character.name} · 无人干预自主抉择",
                                text=(
                                    f"⏱️ 【无人干预 · {character.name} 自主抉择】\n"
                                    f"「{bot_monologue}」\n"
                                    f"▶ 自主行动：{bot_decision}"
                                ),
                            )
                        )
                elif self._config.pov_mode == "dual_llm":
                    pov = await self._llm.synthesize_bot_pov_action(
                        umo=group_umo,
                        character=character,
                        campaign=campaign,
                        whispers=whispers,
                        recent_turns=recent_turns,
                        companions=active_companions,
                    )
                    bot_monologue = pov.monologue
                    bot_decision = pov.action
                    turn_segments.append(
                        ForwardSegment(
                            sender=f"🧠 {character.name} · 第一视角",
                            text=(
                                f"🧠 【{character.name} · 第一视角】\n"
                                f"「{bot_monologue}」\n"
                                f"▶ 最终行动：{bot_decision}"
                            ),
                        )
                    )
                else:
                    bot_monologue = ""
                    bot_decision = "；".join(
                        f"[队友·{w.character_name or w.user_name}] {w.content}"
                        if w.is_companion
                        else f"[{w.user_name}] {w.content}"
                        for w in whispers
                    )
                    turn_segments.append(
                        ForwardSegment(
                            sender=f"▶ {character.name} · 小队行动",
                            text=f"▶ 【{character.name} 与小队行动】{bot_decision}",
                        )
                    )

                # 1.5 非战斗轮主动辅助/治疗/增益技能权威即时结算（确保探索阶段放辅助技也能真扣蓝、回血/回SAN/挂增益）
                out_of_combat_changes: list[str] = []
                out_of_combat_logs: list[str] = []
                out_of_combat_casts: set[tuple[str, str]] = set()
                in_combat_before = bool(
                    campaign.world_state.combat is not None and campaign.world_state.combat.active
                )
                if not in_combat_before and whispers:
                    all_party = [character, *active_companions]
                    for ch in all_party:
                        ensure_character_abilities(ch)
                    utility_investigate_notes: list[str] = []
                    for w in whispers:
                        m_cast = _CAST_MARKER_RE.search(w.content)
                        if not m_cast:
                            continue
                        ab_name = m_cast.group(1).strip()
                        caster = (
                            next(
                                (c for c in active_companions if c.owner_user_id == w.user_id),
                                None,
                            )
                            if w.is_companion
                            else character
                        )
                        if (
                            caster is None
                            or caster.hp <= 0
                            or not rule_supports_abilities(caster.rule_system)
                        ):
                            continue
                        ab = find_character_ability(caster, ab_name, include_locked=False)
                        if (
                            ab is None
                            or ab.kind not in ("heal", "buff", "defend", "utility")
                            or ab.cd_left > 0
                            or caster.mp < ab.mp_cost
                            or (ab.san_cost > 0 and caster.san < ab.san_cost)
                            or (caster.name, ab.name) in out_of_combat_casts
                        ):
                            continue
                        caster.mp = max(0, caster.mp - ab.mp_cost)
                        if ab.san_cost > 0:
                            caster.san = max(0, caster.san - ab.san_cost)
                        if ab.cooldown > 0:
                            ab.cd_left = ab.cooldown
                        out_of_combat_casts.add((caster.name, ab.name))
                        prefix = f"[{caster.name}] " if caster.name != character.name else ""
                        if ab.mp_cost > 0:
                            out_of_combat_changes.append(
                                f"{prefix}✨ MP -{ab.mp_cost}({caster.mp}/{caster.mp_max})"
                            )
                        if ab.san_cost > 0:
                            lbl = "SAN" if caster.rule_system == RuleSystem.COC7_LITE else "精神"
                            out_of_combat_changes.append(
                                f"{prefix}🧠 {lbl} -{ab.san_cost}({caster.san}/{caster.san_max})"
                            )
                        if ab.target_scope == "all_allies":
                            targets = list(all_party)
                        elif ab.target_scope == "self":
                            targets = [caster]
                        else:
                            # 尝试按低语内容匹配指定队友名，否则治疗选血量最低，稳心选 SAN 最低
                            explicit_t = next(
                                (c for c in all_party if c.name in w.content and c.name != ab.name),
                                None,
                            )
                            if explicit_t is not None:
                                targets = [explicit_t]
                            elif ab.kind == "heal":
                                targets = [min(all_party, key=lambda a: a.hp / max(1, a.hp_max))]
                            elif ab.san_restore > 0:
                                targets = [min(all_party, key=lambda a: a.san / max(1, a.san_max))]
                            else:
                                targets = [caster]
                        sub_notes: list[str] = []
                        if ab.san_cost > 0:
                            sub_notes.append(f"代价-{ab.san_cost}SAN")
                        if ab.kind == "heal" or (ab.kind == "defend" and ab.damage_expr):
                            heal_amt, heal_detail = roll_damage(
                                ab.damage_expr,
                                rule_system=campaign.rule_system,
                                is_heal=True,
                            )
                            for tgt in targets:
                                old_hp = tgt.hp
                                tgt.hp = min(tgt.hp_max, tgt.hp + heal_amt)
                                if old_hp <= 0 and tgt.hp > 0 and "濒死" in tgt.conditions:
                                    tgt.conditions.remove("濒死")
                                bleed_cleared: list[str] = []
                                if ab.kind == "heal" and ab.tier == "advanced":
                                    bleed_cleared = [
                                        c for c in tgt.conditions if any(k in c for k in ("流血", "失血", "出血"))
                                    ]
                                    if bleed_cleared:
                                        tgt.conditions = [c for c in tgt.conditions if c not in bleed_cleared]
                                sub_notes.append(
                                    f"{tgt.name} HP {old_hp}→{tgt.hp}"
                                    + ("(止血)" if bleed_cleared else "")
                                )
                                t_pref = f"[{tgt.name}] " if tgt.name != character.name else ""
                                out_of_combat_changes.append(
                                    f"{t_pref}💚 HP {old_hp}→{tgt.hp}（{ab.name} {heal_detail}"
                                    + (f" · 解除{'/'.join(bleed_cleared)}" if bleed_cleared else "")
                                    + "）"
                                )
                        for tgt in targets:
                            if ab.apply_condition and ab.apply_condition not in tgt.conditions and len(tgt.conditions) < 8:
                                tgt.conditions.append(ab.apply_condition)
                                sub_notes.append(f"{tgt.name}+{ab.apply_condition}")
                                t_pref = f"[{tgt.name}] " if tgt.name != character.name else ""
                                out_of_combat_changes.append(
                                    f"{t_pref}✨ 获得[{ab.apply_condition}]（{ab.name}）"
                                )
                            san_cap = effective_san_restore_cap(tgt)
                            if ab.san_restore > 0 and tgt.san < san_cap:
                                old_s = tgt.san
                                tgt.san = min(san_cap, tgt.san + ab.san_restore)
                                if tgt.san > old_s:
                                    lbl = "SAN" if tgt.rule_system == RuleSystem.COC7_LITE else "精神"
                                    sub_notes.append(f"{tgt.name} {lbl}+{tgt.san - old_s}")
                                    t_pref = f"[{tgt.name}] " if tgt.name != character.name else ""
                                    out_of_combat_changes.append(
                                        f"{t_pref}🧠 {lbl} {old_s}→{tgt.san} (+{tgt.san - old_s})"
                                    )
                        if ab.kind == "utility":
                            utility_investigate_notes.append(
                                f"{caster.name}运用【{ab.name}】({ab.skill_or_stat or '调查'})"
                            )
                        out_of_combat_logs.append(
                            f"⚡ {caster.name} 施放【{ab.name}】({'、'.join(sub_notes) or ab.kind_label_zh})"
                        )
                    if out_of_combat_logs:
                        turn_segments.append(
                            ForwardSegment(
                                sender="⚡ 主动技能结算（非战斗辅助/调查）",
                                text="\n".join(out_of_combat_logs),
                            )
                        )
                        extra_utility_hint = (
                            f"；已动用专业调查技：{'、'.join(utility_investigate_notes)}，"
                            "请结合角色专业手段给予实质细节回报，若检定成功优先揭示隐藏线索、机关细节或目标弱点"
                            if utility_investigate_notes
                            else ""
                        )
                        bot_decision = f"{bot_decision}（已触发辅助技能：{'; '.join(out_of_combat_logs)}{extra_utility_hint}）"

                # 2. DM 阶段 1：判断是否需要检定 / 展开或推进半战术先攻战斗轮
                was_protag_dying = (
                    character.hp <= 0 or campaign.world_state.protag_dying_turns > 0
                )
                adj = await self._llm.dm_adjudicate_action(
                    umo=group_umo,
                    character=character,
                    campaign=campaign,
                    bot_action=bot_decision,
                    recent_turns=recent_turns,
                    companions=active_companions,
                    pending_join=pending_join_chars,
                    pending_leave=pending_leave_chars,
                )

                check_req: CheckRequest | None = None
                dice_res: DiceResult | None = None
                combat_changes: list[str] = list(out_of_combat_changes)
                combat_ended_notice = ""
                combat_started_this_turn = False
                combat_started_summary = ""

                # 若 DM 在阶段 1 宣布遇敌（如玩家先手开打），立刻初始化结构化战斗并掷全员先攻
                if (
                    adj.start_combat
                    and (campaign.world_state.combat is None or not campaign.world_state.combat.active)
                ):
                    new_combat = initialize_combat_state(
                        adj.start_combat,
                        rule_system=campaign.rule_system,
                        character=character,
                        companions=active_companions,
                    )
                    if new_combat is not None:
                        campaign.world_state.combat = new_combat
                        combat_started_this_turn = True
                        combat_started_summary = new_combat.summary
                        combat_changes.append("⚔️ 遭遇战斗！已掷出全员先攻顺位")

                in_active_combat = bool(
                    campaign.world_state.combat is not None and campaign.world_state.combat.active
                )
                ran_combat_round = False

                if adj.need_check and in_active_combat:
                    ran_combat_round = True
                    assert campaign.world_state.combat is not None
                    # 战斗防呆兜底：若玩家已通过 `/w 用 <技能名>` 明确锁定技能但 DM 阶段 1 漏填 ability_name，自动补全绑定
                    planned_actions = list(adj.combat_actions)
                    if whispers:
                        for w in whispers:
                            m_cast = _CAST_MARKER_RE.search(w.content)
                            if not m_cast:
                                continue
                            ab_name = m_cast.group(1).strip()
                            caster = (
                                next(
                                    (c for c in active_companions if c.owner_user_id == w.user_id),
                                    None,
                                )
                                if w.is_companion
                                else character
                            )
                            if caster is None or caster.hp <= 0:
                                continue
                            ab = find_character_ability(caster, ab_name, include_locked=False)
                            if ab is None or (caster.name, ab.name) in out_of_combat_casts:
                                continue
                            existing_spec = next(
                                (
                                    s
                                    for s in planned_actions
                                    if s.side == "ally"
                                    and (
                                        s.actor_name == caster.name
                                        or (s.actor_name and s.actor_name in caster.name)
                                    )
                                ),
                                None,
                            )
                            if existing_spec is not None:
                                if not existing_spec.ability_name:
                                    existing_spec.ability_name = ab.name
                            else:
                                planned_actions.append(
                                    CombatActionSpec(
                                        actor_name=caster.name,
                                        side="ally",
                                        action_type="buff" if ab.kind == "utility" else ab.kind,
                                        ability_name=ab.name,
                                        reason=f"主动释放 {ab.name}",
                                    )
                                )
                    combat_outcome = resolve_combat_round(
                        rule_system=campaign.rule_system,
                        combat=campaign.world_state.combat,
                        character=character,
                        companions=active_companions,
                        planned_actions=planned_actions,
                    )
                    dice_res = combat_outcome.primary_dice_result
                    combat_changes.extend(combat_outcome.changes)
                    turn_segments.append(
                        ForwardSegment(
                            sender=f"⚔️ 先攻结算 · 第 {combat_outcome.round_no} 战斗轮",
                            text=combat_outcome.build_broadcast_text(campaign.world_state.combat),
                        )
                    )
                    resolved = await self._llm.dm_resolve_checked_action(
                        umo=group_umo,
                        character=character,
                        campaign=campaign,
                        bot_action=bot_decision,
                        dice_result=dice_res,
                        recent_turns=recent_turns,
                        companions=active_companions,
                        pending_join=pending_join_chars,
                        pending_leave=pending_leave_chars,
                        combat_summary=combat_outcome.build_prompt_summary(
                            campaign.world_state.combat
                        ),
                    )
                    dm_narration = resolved.narration
                    state_patch = resolved.state_patch
                    # 战斗轮权威护栏：本轮伤害与治疗已由引擎按先攻结算，强制屏蔽 DM 阶段 2 的 hp_delta 防止幻觉双重扣血
                    state_patch.hp_delta = 0
                    for sub_patch_dict in state_patch.companion_patches.values():
                        if isinstance(sub_patch_dict, dict):
                            sub_patch_dict["hp_delta"] = 0
                    if combat_outcome.all_enemies_defeated:
                        campaign.world_state.combat.active = False
                        combat_ended_notice = "🏆 战斗胜利！全部敌方目标已被击倒，退出战斗轮。"
                        living_members = [
                            m_ch for m_ch in (character, *active_companions) if m_ch.hp > 0
                        ]
                        for member_ch in living_members:
                            member_ch.growth_points += 1
                        if campaign.rule_system == RuleSystem.DND5E_LITE:
                            combat_xp = calculate_dnd_combat_xp(
                                campaign.world_state.combat.enemies,
                                len(living_members),
                            )
                            combat_changes.extend(
                                grant_party_dnd_xp(
                                    character,
                                    active_companions,
                                    combat_xp,
                                    reason="战斗胜利",
                                )
                            )
                    elif combat_outcome.escaped:
                        campaign.world_state.combat.active = False
                        combat_ended_notice = "🏃 撤退成功！小队顺利脱离战局。"
                    # 战斗轮高阶技能觉醒判定（需前置历练：战斗大成功顿悟 / 血量≤20%绝境突破 / 高阶战绩达标）
                    for member_ch in (character, *active_companions):
                        is_crit_actor = member_ch.name in combat_outcome.critical_actors
                        if (
                            campaign.rule_system == RuleSystem.DND5E_LITE
                            and is_crit_actor
                            and member_ch.hp > 0
                        ):
                            combat_changes.extend(
                                grant_dnd_xp(
                                    member_ch,
                                    10,
                                    reason="战斗大成功",
                                    emit_gain_notice=True,
                                    prefix=member_ch.name if member_ch.name != character.name else "",
                                )
                            )
                        ev_type = "combat_critical" if is_crit_actor else "combat"
                        combat_changes.extend(
                            check_and_unlock_advanced_abilities(member_ch, event_type=ev_type)
                        )
                elif adj.need_check and len(adj.check_requests) >= 2:
                    # 非战斗探索多角色并发检定
                    multi_lines: list[str] = ["🎲 小队协同并发检定结算"]
                    prompt_lines: list[str] = ["【本回合小队多名成员并发真随机检定结果（不可更改）】"]
                    for idx, req_item in enumerate(adj.check_requests, 1):
                        actor_char = character
                        if req_item.actor_name:
                            matched_actor = next(
                                (
                                    c
                                    for c in active_companions
                                    if c.name == req_item.actor_name
                                    or req_item.actor_name in c.name
                                    or (c.owner_name and c.owner_name == req_item.actor_name)
                                ),
                                None,
                            )
                            if matched_actor is not None:
                                actor_char = matched_actor
                        res_item = perform_check(actor_char, req_item)
                        # 非战斗探索检定生效后即消耗本次临时增益，避免单次 Buff 永久滞留全探索阶段
                        clear_combat_temp_buffs([actor_char])
                        mark_note = record_check_growth(actor_char, res_item)
                        if mark_note:
                            combat_changes.append(mark_note)
                        if campaign.rule_system == RuleSystem.DND5E_LITE and actor_char.hp > 0:
                            chk_xp = (
                                20
                                if res_item.outcome == CheckOutcome.CRITICAL_SUCCESS
                                else (10 if res_item.outcome == CheckOutcome.SUCCESS else 0)
                            )
                            if chk_xp > 0:
                                combat_changes.extend(
                                    grant_dnd_xp(
                                        actor_char,
                                        chk_xp,
                                        reason=f"{res_item.skill_or_stat}检定{res_item.outcome.label_zh}",
                                        emit_gain_notice=True,
                                        prefix=actor_char.name
                                        if actor_char.name != character.name
                                        else "",
                                    )
                                )
                                if req_item.assist_by:
                                    helper = next(
                                        (
                                            h
                                            for h in (character, *active_companions)
                                            if h.hp > 0
                                            and h.name != actor_char.name
                                            and (
                                                h.name == req_item.assist_by
                                                or req_item.assist_by in h.name
                                                or (h.owner_name and h.owner_name == req_item.assist_by)
                                            )
                                        ),
                                        None,
                                    )
                                    if helper is not None:
                                        combat_changes.extend(
                                            grant_dnd_xp(
                                                helper,
                                                5,
                                                reason="协助检定",
                                                emit_gain_notice=True,
                                                prefix=helper.name
                                                if helper.name != character.name
                                                else "",
                                            )
                                        )
                        combat_changes.extend(
                            check_and_unlock_advanced_abilities(
                                actor_char,
                                event_type="critical"
                                if res_item.outcome == CheckOutcome.CRITICAL_SUCCESS
                                else "",
                            )
                        )
                        if dice_res is None or actor_char.name == character.name:
                            check_req = req_item
                            dice_res = res_item
                        assist_tag = f"（🤝{req_item.assist_by}协助）" if req_item.assist_by else ""
                        reason_tag = f"·{req_item.reason}" if req_item.reason else ""
                        line = f"{idx}. {actor_char.name}{assist_tag}{reason_tag}｜{res_item.detail}"
                        multi_lines.append(line)
                        prompt_lines.append(f"- {line}")
                    turn_segments.append(
                        ForwardSegment(
                            sender=f"🎲 并发检定骰点（{len(adj.check_requests)} 人）",
                            text="\n".join(multi_lines),
                        )
                    )
                    resolved = await self._llm.dm_resolve_checked_action(
                        umo=group_umo,
                        character=character,
                        campaign=campaign,
                        bot_action=bot_decision,
                        dice_result=dice_res,
                        recent_turns=recent_turns,
                        companions=active_companions,
                        pending_join=pending_join_chars,
                        pending_leave=pending_leave_chars,
                        multi_check_summary="\n".join(prompt_lines),
                    )
                    dm_narration = resolved.narration
                    state_patch = resolved.state_patch
                elif adj.need_check and adj.check_request is not None:
                    check_req = adj.check_request
                    actor_char = character
                    if check_req.actor_name:
                        matched_actor = next(
                            (
                                c
                                for c in active_companions
                                if c.name == check_req.actor_name
                                or check_req.actor_name in c.name
                                or (c.owner_name and c.owner_name == check_req.actor_name)
                            ),
                            None,
                        )
                        if matched_actor is not None:
                            actor_char = matched_actor
                    dice_res = perform_check(actor_char, check_req)
                    # 非战斗探索检定生效后即消耗本次临时增益，避免单次 Buff 永久滞留全探索阶段
                    clear_combat_temp_buffs([actor_char])
                    mark_note = record_check_growth(actor_char, dice_res)
                    if mark_note:
                        combat_changes.append(mark_note)
                    if campaign.rule_system == RuleSystem.DND5E_LITE and actor_char.hp > 0:
                        chk_xp = (
                            20
                            if dice_res.outcome == CheckOutcome.CRITICAL_SUCCESS
                            else (10 if dice_res.outcome == CheckOutcome.SUCCESS else 0)
                        )
                        if chk_xp > 0:
                            combat_changes.extend(
                                grant_dnd_xp(
                                    actor_char,
                                    chk_xp,
                                    reason=f"{dice_res.skill_or_stat}检定{dice_res.outcome.label_zh}",
                                    emit_gain_notice=True,
                                    prefix=actor_char.name
                                    if actor_char.name != character.name
                                    else "",
                                )
                            )
                            if check_req.assist_by:
                                helper = next(
                                    (
                                        h
                                        for h in (character, *active_companions)
                                        if h.hp > 0
                                        and h.name != actor_char.name
                                        and (
                                            h.name == check_req.assist_by
                                            or check_req.assist_by in h.name
                                            or (h.owner_name and h.owner_name == check_req.assist_by)
                                        )
                                    ),
                                    None,
                                )
                                if helper is not None:
                                    combat_changes.extend(
                                        grant_dnd_xp(
                                            helper,
                                            5,
                                            reason="协助检定",
                                            emit_gain_notice=True,
                                            prefix=helper.name
                                            if helper.name != character.name
                                            else "",
                                        )
                                    )
                    combat_changes.extend(
                        check_and_unlock_advanced_abilities(
                            actor_char,
                            event_type="critical"
                            if dice_res.outcome == CheckOutcome.CRITICAL_SUCCESS
                            else "",
                        )
                    )
                    turn_segments.append(
                        ForwardSegment(
                            sender=f"🎲 检定骰点 · {actor_char.name}",
                            text=format_dice_broadcast(
                                dice_res,
                                check_req.reason,
                                actor_name=actor_char.name,
                                assist_by=check_req.assist_by,
                            ),
                        )
                    )
                    # 3. DM 阶段 2：依据真随机骰点演绎结果
                    resolved = await self._llm.dm_resolve_checked_action(
                        umo=group_umo,
                        character=character,
                        campaign=campaign,
                        bot_action=bot_decision,
                        dice_result=dice_res,
                        recent_turns=recent_turns,
                        companions=active_companions,
                        pending_join=pending_join_chars,
                        pending_leave=pending_leave_chars,
                    )
                    dm_narration = resolved.narration
                    state_patch = resolved.state_patch
                else:
                    dm_narration = adj.narration
                    state_patch = adj.state_patch or StatePatch()
                    if adj.end_combat and campaign.world_state.combat is not None:
                        campaign.world_state.combat.active = False
                        reset_ability_cooldowns([character, *active_companions])
                        clear_combat_temp_buffs([character, *active_companions])
                        combat_ended_notice = "🏳️ 战局平息，已退出战斗轮。"

                # 3.5 非战斗回合统一结算未进战斗的进攻/控场技能消耗与全队冷却推进（含自主回合）
                if not ran_combat_round:
                    all_party_ooc = [character, *active_companions]
                    for ch in all_party_ooc:
                        ensure_character_abilities(ch)
                    if whispers:
                        for w in whispers:
                            m_cast = _CAST_MARKER_RE.search(w.content)
                            if not m_cast:
                                continue
                            ab_name = m_cast.group(1).strip()
                            caster = (
                                next(
                                    (c for c in active_companions if c.owner_user_id == w.user_id),
                                    None,
                                )
                                if w.is_companion
                                else character
                            )
                            if (
                                caster is None
                                or caster.hp <= 0
                                or not rule_supports_abilities(caster.rule_system)
                            ):
                                continue
                            ab = find_character_ability(caster, ab_name, include_locked=False)
                            if (
                                ab is None
                                or (caster.name, ab.name) in out_of_combat_casts
                                or ab.cd_left > 0
                                or caster.mp < ab.mp_cost
                                or (ab.san_cost > 0 and caster.san < ab.san_cost)
                            ):
                                continue
                            caster.mp = max(0, caster.mp - ab.mp_cost)
                            if ab.san_cost > 0:
                                caster.san = max(0, caster.san - ab.san_cost)
                            if ab.cooldown > 0:
                                ab.cd_left = ab.cooldown
                            out_of_combat_casts.add((caster.name, ab.name))
                            prefix = f"[{caster.name}] " if caster.name != character.name else ""
                            if ab.mp_cost > 0:
                                combat_changes.append(
                                    f"{prefix}✨ MP -{ab.mp_cost}({caster.mp}/{caster.mp_max})（{ab.name}）"
                                )
                            if ab.san_cost > 0:
                                lbl = "SAN" if caster.rule_system == RuleSystem.COC7_LITE else "精神"
                                combat_changes.append(
                                    f"{prefix}🧠 {lbl} -{ab.san_cost}({caster.san}/{caster.san_max})（{ab.name}）"
                                )
                    tick_ability_cooldowns(all_party_ooc, skip_keys=out_of_combat_casts)

                # 4. 权威状态校验与更新（主角 + 全体随行队友）
                previous_location = campaign.world_state.scene_location
                companions_for_patch = [*active_companions, *pending_join_chars]
                patch_changes = apply_state_patch(
                    character,
                    campaign.world_state,
                    state_patch,
                    companions=companions_for_patch,
                    scenario_secret=campaign.scenario_secret,
                )
                dot_hot_changes = apply_turn_condition_effects(
                    character,
                    companions=companions_for_patch,
                )
                changes = [*combat_changes, *patch_changes, *dot_hot_changes]
                campaign.world_state.current_narration = dm_narration
                campaign.turn_count += 1

                # 若 DM 在阶段 2 叙事末尾宣布新遇敌，立即展开结构化战斗与先攻面板
                if (
                    state_patch.start_combat
                    and (campaign.world_state.combat is None or not campaign.world_state.combat.active)
                ):
                    new_combat = initialize_combat_state(
                        state_patch.start_combat,
                        rule_system=campaign.rule_system,
                        character=character,
                        companions=companions_for_patch,
                    )
                    if new_combat is not None:
                        campaign.world_state.combat = new_combat
                        combat_started_this_turn = True
                        combat_started_summary = new_combat.summary
                        changes.append("⚔️ 遭遇战斗！已掷出全员先攻顺位")

                # 若因环境补丁导致敌人全灭，自动结束战斗、清理临时状态并补发战利品经验
                if (
                    campaign.world_state.combat is not None
                    and campaign.world_state.combat.active
                    and not campaign.world_state.combat.alive_enemies
                ):
                    campaign.world_state.combat.active = False
                    reset_ability_cooldowns([character, *active_companions])
                    clear_combat_temp_buffs([character, *active_companions])
                    if not combat_ended_notice:
                        combat_ended_notice = "🏆 战斗胜利！全部敌方目标已被击倒，退出战斗轮。"
                    living_after_patch = [
                        m_ch for m_ch in (character, *active_companions) if m_ch.hp > 0
                    ]
                    for member_ch in living_after_patch:
                        member_ch.growth_points += 1
                    if campaign.rule_system == RuleSystem.DND5E_LITE:
                        combat_xp = calculate_dnd_combat_xp(
                            campaign.world_state.combat.enemies,
                            len(living_after_patch),
                        )
                        changes.extend(
                            grant_party_dnd_xp(
                                character,
                                active_companions,
                                combat_xp,
                                reason="战斗胜利",
                            )
                        )
                if combat_ended_notice:
                    changes.append(combat_ended_notice)

                # 兜底统一清理：若本回合结束时已脱离战斗，确保全队临时 Buff 与冷却均已重置
                if (in_combat_before or combat_started_this_turn) and (
                    campaign.world_state.combat is None or not campaign.world_state.combat.active
                ):
                    reset_ability_cooldowns([character, *companions_for_patch])
                    clear_combat_temp_buffs([character, *companions_for_patch])

                # 若插件在 LLM 等待期间已触发卸载/热重载，直接静默中止，避免写入已关闭的数据库
                if self._closing or not self._storage.is_initialized:
                    return

                # 暂存本回合的剧情合流转正与体面离队（待本回合全部 LLM 阶段完成后原子落库）
                joined_names: list[str] = []
                updated_party_members = []
                for m in pending_join_members:
                    m.status = PartyMemberStatus.ACTIVE
                    m.joined_turn = campaign.turn_count
                    updated_party_members.append(m)
                    if m.character is not None:
                        joined_names.append(m.character.name)
                        changes.append(f"🤝 新队友入队合流：{m.character.name}")
                for m in pending_leave_members:
                    m.status = PartyMemberStatus.LEFT
                    updated_party_members.append(m)
                    if m.character is not None:
                        changes.append(f"👋 队友体面离队：{m.character.name}")

                next_active_companions = [
                    m.character
                    for m in [*active_members, *pending_join_members]
                    if m.status == PartyMemberStatus.ACTIVE and m.character is not None
                ]

                # 若战斗仍在进行且有新队友合流，同步补掷新成员先攻
                if (
                    campaign.world_state.combat is not None
                    and campaign.world_state.combat.active
                    and joined_names
                ):
                    sync_combat_initiative(
                        campaign.world_state.combat,
                        rule_system=campaign.rule_system,
                        character=character,
                        companions=next_active_companions,
                    )

                # 判断是否自然结团、主角濒死 2 回合抢救窗口或全队团灭
                ended = bool(state_patch.campaign_ended)
                if character.hp > 0:
                    if was_protag_dying or campaign.world_state.protag_dying_turns > 0:
                        campaign.world_state.protag_dying_turns = 0
                        if "濒死" in character.conditions:
                            character.conditions.remove("濒死")
                        if not any("脱离濒死" in c for c in changes):
                            changes.append(f"💚 {character.name} 被成功拉起，脱离濒死！")
                        changes.extend(
                            check_and_unlock_advanced_abilities(character, event_type="revive")
                        )
                else:
                    if "濒死" not in character.conditions:
                        character.conditions.append("濒死")
                    has_living_companion = any(c.hp > 0 for c in next_active_companions)
                    party_wiped = bool(next_active_companions) and not has_living_companion
                    if party_wiped:
                        character.status = CharacterStatus.DEAD
                        campaign.world_state.protag_dying_turns = 0
                        ended = True
                        if not state_patch.ending_type:
                            state_patch.ending_type = "小队全员濒死团灭"
                        changes.append("💀 小队全员重伤倒地，冒险遗憾落幕……")
                    elif not was_protag_dying:
                        campaign.world_state.protag_dying_turns = 2
                        changes.append(
                            f"🚨 {character.name} 重伤濒死倒地！剩余 2 回合抢救窗口（快急救/治疗/灌药）"
                        )
                    else:
                        remaining = max(0, campaign.world_state.protag_dying_turns - 1)
                        campaign.world_state.protag_dying_turns = remaining
                        if remaining <= 0:
                            character.status = CharacterStatus.DEAD
                            ended = True
                            if not state_patch.ending_type:
                                state_patch.ending_type = "主角重伤不治阵亡"
                            changes.append(f"💀 {character.name} 抢救超时，重伤不治阵亡……")
                        else:
                            changes.append(
                                f"🚨 {character.name} 仍在濒死状态！仅剩 {remaining} 回合抢救机会！"
                            )
                if not ended and character.rule_system == RuleSystem.COC7_LITE and character.san <= 0:
                    ended = True
                    if not state_patch.ending_type:
                        state_patch.ending_type = "主角理智彻底崩解"

                # 关键节点三层审批（先审批再更新 visited_locations）
                cg_decision = evaluate_key_moment(
                    campaign=campaign,
                    character=character,
                    patch=state_patch,
                    dice_result=dice_res,
                    previous_location=previous_location,
                    joined_names=joined_names,
                    combat_started=combat_started_this_turn,
                    combat_summary=combat_started_summary,
                    ended=ended,
                    cooldown_turns=self._config.cg_cooldown_turns,
                    max_auto_cg=self._config.max_auto_cg_per_campaign,
                )
                cur_loc = campaign.world_state.scene_location.strip()
                if cur_loc and cur_loc not in campaign.world_state.visited_locations:
                    campaign.world_state.visited_locations.append(cur_loc)
                will_draw_cg = cg_decision.should_draw and self._is_image_gen_ready()
                if will_draw_cg:
                    campaign.world_state.auto_cg_count += 1
                    campaign.world_state.last_cg_turn = campaign.turn_count

                campaign.phase = (
                    CampaignPhase.ENDED if ended else CampaignPhase.WAITING_WHISPERS
                )

                turn_record = TurnRecord(
                    campaign_id=int(campaign.id or 0),
                    turn_no=campaign.turn_count,
                    whispers=whispers,
                    bot_monologue=bot_monologue,
                    bot_decision=bot_decision,
                    check_request=check_req,
                    dice_result=dice_res,
                    dm_narration=dm_narration,
                    state_patch=state_patch,
                    pre_snapshot=pre_snapshot,
                )

                # 若尚未结团，先由主视角 LLM 为新场景拟定下一轮预设行动，再原子落库避免中断产生幽灵回合
                pov_reaction = ""
                auto_scheduled = False
                auto_limit_hit = False
                if not ended:
                    updated_recent = [*recent_turns, turn_record][-self._config.recent_turns_window :]
                    pov_reaction = await self._refresh_pov_proposals(
                        group_umo=group_umo,
                        character=character,
                        campaign=campaign,
                        scene_narration=dm_narration,
                        recent_turns=updated_recent,
                        companions=next_active_companions,
                    )
                    if scheduled_wake:
                        # 工作日定时推进严格只推进一次，推完后维持休眠暂停态，避免连环空转
                        campaign.phase = CampaignPhase.PAUSED
                    else:
                        if autonomous:
                            self._consecutive_auto_turns[group_umo] = (
                                self._consecutive_auto_turns.get(group_umo, 0) + 1
                            )
                        else:
                            self._consecutive_auto_turns[group_umo] = 0

                        auto_limit_hit = self._is_auto_advance_paused_by_limit(group_umo)
                        if auto_limit_hit:
                            # 触达连续无人干预上限：自动切入休眠存档（PAUSED），绝不长期占坑影响群聊
                            campaign.phase = CampaignPhase.PAUSED
                else:
                    self._consecutive_auto_turns.pop(group_umo, None)

                # 提交前再次确认未关停且群仍处于绑定状态
                if (
                    self._closing
                    or not self._storage.is_initialized
                    or not await self._storage.is_group_bound(group_umo)
                ):
                    return

                campaign.world_state.pre_resolve_phase = ""
                await self._storage.commit_turn_resolution(
                    campaign=campaign,
                    character=character,
                    turn=turn_record,
                    companions=companions_for_patch,
                    party_members=updated_party_members,
                )
                committed = True
                if not ended and not auto_limit_hit and not scheduled_wake:
                    auto_scheduled = self._maybe_schedule_idle_advance(group_umo)
                if ended:
                    # 严格一团一卡：剧情自然完结或主角阵亡/失智后自动归档本局全部存活角色卡
                    try:
                        await self._archive_session_characters(group_umo)
                    except Exception as arch_exc:
                        logger.warning("结团自动归档角色卡异常（本回合已落库）: %s", arch_exc)

                # 5. 将整回合（主角决策 + 骰点 + DM演绎 + 状态变动 + 下轮预设 + 可选战报）合并为 1 条多分段聊天记录推送
                scene_payload = self._build_scene_payload(
                    campaign=campaign,
                    character=character,
                    narration=dm_narration,
                    changes=changes,
                    companions=next_active_companions,
                    pov_reaction=pov_reaction,
                    is_opening=False,
                    ended=ended,
                    ending_type=state_patch.ending_type,
                    auto_scheduled=auto_scheduled,
                    auto_limit_hit=auto_limit_hit,
                    scheduled_wake=scheduled_wake,
                )
                turn_segments.extend(scene_payload.segments)

                if ended:
                    all_turns = await self._storage.get_all_turns(int(campaign.id or 0))
                    epilogue = ""
                    try:
                        epilogue = (
                            await self._llm.generate_campaign_epilogue(
                                umo=group_umo,
                                character=character,
                                campaign=campaign,
                                turns=all_turns,
                                ending_type=state_patch.ending_type,
                                companions=next_active_companions,
                            )
                        ).strip()
                    except Exception as exc:
                        logger.warning(
                            "终幕后日谈 LLM 生成失败（%s），将跳过后日谈直接推送战报",
                            format_llm_error(exc),
                        )
                    if epilogue:
                        campaign.world_state.ending_summary = epilogue
                        try:
                            await self._storage.save_campaign(campaign)
                        except Exception as save_exc:
                            logger.warning("保存终幕后日谈失败: %s", save_exc)
                        turn_segments.append(
                            ForwardSegment(
                                sender=f"🌅 终幕后日谈 · 《{campaign.title}》",
                                text=epilogue,
                            )
                        )
                    try:
                        report = await self._llm.generate_campaign_report(
                            umo=group_umo,
                            character=character,
                            campaign=campaign,
                            turns=all_turns,
                        )
                    except Exception as exc:
                        err_desc = format_llm_error(exc)
                        logger.warning("终局战报 LLM 生成失败（%s）", err_desc)
                        report = (
                            f"⚠️ 终局战报生成失败：{err_desc}\n"
                            f"《{campaign.title}》已顺利完结存档，稍后可发送 `/trpg 战报` 重新生成详细战报。"
                        )
                    turn_segments.append(
                        ForwardSegment(
                            sender=f"🏁 冒险落幕 · 《{campaign.title}》战报",
                            text=(
                                f"{report}\n\n"
                                "📦 本局角色卡已按【一团一卡】自动归档留念。开启下一局请先发 `/trpg 选团 <模组名或主题>` 再重新车卡。"
                            ),
                        )
                    )

                try:
                    await self._messenger.send(group_umo, ReplyPayload(segments=turn_segments))
                except Exception as send_exc:
                    logger.warning("回合结果已原子落库，但群聊主动推送失败: %s", send_exc)

                # 5.5 若命中关键节点，后台异步补发日系场景 CG（不阻塞文字回合）
                if will_draw_cg:
                    # 刷新主角与在队/刚合流队友的最新立绘路径，避免回合结算期间刚落成的立绘漏带入 CG
                    cg_character = character
                    if character.id is not None:
                        latest_protag = await self._storage.get_character_by_id(int(character.id))
                        if latest_protag is not None and latest_protag.portrait_path:
                            cg_character.portrait_path = latest_protag.portrait_path
                    cg_companions: list[CharacterSheet] = []
                    for comp in next_active_companions:
                        if comp.id is not None:
                            latest_comp = await self._storage.get_character_by_id(int(comp.id))
                            if latest_comp is not None and latest_comp.portrait_path:
                                comp.portrait_path = latest_comp.portrait_path
                        cg_companions.append(comp)
                    self._schedule_scene_cg(
                        group_umo=group_umo,
                        campaign=campaign,
                        character=cg_character,
                        companions=cg_companions,
                        narration=dm_narration,
                        trigger_reason=cg_decision.reason,
                        cg_hint=state_patch.cg_prompt_hint,
                        joined_names=joined_names,
                    )

                # 6. 定期滚动摘要压缩（后台静默落库，不打扰群聊）
                if (
                    not ended
                    and campaign.turn_count > 0
                    and campaign.turn_count % self._config.summary_interval_turns == 0
                ):
                    try:
                        latest_chunk = await self._storage.get_recent_turns(
                            int(campaign.id or 0), limit=self._config.summary_interval_turns
                        )
                        campaign.story_summary = await self._llm.summarize_story(
                            umo=group_umo,
                            existing_summary=campaign.story_summary,
                            turns=latest_chunk,
                        )
                        await self._storage.save_campaign(campaign)
                    except Exception as exc:
                        logger.warning(
                            "后台滚动剧情摘要压缩失败（%s），将在后续回合重试",
                            format_llm_error(exc),
                        )

            except Exception as exc:
                err_desc = format_llm_error(exc)
                if committed:
                    logger.exception("回合已提交落库，提交后副效应处理异常（不会回滚状态）: %s", err_desc)
                    return
                if self._closing or not self._storage.is_initialized:
                    logger.info("插件正在关闭，已中止未完成的回合结算（%s）", err_desc)
                    return

                # 从数据库重读结算前的干净团状态并恢复为原等待/暂停阶段，避免阶段 2 失败时落盘半残战斗数据
                restore_phase = (
                    CampaignPhase.PAUSED if scheduled_wake else CampaignPhase.WAITING_WHISPERS
                )
                try:
                    fresh_campaign = await self._storage.get_active_campaign(group_umo)
                    if fresh_campaign is None:
                        return
                    fresh_campaign.world_state.pre_resolve_phase = ""
                    fresh_campaign.phase = restore_phase
                    await self._storage.save_campaign(fresh_campaign)
                except Exception as save_exc:
                    logger.warning("回合异常回滚保存团状态失败: %s", save_exc)
                    return

                if is_safety_error(exc):
                    logger.warning(
                        "跑团回合结算触发模型安全策略拦截，已清空本轮待结算低语防卡死: %s",
                        err_desc,
                    )
                    # 绝不将触发风控的低语塞回队列，避免后续回合持续中毒卡死
                    self._pending_whispers[group_umo] = {}
                    if not scheduled_wake:
                        self._maybe_schedule_idle_advance(group_umo)
                    if autonomous:
                        safety_text = (
                            f"🛡️ 本轮自主推演触发了模型内容安全策略被拦截（{err_desc}），本回合尚未生效。\n"
                            "请发送 `/w <更温和的行动建议>` 调整剧情方向后继续。"
                        )
                    elif len(whispers) <= 1:
                        safety_text = (
                            f"🛡️ 本回合的低语触发了模型内容安全策略被拦截（{err_desc}），本回合尚未生效。\n"
                            "🧹 为避免卡死回合，已自动清除该条异常低语，请换一种更温和的表达重新发送 `/w`。"
                        )
                    else:
                        safety_text = (
                            f"🛡️ 本回合汇总的 {len(whispers)} 条低语中存在触发模型内容安全策略的内容（{err_desc}），本回合尚未生效。\n"
                            "🧹 为避免异常内容反复卡住回合，已清空本轮待结算低语队列，请大家换用更温和的表达重新发送 `/w`。"
                        )
                    try:
                        await self._messenger.send(
                            group_umo,
                            ReplyPayload(text=safety_text),
                        )
                    except Exception as send_exc:
                        logger.warning("推送风控拦截提示失败: %s", send_exc)
                    return

                logger.exception("跑团回合结算发生异常，自动恢复原阶段(%s): %s", restore_phase.value, err_desc)
                # 常规临时故障（如超时/网络抖动）：保留未消费低语便于直接重试
                if not autonomous:
                    self._pending_whispers[group_umo] = {w.user_id: w for w in whispers}
                hint = (
                    "当前跑团已保持暂停态，可随时发送 `/w <建议>` 或 `/trpg 继续` 唤醒续跑。"
                    if scheduled_wake
                    else (
                        "可发送 `/w <建议>` 指挥或 `/trpg 立即行动` 重试。"
                        if autonomous
                        else "已保留大家的脑内低语，可稍后发送 `/trpg 立即行动` 重试，或发送 `/w 撤回` / 补充新低语。"
                    )
                )
                try:
                    await self._messenger.send(
                        group_umo,
                        ReplyPayload(
                            text=(
                                f"⚠️ {gm_full_label(fresh_campaign.rule_system)} 信号受到未知干扰（{err_desc}），本回合尚未生效。\n"
                                f"{hint}"
                            )
                        ),
                    )
                except Exception as send_exc:
                    logger.warning("推送回合异常提示失败: %s", send_exc)

    def _build_scene_payload(
        self,
        *,
        campaign: CampaignState,
        character: CharacterSheet,
        narration: str,
        changes: list[str],
        companions: list[CharacterSheet] | None = None,
        pov_reaction: str = "",
        adaptation_note: str = "",
        party_notice: str = "",
        mutator_notice: str = "",
        is_opening: bool = False,
        ended: bool = False,
        ending_type: str = "",
        auto_scheduled: bool = False,
        auto_limit_hit: bool = False,
        scheduled_wake: bool = False,
    ) -> ReplyPayload:
        """将场景播报拆分为结构清晰的多分段聊天记录载荷。"""
        ws = campaign.world_state
        segments: list[ForwardSegment] = []

        # 分段 A：标题 / 地点 / 入戏微调 / DM 剧情正文
        title_line = (
            f"🎬 【开团序幕】《{campaign.title}》"
            if is_opening
            else f"🎭 【第 {campaign.turn_count} 回合】《{campaign.title}》"
        )
        scene_header_lines = [
            title_line,
            f"📍 {ws.scene_location}  ｜  🕒 {ws.time_label}  ｜  场景：{ws.scene_title}",
        ]
        if is_opening and adaptation_note:
            persona_tag = f"（关联人格：{character.persona_name}）" if character.persona_name else ""
            scene_header_lines.append(f"✨ 主角入戏微调{persona_tag}：{adaptation_note}")
        if is_opening and mutator_notice:
            scene_header_lines.append(mutator_notice)
        if is_opening and party_notice:
            scene_header_lines.append(party_notice)
        scene_header_lines.extend(["─" * 24, narration.strip()])
        segments.append(
            ForwardSegment(
                sender=f"🎭 {gm_full_label(campaign.rule_system)} · {'序幕' if is_opening else f'第 {campaign.turn_count} 回合'}",
                text="\n".join(scene_header_lines),
            )
        )

        # 分段 B：本回合变动 + 主角与随行队友状态栏
        status_lines: list[str] = []
        if changes:
            status_lines.append("📊 本回合变动：" + " ｜ ".join(changes))
        status_lines.append("👑 " + self._format_short_member_bar(character))
        if ws.protag_dying_turns > 0 and not ended:
            status_lines.append(
                f"🚨 【濒死抢救警报】{character.name} 重伤倒地！剩余 {ws.protag_dying_turns} 回合抢救窗口，快发 `/w` 急救/治疗/灌药！"
            )
        if companions:
            for comp in companions:
                status_lines.append("🤝 " + self._format_short_member_bar(comp))
        if ended:
            tag = f"（{ending_type}）" if ending_type else ""
            status_lines.append(f"\n🏁 剧终{tag}！")
        segments.append(
            ForwardSegment(sender="📊 小队状态面板", text="\n".join(status_lines))
        )
        if ws.combat and ws.combat.active and not ended:
            segments.append(
                ForwardSegment(
                    sender=f"⚔️ 战斗态势 · 第 {max(1, ws.combat.round_no)} 轮",
                    text=format_combat_panel(ws.combat),
                )
            )

        if ended:
            return ReplyPayload(segments=segments)

        # 分段 C：主角即时内心反应 + 3 个预设行动 + 干预/超时操作提示
        action_lines: list[str] = []
        if pov_reaction:
            action_lines.append(f"💭 {character.name}心里嘀咕：「{pov_reaction}」")
        if ws.suggested_actions:
            title_prefix = (
                f"🧭 {character.name}盘算的预设行动："
                if self._config.pov_mode == "dual_llm"
                else "🧭 可选行动参考："
            )
            action_lines.append(title_prefix)
            for idx, opt in enumerate(ws.suggested_actions, start=1):
                action_lines.append(f"  {idx}. {opt}")

        at_hint = (
            " / `@我`"
            if self._config.whisper_capture_mode == "command_and_at"
            else " / `>指令`"
            if self._config.whisper_capture_mode == "prefix_enabled"
            else ""
        )
        if scheduled_wake:
            sched_time = self._format_workday_schedule_time()
            action_lines.append(
                f"\n☀️ 本回合为工作日 {sched_time} 自动触发的单次推进，当前团已回到休眠暂停态（不干扰日常 `@Bot` 聊天）。\n"
                "随时发送 `/trpg 继续` 或直接 `/w 1~3`、`/w <自定义干预>` 即可唤醒续跑！"
            )
        elif auto_limit_hit:
            workday_tip = (
                f"\n☀️ 休眠期间每个工作日 {self._format_workday_schedule_time()} 将自动推进一次。"
                if self._config.enable_workday_auto_advance
                else ""
            )
            action_lines.append(
                f"\n💤 {character.name}已连续自主行动 {self._config.max_consecutive_auto_turns} 回合，"
                "已自动扎营休眠存档（不干扰日常 `@Bot` 聊天）！\n"
                "随时发送 `/trpg 继续` 或直接 `/w 1~3`、`/w <自定义干预>` 即可立刻唤醒续跑。"
                f"{workday_tip}"
            )
        elif auto_scheduled:
            action_lines.append(
                f"\n💬 回复 `/w 1~3` 选择预设，或 `/w <自定义指令>`{at_hint} 随时干预（首条指令后 {self._config.whisper_collect_seconds} 秒结算）；\n"
                f"⏱️ 若 {self._config.idle_auto_advance_seconds} 秒内无人干预，{character.name}将自主择一推进！"
            )
        else:
            action_lines.append(
                f"\n💬 回复 `/w 1~3` 选择预设，或 `/w <自定义指令>`{at_hint} 传递脑内低语！"
                f"首条指令后 {self._config.whisper_collect_seconds} 秒结算。"
            )
        segments.append(
            ForwardSegment(
                sender=f"🧭 {character.name} · 下一步行动预设",
                text="\n".join(action_lines),
            )
        )
        return ReplyPayload(segments=segments)
