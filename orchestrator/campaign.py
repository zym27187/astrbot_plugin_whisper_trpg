"""编排器团务生命周期模块：开团、状态查询、零剧透进度梗概、暂停/继续、结团、回溯与战报。"""

from __future__ import annotations

import copy
import logging

from ..core.abilities import clear_combat_temp_buffs, reset_ability_cooldowns
from ..core.dice import format_combat_panel, format_dice_broadcast, perform_check, roll_expression
from ..core.models import (
    CampaignPhase,
    CampaignState,
    CharacterRole,
    CharacterSheet,
    CharacterStatus,
    CheckRequest,
    PartyMember,
    PartyMemberStatus,
    RuleSystem,
    WorldState,
)
from ..core.rules import (
    LONG_REST_COOLDOWN_TURNS,
    LONG_REST_THREAT_PRESSURE,
    SHORT_REST_MAX_BETWEEN_LONG,
    SHORT_REST_THREAT_PRESSURE,
    advance_threat_clock_if_needed,
    apply_party_rest,
    apply_rest_growth,
    extract_threat_clock,
    gm_short_label,
    max_long_rests_for_scenario,
    rule_system_label,
)
from ..llm import format_llm_error, pick_random_mutator
from ..render.image_gen import evaluate_key_moment
from .types import ForwardSegment, ReplyPayload

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)


class CampaignMixin:
    """跑团启停、状态与进度梗概查询、回溯与战报导出能力。"""

    async def start_campaign(self, group_umo: str, topic: str = "") -> ReplyPayload:
        """使用当前已选定筹备模组与锁定主角卡正式开启一场跑团（先选团再车卡，严格一团一卡）。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")

        # 快捷入口：若尚未选团但用户直接发了 `/trpg 开团 <模组名或主题>`，自动转入选团筹备态
        if topic.strip():
            existing_campaign = await self._storage.get_active_campaign(group_umo)
            existing_prep = await self._storage.get_preparation(group_umo)
            if existing_campaign is None and existing_prep is None:
                return await self.select_scenario(group_umo, topic)

        async with self._get_lock(group_umo):
            existing = await self._storage.get_active_campaign(group_umo)
            if existing is not None:
                return ReplyPayload(
                    text=f"⚠️ 本群已有进行中的团《{existing.title}》（第 {existing.turn_count} 回合）。如需重开请先 `/trpg 结束`。"
                )

            prep = await self._storage.get_preparation(group_umo)
            if prep is None:
                return ReplyPayload(
                    text=(
                        "⚠️ 尚未选定本局模组！本系统采用【先选团、再车卡、一团一卡】流程：\n"
                        "1. 发 `/trpg 模组` 查看内置剧本，再发 `/trpg 选团 <模组名或自定义主题>`\n"
                        "2. 为本局车卡并确认：`/trpg 车卡 随机` → `/trpg 车卡 确认`\n"
                        "3. 发送 `/trpg 开团` 正式出发！"
                    )
                )

            # 解析开团指令中可选的 `变体/原版` 覆盖，若附带了其他不同模组名则拦截防串团
            query, _, override_mutator = self._parse_topic_modifiers(topic)
            if query:
                matched_query = self._scenarios.find_scenario(query)
                same_scenario = (
                    (matched_query is not None and matched_query.slug == prep.scenario_slug)
                    or query.lower() == prep.title.lower()
                    or (prep.scenario_slug and query.lower() == prep.scenario_slug.lower())
                    or query.lower() in prep.title.lower()
                )
                if not same_scenario:
                    return ReplyPayload(
                        text=(
                            f"⚠️ 当前已为《{prep.title}》筹备开团，不能直接开另一个模组「{query}」。\n"
                            "如需更换模组请先发送 `/trpg 选团 <新模组名或主题>` 并重新车卡，或直接发 `/trpg 开团` 启动当前已筹备的团。"
                        )
                    )

            character = await self._storage.get_latest_character(group_umo, CharacterStatus.ACTIVE)
            if character is None:
                return ReplyPayload(
                    text=(
                        f"⚠️ 尚未为《{prep.title}》锁定主角角色卡！\n"
                        "请先发 `/trpg 车卡 随机`（或定制/向导）并 `/trpg 车卡 确认`，再发 `/trpg 开团`。"
                    )
                )

            if character.rule_system != prep.rule_system:
                return ReplyPayload(
                    text=(
                        f"⚠️ 当前主角卡规则（{rule_system_label(character.rule_system)}）与已选模组《{prep.title}》"
                        f"（{rule_system_label(prep.rule_system)}）不一致。\n"
                        "请重新发送 `/trpg 车卡 随机` 并 `/trpg 车卡 确认` 后再开团。"
                    )
                )

            force_mutator = (
                override_mutator if override_mutator is not None else prep.force_mutator
            )
            scenario = (
                self._scenarios.find_scenario(prep.scenario_slug)
                if prep.scenario_slug
                else None
            )

            if scenario is not None:
                title = scenario.title
                scenario_summary = scenario.summary
                min_players = scenario.min_players
                max_players = min(scenario.max_players, self._config.max_party_size)
                # 深拷贝一份本局独立大纲，确保绝不污染原模组定义
                secret = dict(scenario.secret_outline)
                world = WorldState(
                    scene_title="序幕",
                    scene_location=scenario.initial_location,
                    time_label=scenario.initial_time,
                    current_narration=scenario.opening_scene,
                    suggested_actions=list(scenario.suggested_actions),
                )
            else:
                theme = prep.title or "暴风雪山庄的诡异委托"
                scenario_summary = prep.summary or theme
                min_players = prep.min_players
                max_players = min(prep.max_players, self._config.max_party_size)
                waiting_preview = await self._storage.list_party_members(
                    group_umo,
                    campaign_id=None,
                    statuses=(PartyMemberStatus.READY,),
                    with_characters=True,
                )
                preview_companions = [
                    m.character
                    for m in waiting_preview[: max(0, max_players - 1)]
                    if m.character is not None
                    and m.character.rule_system == character.rule_system
                ]
                try:
                    generated = await self._llm.generate_improv_scenario(
                        umo=group_umo,
                        theme=theme,
                        character=character,
                        companions=preview_companions,
                    )
                except Exception as exc:
                    err_desc = format_llm_error(exc)
                    logger.warning("即兴开团剧本生成失败（%s）", err_desc)
                    return ReplyPayload(
                        text=(
                            f"⚠️ 即兴剧本生成失败：{err_desc}\n"
                            "本次开团未启动，请稍后重试，或发送 `/trpg 选团 <内置模组名>` 更换内置模组。"
                        )
                    )
                title = str(generated.get("title", theme))[:30]
                secret = dict(generated.get("secret_outline", {}))
                world = WorldState(
                    scene_title="序幕",
                    scene_location=str(generated.get("initial_location", "未知之地"))[:40],
                    time_label=str(generated.get("initial_time", "第 1 天 · 深夜"))[:30],
                    current_narration=str(generated.get("opening_scene", "")).strip(),
                    suggested_actions=[
                        str(x).strip()
                        for x in list(generated.get("suggested_actions", []))
                        if str(x).strip()
                    ][:3],
                )

            # 周目检测与逻辑自洽扭曲词缀（仅写入本局 campaigns.scenario_secret，严格周目隔离）
            past_runs = await self._storage.count_campaigns_by_title(group_umo, title)
            run_number = past_runs + 1
            should_mutate = (
                force_mutator
                if force_mutator is not None
                else (self._config.enable_replay_mutator and run_number >= 2)
            )
            mutator_notice = ""
            if should_mutate:
                m_code, m_label, m_directive = pick_random_mutator()
                try:
                    mutated = await self._llm.apply_scenario_mutator(
                        umo=group_umo,
                        title=title,
                        rule_system=character.rule_system,
                        opening_scene=world.current_narration,
                        secret_outline=secret,
                        mutator_code=m_code,
                        mutator_label=m_label,
                        mutator_directive=m_directive,
                        run_number=run_number,
                    )
                except Exception as exc:
                    logger.warning(
                        "周目扭曲词缀改写失败（%s），安全回退为原模组大纲", format_llm_error(exc)
                    )
                    mutated = {}

                if mutated and isinstance(mutated.get("secret_outline"), dict):
                    merged_secret = copy.deepcopy(secret) if isinstance(secret, dict) else {}
                    merged_secret.update(mutated["secret_outline"])
                    secret = merged_secret
                    m_name = str(mutated.get("mutator_name", "")).strip()[:24] or m_label
                    m_hint = (
                        str(mutated.get("public_hint", "")).strip()[:120]
                        or "今晚的气息似乎与传闻略有不同，请小心应对。"
                    )
                    if mutated.get("opening_scene"):
                        world.current_narration = str(mutated["opening_scene"]).strip()
                    secret["_mutator"] = {
                        "code": m_code,
                        "label": m_label,
                        "name": m_name,
                        "public_hint": m_hint,
                        "run_number": run_number,
                    }
                    mutator_notice = (
                        f"🌀 第 {run_number} 周目专属词缀【{m_name}】（仅本局生效）：{m_hint}"
                    )

            adaptation_note = await self._adapt_character_for_scenario(
                group_umo=group_umo,
                character=character,
                scenario_title=title,
                opening_scene=world.current_narration,
                scenario_summary=scenario_summary,
                era_style=scenario.era_style if scenario is not None else "",
            )
            if adaptation_note or character.persona_prompt:
                await self._storage.save_character(character)

            if world.scene_location and world.scene_location not in world.visited_locations:
                world.visited_locations.append(world.scene_location)

            campaign = CampaignState(
                group_umo=group_umo,
                character_id=int(character.id or 0),
                title=title,
                rule_system=character.rule_system,
                phase=CampaignPhase.WAITING_WHISPERS,
                scenario_secret=secret,
                world_state=world,
                story_summary="",
                turn_count=0,
                min_players=min_players,
                max_players=max_players,
                party_locked=False,
            )
            campaign = await self._storage.save_campaign(campaign)
            # 筹备已转为正式团，清除筹备槽
            await self._storage.delete_preparation(group_umo)

            # 将开团前已集结的同规则队友编入本局（按先来后到至 max_players - 1），并清理残留队列
            admitted_members = await self._storage.bind_waiting_party_to_campaign(
                group_umo,
                int(campaign.id or 0),
                max_companions=max(0, max_players - 1),
                rule_system=campaign.rule_system,
            )
            companions = [
                m.character
                for m in admitted_members
                if m.character is not None
                and m.character.rule_system == campaign.rule_system
            ]

            # 内置模组有随行队友一同开团时，自然融入主角与队友的初次结识与结伴过场
            if scenario is not None and companions:
                meeting_opening = ""
                try:
                    meeting_opening = await self._llm.compose_opening_with_party_meeting(
                        umo=group_umo,
                        title=title,
                        rule_system=campaign.rule_system,
                        opening_scene=world.current_narration,
                        initial_location=world.scene_location,
                        initial_time=world.time_label,
                        character=character,
                        companions=companions,
                    )
                except Exception as exc:
                    logger.warning(
                        "开团主角与队友结识序幕生成失败（%s），将附加自然结识衔接段",
                        format_llm_error(exc),
                    )
                if meeting_opening:
                    world.current_narration = meeting_opening
                else:
                    mate_brief = "、".join(
                        f"{c.name}（{c.race}{c.occupation}）" for c in companions
                    )
                    world.current_narration = (
                        f"{world.current_narration}\n\n"
                        f"临行交汇之际，你在{world.scene_location}与同赴此行的{mate_brief}初次碰面。"
                        "简短互通姓名与来意后，众人发现彼此目标契合，当即决定结伴同行、互相照应。"
                    )

            pov_reaction = await self._refresh_pov_proposals(
                group_umo=group_umo,
                character=character,
                campaign=campaign,
                scene_narration=world.current_narration,
                recent_turns=[],
                companions=companions,
            )

            # 审批并后台异步绘制开团序幕封面 CG（零阻塞开场白）
            opening_cg = evaluate_key_moment(
                campaign=campaign,
                character=character,
                is_opening=True,
                cooldown_turns=self._config.cg_cooldown_turns,
                max_auto_cg=self._config.max_auto_cg_per_campaign,
            )
            if opening_cg.should_draw and self._is_image_gen_ready():
                campaign.world_state.auto_cg_count += 1
                campaign.world_state.last_cg_turn = 0
                self._schedule_scene_cg(
                    group_umo=group_umo,
                    campaign=campaign,
                    character=character,
                    companions=companions,
                    narration=world.current_narration,
                    trigger_reason=opening_cg.reason,
                )

            campaign = await self._storage.save_campaign(campaign)
            self._pending_whispers[group_umo] = {}
            self._consecutive_auto_turns[group_umo] = 0
            auto_scheduled = self._maybe_schedule_idle_advance(group_umo)

            total_party = 1 + len(companions)
            party_notice = ""
            if total_party < min_players:
                party_notice = (
                    f"⚖️ 当前小队 {total_party} 人（低于模组推荐 {min_players}~{max_players} 人），"
                    "已自动启用动态难度适配；群友也可随时 `/trpg 我的卡 随机` + `/trpg 入队` 中途合流！"
                )
            elif companions:
                names = "、".join(f"{c.name}({c.occupation})" for c in companions)
                party_notice = f"🛡️ 同行队友（{total_party}/{max_players} 人）：{names}"

            return self._build_scene_payload(
                campaign=campaign,
                character=character,
                narration=world.current_narration,
                changes=[],
                companions=companions,
                pov_reaction=pov_reaction,
                adaptation_note=adaptation_note,
                party_notice=party_notice,
                mutator_notice=mutator_notice,
                is_opening=True,
                auto_scheduled=auto_scheduled,
            )

    async def get_status_payload(self, group_umo: str) -> ReplyPayload:
        """返回本群当前跑团状态速览。"""
        bound = await self._storage.is_group_bound(group_umo)
        if not bound:
            return ReplyPayload(text="ℹ️ 本群尚未绑定跑团，发送 `/trpg 绑定` 即可启用。")

        campaign = await self._storage.get_active_campaign(group_umo)
        if campaign is None:
            prep = await self._storage.get_preparation(group_umo)
            if prep is None:
                return ReplyPayload(
                    text="🟡 已绑定｜尚未选团。发 `/trpg 模组` 查看内置剧本，再发 `/trpg 选团 <模组名或主题>` 开始筹备！"
                )
            char = await self._storage.get_latest_character(group_umo, CharacterStatus.ACTIVE)
            draft = await self._storage.get_latest_character(group_umo, CharacterStatus.DRAFT)
            waiting = await self._storage.list_party_members(
                group_umo,
                campaign_id=None,
                statuses=(PartyMemberStatus.READY,),
                with_characters=False,
            )
            eff_max = min(prep.max_players, self._config.max_party_size)
            if char:
                return ReplyPayload(
                    text=(
                        f"🟢 筹备就绪｜模组：《{prep.title}》（{rule_system_label(prep.rule_system)}）\n"
                        f"主角：{char.name}（{char.occupation}）｜已集结队友：{len(waiting)} 人（编制上限 {eff_max} 人）\n"
                        "发送 `/trpg 开团` 正式踏入冒险！"
                    )
                )
            if draft:
                return ReplyPayload(
                    text=(
                        f"🟡 筹备中｜模组：《{prep.title}》（{rule_system_label(prep.rule_system)}）\n"
                        f"主角草稿：{draft.name}（{draft.occupation}，待确认）｜已集结队友：{len(waiting)} 人\n"
                        "发送 `/trpg 车卡 确认` 锁定主角，或 `/trpg 车卡 随机` 重投。"
                    )
                )
            return ReplyPayload(
                text=(
                    f"🟡 筹备中｜模组：《{prep.title}》（{rule_system_label(prep.rule_system)}｜推荐 {prep.min_players}~{eff_max} 人）\n"
                    "尚未创建主角卡，请发送 `/trpg 车卡 随机`、`/trpg 车卡 定制 <描述>` 或 `/trpg 车卡 向导`。"
                )
            )

        char = await self._storage.get_character_by_id(campaign.character_id)
        pending = self._pending_whispers.get(group_umo, {})
        idle_rem = self._remaining_idle_seconds(group_umo)
        collect_rem = self._remaining_collect_seconds(group_umo)
        if campaign.phase == CampaignPhase.WAITING_WHISPERS:
            if idle_rem is not None:
                wait_desc = f"等待干预（约 {idle_rem} 秒后无人干预将由主角自动推进）"
            elif self._is_auto_advance_paused_by_limit(group_umo):
                wait_desc = "已达连续自动推进上限，等待群友低语唤醒"
            else:
                wait_desc = "等待首条脑内低语"
        else:
            wait_desc = ""
        collect_tip = f"，约 {collect_rem} 秒后结算" if collect_rem is not None else ""
        paused_desc = (
            f"已暂停（每个工作日 {self._format_workday_schedule_time()} 自动推进一次）"
            if self._config.enable_workday_auto_advance
            else "已暂停"
        )
        phase_zh = {
            CampaignPhase.WAITING_WHISPERS: wait_desc,
            CampaignPhase.COLLECTING: f"低语收集中（已收到 {len(pending)} 位群友{collect_tip}）",
            CampaignPhase.RESOLVING: f"{gm_short_label(campaign.rule_system)} 结算中",
            CampaignPhase.PAUSED: paused_desc,
        }.get(campaign.phase, campaign.phase.value)

        mutator_meta = (
            campaign.scenario_secret.get("_mutator")
            if isinstance(campaign.scenario_secret, dict)
            else None
        )
        mutator_line = ""
        if isinstance(mutator_meta, dict) and mutator_meta.get("name"):
            mutator_line = (
                f"\n本周目词缀：🌀 【{mutator_meta['name']}】"
                f"（第 {mutator_meta.get('run_number', 1)} 周目，仅本局生效）"
            )
        ws = campaign.world_state
        max_long_rests = max_long_rests_for_scenario(campaign.scenario_secret)
        rem_short = max(0, SHORT_REST_MAX_BETWEEN_LONG - ws.short_rests_since_long)
        rem_long = max(0, max_long_rests - ws.long_rest_count)
        long_cd_tip = ""
        if ws.last_long_rest_turn >= 0 and rem_long > 0:
            cd_left = LONG_REST_COOLDOWN_TURNS - (campaign.turn_count - ws.last_long_rest_turn)
            if cd_left > 0:
                long_cd_tip = f"（冷却中，还需 {cd_left} 回合）"
        threat_clock = extract_threat_clock(campaign.scenario_secret)
        clock_line = (
            f"\n外界局势：⏳ 危机时钟第 {min(ws.threat_stage, len(threat_clock))}/{len(threat_clock)} 阶段"
            if threat_clock
            else ""
        )
        segments: list[ForwardSegment] = [
            ForwardSegment(
                sender=f"🎭 跑团进度 · 《{campaign.title}》",
                text=(
                    f"回合：第 {campaign.turn_count} 回合\n"
                    f"阶段：{phase_zh}\n"
                    f"当前场景：{ws.scene_title}（{ws.scene_location} · {ws.time_label}）"
                    f"\n休整余量：🏕️ 短休 {rem_short}/{SHORT_REST_MAX_BETWEEN_LONG}｜长休 {rem_long}/{max_long_rests}{long_cd_tip}"
                    f"{clock_line}"
                    f"{mutator_line}"
                ),
            )
        ]
        team_lines: list[str] = []
        if char:
            team_lines.append("👑 主角：" + self._format_short_member_bar(char))
        if campaign.world_state.protag_dying_turns > 0:
            team_lines.append(
                f"🚨 濒死抢救倒计时：主角仅剩 {campaign.world_state.protag_dying_turns} 回合抢救窗口，请尽快急救/治疗！"
            )
        party_members = await self._storage.list_party_members(
            group_umo,
            campaign_id=int(campaign.id or 0),
            statuses=(
                PartyMemberStatus.ACTIVE,
                PartyMemberStatus.PENDING_JOIN,
                PartyMemberStatus.PENDING_LEAVE,
            ),
            with_characters=True,
        )
        if party_members:
            eff_max = min(campaign.max_players, self._config.max_party_size)
            active_cnt = sum(
                1
                for m in party_members
                if m.status in (PartyMemberStatus.ACTIVE, PartyMemberStatus.PENDING_JOIN)
            )
            team_lines.append(
                f"🛡️ 随行队友（共 {1 + active_cnt}/{eff_max} 人）："
                + "；".join(
                    f"{m.character.name}({'候补' if m.status == PartyMemberStatus.PENDING_JOIN else '待离队' if m.status == PartyMemberStatus.PENDING_LEAVE else f'HP {m.character.hp}/{m.character.hp_max}'})"
                    for m in party_members
                    if m.character is not None
                )
            )
        if team_lines:
            segments.append(ForwardSegment(sender="📊 小队当前状态", text="\n".join(team_lines)))
        if campaign.world_state.combat and campaign.world_state.combat.active:
            segments.append(
                ForwardSegment(
                    sender=f"⚔️ 战斗态势 · 第 {max(1, campaign.world_state.combat.round_no)} 轮",
                    text=format_combat_panel(campaign.world_state.combat),
                )
            )
        if campaign.world_state.clues:
            segments.append(
                ForwardSegment(
                    sender=f"🔎 已获线索（{len(campaign.world_state.clues)}）",
                    text="\n".join(f"- {c}" for c in campaign.world_state.clues[-8:]),
                )
            )
        if pending:
            segments.append(
                ForwardSegment(
                    sender=f"🌀 本回合已收集指令（{len(pending)}）",
                    text="\n".join(f"- [{w.user_name}]: {w.content}" for w in pending.values()),
                )
            )
        return ReplyPayload(segments=segments)

    async def get_progress_brief_payload(self, group_umo: str) -> ReplyPayload:
        """为懒得翻聊天记录的群友生成一分钟跟团进度梗概（零剧透）。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="ℹ️ 本群尚未绑定跑团，发送 `/trpg 绑定` 即可启用。")

        campaign = await self._storage.get_active_campaign(group_umo)
        if campaign is None:
            prep = await self._storage.get_preparation(group_umo)
            if prep is not None:
                char = await self._storage.get_latest_character(group_umo, CharacterStatus.ACTIVE)
                draft = await self._storage.get_latest_character(group_umo, CharacterStatus.DRAFT)
                waiting = await self._storage.list_party_members(
                    group_umo,
                    campaign_id=None,
                    statuses=(PartyMemberStatus.READY,),
                    with_characters=True,
                )
                eff_max = min(prep.max_players, self._config.max_party_size)
                protag_desc = (
                    f"{char.name}（{char.occupation}，已锁定）"
                    if char is not None
                    else (
                        f"{draft.name}（{draft.occupation}，草稿待确认）"
                        if draft is not None
                        else "尚未车卡"
                    )
                )
                comp_names = (
                    "、".join(m.character.name for m in waiting if m.character is not None)
                    or "暂无（可发 `/trpg 队友卡 随机` + `/trpg 入队` 加入）"
                )
                intro_lines = [
                    f"📦 筹备模组：《{prep.title}》（{rule_system_label(prep.rule_system)}｜编制上限 {eff_max} 人）",
                    f"👑 主角：{protag_desc}",
                    f"🛡️ 已集结队友（{len(waiting)} 人）：{comp_names}",
                ]
                if prep.summary.strip():
                    intro_lines.append(f"\n📖 模组简介：{prep.summary.strip()}")
                if prep.opening_scene.strip():
                    intro_lines.append(f"🌅 开场引子：{prep.opening_scene.strip()[:260]}")
                intro_lines.append("\n💡 尚未正式开团，确认主角后发送 `/trpg 开团` 即可出发！")
                return ReplyPayload(
                    segments=[
                        ForwardSegment(
                            sender=f"🎬 筹备梗概 · 《{prep.title}》",
                            text="\n".join(intro_lines),
                        )
                    ]
                )

            latest = await self._storage.get_latest_campaign(group_umo)
            if latest is not None:
                summary_preview = (
                    latest.story_summary.strip()
                    or latest.world_state.current_narration.strip()[:260]
                    or "（暂无剧情摘要）"
                )
                return ReplyPayload(
                    segments=[
                        ForwardSegment(
                            sender=f"🏁 上局回顾 · 《{latest.title}》",
                            text=(
                                f"ℹ️ 本群当前没有进行中的跑团。\n"
                                f"最近一局《{latest.title}》已于第 {latest.turn_count} 回合结团：\n\n"
                                f"{summary_preview}\n\n"
                                "发送 `/trpg 战报` 可查看完整精彩战报，或发 `/trpg 选团 <模组名>` 开启新团！"
                            ),
                        )
                    ]
                )
            return ReplyPayload(
                text="ℹ️ 本群尚未开团，也没有筹备中的模组。发送 `/trpg 模组` 查看剧本，或 `/trpg 选团 <模组名>` 开始筹备！"
            )

        char = await self._storage.get_character_by_id(campaign.character_id)
        if char is None:
            return ReplyPayload(text="ℹ️ 找不到当前跑团的主角档案。")

        party_members = await self._storage.list_party_members(
            group_umo,
            campaign_id=int(campaign.id or 0),
            statuses=(
                PartyMemberStatus.ACTIVE,
                PartyMemberStatus.PENDING_JOIN,
                PartyMemberStatus.PENDING_LEAVE,
            ),
            with_characters=True,
        )
        active_companions = [
            m.character
            for m in party_members
            if m.status == PartyMemberStatus.ACTIVE and m.character is not None
        ]
        turns = await self._storage.get_recent_turns(int(campaign.id or 0), limit=8)

        # 生成或命中缓存的一分钟前情梗概（第 0 回合直接展示开场场景，不额外消耗 LLM）
        if campaign.turn_count == 0 or not turns:
            opening_text = campaign.world_state.current_narration.strip() or "冒险刚刚拉开序幕。"
            brief_text = f"【冒险刚刚开场 · 尚未推进回合】\n{opening_text}"
        else:
            cache_key = (
                int(campaign.id or 0),
                campaign.turn_count,
                int(turns[-1].id or 0),
                tuple(c.name for c in active_companions),
            )
            cached = self._progress_brief_cache.get(group_umo)
            if cached is not None and cached[0] == cache_key:
                brief_text = cached[1]
            else:
                try:
                    generated = await self._llm.generate_progress_brief(
                        umo=group_umo,
                        character=char,
                        campaign=campaign,
                        turns=turns,
                        companions=active_companions,
                    )
                    if not generated:
                        raise ValueError("模型未返回有效梗概文本")
                    brief_text = generated
                    self._progress_brief_cache[group_umo] = (cache_key, brief_text)
                except Exception as exc:
                    err_desc = format_llm_error(exc)
                    logger.warning("跑团进度梗概 LLM 生成失败（%s），降级使用结构化摘要", err_desc)
                    fallback_parts = [f"⚠️ 梗概润色暂时不可用（{err_desc}），已为你整理快速跟团摘要：\n"]
                    if campaign.story_summary.strip():
                        fallback_parts.append(f"【前情摘要】\n{campaign.story_summary.strip()}")
                    recent_digest = [
                        f"• R{t.turn_no}：{t.bot_decision[:50]} → {t.dm_narration[:70]}"
                        for t in turns[-3:]
                    ]
                    if recent_digest:
                        fallback_parts.append("【最近几回合】\n" + "\n".join(recent_digest))
                    if campaign.world_state.current_narration.strip():
                        fallback_parts.append(
                            f"【当前画面】\n{campaign.world_state.current_narration.strip()[:220]}"
                        )
                    brief_text = "\n\n".join(fallback_parts)

        paused_brief_label = (
            f"已暂停（每个工作日 {self._format_workday_schedule_time()} 自动推进一次，发 `/w` 或 `/trpg 继续` 可随时唤醒）"
            if self._config.enable_workday_auto_advance
            else "已暂停（发 `/w` 或 `/trpg 继续` 可唤醒）"
        )
        phase_label = {
            CampaignPhase.WAITING_WHISPERS: "等待干预中",
            CampaignPhase.COLLECTING: "低语收集中",
            CampaignPhase.RESOLVING: f"{gm_short_label(campaign.rule_system)} 结算中",
            CampaignPhase.PAUSED: paused_brief_label,
        }.get(campaign.phase, campaign.phase.value)

        situation_lines = [
            f"📌 进度：第 {campaign.turn_count} 回合｜{phase_label}",
            f"🗺️ 地点：{campaign.world_state.scene_title}（{campaign.world_state.scene_location} · {campaign.world_state.time_label}）",
            f"👑 主角：{self._format_short_member_bar(char)}",
        ]
        if campaign.world_state.protag_dying_turns > 0:
            situation_lines.append(
                f"🚨 濒死抢救警报：主角仅剩 {campaign.world_state.protag_dying_turns} 回合抢救窗口！"
            )
        if party_members:
            member_desc = "；".join(
                f"{m.character.name}({'候补合流中' if m.status == PartyMemberStatus.PENDING_JOIN else '申请离队中' if m.status == PartyMemberStatus.PENDING_LEAVE else f'HP {m.character.hp}/{m.character.hp_max}'})"
                for m in party_members
                if m.character is not None
            )
            if member_desc:
                situation_lines.append(f"🛡️ 随行队友：{member_desc}")
        if campaign.world_state.combat and campaign.world_state.combat.active:
            situation_lines.append("\n" + format_combat_panel(campaign.world_state.combat))

        if campaign.world_state.clues:
            clues_block = "\n".join(f"• {c}" for c in campaign.world_state.clues[-8:])
            situation_lines.append(f"\n🔎 关键公开线索（共 {len(campaign.world_state.clues)} 条）：\n{clues_block}")

        if campaign.world_state.suggested_actions:
            actions_block = "\n".join(
                f"{idx}. {act}"
                for idx, act in enumerate(campaign.world_state.suggested_actions, 1)
            )
            situation_lines.append(
                f"\n🧭 当前可选方向：\n{actions_block}\n"
                "💬 直接发 `/w 1~3` 或 `/w <你的想法>` 即可无缝跟团！"
            )
        else:
            situation_lines.append("\n💬 直接发 `/w <你的想法>` 即可传达脑内低语或操控队友参与本回合！")

        return ReplyPayload(
            segments=[
                ForwardSegment(
                    sender=f"🎬 前情提要 · 《{campaign.title}》（第 {campaign.turn_count} 回合）",
                    text=brief_text,
                ),
                ForwardSegment(
                    sender="📍 眼下局势与快速跟团",
                    text="\n".join(situation_lines),
                ),
            ]
        )

    async def pause_campaign(self, group_umo: str) -> ReplyPayload:
        """暂停当前跑团与倒计时。"""
        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is None:
                return ReplyPayload(text="ℹ️ 当前没有进行中的跑团。")
            if campaign.phase == CampaignPhase.PAUSED:
                return ReplyPayload(text="ℹ️ 跑团已经处于暂停状态。")
            self._cancel_all_timers(group_umo)
            cleared_whispers = len(self._pending_whispers.pop(group_umo, {}) or {})
            campaign.phase = CampaignPhase.PAUSED
            await self._storage.save_campaign(campaign)
            workday_tip = (
                f"\n☀️ 暂停期间每个工作日 {self._format_workday_schedule_time()} 将自动触发一次推进。"
                if self._config.enable_workday_auto_advance
                else ""
            )
            whisper_tip = (
                f"（已同步清空本轮未结算的 {cleared_whispers} 条待收集低语）"
                if cleared_whispers > 0
                else ""
            )
            return ReplyPayload(
                text=f"⏸️ 已暂停《{campaign.title}》{whisper_tip}。发送 `/trpg 继续` 可随时恢复。{workday_tip}"
            )

    async def resume_campaign(self, group_umo: str) -> ReplyPayload:
        """恢复已暂停的跑团。"""
        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is None:
                return ReplyPayload(text="ℹ️ 当前没有可恢复的跑团。")
            if campaign.phase != CampaignPhase.PAUSED:
                return ReplyPayload(text="ℹ️ 当前跑团并未暂停。")
            campaign.phase = CampaignPhase.WAITING_WHISPERS
            await self._storage.save_campaign(campaign)
            self._pending_whispers[group_umo] = {}
            self._consecutive_auto_turns[group_umo] = 0
            auto_scheduled = self._maybe_schedule_idle_advance(group_umo)
            auto_tip = (
                f"（若 {self._config.idle_auto_advance_seconds} 秒无人干预，主角将自主择一推进）"
                if auto_scheduled
                else ""
            )
            at_hint = (
                " 或 `@我`" if self._config.whisper_capture_mode == "command_and_at" else ""
            )
            return ReplyPayload(
                text=(
                    f"▶️ 已恢复《{campaign.title}》（当前：{campaign.world_state.scene_location}）。\n"
                    f"群友们可以继续通过 `/w 1~3`、`/w <建议>`{at_hint} 传达脑内低语！{auto_tip}"
                )
            )

    async def end_campaign(self, group_umo: str) -> ReplyPayload:
        """强制结团并生成战报总结。"""
        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is None:
                return ReplyPayload(text="ℹ️ 当前没有进行中的跑团。")
            self._cancel_all_timers(group_umo)
            self._pending_whispers.pop(group_umo, None)
            self._consecutive_auto_turns.pop(group_umo, None)
            campaign.phase = CampaignPhase.ENDED
            await self._storage.save_campaign(campaign)
            char = await self._storage.get_character_by_id(campaign.character_id)
            turns = await self._storage.get_all_turns(int(campaign.id or 0))
            # 严格一团一卡：结团自动归档本局主角与所有参战/活跃队友卡
            archived_count = await self._archive_session_characters(group_umo)

        if char is not None:
            try:
                report = await self._llm.generate_campaign_report(
                    umo=group_umo,
                    character=char,
                    campaign=campaign,
                    turns=turns,
                )
            except Exception as exc:
                err_desc = format_llm_error(exc)
                logger.warning("结团战报 LLM 生成失败（%s）", err_desc)
                report = (
                    f"⚠️ 战报 LLM 生成失败：{err_desc}\n"
                    f"《{campaign.title}》已安全结团存档（共经历 {campaign.turn_count} 回合），"
                    "稍后可随时发送 `/trpg 战报` 重新生成详细战报。"
                )
        else:
            report = f"《{campaign.title}》已结束，共经历 {campaign.turn_count} 回合。"
        archive_tip = (
            f"\n📦 本局 {archived_count} 张角色卡已按【一团一卡】自动归档留念。"
            if archived_count > 0
            else "\n📦 本局角色卡已按【一团一卡】封存留念。"
        )
        return ReplyPayload(
            segments=[
                ForwardSegment(
                    sender=f"🏁 跑团结团 · 《{campaign.title}》",
                    text=(
                        f"🏁 跑团已结团：《{campaign.title}》（共 {campaign.turn_count} 回合）"
                        f"{archive_tip}\n"
                        "开启下一场冒险请先发 `/trpg 选团 <模组名或主题>` 再重新车卡。"
                    ),
                ),
                ForwardSegment(sender="📖 本局精彩战报", text=report),
            ]
        )

    async def rollback_last_turn(self, group_umo: str) -> ReplyPayload:
        """回溯到上一回合结束时的角色卡与世界状态。"""
        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is None:
                return ReplyPayload(text="ℹ️ 当前没有进行中的跑团，无法回溯。")
            if campaign.phase == CampaignPhase.RESOLVING:
                return ReplyPayload(text="⚠️ 当前回合正在结算中，请稍候再试。")

            last_turn = await self._storage.get_latest_turn(int(campaign.id or 0))
            if (
                last_turn is None
                or not last_turn.pre_snapshot
                or "character" not in last_turn.pre_snapshot
                or "world_state" not in last_turn.pre_snapshot
            ):
                return ReplyPayload(text="ℹ️ 当前在第 0 回合或没有可回溯的历史快照。")

            snap = last_turn.pre_snapshot
            restored_char = CharacterSheet.from_dict(snap["character"])
            restored_char.id = campaign.character_id

            restored_companions: list[CharacterSheet] = []
            restored_party_members: list[PartyMember] = []
            for raw_m in list(snap.get("party_members", [])):
                if not isinstance(raw_m, dict):
                    continue
                if isinstance(raw_m.get("character"), dict):
                    restored_companions.append(CharacterSheet.from_dict(raw_m["character"]))
                m_id = raw_m.get("id")
                restored_party_members.append(
                    PartyMember(
                        id=int(m_id) if m_id is not None else None,
                        group_umo=str(raw_m.get("group_umo", group_umo)),
                        campaign_id=raw_m.get("campaign_id", campaign.id),
                        character_id=int(raw_m.get("character_id", 0)),
                        owner_user_id=str(raw_m.get("owner_user_id", "")),
                        owner_name=str(raw_m.get("owner_name", "")),
                        status=PartyMemberStatus(
                            raw_m.get("status", PartyMemberStatus.ACTIVE.value)
                        ),
                        joined_turn=int(raw_m.get("joined_turn", 0)),
                    )
                )

            campaign.world_state = WorldState.from_dict(snap["world_state"])
            campaign.story_summary = str(snap.get("story_summary", ""))
            campaign.turn_count = int(snap.get("turn_count", max(0, campaign.turn_count - 1)))
            campaign.phase = CampaignPhase.WAITING_WHISPERS

            await self._storage.rollback_latest_turn_atomic(
                campaign=campaign,
                turn=last_turn,
                restored_character=restored_char,
                restored_companions=restored_companions,
                restored_party_members=restored_party_members,
            )

            self._cancel_all_timers(group_umo)
            self._pending_whispers[group_umo] = {}
            self._consecutive_auto_turns[group_umo] = 0
            self._progress_brief_cache.pop(group_umo, None)
            self._maybe_schedule_idle_advance(group_umo)

            return ReplyPayload(
                text=(
                    f"⏪ 已回溯至第 {campaign.turn_count} 回合结束时的状态（已撤销第 {last_turn.turn_no} 回合）。\n"
                    f"主角 {restored_char.name}：HP {restored_char.hp}/{restored_char.hp_max}｜"
                    f"SAN {restored_char.san}/{restored_char.san_max}\n"
                    f"当前场景：{campaign.world_state.scene_title}（{campaign.world_state.scene_location}）\n"
                    "请重新发送 `/w <建议>` 传达脑内低语。"
                )
            )

    async def rest_party(
        self,
        group_umo: str,
        mode: str = "short",
        *,
        operator_id: str = "",
        is_admin: bool = True,
    ) -> ReplyPayload:
        """在非战斗状态下扎营休整（短休 / 长休），按规则回血、回蓝并清理轻度异常状态。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="ℹ️ 本群尚未绑定跑团，发送 `/trpg 绑定` 即可启用。")

        is_long = mode.lower().strip() in ("long", "长休", "长", "扎营过夜", "过夜")
        mode_label = "长休扎营" if is_long else "短休喘息"

        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is None:
                return ReplyPayload(text="ℹ️ 当前没有进行中的跑团，无法休整。")
            if campaign.phase == CampaignPhase.RESOLVING:
                return ReplyPayload(text="⏳ 当前回合正在结算中，请稍候再休整。")
            if campaign.phase == CampaignPhase.PAUSED:
                return ReplyPayload(text="⏸️ 当前跑团已暂停，请先 `/trpg 继续` 后再休整。")
            if campaign.world_state.combat and campaign.world_state.combat.active:
                return ReplyPayload(text="⚔️ 当前正处于战斗轮中，无法原地休整！请先击倒敌人或脱离战局。")
            ws = campaign.world_state
            if ws.last_rest_turn >= campaign.turn_count:
                return ReplyPayload(
                    text="ℹ️ 本回合刚刚休整过，请至少推进 1 回合剧情后再再次扎营休整。"
                )

            party_members = await self._storage.list_party_members(
                group_umo,
                campaign_id=int(campaign.id or 0),
                statuses=(PartyMemberStatus.ACTIVE,),
                with_characters=True,
            )
            if self._config.restrict_sensitive_commands and operator_id and not is_admin:
                is_party_member = any(m.owner_user_id == operator_id for m in party_members)
                if not is_party_member:
                    return ReplyPayload(
                        text=f"⚠️ 为防误触刷血，仅管理员或在队队友可执行 `/trpg 休整`（{mode_label}）。"
                    )

            max_long_rests = max_long_rests_for_scenario(campaign.scenario_secret)
            if is_long:
                if ws.long_rest_count >= max_long_rests:
                    return ReplyPayload(
                        text=(
                            f"⏳ 本局【长休扎营】次数已用尽（{ws.long_rest_count}/{max_long_rests} 次）。\n"
                            "局势已不容再次通宵扎营，请改用短休喘息、回复技能/道具或推进主线剧情。"
                        )
                    )
                if ws.last_long_rest_turn >= 0:
                    turns_passed = campaign.turn_count - ws.last_long_rest_turn
                    if turns_passed < LONG_REST_COOLDOWN_TURNS:
                        cd_left = LONG_REST_COOLDOWN_TURNS - turns_passed
                        rem_short = max(0, SHORT_REST_MAX_BETWEEN_LONG - ws.short_rests_since_long)
                        short_hint = (
                            f"期间可先用 `/trpg 休整 短休`（剩余 {rem_short}/{SHORT_REST_MAX_BETWEEN_LONG} 次）。"
                            if rem_short > 0
                            else "请先推进剧情或使用技能/道具恢复。"
                        )
                        return ReplyPayload(
                            text=(
                                f"⏳ 距离上次长休扎营间隔不足（长休冷却 {LONG_REST_COOLDOWN_TURNS} 回合），"
                                f"还需推进 {cd_left} 回合剧情才可再次长休。\n{short_hint}"
                            )
                        )
            elif ws.short_rests_since_long >= SHORT_REST_MAX_BETWEEN_LONG:
                rem_long = max(0, max_long_rests - ws.long_rest_count)
                long_hint = (
                    "请择机执行 `/trpg 休整 长休` 深度恢复（并重置短休额度）。"
                    if rem_long > 0
                    else "本局长休额度也已用尽，请借助治疗技能、道具或探索契机恢复。"
                )
                return ReplyPayload(
                    text=(
                        f"⏳ 距上次长休已连续短休 {ws.short_rests_since_long}/{SHORT_REST_MAX_BETWEEN_LONG} 次，"
                        f"单纯短暂喘息已难以继续恢复体力。\n{long_hint}"
                    )
                )

            protag = await self._storage.get_character_by_id(campaign.character_id)
            if protag is None:
                return ReplyPayload(text="ℹ️ 找不到当前主角档案。")
            companions = [m.character for m in party_members if m.character is not None]

            changes = apply_party_rest(
                protag,
                companions,
                mode="long" if is_long else "short",
            )
            if is_long:
                changes.extend(apply_rest_growth(protag, companions))
            if protag.hp > 0 and ws.protag_dying_turns > 0:
                ws.protag_dying_turns = 0
                if "濒死" in protag.conditions:
                    protag.conditions.remove("濒死")
                changes.append(f"💚 {protag.name} 在休整中脱离濒死状态！")

            ws.last_rest_turn = campaign.turn_count
            if is_long:
                ws.last_long_rest_turn = campaign.turn_count
                ws.long_rest_count += 1
                ws.short_rests_since_long = 0
                if "休整后" not in ws.time_label:
                    ws.time_label = f"{ws.time_label[:24]} · 休整后"
                ws.turns_since_time_change = 0
                ws.turns_since_threat_advance += LONG_REST_THREAT_PRESSURE
            else:
                ws.short_rests_since_long += 1
                ws.turns_since_threat_advance += SHORT_REST_THREAT_PRESSURE

            clock_changes = advance_threat_clock_if_needed(
                ws,
                campaign.scenario_secret,
                source="rest",
            )
            changes.extend(clock_changes)

            await self._storage.save_character(protag)
            for comp in companions:
                await self._storage.save_character(comp)
            await self._storage.save_campaign(campaign)

            rem_short = max(0, SHORT_REST_MAX_BETWEEN_LONG - ws.short_rests_since_long)
            rem_long = max(0, max_long_rests - ws.long_rest_count)
            threat_clock = extract_threat_clock(campaign.scenario_secret)
            clock_footer = (
                f"｜⏳ 危机时钟 {min(ws.threat_stage, len(threat_clock))}/{len(threat_clock)}"
                if threat_clock
                else ""
            )
            summary_lines = [
                f"🏕️ 【{mode_label}完成】《{campaign.title}》（第 {campaign.turn_count} 回合）",
                *(f"• {c}" for c in (changes or ["全员状态已饱满，稍作整备后整装待发。"])),
                "",
                "👑 " + self._format_short_member_bar(protag),
                *("🤝 " + self._format_short_member_bar(c) for c in companions),
                "",
                f"📊 休整余量：短休 {rem_short}/{SHORT_REST_MAX_BETWEEN_LONG}｜"
                f"长休 {rem_long}/{max_long_rests}（长休冷却 {LONG_REST_COOLDOWN_TURNS} 回合）"
                f"{clock_footer}",
            ]
            return ReplyPayload(
                segments=[
                    ForwardSegment(
                        sender=f"🏕️ 小队{mode_label}",
                        text="\n".join(summary_lines),
                    )
                ]
            )

    async def force_end_combat(self, group_umo: str) -> ReplyPayload:
        """管理员纠偏指令：强制结束当前战斗轮状态并保留全部角色卡进度。"""
        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is None:
                return ReplyPayload(text="ℹ️ 当前没有进行中的跑团。")
            if campaign.phase == CampaignPhase.RESOLVING:
                return ReplyPayload(text="⏳ 当前回合正在结算中，请稍候再试。")
            if not (campaign.world_state.combat and campaign.world_state.combat.active):
                return ReplyPayload(text="ℹ️ 当前并未处于战斗轮状态。")
            campaign.world_state.combat.active = False
            protag = await self._storage.get_character_by_id(campaign.character_id)
            party_members = await self._storage.list_party_members(
                group_umo,
                campaign_id=int(campaign.id or 0),
                statuses=(PartyMemberStatus.ACTIVE,),
                with_characters=True,
            )
            members_to_reset = [
                ch
                for ch in [protag, *(m.character for m in party_members)]
                if ch is not None
            ]
            changed_cd = reset_ability_cooldowns(members_to_reset)
            cleared_buffs = clear_combat_temp_buffs(members_to_reset)
            if changed_cd > 0 or cleared_buffs > 0:
                for ch in members_to_reset:
                    await self._storage.save_character(ch)
            await self._storage.save_campaign(campaign)
            return ReplyPayload(
                text=(
                    f"🏳️ 已手动结束《{campaign.title}》的当前战斗轮（已保留当前全员血量与场景状态）。\n"
                    "后续可继续发 `/w <行动>` 探索或 `/trpg 休整` 恢复状态。"
                )
            )

    async def get_archive_payload(
        self, group_umo: str, query: str = "", *, is_admin: bool = True
    ) -> ReplyPayload:
        """查看本群已归档/阵亡的历史角色卡列表、按序号查看指定历史卡面，或安全清理未参团废卡。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="ℹ️ 本群尚未绑定跑团，发送 `/trpg 绑定` 即可启用。")

        raw_q = query.strip()
        tokens = raw_q.split()
        head = tokens[0].lower() if tokens else ""

        if head in ("清理", "清空", "清理废卡", "清空废卡", "prune", "clean"):
            if self._config.restrict_sensitive_commands and not is_admin:
                return ReplyPayload(
                    text="⚠️ 为防大群误删历史档案，仅管理员可执行 `/trpg 档案 清理`。"
                )
            keep_recent = 0
            tail_tokens = [t for t in tokens[1:] if t.lower() not in ("保留", "keep")]
            if tail_tokens:
                if not tail_tokens[0].isdigit():
                    return ReplyPayload(
                        text="⚠️ 参数格式不正确，用法：`/trpg 档案 清理`（清理全部未参团废卡）或 `/trpg 档案 清理 5`（保留最近 5 张未参团废卡）。"
                    )
                keep_recent = max(0, int(tail_tokens[0]))
            async with self._get_lock(group_umo):
                deleted = await self._storage.prune_archived_characters(
                    group_umo,
                    keep_recent=keep_recent,
                )
                removed_files = self._remove_character_media_files(deleted)
                remain_total, remain_cleanable = await self._storage.count_archived_characters(
                    group_umo
                )
            protected = max(0, remain_total - remain_cleanable)
            if not deleted:
                if remain_total == 0:
                    return ReplyPayload(text="ℹ️ 本群当前没有任何历史归档角色卡，无需清理。")
                if remain_cleanable == 0:
                    return ReplyPayload(
                        text=(
                            f"ℹ️ 本群没有可清理的未参团归档废卡（当前共 {remain_total} 张历史档案，"
                            "均已关联历届跑团战报或为阵亡留念卡，已自动保护）。"
                        )
                    )
                return ReplyPayload(
                    text=(
                        f"ℹ️ 当前未参团归档废卡仅 {remain_cleanable} 张（不超过保留数 {keep_recent} 张），无需清理。"
                    )
                )
            file_tip = f"，同步回收 {removed_files} 个立绘/卡面缓存文件" if removed_files > 0 else ""
            protect_tip = (
                f"（其中 {protected} 张关联历届战报或阵亡留念，已自动保护）"
                if protected > 0
                else ""
            )
            return ReplyPayload(
                text=(
                    f"🧹 已清理 {len(deleted)} 张未参团的历史归档废卡{file_tip}。\n"
                    f"当前本群剩余历史档案 {remain_total} 张{protect_tip}。"
                )
            )

        if head in ("删除", "删", "移除", "del", "delete", "rm"):
            if self._config.restrict_sensitive_commands and not is_admin:
                return ReplyPayload(
                    text="⚠️ 为防大群误删历史档案，仅管理员可执行 `/trpg 档案 删除`。"
                )
            if len(tokens) < 2 or not tokens[1].lstrip("#").isdigit():
                return ReplyPayload(
                    text="⚠️ 请指定要删除的档案序号，例如：`/trpg 档案 删除 1`（先发 `/trpg 档案` 查看序号）。"
                )
            target_num = int(tokens[1].lstrip("#"))
            async with self._get_lock(group_umo):
                archived_list = await self._storage.list_archived_characters(group_umo, limit=10)
                if 1 <= target_num <= len(archived_list):
                    target_id = int(archived_list[target_num - 1].id or 0)
                else:
                    target_id = target_num
                if target_id <= 0:
                    return ReplyPayload(
                        text=f"⚠️ 未找到编号为 `{target_num}` 的归档角色卡，请先发 `/trpg 档案` 查看可用序号。"
                    )
                removed_char, reason = await self._storage.delete_archived_character_by_id(
                    group_umo, target_id
                )
                if reason == "referenced" and removed_char is not None:
                    return ReplyPayload(
                        text=(
                            f"🛡️ 角色「{removed_char.name}」关联了本群的历史跑团/战报记录，"
                            "为避免破坏战报回看与参战档案已自动保护，不可直接删除。"
                        )
                    )
                if reason != "deleted" or removed_char is None:
                    return ReplyPayload(
                        text=f"⚠️ 未找到编号为 `{target_num}` 的归档角色卡，请先发 `/trpg 档案` 查看可用序号。"
                    )
                removed_files = self._remove_character_media_files([removed_char])
            file_tip = f"（同步回收 {removed_files} 个关联图片文件）" if removed_files > 0 else ""
            return ReplyPayload(
                text=f"🗑️ 已删除未参团历史归档卡「{removed_char.name}（{removed_char.occupation}）」{file_tip}。"
            )

        archived = await self._storage.list_archived_characters(group_umo, limit=10)
        if not archived:
            return ReplyPayload(
                text="ℹ️ 本群暂无已归档的历史角色卡（结团或重选模组时会自动封存历代角色卡留念）。"
            )

        q = raw_q.lstrip("#")
        if q.isdigit():
            idx = int(q)
            chosen: CharacterSheet | None = None
            if 1 <= idx <= len(archived):
                chosen = archived[idx - 1]
            else:
                chosen = next((c for c in archived if c.id == idx), None)
            if chosen is None:
                return ReplyPayload(
                    text=f"⚠️ 未找到编号为 `{q}` 的归档角色卡，请发 `/trpg 档案` 查看可用序号（1~{len(archived)}）。"
                )
            img = self._render_card_if_enabled(chosen)
            role_txt = (
                f"群友队友（操控者：{chosen.owner_name or chosen.owner_user_id}）"
                if chosen.role_type == CharacterRole.COMPANION
                else "第一视角主角"
            )
            st_txt = "💀 阵亡留念" if chosen.status == CharacterStatus.DEAD else "📦 已归档"
            header = (
                f"🏛️ 历史归档角色卡 #{idx}｜{st_txt}｜{role_txt}\n"
                f"{chosen.name}（{chosen.race} {chosen.occupation}｜{rule_system_label(chosen.rule_system)}）"
            )
            return self._build_card_payload(header, chosen, img)

        total_archived, cleanable_count = await self._storage.count_archived_characters(group_umo)
        referenced_ids = await self._storage.list_referenced_character_ids(group_umo)
        count_stat = (
            f"最近 {len(archived)} / 共 {total_archived} 张"
            if total_archived > len(archived)
            else f"共 {total_archived} 张"
        )
        clean_stat = f"｜未参团废卡 {cleanable_count} 张" if cleanable_count > 0 else ""
        lines = [f"🏛️ 【本群历史归档角色卡（{count_stat}{clean_stat}）】"]
        for i, ch in enumerate(archived, 1):
            role_icon = "🛡️" if ch.role_type == CharacterRole.COMPANION else "👑"
            if ch.status == CharacterStatus.DEAD:
                st_tag = "💀阵亡"
            elif ch.id is not None and int(ch.id) in referenced_ids:
                st_tag = "📖参团归档"
            else:
                st_tag = "📝未参团"
            owner_tip = f"｜操控者:{ch.owner_name}" if ch.role_type == CharacterRole.COMPANION and ch.owner_name else ""
            lines.append(
                f"{i}. {role_icon} {ch.name}（{ch.occupation}｜{rule_system_label(ch.rule_system)}｜{st_tag}{owner_tip}）"
            )
        lines.append("\n💡 发送 `/trpg 档案 <序号>`（如 `/trpg 档案 1`）查看对应历史卡面。")
        if cleanable_count > 0:
            lines.append(
                "🧹 清理废卡：`/trpg 档案 清理 [保留数]`（一键清理未参团废卡，自动保护战报关联卡）或 `/trpg 档案 删除 <序号>`。"
            )
        return ReplyPayload(
            segments=[ForwardSegment(sender="🏛️ 历代角色档案馆", text="\n".join(lines))]
        )

    async def generate_report_payload(
        self, group_umo: str, query: str = ""
    ) -> ReplyPayload:
        """导出最近一局、指定序号历史局战报，或查看历届跑团战报目录。"""
        q = query.strip().lstrip("#").lower()
        if q in ("列表", "目录", "历史", "历届", "list", "all"):
            past = await self._storage.list_past_campaigns(group_umo, limit=10)
            if not past:
                return ReplyPayload(text="ℹ️ 本群尚未有过跑团记录。")
            lines = ["📚 【本群历届跑团记录（最近 10 局）】"]
            for i, c in enumerate(past, 1):
                st = "🏁已结团" if c.phase == CampaignPhase.ENDED else "🔥进行中"
                date_tag = (c.created_at or "")[:10]
                lines.append(
                    f"{i}. 《{c.title}》（{rule_system_label(c.rule_system)}｜{c.turn_count} 回合｜{st}｜{date_tag}）"
                )
            lines.append("\n💡 发送 `/trpg 战报 <序号>`（如 `/trpg 战报 2`）即可重温该局精彩战报！")
            return ReplyPayload(
                segments=[ForwardSegment(sender="📚 历届跑团战报目录", text="\n".join(lines))]
            )

        campaign: CampaignState | None = None
        if q.isdigit():
            past = await self._storage.list_past_campaigns(group_umo, limit=10)
            idx = int(q)
            if 1 <= idx <= len(past):
                campaign = past[idx - 1]
            else:
                campaign = next((c for c in past if c.id == idx), None)
            if campaign is None:
                return ReplyPayload(
                    text=f"⚠️ 未找到编号为 `{q}` 的跑团记录，请发 `/trpg 战报 列表` 查看可用序号。"
                )
        else:
            campaign = await self._storage.get_latest_campaign(group_umo)

        if campaign is None:
            return ReplyPayload(text="ℹ️ 本群尚未有过跑团记录。")
        char = await self._storage.get_character_by_id(campaign.character_id)
        if char is None:
            return ReplyPayload(text="ℹ️ 找不到对应主角档案。")
        turns = await self._storage.get_all_turns(int(campaign.id or 0))
        try:
            report = await self._llm.generate_campaign_report(
                umo=group_umo,
                character=char,
                campaign=campaign,
                turns=turns,
            )
        except Exception as exc:
            err_desc = format_llm_error(exc)
            logger.warning("战报导出 LLM 生成失败（%s）", err_desc)
            return ReplyPayload(
                text=f"⚠️ 战报生成失败：{err_desc}\n请稍后重新发送 `/trpg 战报`。"
            )
        segments: list[ForwardSegment] = []
        if campaign.world_state.ending_summary:
            segments.append(
                ForwardSegment(
                    sender=f"🌅 终幕后日谈 · 《{campaign.title}》",
                    text=campaign.world_state.ending_summary,
                )
            )
        segments.append(
            ForwardSegment(
                sender=f"📖 跑团战报 · 《{campaign.title}》",
                text=report,
            )
        )
        return ReplyPayload(segments=segments)

    async def free_roll_payload(
        self,
        group_umo: str,
        user_id: str,
        user_name: str,
        query: str = "",
    ) -> ReplyPayload:
        """自由掷骰或自主技能检定（不修改剧情状态，支持 XdY+Z 表达式与角色技能名）。"""
        raw = query.strip()

        # 1. 空参数：按当前团/筹备规则掷默认主骰
        if not raw:
            camp = await self._storage.get_active_campaign(group_umo)
            prep = await self._storage.get_preparation(group_umo)
            rs = (
                camp.rule_system
                if camp is not None
                else (prep.rule_system if prep is not None else self._config.default_rule_system)
            )
            default_expr = (
                "1d100"
                if rs == RuleSystem.COC7_LITE
                else ("2d6" if rs == RuleSystem.FREEFORM else "1d20")
            )
            rolls, mod, total = roll_expression(default_expr)
            rolls_str = "+".join(str(r) for r in rolls)
            return ReplyPayload(
                text=f"🎲 [{user_name}] 自由掷骰 `{default_expr}` = ({rolls_str}) = **{total}**"
            )

        # 2. 尝试解析标准骰子表达式（如 1d100、2d6+3、3d8-1），做安全上限防 DoS
        expr_candidate = raw.split()[0]
        try:
            # 先粗检骰数与面数上限，避免超大表达式卡死
            parts = expr_candidate.lower().split("d", 1)
            if len(parts) == 2 and parts[0].strip().isdigit():
                cnt = int(parts[0].strip())
                sides_part = parts[1].split("+")[0].split("-")[0].strip()
                if sides_part.isdigit():
                    sides = int(sides_part)
                    if cnt > 20 or sides > 1000:
                        return ReplyPayload(text="⚠️ 自由掷骰上限为 20 颗骰子、1000 面以内。")
            rolls, mod, total = roll_expression(expr_candidate)
            rolls_str = "+".join(str(r) for r in rolls)
            mod_str = f"{mod:+d}" if mod != 0 else ""
            reason = raw[len(expr_candidate) :].strip()
            reason_tip = f"（{reason}）" if reason else ""
            return ReplyPayload(
                text=(
                    f"🎲 [{user_name}] 自由掷骰{reason_tip}：`{expr_candidate}` = "
                    f"({rolls_str}){mod_str} = **{total}**"
                )
            )
        except ValueError:
            pass

        # 3. 非骰子表达式：当作技能/属性名，优先使用群友自己的队友卡，其次使用本群主角卡
        target_char = await self._storage.get_latest_character(
            group_umo,
            CharacterStatus.ACTIVE,
            role_type=CharacterRole.COMPANION,
            owner_user_id=user_id,
        )
        if target_char is None:
            camp = await self._storage.get_active_campaign(group_umo)
            if camp is not None:
                target_char = await self._storage.get_character_by_id(camp.character_id)
            else:
                target_char = await self._storage.get_latest_character(
                    group_umo, CharacterStatus.ACTIVE, role_type=CharacterRole.PROTAGONIST
                )
        if target_char is None:
            return ReplyPayload(
                text=(
                    f"⚠️ 未识别为骰子表达式 `{raw}`，且本群尚无可用角色卡。\n"
                    "可发送 `/trpg 掷骰 1d100`、`/trpg 掷骰 2d6+3` 或车卡后发 `/trpg 检定 侦查`。"
                )
            )

        res = perform_check(
            target_char,
            CheckRequest(skill_or_stat=raw, reason=f"{user_name} 发起的自由娱乐检定"),
        )
        text = format_dice_broadcast(res, reason="自由娱乐检定（不计入剧情状态）", actor_name=target_char.name)
        return ReplyPayload(text=text)
