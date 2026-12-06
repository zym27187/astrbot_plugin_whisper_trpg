"""核心跑团状态机、低语收集窗口、车卡流程与双引擎回合编排器。"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Coroutine
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .card_renderer import CharacterCardRenderer
from .dice import (
    format_combat_panel,
    format_dice_broadcast,
    initialize_combat_state,
    perform_check,
    resolve_combat_round,
    sync_combat_initiative,
)
from .image_gen import (
    ImageBackend,
    build_portrait_prompt,
    build_scene_cg_prompt,
    evaluate_key_moment,
    save_validated_png,
)
from .llm_client import TrpgLlmService, format_llm_error, pick_random_mutator
from .models import (
    BotPersonaProfile,
    CampaignPhase,
    CampaignPreparation,
    CampaignState,
    CharacterRole,
    CharacterSheet,
    CharacterStatus,
    CheckRequest,
    CreationWizardState,
    DiceResult,
    PartyMember,
    PartyMemberStatus,
    RuleSystem,
    StatePatch,
    TurnRecord,
    WhisperMessage,
    WorldState,
)
from .rules import (
    apply_state_patch,
    format_character_text,
    generate_random_character,
    parse_rule_system,
    rule_system_label,
    sanitize_custom_character,
)
from .scenarios import ScenarioRepository
from .storage import TrpgStorage, build_snapshot

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)


@dataclass
class ForwardSegment:
    """合并转发聊天记录中的单个分段节点（支持自定义角色显示名、文本与图片）。"""

    sender: str
    text: str = ""
    image_path: Path | None = None


@dataclass
class ReplyPayload:
    """统一消息载荷（支持多分段合并转发防刷屏，同时保留拼接纯文本便于日志与降级）。"""

    text: str = ""
    image_path: Path | None = None
    segments: list[ForwardSegment] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.segments and not self.text:
            self.text = "\n\n".join(s.text for s in self.segments if s.text)
        if self.segments and self.image_path is None:
            for seg in self.segments:
                if seg.image_path is not None:
                    self.image_path = seg.image_path
                    break


@dataclass
class OrchestratorConfig:
    """编排器运行期配置。"""

    pov_mode: str = "dual_llm"
    default_rule_system: RuleSystem = RuleSystem.DND5E_LITE
    default_target_umo: str = ""
    max_party_size: int = 5
    use_astrbot_persona: bool = True
    adapt_persona_to_scenario: bool = True
    enable_replay_mutator: bool = True
    whisper_collect_seconds: int = 35
    idle_auto_advance_seconds: int = 120
    max_consecutive_auto_turns: int = 3
    max_whispers_per_turn: int = 12
    whisper_capture_mode: str = "strict_command"
    suppress_default_chat: bool = True
    enable_card_image: bool = True
    enable_gpt_image: bool = False
    cg_cooldown_turns: int = 2
    max_auto_cg_per_campaign: int = 8
    summary_interval_turns: int = 5
    recent_turns_window: int = 6
    max_reroll_count: int = 3


class GroupMessenger(Protocol):
    """主动向指定群聊推送消息的传输抽象。"""

    async def send(self, group_umo: str, payload: ReplyPayload) -> None:
        """发送消息到目标群聊。"""
        ...


class PersonaProvider(Protocol):
    """获取当前会话生效 AstrBot 人格的抽象接口。"""

    async def get_active_persona(self, group_umo: str) -> BotPersonaProfile | None:
        """返回指定群聊当前生效的人格配置，不可用时返回 None。"""
        ...


class TrpgOrchestrator:
    """Whisper TRPG 核心业务编排器。"""

    def __init__(
        self,
        *,
        storage: TrpgStorage,
        llm_service: TrpgLlmService,
        scenarios: ScenarioRepository,
        renderer: CharacterCardRenderer,
        messenger: GroupMessenger,
        config: OrchestratorConfig,
        persona_provider: PersonaProvider | None = None,
        image_backend: ImageBackend | None = None,
        media_dir: Path | None = None,
    ) -> None:
        self._storage = storage
        self._llm = llm_service
        self._scenarios = scenarios
        self._renderer = renderer
        self._messenger = messenger
        self._config = config
        self._persona_provider = persona_provider
        self._image_backend = image_backend
        self._media_dir = media_dir or (renderer._output_dir.parent / "media")

        self._locks: dict[str, asyncio.Lock] = {}
        self._pending_whispers: dict[str, dict[str, WhisperMessage]] = {}
        self._collect_tasks: dict[str, asyncio.Task[None]] = {}
        self._collect_deadlines: dict[str, float] = {}
        self._idle_tasks: dict[str, asyncio.Task[None]] = {}
        self._idle_deadlines: dict[str, float] = {}
        self._bg_image_tasks: set[asyncio.Task[None]] = set()
        self._consecutive_auto_turns: dict[str, int] = {}
        self._wizards: dict[str, CreationWizardState] = {}
        self._progress_brief_cache: dict[str, tuple[tuple[Any, ...], str]] = {}

    def _get_lock(self, group_umo: str) -> asyncio.Lock:
        lock = self._locks.get(group_umo)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[group_umo] = lock
        return lock

    def _cancel_collect_task(self, group_umo: str) -> None:
        task = self._collect_tasks.pop(group_umo, None)
        self._collect_deadlines.pop(group_umo, None)
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()

    def _cancel_idle_task(self, group_umo: str) -> None:
        task = self._idle_tasks.pop(group_umo, None)
        self._idle_deadlines.pop(group_umo, None)
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()

    def _remaining_collect_seconds(self, group_umo: str) -> int | None:
        task = self._collect_tasks.get(group_umo)
        deadline = self._collect_deadlines.get(group_umo)
        if task is None or task.done() or deadline is None:
            return None
        return max(0, math.ceil(deadline - time.monotonic()))

    def _remaining_idle_seconds(self, group_umo: str) -> int | None:
        task = self._idle_tasks.get(group_umo)
        deadline = self._idle_deadlines.get(group_umo)
        if task is None or task.done() or deadline is None:
            return None
        return max(0, math.ceil(deadline - time.monotonic()))

    def _cancel_all_timers(self, group_umo: str) -> None:
        self._cancel_collect_task(group_umo)
        self._cancel_idle_task(group_umo)

    def _is_auto_advance_paused_by_limit(self, group_umo: str) -> bool:
        limit = self._config.max_consecutive_auto_turns
        return limit > 0 and self._consecutive_auto_turns.get(group_umo, 0) >= limit

    def _maybe_schedule_idle_advance(self, group_umo: str) -> bool:
        """若启用了无人干预自动推进且未触达熔断上限，则启动超时自动决策计时器。"""
        self._cancel_idle_task(group_umo)
        if self._config.idle_auto_advance_seconds <= 0:
            return False
        if self._is_auto_advance_paused_by_limit(group_umo):
            return False

        async def _idle_worker() -> None:
            try:
                await asyncio.sleep(self._config.idle_auto_advance_seconds)
                self._idle_deadlines.pop(group_umo, None)
                await self.resolve_turn(group_umo, autonomous=True)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.exception("无人干预自动推进任务异常: %s", exc)

        self._idle_deadlines[group_umo] = time.monotonic() + self._config.idle_auto_advance_seconds
        self._idle_tasks[group_umo] = asyncio.create_task(_idle_worker())
        return True

    async def _resolve_persona(self, group_umo: str) -> BotPersonaProfile | None:
        """解析当前群聊正在使用的 AstrBot 人格（未启用或读取失败时安全返回 None）。"""
        if not self._config.use_astrbot_persona or self._persona_provider is None:
            return None
        try:
            persona = await self._persona_provider.get_active_persona(group_umo)
            if persona and (persona.system_prompt.strip() or persona.name.strip()):
                return persona
        except Exception as exc:
            logger.warning("读取 AstrBot 当前人格失败，回退至默认主角设定: %s", exc)
        return None

    async def _apply_persona_profile(
        self,
        *,
        group_umo: str,
        sheet: CharacterSheet,
        persona: BotPersonaProfile,
        occupation_hint: str = "",
        prep: CampaignPreparation | None = None,
    ) -> str | None:
        """将 AstrBot 当前人格（含外貌与性格）注入到角色卡中，同时保留规则掷骰数值。

        Returns:
            提炼成功返回 None；若 LLM 调用超时/失败或未返回有效结构则返回可读错误说明。
        """
        sheet.persona_name = persona.name[:30]
        sheet.persona_prompt = persona.system_prompt.strip()[:3000]
        failure_reason: str | None = None
        try:
            extracted = await self._llm.extract_character_from_persona(
                umo=group_umo,
                rule_system=sheet.rule_system,
                persona=persona,
                occupation_hint=occupation_hint,
                base_occupation=sheet.occupation,
                base_skills=sheet.skills,
                base_attributes=sheet.attributes,
                base_inventory=sheet.inventory,
                scenario_title=prep.title if prep else "",
                scenario_summary=prep.summary if prep else "",
                opening_scene=prep.opening_scene if prep else "",
            )
            if not extracted:
                failure_reason = "模型未返回有效 JSON 格式的角色设定"
                logger.warning(
                    "提炼人格角色设定失败（%s），直接使用人格名作为基底", failure_reason
                )
        except Exception as exc:
            failure_reason = format_llm_error(exc)
            logger.warning("提炼人格角色设定失败（%s），直接使用人格名作为基底", failure_reason)
            extracted = {}

        if extracted.get("name"):
            sheet.name = str(extracted["name"]).strip()[:20]
        elif persona.name and persona.name.lower() != "default":
            sheet.name = persona.name[:20]

        if extracted.get("race"):
            sheet.race = str(extracted["race"]).strip()[:16]
        if extracted.get("occupation"):
            sheet.occupation = str(extracted["occupation"]).strip()[:20]
        if extracted.get("appearance"):
            sheet.appearance = str(extracted["appearance"]).strip()[:180]
        if extracted.get("personality"):
            sheet.personality = str(extracted["personality"]).strip()[:100]
        if extracted.get("background"):
            sheet.background = str(extracted["background"]).strip()[:240]

        raw_traits = extracted.get("traits")
        if isinstance(raw_traits, list) and raw_traits:
            sheet.traits = [str(x).strip()[:24] for x in raw_traits if str(x).strip()][:3]
            if sheet.rule_system == RuleSystem.FREEFORM:
                sheet.skills = dict.fromkeys(sheet.traits, 2)

        raw_flaws = extracted.get("flaws")
        if isinstance(raw_flaws, list) and raw_flaws:
            cleaned_flaws: list[str] = []
            for x in raw_flaws:
                item = str(x).strip()
                for prefix in ("弱点·", "弱点：", "弱点:", "弱点 "):
                    if item.startswith(prefix):
                        item = item[len(prefix) :].strip()
                if item:
                    cleaned_flaws.append(item[:24])
            if cleaned_flaws:
                sheet.flaws = cleaned_flaws[:2]

        raw_items = extracted.get("inventory")
        if isinstance(raw_items, list) and raw_items:
            sheet.inventory = [str(x).strip()[:24] for x in raw_items if str(x).strip()][:6]
        return failure_reason

    async def _adapt_character_for_scenario(
        self,
        *,
        group_umo: str,
        character: CharacterSheet,
        scenario_title: str,
        opening_scene: str,
        scenario_summary: str = "",
    ) -> str:
        """开团时按模组世界观温和微调主角服饰外貌与入场背景，返回展示给群友的微调说明。"""
        if not self._config.adapt_persona_to_scenario:
            return ""
        # 若角色卡尚未同步人格但当前群启用了人格关联，开团前先挂载人格基底
        if not character.persona_prompt and self._config.use_astrbot_persona:
            persona = await self._resolve_persona(group_umo)
            if persona is not None:
                character.persona_name = persona.name[:30]
                character.persona_prompt = persona.system_prompt.strip()[:3000]
        try:
            adapted = await self._llm.adapt_character_to_scenario(
                umo=group_umo,
                character=character,
                scenario_title=scenario_title,
                opening_scene=opening_scene,
                scenario_summary=scenario_summary,
            )
        except Exception as exc:
            logger.warning("开团模组微调失败（%s），保持原角色设定开团", format_llm_error(exc))
            return ""

        if not adapted:
            return ""
        if adapted.get("occupation"):
            character.occupation = str(adapted["occupation"]).strip()[:20]
        if adapted.get("appearance"):
            character.appearance = str(adapted["appearance"]).strip()[:180]
        if adapted.get("background"):
            character.background = str(adapted["background"]).strip()[:240]
        note = str(adapted.get("adaptation_note", "")).strip()[:140]
        if note:
            character.scenario_adaptation = note
        bonus_item = str(adapted.get("bonus_item", "")).strip()[:24]
        if bonus_item and bonus_item not in character.inventory and len(character.inventory) < 16:
            character.inventory.append(bonus_item)
        return note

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

    async def initialize(self) -> None:
        """初始化存储并自动绑定配置里的默认目标群聊。"""
        await self._storage.initialize()
        if self._config.default_target_umo.strip():
            await self._storage.bind_group(
                self._config.default_target_umo.strip(), bound_by="config"
            )

    async def shutdown(self) -> None:
        """插件卸载时安全取消所有倒计时与后台生图任务并关闭数据库。"""
        for umo in set(self._collect_tasks.keys()) | set(self._idle_tasks.keys()):
            self._cancel_all_timers(umo)
        for task in list(self._bg_image_tasks):
            if not task.done():
                task.cancel()
        self._bg_image_tasks.clear()
        await self._storage.close()

    # ------------------------------------------------------------------
    # GPT 异步生图（角色立绘 + 锁脸参考 + 关键节点 CG 补图）
    # ------------------------------------------------------------------

    def _is_image_gen_ready(self) -> bool:
        return (
            self._config.enable_gpt_image
            and self._image_backend is not None
            and self._image_backend.is_available()
        )

    def _spawn_bg_image_task(self, coro: Coroutine[Any, Any, None]) -> None:
        task: asyncio.Task[None] = asyncio.create_task(coro)
        self._bg_image_tasks.add(task)
        task.add_done_callback(self._bg_image_tasks.discard)

    def _collect_portrait_references(
        self, character: CharacterSheet, companions: list[CharacterSheet]
    ) -> tuple[list[str], list[str]]:
        """收集主角与在队队友已生成的立绘路径（最多 3 张）作为场景 CG 锁脸参考。"""
        ref_paths: list[str] = []
        ref_labels: list[str] = []
        for idx, ch in enumerate([character, *companions]):
            if len(ref_paths) >= 3:
                break
            p = Path(ch.portrait_path) if ch.portrait_path else None
            if p is not None and p.is_file():
                ref_paths.append(str(p))
                role = "主角" if idx == 0 else "队友"
                ref_labels.append(f"{role} {ch.name}（{ch.race}{ch.occupation}）")
        return ref_paths, ref_labels

    def _schedule_portrait_generation(
        self,
        group_umo: str,
        character: CharacterSheet,
        *,
        extra_hint: str = "",
        reference_path: str = "",
        notify_on_fail: bool = False,
    ) -> bool:
        """后台异步生成角色日系半身立绘，完成后回写角色卡并补发立绘与更新后卡面。"""
        if not self._is_image_gen_ready() or character.id is None:
            return False
        char_id = int(character.id)
        char_snapshot = CharacterSheet.from_dict(character.to_dict())
        prompt = build_portrait_prompt(
            char_snapshot,
            extra_hint=extra_hint,
            has_reference=bool(reference_path),
        )
        ref_list = [reference_path] if reference_path else None

        async def _worker() -> None:
            assert self._image_backend is not None
            try:
                raw_bytes = await self._image_backend.generate_image(
                    prompt=prompt,
                    reference_paths=ref_list,
                )
                if not raw_bytes:
                    if notify_on_fail:
                        await self._messenger.send(
                            group_umo,
                            ReplyPayload(
                                segments=[
                                    ForwardSegment(
                                        sender="🎨 角色立绘",
                                        text=f"⚠️ 为【{char_snapshot.name}】生成立绘未返回图片，请稍后重试。",
                                    )
                                ]
                            ),
                        )
                    return

                out_path = self._media_dir / "portraits" / f"portrait_{char_id}.png"
                saved = save_validated_png(raw_bytes, out_path)
                if saved is None:
                    return

                async with self._get_lock(group_umo):
                    latest = await self._storage.get_character_by_id(char_id)
                    if latest is None:
                        return
                    latest.portrait_path = str(saved)
                    await self._storage.save_character(latest)
                    card_img = self._render_card_if_enabled(latest)

                segs = [
                    ForwardSegment(
                        sender=f"🎨 立绘落成 · {latest.name}",
                        text=(
                            f"✨ 【{latest.name}（{latest.occupation}）】的日系角色立绘已绘制完成！\n"
                            "后续关键节点场景 CG 将自动引用此立绘保持长相与装扮一致。"
                        ),
                    ),
                    ForwardSegment(
                        sender=f"🖼️ 角色立绘 · {latest.name}",
                        image_path=saved,
                    ),
                ]
                if card_img is not None:
                    segs.append(
                        ForwardSegment(
                            sender=f"📜 更新后角色卡 · {latest.name}",
                            image_path=card_img,
                        )
                    )
                await self._messenger.send(group_umo, ReplyPayload(segments=segs))
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("后台生成角色立绘异常: %s", exc)

        self._spawn_bg_image_task(_worker())
        return True

    def _schedule_scene_cg(
        self,
        *,
        group_umo: str,
        campaign: CampaignState,
        character: CharacterSheet,
        companions: list[CharacterSheet],
        narration: str,
        trigger_reason: str,
        cg_hint: str = "",
        extra_hint: str = "",
        notify_on_fail: bool = False,
    ) -> bool:
        """后台异步生成偏日系关键节点场景 CG，完成后以折叠卡片补发到群聊。"""
        if not self._is_image_gen_ready():
            return False

        ref_paths, ref_labels = self._collect_portrait_references(character, companions)
        prompt = build_scene_cg_prompt(
            campaign=campaign,
            character=character,
            companions=companions,
            narration=narration,
            trigger_reason=trigger_reason,
            cg_hint=cg_hint,
            ref_labels=ref_labels,
            extra_hint=extra_hint,
        )
        camp_id = int(campaign.id or 0)
        turn_no = campaign.turn_count
        loc = campaign.world_state.scene_location
        title = campaign.title

        async def _worker() -> None:
            assert self._image_backend is not None
            try:
                raw_bytes = await self._image_backend.generate_image(
                    prompt=prompt,
                    reference_paths=ref_paths or None,
                )
                if not raw_bytes:
                    if notify_on_fail:
                        await self._messenger.send(
                            group_umo,
                            ReplyPayload(
                                segments=[
                                    ForwardSegment(
                                        sender="🎨 实况场景 CG",
                                        text="⚠️ 场景插画生图未返回图片，请稍后重试。",
                                    )
                                ]
                            ),
                        )
                    return

                cg_name = f"cg_c{camp_id}_t{turn_no}_{abs(hash(trigger_reason)) % 100000}.png"
                saved = save_validated_png(raw_bytes, self._media_dir / "cg" / cg_name)
                if saved is None:
                    return

                ref_note = (
                    f"\n🔗 已应用锁脸参考图：{'、'.join(ref_labels)}"
                    if ref_labels
                    else ""
                )
                segs = [
                    ForwardSegment(
                        sender=f"🎨 实况关键 CG · {trigger_reason}",
                        text=f"《{title}》第 {turn_no} 回合｜📍 {loc}{ref_note}",
                    ),
                    ForwardSegment(
                        sender=f"🖼️ 剧场插画 · 第 {turn_no} 回合",
                        image_path=saved,
                    ),
                ]
                await self._messenger.send(group_umo, ReplyPayload(segments=segs))
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("后台生成关键节点 CG 异常: %s", exc)

        self._spawn_bg_image_task(_worker())
        return True

    async def request_portrait_command(
        self,
        group_umo: str,
        *,
        is_protagonist: bool,
        user_id: str = "",
        user_name: str = "",
        extra_hint: str = "",
        reference_bytes: bytes | None = None,
    ) -> ReplyPayload:
        """手动触发主角或群友队友的日系立绘生成（可选附带参考图二创）。"""
        if not self._is_image_gen_ready():
            return ReplyPayload(text="⚠️ 当前暂未启用立绘生成功能。")
        if is_protagonist:
            char = await self._storage.get_latest_character(group_umo, CharacterStatus.ACTIVE)
            if char is None:
                char = await self._storage.get_latest_character(group_umo, CharacterStatus.DRAFT)
            if char is None:
                return ReplyPayload(text="⚠️ 当前暂无主角卡，请先 `/trpg 车卡 随机`。")
        else:
            char = await self._storage.get_latest_character(
                group_umo,
                CharacterStatus.ACTIVE,
                role_type=CharacterRole.COMPANION,
                owner_user_id=user_id,
            )
            if char is None:
                return ReplyPayload(
                    text=f"⚠️ [{user_name}] 还没有队友卡，请先 `/trpg 队友卡 [@TA] 随机` 车卡。"
                )

        ref_path_str = ""
        if reference_bytes:
            ref_file = self._media_dir / "refs" / f"ref_char_{char.id}.png"
            saved_ref = save_validated_png(reference_bytes, ref_file)
            if saved_ref is not None:
                ref_path_str = str(saved_ref)

        self._schedule_portrait_generation(
            group_umo,
            char,
            extra_hint=extra_hint,
            reference_path=ref_path_str,
            notify_on_fail=True,
        )
        ref_tip = "（已融合附带参考图）" if ref_path_str else ""
        return ReplyPayload(
            text=f"🎨 已提交【{char.name}】的日系半身立绘绘制任务{ref_tip}，后台异步生成中，完成后将自动补发到群里！"
        )

    async def set_portrait_from_bytes(
        self,
        group_umo: str,
        *,
        is_protagonist: bool,
        user_id: str = "",
        user_name: str = "",
        raw_bytes: bytes | None = None,
    ) -> ReplyPayload:
        """零成本直接上传一张现成图片设为角色立绘（自动嵌进角色卡并作为后续场景 CG 锁脸参考）。"""
        if not raw_bytes:
            return ReplyPayload(
                text="⚠️ 请在发送 `/trpg 设立绘 [@群友]`（或 `/trpg 设主角立绘`）时附带或引用一张图片！"
            )
        async with self._get_lock(group_umo):
            if is_protagonist:
                char = await self._storage.get_latest_character(group_umo, CharacterStatus.ACTIVE)
                if char is None:
                    char = await self._storage.get_latest_character(group_umo, CharacterStatus.DRAFT)
                if char is None:
                    return ReplyPayload(text="⚠️ 当前暂无主角卡，请先 `/trpg 车卡 随机`。")
            else:
                char = await self._storage.get_latest_character(
                    group_umo,
                    CharacterStatus.ACTIVE,
                    role_type=CharacterRole.COMPANION,
                    owner_user_id=user_id,
                )
                if char is None:
                    return ReplyPayload(
                        text=f"⚠️ [{user_name}] 还没有队友卡，请先 `/trpg 队友卡 [@TA] 随机` 车卡。"
                    )

            out_path = self._media_dir / "portraits" / f"portrait_{char.id}.png"
            saved = save_validated_png(raw_bytes, out_path)
            if saved is None:
                return ReplyPayload(text="⚠️ 无法解析该图片文件，请换一张常见格式（PNG/JPG/WebP）重试。")
            char.portrait_path = str(saved)
            await self._storage.save_character(char)
            card_img = self._render_card_if_enabled(char)

        header = (
            f"🖼️ 已将上传图片设为【{char.name}】的专属立绘！\n"
            "已自动嵌入角色卡顶部，并将作为后续关键节点 CG 的锁脸参考图。"
        )
        return self._build_card_payload(header, char, card_img)

    async def draw_current_scene_command(
        self, group_umo: str, extra_hint: str = ""
    ) -> ReplyPayload:
        """手动为当前跑团场景异步补画一张日系剧场 CG（不受自动冷却与张数上限限制）。"""
        if not self._is_image_gen_ready():
            return ReplyPayload(text="⚠️ 当前暂未启用场景插画生成功能。")
        campaign = await self._storage.get_active_campaign(group_umo)
        if campaign is None:
            return ReplyPayload(text="ℹ️ 当前没有进行中的跑团场景可供绘图。")
        character = await self._storage.get_character_by_id(campaign.character_id)
        if character is None:
            return ReplyPayload(text="⚠️ 找不到本局主角档案。")
        members = await self._storage.list_party_members(
            group_umo,
            campaign_id=int(campaign.id or 0),
            statuses=(PartyMemberStatus.ACTIVE,),
            with_characters=True,
        )
        companions = [m.character for m in members if m.character is not None]
        self._schedule_scene_cg(
            group_umo=group_umo,
            campaign=campaign,
            character=character,
            companions=companions,
            narration=campaign.world_state.current_narration,
            trigger_reason="群友点播场景 CG",
            extra_hint=extra_hint,
            notify_on_fail=True,
        )
        return ReplyPayload(
            text=f"🎨 已提交《{campaign.title}》当前场景的日系插画 CG 绘制任务，后台异步生成中，完成后将自动补发！"
        )

    # ------------------------------------------------------------------
    # 群聊绑定与查询
    # ------------------------------------------------------------------

    async def bind_group(self, group_umo: str, user_id: str) -> ReplyPayload:
        """将当前群聊绑定为跑团实况群。"""
        await self._storage.bind_group(group_umo, bound_by=user_id)
        return ReplyPayload(
            text=(
                "✅ 本群已绑定为【脑内低语 · 第一视角跑团】实况群！\n"
                "下一步（先选团、再车卡，严格一团一卡）：\n"
                "1. 选团：发 `/trpg 模组` 查看内置剧本，再发 `/trpg 选团 <模组名或自定义主题>`\n"
                "2. 车卡：`/trpg 车卡 随机`、`/trpg 车卡 定制 <描述>` 或 `/trpg 车卡 向导`\n"
                "3. 确认主角：`/trpg 车卡 确认`（群友也可发 `/trpg 队友卡 随机` + `/trpg 入队` 集结）\n"
                "4. 正式开团：`/trpg 开团`"
            )
        )

    async def unbind_group(self, group_umo: str) -> ReplyPayload:
        """解除当前群聊的跑团绑定。"""
        self._cancel_all_timers(group_umo)
        self._pending_whispers.pop(group_umo, None)
        self._consecutive_auto_turns.pop(group_umo, None)
        self._wizards.pop(group_umo, None)
        await self._storage.delete_preparation(group_umo)
        removed = await self._storage.unbind_group(group_umo)
        if not removed:
            return ReplyPayload(text="ℹ️ 当前群聊尚未绑定跑团。")
        return ReplyPayload(text="✅ 已解绑当前群聊的跑团监听（历史存档仍保留在数据库中）。")

    async def is_group_bound(self, group_umo: str) -> bool:
        """判断当前群是否已绑定。"""
        return await self._storage.is_group_bound(group_umo)

    def has_active_wizard(self, group_umo: str) -> bool:
        """判断当前群是否正在进行向导车卡。"""
        return group_umo in self._wizards

    async def can_capture_whisper(self, group_umo: str) -> bool:
        """判断当前群是否处于跑团活跃交互阶段（含结算间隙，用于拦截 @Bot 避免主聊天抢答）。"""
        if not await self._storage.is_group_bound(group_umo):
            return False
        campaign = await self._storage.get_active_campaign(group_umo)
        if campaign is None:
            return False
        return campaign.phase in (
            CampaignPhase.WAITING_WHISPERS,
            CampaignPhase.COLLECTING,
            CampaignPhase.RESOLVING,
        )

    # ------------------------------------------------------------------
    # 模组列表
    # ------------------------------------------------------------------

    def list_scenarios_payload(self) -> ReplyPayload:
        """列出所有可用的内置与自定义模组（按模组分段防刷屏）。"""
        scenarios = self._scenarios.list_scenarios()
        if not scenarios:
            return ReplyPayload(
                segments=[
                    ForwardSegment(
                        sender="📚 模组库",
                        text="当前暂无本地模组。你可以直接发 `/trpg 选团 <任意主题>` 由 DM 筹备即兴剧本！",
                    )
                ]
            )
        segments: list[ForwardSegment] = [
            ForwardSegment(
                sender="📚 可用跑团模组目录",
                text=(
                    f"共发现 {len(scenarios)} 个本地模组。\n"
                    "发送 `/trpg 选团 <模组名或标识>` 选定本局剧本并锁定规则，或 `/trpg 选团 <自定义主题> [dnd/coc/free]` 筹备即兴团。"
                ),
            )
        ]
        for idx, sc in enumerate(scenarios, start=1):
            tags = f" [{'/'.join(sc.tags)}]" if sc.tags else ""
            cap = min(sc.max_players, self._config.max_party_size)
            segments.append(
                ForwardSegment(
                    sender=f"📖 模组 {idx} · 《{sc.title}》",
                    text=(
                        f"标识：`{sc.slug}`\n"
                        f"规则：{rule_system_label(sc.rule_system)}｜推荐 {sc.min_players}~{cap} 人{tags}\n"
                        f"简介：{sc.summary}"
                    ),
                )
            )
        return ReplyPayload(segments=segments)

    # ------------------------------------------------------------------
    # 选团筹备（先选团再车卡，严格一团一卡）
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_topic_modifiers(topic: str) -> tuple[str, RuleSystem | None, bool | None]:
        """解析选团/开团命令中的主体名称、可选规则提示与变体/原版后缀。"""
        rule_aliases = {
            "coc",
            "coc7",
            "coc7_lite",
            "克苏鲁",
            "dnd",
            "dnd5e",
            "dnd5e_lite",
            "西幻",
            "龙与地下城",
            "奇幻",
            "free",
            "freeform",
            "自由",
            "通用",
            "2d6",
            "轻规则",
        }
        tokens = topic.strip().split()
        force_mutator: bool | None = None
        explicit_rule: RuleSystem | None = None
        if tokens and tokens[-1].lower() in ("变体", "词缀", "扭曲", "mutator"):
            force_mutator = True
            tokens.pop()
        elif tokens and tokens[-1].lower() in ("原版", "经典", "vanilla"):
            force_mutator = False
            tokens.pop()
        if len(tokens) >= 2 and tokens[-1].lower() in rule_aliases:
            explicit_rule = parse_rule_system(tokens.pop())
        elif len(tokens) >= 2 and tokens[0].lower() in rule_aliases:
            explicit_rule = parse_rule_system(tokens.pop(0))
        return " ".join(tokens).strip(), explicit_rule, force_mutator

    async def _archive_session_characters(self, group_umo: str) -> int:
        """按【一团一卡】归档当前群内全部活跃/草稿角色卡并清理待集结队列与筹备记录。"""
        archived_count = await self._storage.archive_all_active_characters(group_umo)
        await self._storage.clear_waiting_party(group_umo)
        await self._storage.delete_preparation(group_umo)
        self._wizards.pop(group_umo, None)
        return archived_count

    async def select_scenario(self, group_umo: str, topic: str = "") -> ReplyPayload:
        """选定本局要游玩的模组或自定义主题并进入筹备态（先选团，再车卡）。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")

        raw = topic.strip()
        if raw.lower() in ("取消", "清空", "退出", "cancel", "clear"):
            return await self.cancel_preparation(group_umo)

        async with self._get_lock(group_umo):
            active_campaign = await self._storage.get_active_campaign(group_umo)
            if active_campaign is not None:
                return ReplyPayload(
                    text=(
                        f"⚠️ 当前正在进行《{active_campaign.title}》（第 {active_campaign.turn_count} 回合）。\n"
                        "请先 `/trpg 结束` 当前团，再通过 `/trpg 选团 <模组名或主题>` 筹备下一局。"
                    )
                )

            if not raw:
                existing_prep = await self._storage.get_preparation(group_umo)
                if existing_prep is not None:
                    cap = min(existing_prep.max_players, self._config.max_party_size)
                    return ReplyPayload(
                        text=(
                            f"📋 当前已选定筹备模组：《{existing_prep.title}》\n"
                            f"规则：{rule_system_label(existing_prep.rule_system)}｜推荐 {existing_prep.min_players}~{cap} 人\n"
                            f"简介：{existing_prep.summary or '自定义即兴主题'}\n\n"
                            "下一步：发送 `/trpg 车卡 随机`（或定制/向导）为本局车卡，确认后发 `/trpg 开团`。\n"
                            "如需更换模组请发 `/trpg 选团 <新模组名或主题>`，取消筹备发 `/trpg 选团 取消`。"
                        )
                    )
                return self.list_scenarios_payload()

            query, explicit_rule, force_mutator = self._parse_topic_modifiers(raw)
            if not query:
                return ReplyPayload(
                    text="请指定模组名或自定义主题，例如：`/trpg 选团 星夜庭` 或 `/trpg 选团 暴风雪山庄悬案 coc`。"
                )

            scenario = self._scenarios.find_scenario(query)
            if scenario is not None:
                prep = CampaignPreparation(
                    group_umo=group_umo,
                    scenario_slug=scenario.slug,
                    title=scenario.title,
                    rule_system=scenario.rule_system,
                    summary=scenario.summary,
                    opening_scene=scenario.opening_scene,
                    min_players=scenario.min_players,
                    max_players=min(scenario.max_players, self._config.max_party_size),
                    force_mutator=force_mutator,
                )
                source_tag = f"内置模组（`{scenario.slug}`）"
            else:
                chosen_rule = explicit_rule or self._config.default_rule_system
                prep = CampaignPreparation(
                    group_umo=group_umo,
                    scenario_slug="",
                    title=query[:30],
                    rule_system=chosen_rule,
                    summary=query[:200],
                    opening_scene="",
                    min_players=1,
                    max_players=self._config.max_party_size,
                    force_mutator=force_mutator,
                )
                source_tag = "即兴自定义主题"

            existing_prep = await self._storage.get_preparation(group_umo)
            switched = existing_prep is not None and (
                existing_prep.title != prep.title
                or existing_prep.scenario_slug != prep.scenario_slug
                or existing_prep.rule_system != prep.rule_system
            )
            reset_note = ""
            if switched or existing_prep is None:
                archived = await self._storage.archive_all_active_characters(group_umo)
                await self._storage.clear_waiting_party(group_umo)
                self._wizards.pop(group_umo, None)
                if archived > 0:
                    reset_note = f"\n🧹 已按【一团一卡】自动归档先前的 {archived} 张筹备/旧角色卡并清空待集结队列，请为新模组重新车卡。"

            await self._storage.save_preparation(prep)
            past_runs = await self._storage.count_campaigns_by_title(group_umo, prep.title)
            run_number = past_runs + 1
            mutator_tip = ""
            if force_mutator is True:
                mutator_tip = "\n🌀 本局已手动开启【多周目扭曲词缀】。"
            elif force_mutator is False:
                mutator_tip = "\n📖 本局已手动锁定为【原版剧情】。"
            elif self._config.enable_replay_mutator and run_number >= 2:
                mutator_tip = f"\n🌀 检测到本群第 {run_number} 次游玩此模组，开团时将自动启用逻辑自洽扭曲词缀（如需原版请加 `原版`）。"

            return ReplyPayload(
                segments=[
                    ForwardSegment(
                        sender=f"📋 选团筹备 · 《{prep.title}》",
                        text=(
                            f"🎯 已选定本局模组：《{prep.title}》（{source_tag}）\n"
                            f"规则锁定：{rule_system_label(prep.rule_system)}｜推荐人数：{prep.min_players}~{prep.max_players} 人\n"
                            f"简介：{prep.summary}"
                            f"{mutator_tip}"
                            f"{reset_note}\n\n"
                            "下一步（按本模组世界观车卡，严格一团一卡）：\n"
                            "1️⃣ 主角车卡：`/trpg 车卡 随机 [职业]`、`/trpg 车卡 定制 <描述>` 或 `/trpg 车卡 向导`\n"
                            "2️⃣ 确认主角：`/trpg 车卡 确认`\n"
                            "3️⃣ 群友组队（可选）：`/trpg 队友卡 [@群友] 随机/定制` → `/trpg 入队`\n"
                            "4️⃣ 正式启程：`/trpg 开团`"
                        ),
                    )
                ]
            )

    async def cancel_preparation(self, group_umo: str) -> ReplyPayload:
        """取消当前尚未开团的选团筹备，并归档筹备中的角色卡与集结队列。"""
        async with self._get_lock(group_umo):
            active = await self._storage.get_active_campaign(group_umo)
            if active is not None:
                return ReplyPayload(
                    text=f"⚠️ 当前正在进行《{active.title}》，如需结束请使用 `/trpg 结束`。"
                )
            prep = await self._storage.get_preparation(group_umo)
            if prep is None:
                return ReplyPayload(text="ℹ️ 当前没有待开团的选团筹备。")
            archived = await self._archive_session_characters(group_umo)
            extra = f"（已同步归档 {archived} 张筹备角色卡）" if archived > 0 else ""
            return ReplyPayload(
                text=f"🗑️ 已取消《{prep.title}》的开团筹备{extra}。发送 `/trpg 选团 <模组名或主题>` 可重新选团。"
            )

    async def _require_preparation_for_protagonist(
        self, group_umo: str
    ) -> tuple[CampaignPreparation | None, ReplyPayload | None]:
        """校验主角车卡前置条件：群已绑定、无进行中团、且已先选定本局模组。"""
        if not await self._storage.is_group_bound(group_umo):
            return None, ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")
        active_campaign = await self._storage.get_active_campaign(group_umo)
        if active_campaign is not None:
            return None, ReplyPayload(
                text=f"⚠️ 当前正在进行《{active_campaign.title}》，不可中途重车主角卡；如需开新团请先 `/trpg 结束`。"
            )
        prep = await self._storage.get_preparation(group_umo)
        if prep is None:
            return None, ReplyPayload(
                text=(
                    "⚠️ 请先选定本局模组再车卡（先选团、再车卡，严格一团一卡）！\n"
                    "发送 `/trpg 模组` 查看内置剧本，再发 `/trpg 选团 <模组名或自定义主题>`（例如 `/trpg 选团 星夜庭`）。"
                )
            )
        return prep, None

    # ------------------------------------------------------------------
    # 车卡系统（随机 / 定制 / 向导 / 确认 / 查看）
    # ------------------------------------------------------------------

    def render_manual_image(self) -> Path | None:
        """渲染并缓存固定版本的《脑内低语 · 指令速查图》（不可用时返回 None 降级为文本）。"""
        if not self._config.enable_card_image:
            return None
        try:
            return self._renderer.render_command_manual()
        except Exception as exc:
            logger.warning("渲染指令速查图异常，自动降级为纯文本说明: %s", exc)
            return None

    def _render_card_if_enabled(self, character: CharacterSheet) -> Path | None:
        if not self._config.enable_card_image:
            return None
        try:
            return self._renderer.render(character)
        except Exception as exc:
            logger.warning("渲染角色卡图片异常，自动降级为纯文本: %s", exc)
            return None

    def _build_card_payload(
        self, header: str, character: CharacterSheet, img: Path | None
    ) -> ReplyPayload:
        """构造角色卡多分段回复载荷（摘要段 + 独立卡面图片段或详细文本段）。"""
        role_label = (
            f"🛡️ 队友卡 · {character.name}"
            if character.role_type == CharacterRole.COMPANION
            else f"📜 主角档案 · {character.name}"
        )
        segments = [ForwardSegment(sender=role_label, text=header)]
        if img is not None:
            segments.append(ForwardSegment(sender=f"🖼️ 角色卡面 · {character.name}", image_path=img))
        else:
            segments.append(
                ForwardSegment(
                    sender=f"📋 详细面板 · {character.name}",
                    text=format_character_text(character),
                )
            )
        return ReplyPayload(segments=segments)

    async def create_random_character(
        self,
        group_umo: str,
        rule_text: str = "",
        occupation_hint: str = "",
    ) -> ReplyPayload:
        """为当前已选定模组随机生成（或重投）主角草稿角色卡。"""
        async with self._get_lock(group_umo):
            prep, err_payload = await self._require_preparation_for_protagonist(group_umo)
            if err_payload is not None or prep is None:
                return err_payload or ReplyPayload(text="⚠️ 请先 `/trpg 选团 <模组名或主题>`。")

            rule_system = prep.rule_system
            rule_notice = ""
            if rule_text.strip():
                req_rule = parse_rule_system(rule_text, default=rule_system)
                if req_rule != rule_system:
                    rule_notice = (
                        f"ℹ️ 当前已选定《{prep.title}》，已自动锁定规则为 {rule_system_label(rule_system)}。\n"
                    )

            existing_draft = await self._storage.get_latest_character(
                group_umo, CharacterStatus.DRAFT
            )
            reroll_count = 0
            if existing_draft is not None:
                reroll_count = existing_draft.reroll_count + 1
                if reroll_count > self._config.max_reroll_count:
                    img = self._render_card_if_enabled(existing_draft)
                    header = (
                        f"⚠️ 已达到最大重投次数（{self._config.max_reroll_count} 次），"
                        "保留当前草稿卡！发送 `/trpg 车卡 确认` 锁定主角，或使用 `/trpg 车卡 定制 <描述>`。"
                    )
                    return self._build_card_payload(header, existing_draft, img)
                await self._storage.archive_characters_by_status(group_umo, CharacterStatus.DRAFT)

            sheet = generate_random_character(
                group_umo=group_umo,
                rule_system=rule_system,
                occupation_hint=occupation_hint,
                reroll_count=reroll_count,
            )
            persona = await self._resolve_persona(group_umo)
            persona_error: str | None = None
            if persona is not None:
                persona_error = await self._apply_persona_profile(
                    group_umo=group_umo,
                    sheet=sheet,
                    persona=persona,
                    occupation_hint=occupation_hint,
                    prep=prep,
                )
                if persona_error and existing_draft is not None:
                    # 人格提炼超时或失败时不白白消耗玩家重投机会
                    reroll_count = existing_draft.reroll_count
                    sheet.reroll_count = reroll_count
            sheet = await self._storage.save_character(sheet)
            img = self._render_card_if_enabled(sheet)
            remain = max(0, self._config.max_reroll_count - reroll_count)
            warning_prefix = ""
            if persona_error:
                persona_label = sheet.persona_name or (persona.name if persona else "当前人格")
                warning_prefix = (
                    f"⚠️ 关联人格「{persona_label}」提炼设定失败：{persona_error}\n"
                    "本次已降级使用基础随机模板生成草稿（不消耗重投次数），"
                    "请检查 DM 模型状态或稍后重试 `/trpg 车卡 随机` / `/trpg 微调 <描述>`。\n\n"
                )
                persona_tip = f"｜人格「{persona_label}」提炼失败已降级"
            else:
                persona_tip = f"｜已关联人格「{sheet.persona_name}」" if sheet.persona_name else ""
            header = (
                f"{warning_prefix}{rule_notice}"
                f"🎲 随机车卡完成（本局《{prep.title}》）：{sheet.name}（{sheet.occupation}｜{rule_system_label(sheet.rule_system)}{persona_tip}）\n"
                f"发送 `/trpg 车卡 确认` 锁定主角，`/trpg 微调 <描述>` 微调外貌/身份，或 `/trpg 车卡 随机` 重投（剩余 {remain} 次）。"
            )
            return self._build_card_payload(header, sheet, img)

    async def create_custom_character(
        self,
        group_umo: str,
        description: str,
        rule_text: str = "",
    ) -> ReplyPayload:
        """为当前已选定模组根据自然语言描述生成经规则校验的定制角色卡。"""
        if not description.strip():
            return ReplyPayload(
                text="请附上角色设定描述，例如：`/trpg 车卡 定制 一个怕黑但极擅长撬锁和吐槽的落魄私家侦探`"
            )

        async with self._get_lock(group_umo):
            prep, err_payload = await self._require_preparation_for_protagonist(group_umo)
            if err_payload is not None or prep is None:
                return err_payload or ReplyPayload(text="⚠️ 请先 `/trpg 选团 <模组名或主题>`。")

            rule_system = prep.rule_system
            rule_notice = ""
            if rule_text.strip():
                req_rule = parse_rule_system(rule_text, default=rule_system)
                if req_rule != rule_system:
                    rule_notice = (
                        f"ℹ️ 当前已选定《{prep.title}》，已自动锁定规则为 {rule_system_label(rule_system)}。\n"
                    )

            persona = await self._resolve_persona(group_umo)
            llm_error: str | None = None
            try:
                raw_data = await self._llm.generate_custom_character(
                    umo=group_umo,
                    rule_system=rule_system,
                    description=description.strip(),
                    persona=persona,
                    scenario_title=prep.title,
                    scenario_summary=prep.summary,
                    opening_scene=prep.opening_scene,
                )
                if not raw_data:
                    llm_error = "模型未返回有效 JSON 格式的角色设定"
                    logger.warning("定制车卡 LLM 调用失败（%s），回退至随机规则底稿", llm_error)
            except Exception as exc:
                llm_error = format_llm_error(exc)
                logger.warning("定制车卡 LLM 调用失败（%s），回退至随机规则底稿", llm_error)
                raw_data = {}

            await self._storage.archive_characters_by_status(group_umo, CharacterStatus.DRAFT)
            sheet = sanitize_custom_character(
                group_umo=group_umo,
                rule_system=rule_system,
                raw_data=raw_data,
                fallback_description=description.strip(),
            )
            if persona is not None:
                sheet.persona_name = persona.name[:30]
                sheet.persona_prompt = persona.system_prompt.strip()[:3000]
            sheet = await self._storage.save_character(sheet)
            img = self._render_card_if_enabled(sheet)
            persona_tip = f"｜基于人格「{sheet.persona_name}」" if sheet.persona_name else ""
            warning_prefix = (
                f"⚠️ 定制车卡 LLM 调用失败：{llm_error}\n"
                "已自动回退为随机规则底稿，请检查 DM 模型状态或稍后重新 `/trpg 车卡 定制` / `/trpg 微调 <描述>`。\n\n"
                if llm_error
                else ""
            )
            header = (
                f"{warning_prefix}{rule_notice}"
                f"✨ 定制车卡完成（本局《{prep.title}》）：{sheet.name}（{sheet.occupation}｜{rule_system_label(sheet.rule_system)}{persona_tip}）\n"
                "数值已按规则点数上限校验。发送 `/trpg 车卡 确认` 锁定此主角，或 `/trpg 微调 <描述>` 继续微调。"
            )
            return self._build_card_payload(header, sheet, img)

    async def tweak_character(self, group_umo: str, instruction: str) -> ReplyPayload:
        """按群友或模组需求，手动微调当前主角（草稿或活跃）的外貌、身份或背景（保留核心数值与人格）。"""
        if not instruction.strip():
            return ReplyPayload(
                text="请提供微调说明，例如：`/trpg 微调 换上复古侦探风衣，随身带一把黄铜手电`"
            )

        async with self._get_lock(group_umo):
            char = await self._storage.get_latest_character(group_umo, CharacterStatus.DRAFT)
            if char is None:
                char = await self._storage.get_latest_character(group_umo, CharacterStatus.ACTIVE)
            if char is None:
                return ReplyPayload(text="⚠️ 暂无可微调的角色卡，请先 `/trpg 车卡 随机`。")

            try:
                adapted = await self._llm.adapt_character_to_scenario(
                    umo=group_umo,
                    character=char,
                    scenario_title="玩家手动微调",
                    opening_scene=instruction.strip(),
                    scenario_summary=instruction.strip(),
                )
            except Exception as exc:
                err_desc = format_llm_error(exc)
                logger.warning("主角设定手动微调 LLM 调用失败（%s）", err_desc)
                return ReplyPayload(
                    text=f"⚠️ 角色设定微调失败：{err_desc}\n原角色卡未改动，请稍后重试 `/trpg 微调 <描述>`。"
                )
            if adapted:
                if adapted.get("occupation"):
                    char.occupation = str(adapted["occupation"]).strip()[:20]
                if adapted.get("appearance"):
                    char.appearance = str(adapted["appearance"]).strip()[:180]
                if adapted.get("background"):
                    char.background = str(adapted["background"]).strip()[:240]
                note = str(adapted.get("adaptation_note", "")).strip()[:140]
                char.scenario_adaptation = note or instruction.strip()[:120]
                bonus_item = str(adapted.get("bonus_item", "")).strip()[:24]
                if bonus_item and bonus_item not in char.inventory and len(char.inventory) < 16:
                    char.inventory.append(bonus_item)
            else:
                char.scenario_adaptation = instruction.strip()[:120]

            await self._storage.save_character(char)
            img = self._render_card_if_enabled(char)
            header = (
                f"🎨 已完成主角设定微调：{char.name}（{char.occupation}）\n"
                f"微调备注：{char.scenario_adaptation}"
            )
            return self._build_card_payload(header, char, img)

    async def start_wizard(self, group_umo: str) -> ReplyPayload:
        """为当前已选定模组开启交互式向导车卡（自动锁定模组规则，2 步完成）。"""
        prep, err_payload = await self._require_preparation_for_protagonist(group_umo)
        if err_payload is not None or prep is None:
            return err_payload or ReplyPayload(text="⚠️ 请先 `/trpg 选团 <模组名或主题>`。")

        self._wizards[group_umo] = CreationWizardState(
            step=2, rule_system=prep.rule_system
        )
        persona = await self._resolve_persona(group_umo)
        inherit_hint = (
            f"\n（检测到当前人格「{persona.name}」，也可直接回复 `/trpg 车卡 答 继承` 按《{prep.title}》世界观本地化继承）"
            if persona is not None
            else ""
        )
        return ReplyPayload(
            text=(
                f"🧭 已为《{prep.title}》开启【交互式车卡向导】（已锁定规则：{rule_system_label(prep.rule_system)}，共 2 步，随时可发 `/trpg 车卡 取消` 退出）：\n"
                "第 1 步：请发 `/trpg 车卡 答 <姓名> <职业> <一句话性格>`\n"
                f"例如：`/trpg 车卡 答 林深 游荡者 嘴硬心软但好奇心过剩`{inherit_hint}"
            )
        )

    async def cancel_wizard(self, group_umo: str) -> ReplyPayload:
        """取消向导车卡。"""
        if self._wizards.pop(group_umo, None) is None:
            return ReplyPayload(text="ℹ️ 当前没有进行中的车卡向导。")
        return ReplyPayload(text="已退出车卡向导。")

    async def handle_wizard_answer(self, group_umo: str, answer: str) -> ReplyPayload:
        """推进交互式向导车卡的下一步。"""
        wiz = self._wizards.get(group_umo)
        if wiz is None:
            return ReplyPayload(text="ℹ️ 当前未开启车卡向导，发送 `/trpg 车卡 向导` 开始。")

        ans = answer.strip()
        if not ans:
            return ReplyPayload(text="请在 `/trpg 车卡 答` 后输入你的回答。")

        if wiz.step == 2:
            if ans in ("继承", "默认", "人格"):
                persona = await self._resolve_persona(group_umo)
                wiz.name = persona.name[:20] if persona else ""
                wiz.occupation = ""
                wiz.personality = ""
                wiz.step = 3
                return ReplyPayload(
                    text=(
                        f"✅ 将基于当前人格「{wiz.name or '默认人格'}」按本局模组世界观本地化建卡！\n"
                        "第 2 步：请发 `/trpg 车卡 答 <针对模组的补充/微调>`（或填 `自动` 直接完成建卡）"
                    )
                )
            parts = ans.split(maxsplit=2)
            wiz.name = parts[0][:20]
            wiz.occupation = parts[1][:20] if len(parts) >= 2 else "自由调查员"
            wiz.personality = parts[2][:80] if len(parts) >= 3 else "吐槽役、容易被脑内低语带偏"
            wiz.step = 3
            return ReplyPayload(
                text=(
                    f"✅ 已记录主角：{wiz.name}（{wiz.occupation}｜{wiz.personality}）\n"
                    "第 2 步：请发 `/trpg 车卡 答 <背景与擅长方向>`（或填 `自动` 由引擎生成），完成最终建卡！"
                )
            )

        # Step 3: 生成并锁定草稿
        self._wizards.pop(group_umo, None)
        if ans in ("自动", "跳过", "skip"):
            async with self._get_lock(group_umo):
                prep, err_payload = await self._require_preparation_for_protagonist(group_umo)
                if err_payload is not None or prep is None:
                    return err_payload or ReplyPayload(text="⚠️ 请先 `/trpg 选团 <模组名或主题>`。")
                await self._storage.archive_characters_by_status(group_umo, CharacterStatus.DRAFT)
                sheet = generate_random_character(
                    group_umo=group_umo,
                    rule_system=prep.rule_system,
                    name_hint=wiz.name,
                    occupation_hint=wiz.occupation,
                )
                persona = await self._resolve_persona(group_umo)
                persona_error: str | None = None
                if persona is not None:
                    persona_error = await self._apply_persona_profile(
                        group_umo=group_umo,
                        sheet=sheet,
                        persona=persona,
                        occupation_hint=wiz.occupation,
                        prep=prep,
                    )
                    if wiz.name and wiz.name != persona.name:
                        sheet.name = wiz.name
                if wiz.personality:
                    sheet.personality = wiz.personality
                sheet = await self._storage.save_character(sheet)
                img = self._render_card_if_enabled(sheet)
                warning_prefix = (
                    f"⚠️ 关联人格「{sheet.persona_name or (persona.name if persona else '当前人格')}」提炼设定失败：{persona_error}\n"
                    "已降级使用基础随机模板完成建卡，稍后可用 `/trpg 微调 <描述>` 补充。\n\n"
                    if persona_error
                    else ""
                )
                header = (
                    f"{warning_prefix}"
                    f"🎉 向导车卡完成（本局《{prep.title}》）：{sheet.name}（{sheet.occupation}）！\n"
                    "发送 `/trpg 车卡 确认` 锁定为主角卡。"
                )
                return self._build_card_payload(header, sheet, img)

        desc = f"姓名：{wiz.name}；职业：{wiz.occupation}；性格：{wiz.personality}；补充设定：{ans}"
        return await self.create_custom_character(group_umo, desc, wiz.rule_system.value)

    async def confirm_character(self, group_umo: str) -> ReplyPayload:
        """确认当前草稿角色卡为本局活跃主角卡。"""
        async with self._get_lock(group_umo):
            active_campaign = await self._storage.get_active_campaign(group_umo)
            if active_campaign is not None:
                return ReplyPayload(
                    text=f"⚠️ 当前正在进行《{active_campaign.title}》，请先 `/trpg 结束` 当前团再筹备新主角。"
                )

            prep = await self._storage.get_preparation(group_umo)
            if prep is None:
                return ReplyPayload(
                    text="⚠️ 当前未选定筹备模组，请先 `/trpg 选团 <模组名或主题>` 再车卡确认。"
                )

            draft = await self._storage.get_latest_character(group_umo, CharacterStatus.DRAFT)
            if draft is None:
                active = await self._storage.get_latest_character(group_umo, CharacterStatus.ACTIVE)
                if active is not None:
                    return ReplyPayload(
                        text=f"ℹ️ 本局《{prep.title}》已有锁定主角「{active.name}」，可直接 `/trpg 开团` 或重新 `/trpg 车卡 随机`。"
                    )
                return ReplyPayload(text="⚠️ 暂无待确认的草稿角色卡，请先 `/trpg 车卡 随机` 或 `/trpg 车卡 定制 <描述>`。")

            if draft.rule_system != prep.rule_system:
                return ReplyPayload(
                    text=(
                        f"⚠️ 该草稿卡规则（{rule_system_label(draft.rule_system)}）与当前选定模组《{prep.title}》"
                        f"（{rule_system_label(prep.rule_system)}）不一致，请重新 `/trpg 车卡 随机`。"
                    )
                )

            await self._storage.archive_characters_by_status(group_umo, CharacterStatus.ACTIVE)
            draft.status = CharacterStatus.ACTIVE
            await self._storage.save_character(draft)
            img = self._render_card_if_enabled(draft)
            portrait_queued = False
            if not draft.portrait_path:
                portrait_queued = self._schedule_portrait_generation(group_umo, draft)
            portrait_tip = (
                "\n🎨 已在后台异步绘制主角日系半身立绘，完成后将自动补发并嵌入角色卡！"
                if portrait_queued
                else ""
            )
            header = (
                f"🔒 本局主角档案已锁定（《{prep.title}》）：{draft.name}（{draft.occupation}｜{rule_system_label(draft.rule_system)}）！\n"
                f"现在可以发送 `/trpg 开团` 正式踏入《{prep.title}》！（群友也可发 `/trpg 队友卡 随机` + `/trpg 入队` 同行）{portrait_tip}"
            )
            return self._build_card_payload(header, draft, img)

    async def get_character_payload(self, group_umo: str) -> ReplyPayload:
        """查看当前活跃（或最新草稿）角色卡。"""
        char = await self._storage.get_latest_character(group_umo, CharacterStatus.ACTIVE)
        if char is None:
            char = await self._storage.get_latest_character(group_umo, CharacterStatus.DRAFT)
        if char is None:
            return ReplyPayload(text="ℹ️ 本群尚未创建角色卡，发送 `/trpg 车卡 随机` 即可快速开卡。")
        img = self._render_card_if_enabled(char)
        header = f"📜 当前主角档案：{self._format_short_member_bar(char)}"
        return self._build_card_payload(header, char, img)

    # ------------------------------------------------------------------
    # 群友个人队友车卡与小队管理（入队 / 离队 / 队伍 / 锁队）
    # ------------------------------------------------------------------

    async def _resolve_companion_context(
        self, group_umo: str
    ) -> tuple[RuleSystem, str, str, str] | None:
        """确定群友车队友卡所绑定的本局规则与模组背景（活跃团 > 筹备选团；均无则返回 None）。"""
        campaign = await self._storage.get_active_campaign(group_umo)
        if campaign is not None:
            return (
                campaign.rule_system,
                campaign.title,
                "",
                campaign.world_state.current_narration,
            )
        prep = await self._storage.get_preparation(group_umo)
        if prep is not None:
            return (
                prep.rule_system,
                prep.title,
                prep.summary,
                prep.opening_scene,
            )
        return None

    async def create_user_random_character(
        self,
        group_umo: str,
        user_id: str,
        user_name: str,
        rule_text: str = "",
        occupation_hint: str = "",
        operator_name: str = "",
    ) -> ReplyPayload:
        """群友为自己（或代其他群友）按当前已选/进行中模组随机车一张队友角色卡。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")

        async with self._get_lock(group_umo):
            ctx = await self._resolve_companion_context(group_umo)
            if ctx is None:
                return ReplyPayload(
                    text=(
                        "⚠️ 当前尚未选定本局模组，请先发 `/trpg 选团 <模组名或主题>`（例如 `/trpg 选团 星夜庭`），"
                        "锁定规则后再车队友卡！"
                    )
                )
            rule_system, scenario_title, scenario_summary, opening_scene = ctx
            await self._storage.archive_characters_by_status(
                group_umo,
                CharacterStatus.ACTIVE,
                role_type=CharacterRole.COMPANION,
                owner_user_id=user_id,
            )
            sheet = generate_random_character(
                group_umo=group_umo,
                rule_system=rule_system,
                name_hint=user_name[:12] if user_name else "",
                occupation_hint=occupation_hint,
            )
            sheet.role_type = CharacterRole.COMPANION
            sheet.owner_user_id = user_id
            sheet.owner_name = user_name or user_id
            sheet.status = CharacterStatus.ACTIVE
            # 随行队友兜底基础设定（不套用主角专属的“脑内低语”，并确保外貌不为空）
            lead_gear = sheet.inventory[0] if sheet.inventory else "行囊"
            sheet.appearance = (
                f"约{sheet.age}岁的{sheet.race}{sheet.occupation}，神态利落，身着便于长途跋涉的旅装，"
                f"随身携带着{lead_gear}与冒险行囊。"
            )
            sheet.background = (
                f"与主角结伴踏入《{scenario_title}》的{sheet.race}{sheet.occupation}，"
                "带着各自的执念与本领，在险境中彼此照应。"
            )
            sheet.traits = [
                "并肩协同直觉" if t in ("异界低语契约", "脑内杂音共鸣体") else t
                for t in sheet.traits
            ]

            # 调用 LLM 按本局模组世界观与已掷出底盘润色队友外貌、性格、背景、特质与装备
            enrich_error: str | None = None
            try:
                enriched = await self._llm.enrich_random_companion(
                    umo=group_umo,
                    rule_system=rule_system,
                    race=sheet.race,
                    occupation=sheet.occupation,
                    age=sheet.age,
                    attributes=sheet.attributes,
                    skills=sheet.skills,
                    base_inventory=sheet.inventory,
                    owner_name=sheet.owner_name,
                    scenario_title=scenario_title,
                    scenario_summary=scenario_summary,
                    opening_scene=opening_scene,
                )
                if not enriched:
                    enrich_error = "模型未返回有效 JSON 格式的队友设定"
            except Exception as exc:
                enrich_error = format_llm_error(exc)
                logger.warning("随机队友卡 LLM 润色失败（%s），降级使用基础模板", enrich_error)
                enriched = {}

            if enriched:
                if enriched.get("name"):
                    sheet.name = str(enriched["name"]).strip()[:20]
                if enriched.get("occupation"):
                    sheet.occupation = str(enriched["occupation"]).strip()[:20]
                if enriched.get("appearance"):
                    sheet.appearance = str(enriched["appearance"]).strip()[:180]
                if enriched.get("personality"):
                    sheet.personality = str(enriched["personality"]).strip()[:100]
                if enriched.get("background"):
                    sheet.background = str(enriched["background"]).strip()[:240]
                raw_traits = enriched.get("traits")
                if isinstance(raw_traits, list) and raw_traits:
                    sheet.traits = [str(x).strip()[:24] for x in raw_traits if str(x).strip()][:3]
                    if sheet.rule_system == RuleSystem.FREEFORM:
                        sheet.skills = dict.fromkeys(sheet.traits, 2)
                raw_flaws = enriched.get("flaws")
                if isinstance(raw_flaws, list) and raw_flaws:
                    cleaned_flaws: list[str] = []
                    for x in raw_flaws:
                        item = str(x).strip()
                        for prefix in ("弱点·", "弱点：", "弱点:", "弱点 "):
                            if item.startswith(prefix):
                                item = item[len(prefix) :].strip()
                        if item:
                            cleaned_flaws.append(item[:24])
                    if cleaned_flaws:
                        sheet.flaws = cleaned_flaws[:2]
                raw_items = enriched.get("inventory")
                if isinstance(raw_items, list) and raw_items:
                    sheet.inventory = [str(x).strip()[:24] for x in raw_items if str(x).strip()][:6]

            sheet = await self._storage.save_character(sheet)

            # 若该群友已在开团前集结队列，同步刷新其绑定角色卡 ID
            waiting = await self._storage.list_party_members(
                group_umo,
                campaign_id=None,
                statuses=(PartyMemberStatus.READY,),
                with_characters=False,
            )
            for member in waiting:
                if member.owner_user_id == user_id:
                    member.character_id = int(sheet.id or 0)
                    member.owner_name = sheet.owner_name
                    await self._storage.save_party_member(member)

            img = self._render_card_if_enabled(sheet)
            by_prefix = (
                f"🎲 [{operator_name}] 已帮 [{sheet.owner_name}] 为《{scenario_title}》随机车好队友卡："
                if operator_name and operator_name != sheet.owner_name
                else f"🎲 [{sheet.owner_name}] 的《{scenario_title}》队友角色卡已生成："
            )
            warning_prefix = (
                f"⚠️ 队友外貌与背景润色失败（{enrich_error}），已使用基础模板兜底，可用 `/trpg 队友卡 定制 <描述>` 进一步定制。\n\n"
                if enrich_error
                else ""
            )
            header = (
                f"{warning_prefix}"
                f"{by_prefix}{sheet.name}（{sheet.occupation}｜{rule_system_label(sheet.rule_system)}）\n"
                "发送 `/trpg 入队`（或 `/trpg 入队 @TA`）即可作为随行队友加入当前冒险小队。"
            )
            return self._build_card_payload(header, sheet, img)

    async def create_user_custom_character(
        self,
        group_umo: str,
        user_id: str,
        user_name: str,
        description: str,
        rule_text: str = "",
        operator_name: str = "",
    ) -> ReplyPayload:
        """群友为自己（或代其他群友）按当前已选/进行中模组通过自然语言定制队友角色卡。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")
        if not description.strip():
            return ReplyPayload(
                text="请附上队友设定，例如：`/trpg 队友卡 [@群友] 定制 扛着大盾的社恐矮人牧师，特别会急救`"
            )

        async with self._get_lock(group_umo):
            ctx = await self._resolve_companion_context(group_umo)
            if ctx is None:
                return ReplyPayload(
                    text=(
                        "⚠️ 当前尚未选定本局模组，请先发 `/trpg 选团 <模组名或主题>`（例如 `/trpg 选团 星夜庭`），"
                        "锁定规则后再定制队友卡！"
                    )
                )
            rule_system, scenario_title, scenario_summary, opening_scene = ctx
            llm_error: str | None = None
            try:
                raw_data = await self._llm.generate_custom_character(
                    umo=group_umo,
                    rule_system=rule_system,
                    description=description.strip(),
                    persona=None,
                    scenario_title=scenario_title,
                    scenario_summary=scenario_summary,
                    opening_scene=opening_scene,
                    is_companion=True,
                )
                if not raw_data:
                    llm_error = "模型未返回有效 JSON 格式的角色设定"
                    logger.warning("群友定制队友卡 LLM 调用失败（%s），回退至随机规则底稿", llm_error)
            except Exception as exc:
                llm_error = format_llm_error(exc)
                logger.warning("群友定制队友卡 LLM 调用失败（%s），回退至随机规则底稿", llm_error)
                raw_data = {}

            await self._storage.archive_characters_by_status(
                group_umo,
                CharacterStatus.ACTIVE,
                role_type=CharacterRole.COMPANION,
                owner_user_id=user_id,
            )
            sheet = sanitize_custom_character(
                group_umo=group_umo,
                rule_system=rule_system,
                raw_data=raw_data,
                fallback_description=description.strip(),
            )
            sheet.role_type = CharacterRole.COMPANION
            sheet.owner_user_id = user_id
            sheet.owner_name = user_name or user_id
            sheet.status = CharacterStatus.ACTIVE
            sheet = await self._storage.save_character(sheet)

            waiting = await self._storage.list_party_members(
                group_umo,
                campaign_id=None,
                statuses=(PartyMemberStatus.READY,),
                with_characters=False,
            )
            for member in waiting:
                if member.owner_user_id == user_id:
                    member.character_id = int(sheet.id or 0)
                    member.owner_name = sheet.owner_name
                    await self._storage.save_party_member(member)

            img = self._render_card_if_enabled(sheet)
            by_prefix = (
                f"✨ [{operator_name}] 已帮 [{sheet.owner_name}] 为《{scenario_title}》定制好队友卡："
                if operator_name and operator_name != sheet.owner_name
                else f"✨ [{sheet.owner_name}] 的《{scenario_title}》定制队友卡完成："
            )
            warning_prefix = (
                f"⚠️ 定制队友卡 LLM 调用失败：{llm_error}\n"
                "已自动回退为随机规则底稿，可稍后重新发送 `/trpg 队友卡 定制 <描述>`。\n\n"
                if llm_error
                else ""
            )
            header = (
                f"{warning_prefix}"
                f"{by_prefix}{sheet.name}（{sheet.occupation}｜{rule_system_label(sheet.rule_system)}）\n"
                "发送 `/trpg 入队`（或 `/trpg 入队 @TA`）即可作为随行队友加入当前冒险小队！"
            )
            return self._build_card_payload(header, sheet, img)

    async def get_user_character_payload(
        self, group_umo: str, user_id: str, user_name: str
    ) -> ReplyPayload:
        """查看群友自己的个人队友角色卡。"""
        char = await self._storage.get_latest_character(
            group_umo,
            CharacterStatus.ACTIVE,
            role_type=CharacterRole.COMPANION,
            owner_user_id=user_id,
        )
        if char is None:
            return ReplyPayload(
                text=(
                    f"ℹ️ [{user_name}] 还没有队友角色卡。\n"
                    "发送 `/trpg 队友卡 [@TA] 随机` 或 `/trpg 队友卡 [@TA] 定制 <设定描述>` 即可快速车卡，车好后发 `/trpg 入队` 加入小队！"
                )
            )
        img = self._render_card_if_enabled(char)
        header = f"📜 [{user_name}] 的队友档案：{self._format_short_member_bar(char)}"
        return self._build_card_payload(header, char, img)

    async def rename_user_character(
        self,
        group_umo: str,
        user_id: str,
        user_name: str,
        new_name: str,
        operator_name: str = "",
    ) -> ReplyPayload:
        """为群友的队友卡单独改名（不修改主角名，保留全部属性、队伍绑定与立绘）。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")

        cleaned_name = " ".join(new_name.strip().split())
        if not cleaned_name:
            return ReplyPayload(
                text="请附上新的队友名字，例如：`/trpg 队友卡 [@群友] 改名 林野`"
            )
        if len(cleaned_name) > 20:
            return ReplyPayload(text="⚠️ 队友名字最长支持 20 个字，请精简后再试。")

        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is not None and campaign.phase == CampaignPhase.RESOLVING:
                return ReplyPayload(
                    text="⏳ 当前回合正在 DM 结算中，请等本回合结算完成后再改名。"
                )

            char: CharacterSheet | None = None
            active_party: list[PartyMember] = []
            if campaign is not None:
                active_party = await self._storage.list_party_members(
                    group_umo,
                    campaign_id=int(campaign.id or 0),
                    statuses=(
                        PartyMemberStatus.ACTIVE,
                        PartyMemberStatus.PENDING_JOIN,
                        PartyMemberStatus.PENDING_LEAVE,
                    ),
                    with_characters=True,
                )
                matched = next(
                    (
                        m
                        for m in active_party
                        if m.owner_user_id == user_id and m.character is not None
                    ),
                    None,
                )
                if matched is not None:
                    char = matched.character

            if char is None:
                char = await self._storage.get_latest_character(
                    group_umo,
                    CharacterStatus.ACTIVE,
                    role_type=CharacterRole.COMPANION,
                    owner_user_id=user_id,
                )
            if char is None:
                return ReplyPayload(
                    text=(
                        f"⚠️ [{user_name}] 还没有队友卡，无法改名。\n"
                        "请先发送 `/trpg 队友卡 [@TA] 随机` 或 `/trpg 队友卡 [@TA] 定制 <设定描述>` 车卡。"
                    )
                )

            old_name = char.name
            if old_name == cleaned_name:
                return ReplyPayload(text=f"ℹ️ 队友角色当前已名为【{cleaned_name}】，无需修改。")

            # 同队防重名校验，避免回合结算时 companion_patches / actor_name 匹配串台
            occupied_names: set[str] = set()
            if campaign is not None:
                protag = await self._storage.get_character_by_id(campaign.character_id)
                if protag is not None and protag.id != char.id:
                    occupied_names.add(protag.name.strip().lower())
                for m in active_party:
                    if m.character is not None and m.character.id != char.id:
                        occupied_names.add(m.character.name.strip().lower())
            else:
                for st in (CharacterStatus.ACTIVE, CharacterStatus.DRAFT):
                    protag = await self._storage.get_latest_character(
                        group_umo, st, role_type=CharacterRole.PROTAGONIST
                    )
                    if protag is not None and protag.id != char.id:
                        occupied_names.add(protag.name.strip().lower())
                waiting = await self._storage.list_party_members(
                    group_umo,
                    campaign_id=None,
                    statuses=(PartyMemberStatus.READY,),
                    with_characters=True,
                )
                for m in waiting:
                    if m.character is not None and m.character.id != char.id:
                        occupied_names.add(m.character.name.strip().lower())

            if cleaned_name.lower() in occupied_names:
                return ReplyPayload(
                    text=(
                        f"⚠️ 队内已存在名为【{cleaned_name}】的角色（含主角或队友），"
                        "请换一个不重名的名字，以免回合结算时状态串台。"
                    )
                )

            char.name = cleaned_name
            char = await self._storage.save_character(char)

            # 若该玩家在本回合 COLLECTING 阶段已有待结算队友发言，顺手同步新角色名
            pending_bucket = self._pending_whispers.get(group_umo)
            if pending_bucket and user_id in pending_bucket:
                w = pending_bucket[user_id]
                if w.is_companion:
                    w.character_name = cleaned_name
            self._progress_brief_cache.pop(group_umo, None)

            img = self._render_card_if_enabled(char)
            is_proxy = bool(operator_name and operator_name != (char.owner_name or user_name))
            who_prefix = (
                f"[{operator_name}] 已帮 [{char.owner_name or user_name}] 将队友卡"
                if is_proxy
                else f"[{char.owner_name or user_name}] 的队友卡"
            )
            header = (
                f"✏️ {who_prefix}改名为【{cleaned_name}】（原名：{old_name}）！\n"
                "属性、物品、入队状态与已生成立绘均已完整保留。"
            )
            return self._build_card_payload(header, char, img)

    async def join_party(
        self,
        group_umo: str,
        user_id: str,
        user_name: str,
        operator_name: str = "",
    ) -> ReplyPayload:
        """群友携个人卡（或由他人代为拉入）加入当前小队。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")

        is_proxy = bool(operator_name and operator_name != user_name)
        who_prefix = f"[{operator_name}] 已帮 [{user_name}] 的" if is_proxy else f"[{user_name}] 的"

        async with self._get_lock(group_umo):
            char = await self._storage.get_latest_character(
                group_umo,
                CharacterStatus.ACTIVE,
                role_type=CharacterRole.COMPANION,
                owner_user_id=user_id,
            )
            if char is None:
                return ReplyPayload(
                    text=(
                        f"⚠️ [{user_name}] 还没有队友卡，请先发 `/trpg 队友卡 [@TA] 随机` 或 `/trpg 队友卡 [@TA] 定制 <描述>` 车卡后再入队。"
                    )
                )

            campaign = await self._storage.get_active_campaign(group_umo)
            # 1. 开团前集结阶段
            if campaign is None:
                prep = await self._storage.get_preparation(group_umo)
                if prep is None:
                    return ReplyPayload(
                        text="⚠️ 请先发 `/trpg 选团 <模组名或主题>` 确定本局模组后再集结入队。"
                    )
                if char.rule_system != prep.rule_system:
                    return ReplyPayload(
                        text=(
                            f"⚠️ [{user_name}] 的队友卡规则为「{rule_system_label(char.rule_system)}」，"
                            f"与当前筹备模组《{prep.title}》的「{rule_system_label(prep.rule_system)}」不一致。\n"
                            "请重新发 `/trpg 队友卡 [@TA] 随机`（自动匹配本局规则）后再入队。"
                        )
                    )
                effective_max = min(prep.max_players, self._config.max_party_size)
                waiting = await self._storage.list_party_members(
                    group_umo,
                    campaign_id=None,
                    statuses=(PartyMemberStatus.READY,),
                    with_characters=False,
                )
                for m in waiting:
                    if m.owner_user_id == user_id:
                        m.character_id = int(char.id or 0)
                        m.owner_name = user_name or user_id
                        await self._storage.save_party_member(m)
                        return ReplyPayload(
                            text=f"ℹ️ [{user_name}] 的队友【{char.name}】已在《{prep.title}》集结队列中（当前集结 {1 + len(waiting)}/{effective_max} 人，含主角）。"
                        )

                if 1 + len(waiting) >= effective_max:
                    return ReplyPayload(
                        text=(
                            f"⚠️ 《{prep.title}》小队集结人数已达上限（{effective_max} 人，含 Bot 主角）。\n"
                            "开团后你依然可以通过 `/w <建议>` 作为脑内低语参谋团参与指挥！"
                        )
                    )

                await self._storage.save_party_member(
                    PartyMember(
                        group_umo=group_umo,
                        campaign_id=None,
                        character_id=int(char.id or 0),
                        owner_user_id=user_id,
                        owner_name=user_name or user_id,
                        status=PartyMemberStatus.READY,
                        joined_turn=0,
                    )
                )
                p_tip = ""
                if not char.portrait_path and self._schedule_portrait_generation(group_umo, char):
                    p_tip = "\n🎨 已在后台异步绘制该队友的日系立绘，完成后将自动补发！"
                return ReplyPayload(
                    text=(
                        f"🛡️ {who_prefix}队友【{char.name}（{char.occupation}）】已加入《{prep.title}》冒险集结小队！\n"
                        f"当前总人数：{1 + len(waiting) + 1}/{effective_max} 人（含主角），开团时将直接同行。\n"
                        f"（开团前可随时发 `/trpg 退队` 或 `/trpg 退队 @TA` 退出集结）{p_tip}"
                    )
                )

            # 2. 开团中：校验锁队、规则一致与人数上限，走「候补待剧情合流」
            if campaign.party_locked:
                return ReplyPayload(
                    text=(
                        "🔒 管理员已锁定本局小队，暂不开放中途入队。\n"
                        "你依然可以通过 `/w <建议>` 或 `@我` 作为脑内低语参谋团指挥主角！"
                    )
                )

            if char.rule_system != campaign.rule_system:
                return ReplyPayload(
                    text=(
                        f"⚠️ [{user_name}] 的队友卡规则为「{rule_system_label(char.rule_system)}」，"
                        f"与当前团《{campaign.title}》的「{rule_system_label(campaign.rule_system)}」不一致。\n"
                        "请发 `/trpg 队友卡 [@TA] 随机`（会自动匹配本团规则）重车后再入队。"
                    )
                )

            current_members = await self._storage.list_party_members(
                group_umo,
                campaign_id=int(campaign.id or 0),
                statuses=(
                    PartyMemberStatus.ACTIVE,
                    PartyMemberStatus.PENDING_JOIN,
                    PartyMemberStatus.PENDING_LEAVE,
                ),
                with_characters=False,
            )
            for m in current_members:
                if m.owner_user_id == user_id:
                    if m.status == PartyMemberStatus.PENDING_LEAVE:
                        m.status = PartyMemberStatus.ACTIVE
                        await self._storage.save_party_member(m)
                        return ReplyPayload(
                            text=f"🤝 已取消离队申请，【{char.name}】继续留在小队中同行！"
                        )
                    st = "已在队同行" if m.status == PartyMemberStatus.ACTIVE else "已登记候补，将在下一回合剧情合流"
                    return ReplyPayload(text=f"ℹ️ [{user_name}] 的队友【{char.name}】{st}。")

            effective_max = min(campaign.max_players, self._config.max_party_size)
            occupied = sum(
                1
                for m in current_members
                if m.status in (PartyMemberStatus.ACTIVE, PartyMemberStatus.PENDING_JOIN)
            )
            if 1 + occupied >= effective_max:
                return ReplyPayload(
                    text=(
                        f"⚠️ 本局小队人数已满（当前 {1 + occupied}/{effective_max} 人，受本模组与全局上限限制）。\n"
                        "你依然可以随时发 `/w <建议>` 作为脑内低语参谋团左右主角命运！"
                    )
                )

            await self._storage.save_party_member(
                PartyMember(
                    group_umo=group_umo,
                    campaign_id=int(campaign.id or 0),
                    character_id=int(char.id or 0),
                    owner_user_id=user_id,
                    owner_name=user_name or user_id,
                    status=PartyMemberStatus.PENDING_JOIN,
                    joined_turn=campaign.turn_count + 1,
                )
            )
            p_tip = ""
            if not char.portrait_path and self._schedule_portrait_generation(group_umo, char):
                p_tip = "\n🎨 已在后台异步绘制该队友的日系立绘（完成后将自动用于合流同框 CG）！"
            return ReplyPayload(
                text=(
                    f"✨ {who_prefix}队友【{char.name}（{char.occupation}）】已登记中途入队候补！\n"
                    f"（当前编制：{1 + occupied + 1}/{effective_max} 人）\n"
                    f"下一回合结算时，DM 会结合当前环境安排自然合理的剧情合流切入点，随后本人发 `/w` 即可亲自驱动该队友行动，没空时也会由 AI 自动托管协同！{p_tip}"
                )
            )

    async def leave_party(
        self,
        group_umo: str,
        user_id: str,
        user_name: str,
        *,
        operator_name: str = "",
        target_query: str = "",
    ) -> ReplyPayload:
        """群友退出当前小队（开团前直接移出，支持本人/@群友/角色名退队；开团中登记下回合体面退场）。"""
        query = target_query.strip().lstrip("@")

        def _match_member(members: list[PartyMember]) -> PartyMember | None:
            if query:
                for m in members:
                    cname = m.character.name if m.character else ""
                    if query in (cname, m.owner_name, m.owner_user_id):
                        return m
                q_low = query.lower()
                for m in members:
                    cname = (m.character.name if m.character else "").lower()
                    if (cname and q_low in cname) or (m.owner_name and q_low in m.owner_name.lower()):
                        return m
                return None
            return next((m for m in members if m.owner_user_id == user_id), None)

        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is None:
                waiting = await self._storage.list_party_members(
                    group_umo,
                    campaign_id=None,
                    statuses=(PartyMemberStatus.READY,),
                    with_characters=True,
                )
                matched = _match_member(waiting)
                if matched is not None and matched.id is not None:
                    await self._storage.delete_party_member(matched.id)
                    cname = matched.character.name if matched.character else matched.owner_name
                    owner_label = matched.owner_name or matched.owner_user_id
                    is_proxy = bool(operator_name and operator_name != owner_label)
                    who = f"[{operator_name}] 已将 [{owner_label}] 的" if is_proxy else f"[{owner_label}] 的"
                    prep = await self._storage.get_preparation(group_umo)
                    eff_max = (
                        min(prep.max_players, self._config.max_party_size)
                        if prep is not None
                        else self._config.max_party_size
                    )
                    remain_total = 1 + max(0, len(waiting) - 1)
                    return ReplyPayload(
                        text=(
                            f"👋 {who}队友【{cname}】移出开团集结小队（当前集结 {remain_total}/{eff_max} 人，含主角）。\n"
                            "个人队友卡仍保留，发 `/trpg 入队` 可重新归队，或发 `/trpg 队友卡 随机` 重新车卡。"
                        )
                    )
                if query:
                    return ReplyPayload(text=f"ℹ️ 未在开团集结队列中找到名为「{query}」的队友。")
                target_label = user_name or user_id
                return ReplyPayload(text=f"ℹ️ [{target_label}] 当前未在开团集结队列中。")

            members = await self._storage.list_party_members(
                group_umo,
                campaign_id=int(campaign.id or 0),
                statuses=(PartyMemberStatus.ACTIVE, PartyMemberStatus.PENDING_JOIN),
                with_characters=True,
            )
            matched = _match_member(members)
            if matched is not None:
                cname = matched.character.name if matched.character else matched.owner_name
                if matched.status == PartyMemberStatus.PENDING_JOIN:
                    matched.status = PartyMemberStatus.LEFT
                    await self._storage.save_party_member(matched)
                    return ReplyPayload(text=f"👋 已取消【{cname}】的中途入队候补。")
                matched.status = PartyMemberStatus.PENDING_LEAVE
                await self._storage.save_party_member(matched)
                return ReplyPayload(
                    text=f"👋 已登记【{cname}】离队，下一回合 DM 会安排 TA 留守或撤离体面退场。"
                )
            if query:
                return ReplyPayload(text=f"ℹ️ 未在本局随行小队中找到名为「{query}」的队友。")
            return ReplyPayload(text=f"ℹ️ [{user_name}] 当前不在本局随行小队中。")

    async def set_party_lock(self, group_umo: str, locked: bool) -> ReplyPayload:
        """管理员锁定或解锁本局小队中途入队开关。"""
        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is None:
                return ReplyPayload(text="ℹ️ 当前没有进行中的跑团。")
            campaign.party_locked = locked
            await self._storage.save_campaign(campaign)
            if locked:
                return ReplyPayload(
                    text=f"🔒 已锁定《{campaign.title}》小队，暂不再接受中途入队（未入队群友仍可 `/w` 低语指挥）。"
                )
            return ReplyPayload(
                text=f"🔓 已解锁《{campaign.title}》小队，未满员前群友可通过 `/trpg 入队` 申请剧情合流。"
            )

    async def get_party_payload(self, group_umo: str) -> ReplyPayload:
        """展示当前群聊的小队阵容与人数上下限信息。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="ℹ️ 本群尚未绑定跑团，发送 `/trpg 绑定` 即可启用。")

        campaign = await self._storage.get_active_campaign(group_umo)
        if campaign is None:
            prep = await self._storage.get_preparation(group_umo)
            protag = await self._storage.get_latest_character(group_umo, CharacterStatus.ACTIVE)
            waiting = await self._storage.list_party_members(
                group_umo,
                campaign_id=None,
                statuses=(PartyMemberStatus.READY,),
                with_characters=True,
            )
            eff_max = (
                min(prep.max_players, self._config.max_party_size)
                if prep is not None
                else self._config.max_party_size
            )
            title_tag = (
                f"《{prep.title}》（{rule_system_label(prep.rule_system)}｜推荐 {prep.min_players}~{eff_max} 人）"
                if prep is not None
                else "尚未选团（请先 `/trpg 选团 <模组名或主题>`）"
            )
            lines = [
                f"🛡️ 开团前集结小队（当前 {(1 if protag else 0) + len(waiting)}/{eff_max} 人）",
                f"📋 筹备模组：{title_tag}",
            ]
            if protag:
                lines.append(
                    f"👑 主角：{protag.name}（{protag.occupation}｜{rule_system_label(protag.rule_system)}）"
                )
            else:
                lines.append("👑 主角：尚未锁定（选团后请 `/trpg 车卡 随机` 并 `/trpg 车卡 确认`）")
            if waiting:
                for idx, m in enumerate(waiting, start=1):
                    c = m.character
                    if c:
                        lines.append(
                            f"  {idx}. {c.name}（{c.occupation}｜操控者：{m.owner_name}｜❤️ HP {c.hp}/{c.hp_max}）"
                        )
                lines.append("💡 开团前可随时发 `/trpg 退队`（或 `/trpg 退队 @TA` / `/trpg 退队 <角色名>`）退出集结。")
            else:
                lines.append("（暂无群友队友入队，选团后发 `/trpg 队友卡 随机` + `/trpg 入队` 即可组队同行）")
            return ReplyPayload(text="\n".join(lines))

        protag = await self._storage.get_character_by_id(campaign.character_id)
        members = await self._storage.list_party_members(
            group_umo,
            campaign_id=int(campaign.id or 0),
            statuses=(
                PartyMemberStatus.ACTIVE,
                PartyMemberStatus.PENDING_JOIN,
                PartyMemberStatus.PENDING_LEAVE,
            ),
            with_characters=True,
        )
        effective_max = min(campaign.max_players, self._config.max_party_size)
        active_count = sum(
            1
            for m in members
            if m.status in (PartyMemberStatus.ACTIVE, PartyMemberStatus.PENDING_JOIN)
        )
        lock_tag = "🔒已锁队" if campaign.party_locked else "🔓可中途合流"
        lines = [
            f"🛡️ 《{campaign.title}》小队阵容（{1 + active_count}/{effective_max} 人｜模组推荐 {campaign.min_players}~{effective_max} 人｜{lock_tag}）"
        ]
        if protag:
            lines.append("👑 " + self._format_short_member_bar(protag))
        if members:
            for m in members:
                c = m.character
                if not c:
                    continue
                st_tag = {
                    PartyMemberStatus.ACTIVE: "🤝 在队",
                    PartyMemberStatus.PENDING_JOIN: "⏳ 候补待合流",
                    PartyMemberStatus.PENDING_LEAVE: "🚪 待退场",
                }.get(m.status, "")
                lines.append(
                    f"{st_tag}｜{self._format_short_member_bar(c)}（{m.owner_name}）"
                )
        else:
            lines.append("（当前为主角单人行动，群友可发 `/trpg 我的卡 随机` + `/trpg 入队` 申请中途合流）")
        return ReplyPayload(text="\n".join(lines))

    @staticmethod
    def _format_short_member_bar(char: CharacterSheet) -> str:
        if char.rule_system == RuleSystem.COC7_LITE:
            bar = (
                f"{char.name}({char.occupation})｜❤️ HP {char.hp}/{char.hp_max}"
                f"｜🧠 SAN {char.san}/{char.san_max}｜✨ MP {char.mp}/{char.mp_max}"
            )
        elif char.rule_system == RuleSystem.DND5E_LITE:
            bar = (
                f"{char.name}({char.occupation})｜❤️ HP {char.hp}/{char.hp_max}"
                f"｜🛡️ AC {char.ac}｜✨ MP {char.mp}/{char.mp_max}"
            )
        else:
            bar = (
                f"{char.name}({char.occupation})｜❤️ 体力 {char.hp}/{char.hp_max}"
                f"｜🧠 精神 {char.san}/{char.san_max}"
            )
        if char.conditions:
            bar += f"｜⚠️ {','.join(char.conditions)}"
        return bar

    # ------------------------------------------------------------------
    # 开团 / 状态 / 暂停 / 继续 / 回溯 / 结束 / 战报
    # ------------------------------------------------------------------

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
                    secret = dict(mutated["secret_outline"])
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

            # 将开团前已集结的同规则队友编入本局（按先来后到至 max_players - 1）
            admitted_members = await self._storage.bind_waiting_party_to_campaign(
                group_umo,
                int(campaign.id or 0),
                max_companions=max(0, max_players - 1),
            )
            companions = [
                m.character
                for m in admitted_members
                if m.character is not None
                and m.character.rule_system == campaign.rule_system
            ]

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
        phase_zh = {
            CampaignPhase.WAITING_WHISPERS: wait_desc,
            CampaignPhase.COLLECTING: f"低语收集中（已收到 {len(pending)} 位群友{collect_tip}）",
            CampaignPhase.RESOLVING: "DM 结算中",
            CampaignPhase.PAUSED: "已暂停",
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
        segments: list[ForwardSegment] = [
            ForwardSegment(
                sender=f"🎭 跑团进度 · 《{campaign.title}》",
                text=(
                    f"回合：第 {campaign.turn_count} 回合\n"
                    f"阶段：{phase_zh}\n"
                    f"当前场景：{campaign.world_state.scene_title}（{campaign.world_state.scene_location} · {campaign.world_state.time_label}）"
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

        phase_label = {
            CampaignPhase.WAITING_WHISPERS: "等待干预中",
            CampaignPhase.COLLECTING: "低语收集中",
            CampaignPhase.RESOLVING: "DM 结算中",
            CampaignPhase.PAUSED: "已暂停（发 `/w` 或 `/trpg 继续` 可唤醒）",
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
            campaign.phase = CampaignPhase.PAUSED
            await self._storage.save_campaign(campaign)
            return ReplyPayload(text=f"⏸️ 已暂停《{campaign.title}》。发送 `/trpg 继续` 可随时恢复。")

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
            return ReplyPayload(
                text=(
                    f"▶️ 已恢复《{campaign.title}》（当前：{campaign.world_state.scene_location}）。\n"
                    f"群友们可以继续通过 `/w 1~3`、`/w <建议>` 或 `@我` 传达脑内低语！{auto_tip}"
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

            self._cancel_all_timers(group_umo)
            self._pending_whispers[group_umo] = {}
            self._consecutive_auto_turns[group_umo] = 0

            last_turn = await self._storage.pop_latest_turn(int(campaign.id or 0))
            if last_turn is None or not last_turn.pre_snapshot:
                return ReplyPayload(text="ℹ️ 当前在第 0 回合或没有可回溯的历史快照。")

            snap = last_turn.pre_snapshot
            restored_char = CharacterSheet.from_dict(snap["character"])
            restored_char.id = campaign.character_id
            await self._storage.save_character(restored_char)

            # 同步恢复回溯快照中的随行队友角色卡与队列状态
            for raw_m in list(snap.get("party_members", [])):
                if not isinstance(raw_m, dict):
                    continue
                if isinstance(raw_m.get("character"), dict):
                    c_obj = CharacterSheet.from_dict(raw_m["character"])
                    await self._storage.save_character(c_obj)
                m_id = raw_m.get("id")
                if m_id is not None:
                    await self._storage.save_party_member(
                        PartyMember(
                            id=int(m_id),
                            group_umo=str(raw_m.get("group_umo", group_umo)),
                            campaign_id=raw_m.get("campaign_id"),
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
            await self._storage.save_campaign(campaign)

            return ReplyPayload(
                text=(
                    f"⏪ 已回溯至第 {campaign.turn_count} 回合结束时的状态（已撤销第 {last_turn.turn_no} 回合）。\n"
                    f"主角 {restored_char.name}：HP {restored_char.hp}/{restored_char.hp_max}｜"
                    f"SAN {restored_char.san}/{restored_char.san_max}\n"
                    f"当前场景：{campaign.world_state.scene_title}（{campaign.world_state.scene_location}）\n"
                    "请重新发送 `/w <建议>` 传达脑内低语。"
                )
            )

    async def generate_report_payload(self, group_umo: str) -> ReplyPayload:
        """导出最近一局团的战报总结。"""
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
        return ReplyPayload(
            segments=[
                ForwardSegment(
                    sender=f"📖 跑团战报 · 《{campaign.title}》",
                    text=report,
                )
            ]
        )

    # ------------------------------------------------------------------
    # 群友低语收集与回合结算
    # ------------------------------------------------------------------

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
                return ReplyPayload(text="⏳ 主角正在执行上一轮行动，DM 结算完毕后即可继续低语。")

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

            if was_empty:
                campaign.phase = CampaignPhase.COLLECTING
                await self._storage.save_campaign(campaign)
                wake_prefix = "🔥 已从休眠存档唤醒跑团！\n" if woke_from_pause else ""
                if count >= self._config.max_whispers_per_turn:
                    trigger_now = True
                    reply = ReplyPayload(
                        text=f"{wake_prefix}🌀 收到 {speaker_tag} 的行动指令，小队立刻行动……"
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
                            f"{wake_prefix}{lead}\n"
                            f"⏳ 将在 {self._config.whisper_collect_seconds} 秒后汇总小队与低语并行动"
                            f"（其他群友可继续发 `/w` {at_hint}补充/配合，或发 `/trpg 立即行动` 提前结算）。"
                        )
                    )
            else:
                if count >= self._config.max_whispers_per_turn:
                    self._cancel_collect_task(group_umo)
                    trigger_now = True
                    reply = ReplyPayload(
                        text=f"🌀 已集齐 {count} 条队友行动与脑内低语，立刻推进！"
                    )
                else:
                    action_word = "更新了" if is_update else "加入了"
                    kind_word = "队友配合行动" if is_companion else "脑内低语"
                    rem = self._remaining_collect_seconds(group_umo)
                    rem_tip = f"，约 {rem} 秒后结算" if rem is not None else ""
                    reply = ReplyPayload(
                        text=f"💭 {speaker_tag} {action_word}{kind_word}（当前共 {count} 条声音{rem_tip}）。"
                    )

        if trigger_now:
            await self.resolve_turn(group_umo)
        return reply

    def _start_collect_timer(self, group_umo: str) -> None:
        self._cancel_collect_task(group_umo)

        async def _timer_worker() -> None:
            try:
                await asyncio.sleep(self._config.whisper_collect_seconds)
                self._collect_deadlines.pop(group_umo, None)
                await self.resolve_turn(group_umo)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.exception("低语倒计时结算任务异常: %s", exc)

        self._collect_deadlines[group_umo] = (
            time.monotonic() + self._config.whisper_collect_seconds
        )
        self._collect_tasks[group_umo] = asyncio.create_task(_timer_worker())

    async def trigger_resolve_now(self, group_umo: str) -> ReplyPayload | None:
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
            if not self._pending_whispers.get(group_umo):
                autonomous = True
            self._cancel_all_timers(group_umo)

        await self.resolve_turn(group_umo, autonomous=autonomous)
        return None

    async def resolve_turn(self, group_umo: str, *, autonomous: bool = False) -> None:
        """执行完整回合结算（POV 整合或自主抉择 -> DM 裁定 -> 真随机检定 -> DM 演绎 -> 生成下轮预设 -> 定时推进）。"""
        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is None:
                return

            bucket = self._pending_whispers.get(group_umo) or {}
            if autonomous:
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
            campaign.phase = CampaignPhase.RESOLVING
            await self._storage.save_campaign(campaign)

            recent_turns = await self._storage.get_recent_turns(
                int(campaign.id or 0), limit=self._config.recent_turns_window
            )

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
                combat_changes: list[str] = []
                combat_ended_notice = ""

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
                        combat_changes.append("⚔️ 遭遇战斗！已掷出全员先攻顺位")

                in_active_combat = bool(
                    campaign.world_state.combat is not None and campaign.world_state.combat.active
                )

                if adj.need_check and in_active_combat:
                    assert campaign.world_state.combat is not None
                    combat_outcome = resolve_combat_round(
                        rule_system=campaign.rule_system,
                        combat=campaign.world_state.combat,
                        character=character,
                        companions=active_companions,
                        planned_actions=adj.combat_actions,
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
                    if combat_outcome.all_enemies_defeated:
                        campaign.world_state.combat.active = False
                        combat_ended_notice = "🏆 战斗胜利！全部敌方目标已被击倒，退出战斗轮。"
                    elif combat_outcome.escaped:
                        campaign.world_state.combat.active = False
                        combat_ended_notice = "🏃 撤退成功！小队顺利脱离战局。"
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
                        combat_ended_notice = "🏳️ 战局平息，已退出战斗轮。"

                # 4. 权威状态校验与更新（主角 + 全体随行队友）
                previous_location = campaign.world_state.scene_location
                companions_for_patch = [*active_companions, *pending_join_chars]
                patch_changes = apply_state_patch(
                    character,
                    campaign.world_state,
                    state_patch,
                    companions=companions_for_patch,
                )
                changes = [*combat_changes, *patch_changes]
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
                        changes.append("⚔️ 遭遇战斗！已掷出全员先攻顺位")

                # 若因环境补丁导致敌人全灭，自动结束战斗
                if (
                    campaign.world_state.combat is not None
                    and campaign.world_state.combat.active
                    and not campaign.world_state.combat.alive_enemies
                ):
                    campaign.world_state.combat.active = False
                    if not combat_ended_notice:
                        combat_ended_notice = "🏆 战斗胜利！全部敌方目标已被击倒，退出战斗轮。"
                if combat_ended_notice:
                    changes.append(combat_ended_notice)

                # 落地本回合的剧情合流转正与体面离队
                joined_names: list[str] = []
                for m in pending_join_members:
                    m.status = PartyMemberStatus.ACTIVE
                    m.joined_turn = campaign.turn_count
                    await self._storage.save_party_member(m)
                    if m.character is not None:
                        joined_names.append(m.character.name)
                        changes.append(f"🤝 新队友入队合流：{m.character.name}")
                for m in pending_leave_members:
                    m.status = PartyMemberStatus.LEFT
                    await self._storage.save_party_member(m)
                    if m.character is not None:
                        changes.append(f"👋 队友体面离队：{m.character.name}")

                # 持久化更新后的队友卡状态
                for comp in companions_for_patch:
                    await self._storage.save_character(comp)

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

                # 关键节点三层审批（先审批再更新 visited_locations）
                cg_decision = evaluate_key_moment(
                    campaign=campaign,
                    character=character,
                    patch=state_patch,
                    dice_result=dice_res,
                    previous_location=previous_location,
                    joined_names=joined_names,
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
                await self._storage.append_turn(turn_record)

                # 若尚未结团，由主视角 LLM 为新场景拟定下一轮预设行动
                pov_reaction = ""
                auto_scheduled = False
                auto_limit_hit = False
                if not ended:
                    if autonomous:
                        self._consecutive_auto_turns[group_umo] = (
                            self._consecutive_auto_turns.get(group_umo, 0) + 1
                        )
                    else:
                        self._consecutive_auto_turns[group_umo] = 0

                    updated_recent = [*recent_turns, turn_record][-self._config.recent_turns_window :]
                    pov_reaction = await self._refresh_pov_proposals(
                        group_umo=group_umo,
                        character=character,
                        campaign=campaign,
                        scene_narration=dm_narration,
                        recent_turns=updated_recent,
                        companions=next_active_companions,
                    )
                    auto_limit_hit = self._is_auto_advance_paused_by_limit(group_umo)
                    if auto_limit_hit:
                        # 触达连续无人干预上限：自动切入休眠存档（PAUSED），绝不长期占坑影响群聊
                        campaign.phase = CampaignPhase.PAUSED
                        auto_scheduled = False
                    else:
                        auto_scheduled = self._maybe_schedule_idle_advance(group_umo)
                else:
                    self._consecutive_auto_turns.pop(group_umo, None)

                await self._storage.save_character(character)
                await self._storage.save_campaign(campaign)
                if ended:
                    # 严格一团一卡：剧情自然完结或主角阵亡/失智后自动归档本局全部存活角色卡
                    await self._archive_session_characters(group_umo)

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
                )
                turn_segments.extend(scene_payload.segments)

                if ended:
                    all_turns = await self._storage.get_all_turns(int(campaign.id or 0))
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

                await self._messenger.send(group_umo, ReplyPayload(segments=turn_segments))

                # 5.5 若命中关键节点，后台异步补发日系场景 CG（不阻塞文字回合）
                if will_draw_cg:
                    self._schedule_scene_cg(
                        group_umo=group_umo,
                        campaign=campaign,
                        character=character,
                        companions=next_active_companions,
                        narration=dm_narration,
                        trigger_reason=cg_decision.reason,
                        cg_hint=state_patch.cg_prompt_hint,
                    )

                # 6. 定期滚动摘要压缩（后台静默落库，不打扰群聊）
                if (
                    not ended
                    and campaign.turn_count > 0
                    and campaign.turn_count % self._config.summary_interval_turns == 0
                ):
                    latest_chunk = await self._storage.get_recent_turns(
                        int(campaign.id or 0), limit=self._config.summary_interval_turns
                    )
                    try:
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
                logger.exception("跑团回合结算发生异常，自动恢复等待态: %s", err_desc)
                # 恢复等待低语状态；若非自动推进则保留未消费低语，避免状态机锁死
                campaign.phase = CampaignPhase.WAITING_WHISPERS
                await self._storage.save_campaign(campaign)
                if not autonomous:
                    self._pending_whispers[group_umo] = {w.user_id: w for w in whispers}
                hint = (
                    "可发送 `/w <建议>` 指挥或 `/trpg 立即行动` 重试。"
                    if autonomous
                    else "已保留大家的脑内低语，可稍后发送 `/trpg 立即行动` 重试，或补充新低语。"
                )
                await self._messenger.send(
                    group_umo,
                    ReplyPayload(
                        text=(
                            f"⚠️ 守秘人信号受到未知干扰（{err_desc}），本回合尚未生效。\n"
                            f"{hint}"
                        )
                    ),
                )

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
                sender=f"🎭 守秘人 DM · {'序幕' if is_opening else f'第 {campaign.turn_count} 回合'}",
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
        if auto_limit_hit:
            action_lines.append(
                f"\n💤 {character.name}已连续自主行动 {self._config.max_consecutive_auto_turns} 回合，"
                "已自动扎营休眠存档（不干扰日常 `@Bot` 聊天）！\n"
                "随时发送 `/trpg 继续` 或直接 `/w 1~3`、`/w <自定义干预>` 即可立刻唤醒续跑。"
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
