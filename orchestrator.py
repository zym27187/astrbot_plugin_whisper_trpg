"""核心跑团状态机、低语收集窗口、车卡流程与双引擎回合编排器。"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .card_renderer import CharacterCardRenderer
from .dice import format_dice_broadcast, perform_check
from .llm_client import TrpgLlmService
from .models import (
    BotPersonaProfile,
    CampaignPhase,
    CampaignState,
    CharacterSheet,
    CharacterStatus,
    CheckRequest,
    CreationWizardState,
    DiceResult,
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

logger = logging.getLogger(__name__)


@dataclass
class ReplyPayload:
    """统一消息载荷（支持文本与可选角色卡图片）。"""

    text: str
    image_path: Path | None = None


@dataclass
class OrchestratorConfig:
    """编排器运行期配置。"""

    pov_mode: str = "dual_llm"
    default_rule_system: RuleSystem = RuleSystem.DND5E_LITE
    default_target_umo: str = ""
    use_astrbot_persona: bool = True
    adapt_persona_to_scenario: bool = True
    whisper_collect_seconds: int = 35
    idle_auto_advance_seconds: int = 120
    max_consecutive_auto_turns: int = 3
    max_whispers_per_turn: int = 12
    whisper_capture_mode: str = "command_only"
    suppress_default_chat: bool = True
    enable_card_image: bool = True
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
    ) -> None:
        self._storage = storage
        self._llm = llm_service
        self._scenarios = scenarios
        self._renderer = renderer
        self._messenger = messenger
        self._config = config
        self._persona_provider = persona_provider

        self._locks: dict[str, asyncio.Lock] = {}
        self._pending_whispers: dict[str, dict[str, WhisperMessage]] = {}
        self._collect_tasks: dict[str, asyncio.Task[None]] = {}
        self._idle_tasks: dict[str, asyncio.Task[None]] = {}
        self._consecutive_auto_turns: dict[str, int] = {}
        self._wizards: dict[str, CreationWizardState] = {}

    def _get_lock(self, group_umo: str) -> asyncio.Lock:
        lock = self._locks.get(group_umo)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[group_umo] = lock
        return lock

    def _cancel_collect_task(self, group_umo: str) -> None:
        task = self._collect_tasks.pop(group_umo, None)
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()

    def _cancel_idle_task(self, group_umo: str) -> None:
        task = self._idle_tasks.pop(group_umo, None)
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()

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
                await self.resolve_turn(group_umo, autonomous=True)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.exception("无人干预自动推进任务异常: %s", exc)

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
    ) -> None:
        """将 AstrBot 当前人格（含外貌与性格）注入到角色卡中，同时保留规则掷骰数值。"""
        sheet.persona_name = persona.name[:30]
        sheet.persona_prompt = persona.system_prompt.strip()[:3000]
        try:
            extracted = await self._llm.extract_character_from_persona(
                umo=group_umo,
                rule_system=sheet.rule_system,
                persona=persona,
                occupation_hint=occupation_hint,
            )
        except Exception as exc:
            logger.warning("提炼人格角色设定失败，直接使用人格名作为基底: %s", exc)
            extracted = {}

        if extracted.get("name"):
            sheet.name = str(extracted["name"]).strip()[:20]
        elif persona.name and persona.name.lower() != "default":
            sheet.name = persona.name[:20]

        if extracted.get("race"):
            sheet.race = str(extracted["race"]).strip()[:16]
        if extracted.get("occupation") and not occupation_hint.strip():
            sheet.occupation = str(extracted["occupation"]).strip()[:20]
        elif extracted.get("occupation") and occupation_hint.strip():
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
            sheet.flaws = [str(x).strip()[:24] for x in raw_flaws if str(x).strip()][:2]

        raw_items = extracted.get("inventory")
        if isinstance(raw_items, list) and raw_items:
            sheet.inventory = [str(x).strip()[:24] for x in raw_items if str(x).strip()][:6]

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
            logger.warning("开团模组微调失败，保持原角色设定开团: %s", exc)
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
            )
            if proposal.proposed_actions:
                campaign.world_state.suggested_actions = proposal.proposed_actions
            return proposal.reaction
        except Exception as exc:
            logger.warning("主视角预设行动生成失败，沿用默认方向建议: %s", exc)
            return ""

    async def initialize(self) -> None:
        """初始化存储并自动绑定配置里的默认目标群聊。"""
        await self._storage.initialize()
        if self._config.default_target_umo.strip():
            await self._storage.bind_group(
                self._config.default_target_umo.strip(), bound_by="config"
            )

    async def shutdown(self) -> None:
        """插件卸载时安全取消所有倒计时任务并关闭数据库。"""
        for umo in set(self._collect_tasks.keys()) | set(self._idle_tasks.keys()):
            self._cancel_all_timers(umo)
        await self._storage.close()

    # ------------------------------------------------------------------
    # 群聊绑定与查询
    # ------------------------------------------------------------------

    async def bind_group(self, group_umo: str, user_id: str) -> ReplyPayload:
        """将当前群聊绑定为跑团实况群。"""
        await self._storage.bind_group(group_umo, bound_by=user_id)
        return ReplyPayload(
            text=(
                "✅ 本群已绑定为【脑内低语 · 第一视角跑团】实况群！\n"
                "下一步：\n"
                "1. 车卡：`/trpg 车卡 随机`、`/trpg 车卡 定制 <描述>` 或 `/trpg 车卡 向导`\n"
                "2. 确认主角：`/trpg 车卡 确认`\n"
                "3. 开团：`/trpg 开团 [模组名或自定义主题]`（可先发 `/trpg 模组` 查看内置剧本）"
            )
        )

    async def unbind_group(self, group_umo: str) -> ReplyPayload:
        """解除当前群聊的跑团绑定。"""
        self._cancel_all_timers(group_umo)
        self._pending_whispers.pop(group_umo, None)
        self._consecutive_auto_turns.pop(group_umo, None)
        self._wizards.pop(group_umo, None)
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
        """判断当前群是否处于可接收群友脑内低语的状态。"""
        if not await self._storage.is_group_bound(group_umo):
            return False
        campaign = await self._storage.get_active_campaign(group_umo)
        if campaign is None:
            return False
        return campaign.phase in (CampaignPhase.WAITING_WHISPERS, CampaignPhase.COLLECTING)

    # ------------------------------------------------------------------
    # 模组列表
    # ------------------------------------------------------------------

    def list_scenarios_payload(self) -> ReplyPayload:
        """列出所有可用的内置与自定义模组。"""
        scenarios = self._scenarios.list_scenarios()
        if not scenarios:
            return ReplyPayload(
                text="📚 当前暂无本地模组。你可以直接发 `/trpg 开团 <任意主题>` 由 DM 即兴生成隐藏剧本开团！"
            )
        lines = ["📚 可用跑团模组列表："]
        for idx, sc in enumerate(scenarios, start=1):
            tags = f" [{'/'.join(sc.tags)}]" if sc.tags else ""
            lines.append(
                f"{idx}. 《{sc.title}》（标识：`{sc.slug}`｜{rule_system_label(sc.rule_system)}）{tags}\n"
                f"   简介：{sc.summary}"
            )
        lines.append("\n💡 使用 `/trpg 开团 <模组名或标识>` 游玩内置模组，或 `/trpg 开团 <自定义主题>` 即兴开团。")
        return ReplyPayload(text="\n".join(lines))

    # ------------------------------------------------------------------
    # 车卡系统（随机 / 定制 / 向导 / 确认 / 查看）
    # ------------------------------------------------------------------

    def _render_card_if_enabled(self, character: CharacterSheet) -> Path | None:
        if not self._config.enable_card_image:
            return None
        try:
            return self._renderer.render(character)
        except Exception as exc:
            logger.warning("渲染角色卡图片异常，自动降级为纯文本: %s", exc)
            return None

    async def create_random_character(
        self,
        group_umo: str,
        rule_text: str = "",
        occupation_hint: str = "",
    ) -> ReplyPayload:
        """一键随机生成（或重投）草稿角色卡。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")

        async with self._get_lock(group_umo):
            rule_system = parse_rule_system(rule_text, default=self._config.default_rule_system)
            existing_draft = await self._storage.get_latest_character(
                group_umo, CharacterStatus.DRAFT
            )
            reroll_count = 0
            if existing_draft is not None:
                reroll_count = existing_draft.reroll_count + 1
                if reroll_count > self._config.max_reroll_count:
                    img = self._render_card_if_enabled(existing_draft)
                    return ReplyPayload(
                        text=(
                            f"⚠️ 已达到最大重投次数（{self._config.max_reroll_count} 次），"
                            "保留当前草稿卡！发送 `/trpg 车卡 确认` 锁定主角，或使用 `/trpg 车卡 定制 <描述>`。\n\n"
                            + ("" if img else format_character_text(existing_draft))
                        ).strip(),
                        image_path=img,
                    )
                await self._storage.archive_characters_by_status(group_umo, CharacterStatus.DRAFT)

            sheet = generate_random_character(
                group_umo=group_umo,
                rule_system=rule_system,
                occupation_hint=occupation_hint,
                reroll_count=reroll_count,
            )
            persona = await self._resolve_persona(group_umo)
            if persona is not None:
                await self._apply_persona_profile(
                    group_umo=group_umo,
                    sheet=sheet,
                    persona=persona,
                    occupation_hint=occupation_hint,
                )
            sheet = await self._storage.save_character(sheet)
            img = self._render_card_if_enabled(sheet)
            remain = max(0, self._config.max_reroll_count - reroll_count)
            persona_tip = f"｜已关联人格「{sheet.persona_name}」" if sheet.persona_name else ""
            header = (
                f"🎲 随机车卡完成：{sheet.name}（{sheet.occupation}｜{rule_system_label(sheet.rule_system)}{persona_tip}）\n"
                f"发送 `/trpg 车卡 确认` 锁定主角，`/trpg 微调 <描述>` 微调外貌/身份，或 `/trpg 车卡 随机` 重投（剩余 {remain} 次）。"
            )
            text = header if img else f"{header}\n\n{format_character_text(sheet)}"
            return ReplyPayload(text=text, image_path=img)

    async def create_custom_character(
        self,
        group_umo: str,
        description: str,
        rule_text: str = "",
    ) -> ReplyPayload:
        """根据自然语言描述生成经规则校验的定制角色卡。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")
        if not description.strip():
            return ReplyPayload(
                text="请附上角色设定描述，例如：`/trpg 车卡 定制 一个怕黑但极擅长撬锁和吐槽的落魄私家侦探`"
            )

        async with self._get_lock(group_umo):
            rule_system = parse_rule_system(rule_text, default=self._config.default_rule_system)
            persona = await self._resolve_persona(group_umo)
            try:
                raw_data = await self._llm.generate_custom_character(
                    umo=group_umo,
                    rule_system=rule_system,
                    description=description.strip(),
                    persona=persona,
                )
            except Exception as exc:
                logger.warning("定制车卡 LLM 调用失败，回退至随机规则底稿: %s", exc)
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
            header = (
                f"✨ 定制车卡完成：{sheet.name}（{sheet.occupation}｜{rule_system_label(sheet.rule_system)}{persona_tip}）\n"
                "数值已按规则点数上限校验。发送 `/trpg 车卡 确认` 锁定此主角，或 `/trpg 微调 <描述>` 继续微调。"
            )
            text = header if img else f"{header}\n\n{format_character_text(sheet)}"
            return ReplyPayload(text=text, image_path=img)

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

            adapted = await self._llm.adapt_character_to_scenario(
                umo=group_umo,
                character=char,
                scenario_title="玩家手动微调",
                opening_scene=instruction.strip(),
                scenario_summary=instruction.strip(),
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
            return ReplyPayload(
                text=header if img else f"{header}\n\n{format_character_text(char)}",
                image_path=img,
            )

    async def start_wizard(self, group_umo: str) -> ReplyPayload:
        """开启 4 步交互式向导车卡。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")
        self._wizards[group_umo] = CreationWizardState(
            step=1, rule_system=self._config.default_rule_system
        )
        return ReplyPayload(
            text=(
                "🧭 已开启【脑内低语 · 交互式车卡向导】（共 3 步，随时可发 `/trpg 车卡 取消` 退出）：\n"
                "第 1 步：请发 `/trpg 车卡 答 <规则>` 选择规则体系：\n"
                "- `coc`（克苏鲁精简版 d100 + SAN）\n"
                "- `dnd`（西幻精简版 d20）\n"
                "- `free`（通用叙事 2d6）"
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

        if wiz.step == 1:
            wiz.rule_system = parse_rule_system(ans, default=self._config.default_rule_system)
            wiz.step = 2
            persona = await self._resolve_persona(group_umo)
            inherit_hint = (
                f"\n（检测到当前人格「{persona.name}」，也可直接回复 `/trpg 车卡 答 继承` 沿用当前人格的姓名、外貌与性格）"
                if persona is not None
                else ""
            )
            return ReplyPayload(
                text=(
                    f"✅ 已选择规则：{rule_system_label(wiz.rule_system)}\n"
                    "第 2 步：请发 `/trpg 车卡 答 <姓名> <职业> <一句话性格>`\n"
                    f"例如：`/trpg 车卡 答 林深 民俗记者 嘴硬心软但极度怕黑`{inherit_hint}"
                )
            )

        if wiz.step == 2:
            if ans in ("继承", "默认", "人格"):
                persona = await self._resolve_persona(group_umo)
                wiz.name = persona.name[:20] if persona else ""
                wiz.occupation = ""
                wiz.personality = ""
                wiz.step = 3
                return ReplyPayload(
                    text=(
                        f"✅ 将直接继承当前人格「{wiz.name or '默认人格'}」的姓名、外貌与性格！\n"
                        "第 3 步：请发 `/trpg 车卡 答 <针对模组的补充/微调>`（或填 `自动` 直接完成建卡）"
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
                    "第 3 步：请发 `/trpg 车卡 答 <背景与擅长方向>`（或填 `自动` 由引擎生成），完成最终建卡！"
                )
            )

        # Step 3: 生成并锁定草稿
        self._wizards.pop(group_umo, None)
        if ans in ("自动", "跳过", "skip"):
            async with self._get_lock(group_umo):
                await self._storage.archive_characters_by_status(group_umo, CharacterStatus.DRAFT)
                sheet = generate_random_character(
                    group_umo=group_umo,
                    rule_system=wiz.rule_system,
                    name_hint=wiz.name,
                    occupation_hint=wiz.occupation,
                )
                persona = await self._resolve_persona(group_umo)
                if persona is not None:
                    await self._apply_persona_profile(
                        group_umo=group_umo,
                        sheet=sheet,
                        persona=persona,
                        occupation_hint=wiz.occupation,
                    )
                    if wiz.name and wiz.name != persona.name:
                        sheet.name = wiz.name
                if wiz.personality:
                    sheet.personality = wiz.personality
                sheet = await self._storage.save_character(sheet)
                img = self._render_card_if_enabled(sheet)
                header = (
                    f"🎉 向导车卡完成：{sheet.name}（{sheet.occupation}）！\n"
                    "发送 `/trpg 车卡 确认` 锁定为主角卡。"
                )
                return ReplyPayload(
                    text=header if img else f"{header}\n\n{format_character_text(sheet)}",
                    image_path=img,
                )

        desc = f"姓名：{wiz.name}；职业：{wiz.occupation}；性格：{wiz.personality}；补充设定：{ans}"
        return await self.create_custom_character(group_umo, desc, wiz.rule_system.value)

    async def confirm_character(self, group_umo: str) -> ReplyPayload:
        """确认当前草稿角色卡为活跃主角卡。"""
        async with self._get_lock(group_umo):
            draft = await self._storage.get_latest_character(group_umo, CharacterStatus.DRAFT)
            if draft is None:
                active = await self._storage.get_latest_character(group_umo, CharacterStatus.ACTIVE)
                if active is not None:
                    return ReplyPayload(
                        text=f"ℹ️ 当前已有活跃主角「{active.name}」，可直接 `/trpg 开团` 或重新 `/trpg 车卡 随机`。"
                    )
                return ReplyPayload(text="⚠️ 暂无待确认的草稿角色卡，请先 `/trpg 车卡 随机` 或 `/trpg 车卡 定制 <描述>`。")

            active_campaign = await self._storage.get_active_campaign(group_umo)
            if active_campaign is not None:
                return ReplyPayload(
                    text=f"⚠️ 当前正在进行《{active_campaign.title}》，请先 `/trpg 结束` 当前团再更换主角。"
                )

            await self._storage.archive_characters_by_status(group_umo, CharacterStatus.ACTIVE)
            draft.status = CharacterStatus.ACTIVE
            await self._storage.save_character(draft)
            img = self._render_card_if_enabled(draft)
            header = (
                f"🔒 主角档案已锁定：{draft.name}（{draft.occupation}｜{rule_system_label(draft.rule_system)}）！\n"
                "现在可以发送 `/trpg 开团 [模组名或自定义主题]` 正式开启冒险！"
            )
            return ReplyPayload(
                text=header if img else f"{header}\n\n{format_character_text(draft)}",
                image_path=img,
            )

    async def get_character_payload(self, group_umo: str) -> ReplyPayload:
        """查看当前活跃（或最新草稿）角色卡。"""
        char = await self._storage.get_latest_character(group_umo, CharacterStatus.ACTIVE)
        if char is None:
            char = await self._storage.get_latest_character(group_umo, CharacterStatus.DRAFT)
        if char is None:
            return ReplyPayload(text="ℹ️ 本群尚未创建角色卡，发送 `/trpg 车卡 随机` 即可快速开卡。")
        img = self._render_card_if_enabled(char)
        if img is not None:
            return ReplyPayload(
                text=f"📜 当前主角档案：{char.name}（HP {char.hp}/{char.hp_max}｜SAN {char.san}/{char.san_max}）",
                image_path=img,
            )
        return ReplyPayload(text=format_character_text(char))

    # ------------------------------------------------------------------
    # 开团 / 状态 / 暂停 / 继续 / 回溯 / 结束 / 战报
    # ------------------------------------------------------------------

    async def start_campaign(self, group_umo: str, topic: str = "") -> ReplyPayload:
        """使用当前活跃角色卡开启一场跑团。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")

        async with self._get_lock(group_umo):
            existing = await self._storage.get_active_campaign(group_umo)
            if existing is not None:
                return ReplyPayload(
                    text=f"⚠️ 本群已有进行中的团《{existing.title}》（第 {existing.turn_count} 回合）。如需重开请先 `/trpg 结束`。"
                )

            character = await self._storage.get_latest_character(group_umo, CharacterStatus.ACTIVE)
            if character is None:
                return ReplyPayload(
                    text="⚠️ 尚未锁定主角角色卡！请先 `/trpg 车卡 随机` 并 `/trpg 车卡 确认`。"
                )

            query = topic.strip()
            scenario = self._scenarios.find_scenario(query) if query else None
            if not query and not scenario:
                # 未指定主题时，优先挑选与主角规则匹配的内置模组
                all_sc = self._scenarios.list_scenarios()
                matched = [s for s in all_sc if s.rule_system == character.rule_system]
                scenario = matched[0] if matched else (all_sc[0] if all_sc else None)

            if scenario is not None:
                title = scenario.title
                scenario_summary = scenario.summary
                secret = scenario.secret_outline
                world = WorldState(
                    scene_title="序幕",
                    scene_location=scenario.initial_location,
                    time_label=scenario.initial_time,
                    current_narration=scenario.opening_scene,
                    suggested_actions=list(scenario.suggested_actions),
                )
            else:
                theme = query or "暴风雪山庄的诡异委托"
                scenario_summary = theme
                generated = await self._llm.generate_improv_scenario(
                    umo=group_umo,
                    theme=theme,
                    character=character,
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

            adaptation_note = await self._adapt_character_for_scenario(
                group_umo=group_umo,
                character=character,
                scenario_title=title,
                opening_scene=world.current_narration,
                scenario_summary=scenario_summary,
            )
            if adaptation_note or character.persona_prompt:
                await self._storage.save_character(character)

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
            )
            pov_reaction = await self._refresh_pov_proposals(
                group_umo=group_umo,
                character=character,
                campaign=campaign,
                scene_narration=world.current_narration,
                recent_turns=[],
            )
            campaign = await self._storage.save_campaign(campaign)
            self._pending_whispers[group_umo] = {}
            self._consecutive_auto_turns[group_umo] = 0
            auto_scheduled = self._maybe_schedule_idle_advance(group_umo)

            opening_text = self._format_scene_broadcast(
                campaign=campaign,
                character=character,
                narration=world.current_narration,
                changes=[],
                pov_reaction=pov_reaction,
                adaptation_note=adaptation_note,
                is_opening=True,
                auto_scheduled=auto_scheduled,
            )
            return ReplyPayload(text=opening_text)

    async def get_status_payload(self, group_umo: str) -> ReplyPayload:
        """返回本群当前跑团状态速览。"""
        bound = await self._storage.is_group_bound(group_umo)
        if not bound:
            return ReplyPayload(text="ℹ️ 本群尚未绑定跑团，发送 `/trpg 绑定` 即可启用。")

        campaign = await self._storage.get_active_campaign(group_umo)
        if campaign is None:
            char = await self._storage.get_latest_character(group_umo, CharacterStatus.ACTIVE)
            if char:
                return ReplyPayload(
                    text=f"🟢 已就绪｜活跃主角：{char.name}（{char.occupation}），尚未开团。发送 `/trpg 开团` 开始冒险！"
                )
            return ReplyPayload(text="🟡 已绑定｜尚未车卡，发送 `/trpg 车卡 随机` 即可快速开卡。")

        char = await self._storage.get_character_by_id(campaign.character_id)
        pending = self._pending_whispers.get(group_umo, {})
        idle_active = group_umo in self._idle_tasks and not self._idle_tasks[group_umo].done()
        if campaign.phase == CampaignPhase.WAITING_WHISPERS:
            if idle_active:
                wait_desc = f"等待干预（{self._config.idle_auto_advance_seconds}秒无人干预将由主角自动推进）"
            elif self._is_auto_advance_paused_by_limit(group_umo):
                wait_desc = "已达连续自动推进上限，等待群友低语唤醒"
            else:
                wait_desc = "等待首条脑内低语"
        else:
            wait_desc = ""
        phase_zh = {
            CampaignPhase.WAITING_WHISPERS: wait_desc,
            CampaignPhase.COLLECTING: f"低语收集中（已收到 {len(pending)} 位群友）",
            CampaignPhase.RESOLVING: "DM 结算中",
            CampaignPhase.PAUSED: "已暂停",
        }.get(campaign.phase, campaign.phase.value)

        lines = [
            f"🎭 正在跑团：《{campaign.title}》｜第 {campaign.turn_count} 回合",
            f"状态：{phase_zh}",
            f"当前场景：{campaign.world_state.scene_title}（{campaign.world_state.scene_location} · {campaign.world_state.time_label}）",
        ]
        if char:
            lines.append(
                f"主角：{char.name}｜❤️ HP {char.hp}/{char.hp_max}｜🧠 SAN {char.san}/{char.san_max}"
                + (f"｜⚠️ {','.join(char.conditions)}" if char.conditions else "")
            )
        if campaign.world_state.clues:
            lines.append(f"已获线索（{len(campaign.world_state.clues)}）：{'；'.join(campaign.world_state.clues[-5:])}")
        if pending:
            lines.append(
                "本回合已收集低语：\n"
                + "\n".join(f"- [{w.user_name}]: {w.content}" for w in pending.values())
            )
        return ReplyPayload(text="\n".join(lines))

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

        report = (
            await self._llm.generate_campaign_report(
                umo=group_umo,
                character=char,
                campaign=campaign,
                turns=turns,
            )
            if char is not None
            else f"《{campaign.title}》已结束，共经历 {campaign.turn_count} 回合。"
        )
        return ReplyPayload(text=f"🏁 跑团已结团：《{campaign.title}》\n\n{report}")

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
        report = await self._llm.generate_campaign_report(
            umo=group_umo,
            character=char,
            campaign=campaign,
            turns=turns,
        )
        return ReplyPayload(text=f"📖 《{campaign.title}》跑团战报\n\n{report}")

    # ------------------------------------------------------------------
    # 群友低语收集与回合结算
    # ------------------------------------------------------------------

    async def submit_whisper(
        self,
        group_umo: str,
        user_id: str,
        user_name: str,
        content: str,
    ) -> ReplyPayload | None:
        """记录一条群友的脑内低语，首条低语自动激活倒计时。"""
        cleaned = content.strip()
        if not cleaned:
            return ReplyPayload(text="💬 请在低语后附上你的指挥建议，例如：`/w 先躲在柱子后观察门缝`")

        trigger_now = False
        reply: ReplyPayload | None = None

        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is None:
                return ReplyPayload(text="ℹ️ 当前群聊没有进行中的跑团，请先 `/trpg 开团`。")
            if campaign.phase == CampaignPhase.PAUSED:
                return ReplyPayload(text="⏸️ 当前跑团已暂停，发送 `/trpg 继续` 后再指挥。")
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

            bucket[user_id] = WhisperMessage(
                user_id=user_id,
                user_name=user_name or user_id,
                content=expanded[:200],
            )
            count = len(bucket)

            if was_empty:
                campaign.phase = CampaignPhase.COLLECTING
                await self._storage.save_campaign(campaign)
                if count >= self._config.max_whispers_per_turn:
                    trigger_now = True
                    reply = ReplyPayload(text=f"🌀 收到 [{user_name}] 的脑内低语，主角立刻开始行动……")
                else:
                    self._start_collect_timer(group_umo)
                    reply = ReplyPayload(
                        text=(
                            f"🌀 脑海里响起了 [{user_name}] 的低语！\n"
                            f"⏳ 将在 {self._config.whisper_collect_seconds} 秒后汇总所有声音并行动"
                            "（其他群友可继续发 `/w` 或 `@我` 补充/唱反调，或发 `/trpg 立即行动` 提前结算）。"
                        )
                    )
            else:
                if count >= self._config.max_whispers_per_turn:
                    self._cancel_collect_task(group_umo)
                    trigger_now = True
                    reply = ReplyPayload(
                        text=f"🌀 已集齐 {count} 位群友的脑内低语，主角不再犹豫，立刻行动！"
                    )
                else:
                    action_word = "更新了" if is_update else "加入了"
                    reply = ReplyPayload(
                        text=f"💭 [{user_name}] {action_word}脑内低语（当前共 {count} 条声音）。"
                    )

        if trigger_now:
            await self.resolve_turn(group_umo)
        return reply

    def _start_collect_timer(self, group_umo: str) -> None:
        self._cancel_collect_task(group_umo)

        async def _timer_worker() -> None:
            try:
                await asyncio.sleep(self._config.whisper_collect_seconds)
                await self.resolve_turn(group_umo)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.exception("低语倒计时结算任务异常: %s", exc)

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

            whispers = [] if autonomous else list(bucket.values())
            self._pending_whispers[group_umo] = {}
            self._cancel_all_timers(group_umo)

            pre_snapshot = build_snapshot(character, campaign)
            campaign.phase = CampaignPhase.RESOLVING
            await self._storage.save_campaign(campaign)

            recent_turns = await self._storage.get_recent_turns(
                int(campaign.id or 0), limit=self._config.recent_turns_window
            )

            try:
                # 1. Bot 第一视角抉择（无人干预超时自主选择 / 整合群友低语）
                if autonomous:
                    pov = await self._llm.choose_autonomous_pov_action(
                        umo=group_umo,
                        character=character,
                        campaign=campaign,
                        recent_turns=recent_turns,
                    )
                    bot_monologue = pov.monologue
                    bot_decision = pov.action
                    await self._messenger.send(
                        group_umo,
                        ReplyPayload(
                            text=(
                                f"⏱️ 【无人干预 · {character.name} 自主抉择】\n"
                                f"「{bot_monologue}」\n"
                                f"▶ 自主行动：{bot_decision}"
                            )
                        ),
                    )
                elif self._config.pov_mode == "dual_llm":
                    pov = await self._llm.synthesize_bot_pov_action(
                        umo=group_umo,
                        character=character,
                        campaign=campaign,
                        whispers=whispers,
                        recent_turns=recent_turns,
                    )
                    bot_monologue = pov.monologue
                    bot_decision = pov.action
                    await self._messenger.send(
                        group_umo,
                        ReplyPayload(
                            text=(
                                f"🧠 【{character.name} · 第一视角】\n"
                                f"「{bot_monologue}」\n"
                                f"▶ 最终行动：{bot_decision}"
                            )
                        ),
                    )
                else:
                    bot_monologue = ""
                    bot_decision = "；".join(f"[{w.user_name}] {w.content}" for w in whispers)
                    await self._messenger.send(
                        group_umo,
                        ReplyPayload(text=f"▶ 【{character.name} 行动】{bot_decision}"),
                    )

                # 2. DM 阶段 1：判断是否需要检定
                adj = await self._llm.dm_adjudicate_action(
                    umo=group_umo,
                    character=character,
                    campaign=campaign,
                    bot_action=bot_decision,
                    recent_turns=recent_turns,
                )

                check_req: CheckRequest | None = None
                dice_res: DiceResult | None = None
                if adj.need_check and adj.check_request is not None:
                    check_req = adj.check_request
                    dice_res = perform_check(character, check_req)
                    await self._messenger.send(
                        group_umo,
                        ReplyPayload(text=format_dice_broadcast(dice_res, check_req.reason)),
                    )
                    # 3. DM 阶段 2：依据真随机骰点演绎结果
                    resolved = await self._llm.dm_resolve_checked_action(
                        umo=group_umo,
                        character=character,
                        campaign=campaign,
                        bot_action=bot_decision,
                        dice_result=dice_res,
                        recent_turns=recent_turns,
                    )
                    dm_narration = resolved.narration
                    state_patch = resolved.state_patch
                else:
                    dm_narration = adj.narration
                    state_patch = adj.state_patch or StatePatch()

                # 4. 权威状态校验与更新
                changes = apply_state_patch(character, campaign.world_state, state_patch)
                campaign.world_state.current_narration = dm_narration
                campaign.turn_count += 1

                # 判断是否自然结团或主角阵亡/失智
                ended = bool(state_patch.campaign_ended)
                if character.hp <= 0:
                    character.status = CharacterStatus.DEAD
                    ended = True
                elif character.rule_system == RuleSystem.COC7_LITE and character.san <= 0:
                    ended = True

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
                    )
                    auto_limit_hit = self._is_auto_advance_paused_by_limit(group_umo)
                    auto_scheduled = self._maybe_schedule_idle_advance(group_umo)
                else:
                    self._consecutive_auto_turns.pop(group_umo, None)

                await self._storage.save_character(character)
                await self._storage.save_campaign(campaign)

                # 5. 推送新场景或结局到群聊
                scene_text = self._format_scene_broadcast(
                    campaign=campaign,
                    character=character,
                    narration=dm_narration,
                    changes=changes,
                    pov_reaction=pov_reaction,
                    is_opening=False,
                    ended=ended,
                    ending_type=state_patch.ending_type,
                    auto_scheduled=auto_scheduled,
                    auto_limit_hit=auto_limit_hit,
                )
                await self._messenger.send(group_umo, ReplyPayload(text=scene_text))

                # 6. 定期滚动摘要压缩 / 结团战报
                if ended:
                    all_turns = await self._storage.get_all_turns(int(campaign.id or 0))
                    report = await self._llm.generate_campaign_report(
                        umo=group_umo,
                        character=character,
                        campaign=campaign,
                        turns=all_turns,
                    )
                    await self._messenger.send(
                        group_umo,
                        ReplyPayload(text=f"🏁 冒险落幕 · 本局战报\n\n{report}"),
                    )
                elif (
                    campaign.turn_count > 0
                    and campaign.turn_count % self._config.summary_interval_turns == 0
                ):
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
                logger.exception("跑团回合结算发生异常，自动恢复等待态: %s", exc)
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
                            f"⚠️ 守秘人信号受到未知干扰（{type(exc).__name__}: {exc}），本回合尚未生效。\n"
                            f"{hint}"
                        )
                    ),
                )

    def _format_scene_broadcast(
        self,
        *,
        campaign: CampaignState,
        character: CharacterSheet,
        narration: str,
        changes: list[str],
        pov_reaction: str = "",
        adaptation_note: str = "",
        is_opening: bool = False,
        ended: bool = False,
        ending_type: str = "",
        auto_scheduled: bool = False,
        auto_limit_hit: bool = False,
    ) -> str:
        ws = campaign.world_state
        header = (
            f"🎬 【开团序幕】《{campaign.title}》"
            if is_opening
            else f"🎭 【第 {campaign.turn_count} 回合】《{campaign.title}》"
        )
        lines = [
            header,
            f"📍 {ws.scene_location}  ｜  🕒 {ws.time_label}  ｜  场景：{ws.scene_title}",
        ]
        if is_opening and adaptation_note:
            persona_tag = f"（关联人格：{character.persona_name}）" if character.persona_name else ""
            lines.append(f"✨ 主角入戏微调{persona_tag}：{adaptation_note}")
        lines.extend(["─" * 24, narration.strip(), "─" * 24])
        if changes:
            lines.append("📊 本回合变动：" + " ｜ ".join(changes))

        if character.rule_system == RuleSystem.COC7_LITE:
            status_bar = (
                f"👤 {character.name}｜❤️ HP {character.hp}/{character.hp_max}"
                f"｜🧠 SAN {character.san}/{character.san_max}｜✨ MP {character.mp}/{character.mp_max}"
            )
        elif character.rule_system == RuleSystem.DND5E_LITE:
            status_bar = (
                f"👤 {character.name}｜❤️ HP {character.hp}/{character.hp_max}"
                f"｜🛡️ AC {character.ac}｜✨ MP {character.mp}/{character.mp_max}"
            )
        else:
            status_bar = (
                f"👤 {character.name}｜❤️ 体力 {character.hp}/{character.hp_max}"
                f"｜🧠 精神 {character.san}/{character.san_max}"
            )
        if character.conditions:
            status_bar += f"｜⚠️ {','.join(character.conditions)}"
        lines.append(status_bar)

        if ended:
            tag = f"（{ending_type}）" if ending_type else ""
            lines.append(f"\n🏁 剧终{tag}！稍后将奉上本局精彩战报。")
            return "\n".join(lines)

        if pov_reaction:
            lines.append(f"\n💭 {character.name}心里嘀咕：「{pov_reaction}」")

        if ws.suggested_actions:
            title_prefix = (
                f"🧭 {character.name}盘算的预设行动："
                if self._config.pov_mode == "dual_llm"
                else "🧭 可选行动参考："
            )
            lines.append(f"\n{title_prefix}")
            for idx, opt in enumerate(ws.suggested_actions, start=1):
                lines.append(f"  {idx}. {opt}")

        if auto_limit_hit:
            lines.append(
                f"\n💤 {character.name}已连续自主行动 {self._config.max_consecutive_auto_turns} 回合，"
                "先原地喘口气等你回来！随时发送 `/w 1~3`、`/w <自定义干预>` 或 `@我` 即可接管并恢复实况自动推进。"
            )
        elif auto_scheduled:
            lines.append(
                f"\n💬 回复 `/w 1~3` 选择预设，或 `/w <自定义指令>` / `@我` 随时干预（首条低语后 {self._config.whisper_collect_seconds} 秒结算）；"
                f"\n⏱️ 若 {self._config.idle_auto_advance_seconds} 秒内无人干预，{character.name}将自主择一推进！"
            )
        else:
            lines.append(
                f"\n💬 回复 `/w 1~3` 选择预设，或 `/w <自定义指令>` / `@我` 传递脑内低语！"
                f"首条低语后 {self._config.whisper_collect_seconds} 秒结算。"
            )
        return "\n".join(lines)
