"""编排器选团与主角车卡模块：模组浏览、筹备选团、人格继承、随机/定制/向导车卡与微调。"""

from __future__ import annotations

import asyncio
import logging

from ..core.abilities import ensure_character_abilities
from ..core.models import (
    BotPersonaProfile,
    CampaignPhase,
    CampaignPreparation,
    CharacterSheet,
    CharacterStatus,
    CreationWizardState,
    RuleSystem,
    ScenarioDefinition,
)
from ..core.rules import (
    generate_random_character,
    gm_short_label,
    parse_rule_system,
    rule_system_label,
    sanitize_custom_character,
)
from ..llm import format_llm_error
from .types import ForwardSegment, ReplyPayload

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)


CANCEL_PREP_KEYWORDS: frozenset[str] = frozenset(
    {"取消", "清空", "退出", "cancel", "clear", "reset"}
)


class CreationMixin:
    """模组目录、选团筹备、主角车卡与人格世界观本地化能力。"""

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

    def _resolve_scenario_definition(
        self,
        scenario_slug: str = "",
        title: str = "",
    ) -> ScenarioDefinition | None:
        """按模组 slug 或标题解析对应的本地 YAML 模组定义（即兴主题返回 None）。"""
        if scenario_slug.strip():
            found = self._scenarios.find_scenario(scenario_slug)
            if found is not None:
                return found
        if title.strip():
            return self._scenarios.find_scenario(title)
        return None

    async def _apply_persona_profile(
        self,
        *,
        group_umo: str,
        sheet: CharacterSheet,
        persona: BotPersonaProfile,
        occupation_hint: str = "",
        prep: CampaignPreparation | None = None,
        scenario: ScenarioDefinition | None = None,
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
                era_style=scenario.era_style if scenario else "",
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
        era_style: str = "",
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
                era_style=era_style,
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

    def list_scenarios_payload(self) -> ReplyPayload:
        """列出所有可用的内置与自定义模组（按模组分段防刷屏）。"""
        scenarios = self._scenarios.list_scenarios()
        if not scenarios:
            return ReplyPayload(
                segments=[
                    ForwardSegment(
                        sender="📚 模组库",
                        text="当前暂无本地模组。你可以直接发 `/trpg 选团 <任意主题>` 由主持人（KP/DM）筹备即兴剧本！",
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
                        f"名称：《{sc.title}》\n"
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

    async def auto_prune_archived_characters(
        self, group_umo: str | None = None
    ) -> tuple[int, int]:
        """按配置上限自动修剪超额的未参团归档废卡并同步回收关联图片文件。"""
        limit = int(getattr(self._config, "max_archived_characters", 30) or 0)
        if limit <= 0:
            return 0, 0
        pruned = await self._storage.prune_archived_characters(
            group_umo,
            total_limit=limit,
        )
        removed_files = self._remove_character_media_files(pruned)
        return len(pruned), removed_files

    async def _discard_unreferenced_drafts(self, group_umo: str) -> int:
        """清理群内未确认的草稿角色卡及其关联图片，避免重投/换团草稿污染档案馆。"""
        removed = await self._storage.delete_unreferenced_characters_by_status(
            group_umo,
            CharacterStatus.DRAFT,
            role_type=None,
        )
        self._remove_character_media_files(removed)
        return len(removed)

    async def _archive_session_characters(self, group_umo: str) -> int:
        """按【一团一卡】归档当前群内全部已确认活跃角色卡、清理未确认草稿并清空待集结队列与筹备记录。"""
        await self._discard_unreferenced_drafts(group_umo)
        archived_count = await self._storage.archive_all_active_characters(group_umo)
        await self._storage.clear_waiting_party(group_umo)
        await self._storage.delete_preparation(group_umo)
        self._wizards.pop(group_umo, None)
        await self.auto_prune_archived_characters(group_umo)
        return archived_count

    async def select_scenario(
        self,
        group_umo: str,
        topic: str = "",
        *,
        is_admin: bool = True,
    ) -> ReplyPayload:
        """选定本局要游玩的模组或自定义主题并进入筹备态（先选团，再车卡）。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")

        raw = topic.strip()
        if raw.lower() in CANCEL_PREP_KEYWORDS:
            if self._config.restrict_sensitive_commands and not is_admin:
                return ReplyPayload(text="⚠️ 为防误触清空筹备，仅管理员可执行 `/trpg 选团 取消`。")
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
                    existing_sc = self._resolve_scenario_definition(
                        existing_prep.scenario_slug, existing_prep.title
                    )
                    if existing_sc and existing_sc.occupations:
                        preview = " / ".join(t.name for t in existing_sc.occupations[:8])
                        suffix = (
                            f" 等共 {len(existing_sc.occupations)} 种"
                            if len(existing_sc.occupations) > 8
                            else ""
                        )
                        occ_tip = f"\n🎭 模组推荐职业：{preview}{suffix}"
                    else:
                        occ_tip = ""
                    return ReplyPayload(
                        text=(
                            f"📋 当前已选定筹备模组：《{existing_prep.title}》\n"
                            f"规则：{rule_system_label(existing_prep.rule_system)}｜推荐 {existing_prep.min_players}~{cap} 人\n"
                            f"简介：{existing_prep.summary or '自定义即兴主题'}{occ_tip}\n\n"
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
            if switched and self._config.restrict_sensitive_commands and not is_admin:
                return ReplyPayload(
                    text=(
                        f"⚠️ 当前已选定筹备模组《{existing_prep.title}》，"
                        "为防误触清空全群筹备角色卡与集结队列，仅管理员可切换更换模组。"
                    )
                )
            reset_note = ""
            if switched or existing_prep is None:
                discarded_drafts = await self._discard_unreferenced_drafts(group_umo)
                archived = await self._storage.archive_all_active_characters(group_umo)
                await self._storage.clear_waiting_party(group_umo)
                self._wizards.pop(group_umo, None)
                await self.auto_prune_archived_characters(group_umo)
                if archived > 0 and discarded_drafts > 0:
                    reset_note = (
                        f"\n🧹 已按【一团一卡】自动归档先前的 {archived} 张筹备/旧角色卡、"
                        f"清理 {discarded_drafts} 张未确认草稿并清空待集结队列，请为新模组重新车卡。"
                    )
                elif archived > 0:
                    reset_note = f"\n🧹 已按【一团一卡】自动归档先前的 {archived} 张筹备/旧角色卡并清空待集结队列，请为新模组重新车卡。"
                elif discarded_drafts > 0:
                    reset_note = f"\n🧹 已清理先前的 {discarded_drafts} 张未确认草稿卡并清空待集结队列，请为新模组重新车卡。"
            elif existing_prep is not None:
                prep.reroll_count = existing_prep.reroll_count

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

            if scenario is not None and scenario.occupations:
                preview = " / ".join(t.name for t in scenario.occupations[:8])
                suffix = (
                    f" 等共 {len(scenario.occupations)} 种"
                    if len(scenario.occupations) > 8
                    else ""
                )
                occ_tip = (
                    f"\n🎭 本模组推荐职业池：{preview}{suffix}"
                    "（随机车卡将优先从中抽取）"
                )
            else:
                occ_tip = ""
            return ReplyPayload(
                segments=[
                    ForwardSegment(
                        sender=f"📋 选团筹备 · 《{prep.title}》",
                        text=(
                            f"🎯 已选定本局模组：《{prep.title}》（{source_tag}）\n"
                            f"规则锁定：{rule_system_label(prep.rule_system)}｜推荐人数：{prep.min_players}~{prep.max_players} 人\n"
                            f"简介：{prep.summary}"
                            f"{occ_tip}"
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
            existing_active = await self._storage.get_latest_character(
                group_umo, CharacterStatus.ACTIVE
            )
            has_prior_card = existing_draft is not None or existing_active is not None
            prev_rerolls = max(
                int(prep.reroll_count),
                int(existing_draft.reroll_count) if existing_draft is not None else 0,
            )
            reroll_count = (prev_rerolls + 1) if has_prior_card else prev_rerolls
            if has_prior_card and reroll_count > self._config.max_reroll_count:
                display_card = existing_draft or existing_active
                assert display_card is not None
                img = await asyncio.to_thread(self._render_card_if_enabled, display_card)
                header = (
                    f"⚠️ 已达到最大重投次数（{self._config.max_reroll_count} 次），"
                    "保留当前角色卡！发送 `/trpg 车卡 确认` 锁定主角，或使用 `/trpg 车卡 定制 <描述>`。"
                )
                return self._build_card_payload(header, display_card, img)

            scenario = self._resolve_scenario_definition(prep.scenario_slug, prep.title)
            sheet = generate_random_character(
                group_umo=group_umo,
                rule_system=rule_system,
                occupation_hint=occupation_hint,
                reroll_count=reroll_count,
                scenario=scenario,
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
                    scenario=scenario,
                )
                if persona_error and has_prior_card:
                    # 人格提炼超时或失败时不白白消耗玩家重投机会
                    reroll_count = prev_rerolls
                    sheet.reroll_count = reroll_count
            if existing_draft is not None:
                await self._discard_unreferenced_drafts(group_umo)
            sheet = await self._storage.save_character(sheet)
            if reroll_count != prep.reroll_count:
                prep.reroll_count = reroll_count
                await self._storage.save_preparation(prep)
            img = await asyncio.to_thread(self._render_card_if_enabled, sheet)
            remain = max(0, self._config.max_reroll_count - reroll_count)
            warning_prefix = ""
            if persona_error:
                persona_label = sheet.persona_name or (persona.name if persona else "当前人格")
                warning_prefix = (
                    f"⚠️ 关联人格「{persona_label}」提炼设定失败：{persona_error}\n"
                    "本次已降级使用基础随机模板生成草稿（不消耗重投次数），"
                    f"请检查主持人（{gm_short_label(sheet.rule_system)}）模型状态或稍后重试 `/trpg 车卡 随机` / `/trpg 微调 <描述>`。\n\n"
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
            return await self._create_custom_character_locked(group_umo, description, rule_text)

    async def _create_custom_character_locked(
        self,
        group_umo: str,
        description: str,
        rule_text: str = "",
    ) -> ReplyPayload:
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

        scenario = self._resolve_scenario_definition(prep.scenario_slug, prep.title)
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
                era_style=scenario.era_style if scenario else "",
                recommended_occupations=(
                    [t.name for t in scenario.occupations]
                    if scenario and scenario.occupations
                    else None
                ),
            )
            if not raw_data:
                llm_error = "模型未返回有效 JSON 格式的角色设定"
                logger.warning("定制车卡 LLM 调用失败（%s），回退至随机规则底稿", llm_error)
        except Exception as exc:
            llm_error = format_llm_error(exc)
            logger.warning("定制车卡 LLM 调用失败（%s），回退至随机规则底稿", llm_error)
            raw_data = {}

        await self._discard_unreferenced_drafts(group_umo)
        sheet = sanitize_custom_character(
            group_umo=group_umo,
            rule_system=rule_system,
            raw_data=raw_data,
            fallback_description=description.strip(),
            scenario=scenario,
        )
        sheet.reroll_count = int(prep.reroll_count)
        if persona is not None:
            sheet.persona_name = persona.name[:30]
            sheet.persona_prompt = persona.system_prompt.strip()[:3000]
        sheet = await self._storage.save_character(sheet)
        img = await asyncio.to_thread(self._render_card_if_enabled, sheet)
        persona_tip = f"｜基于人格「{sheet.persona_name}」" if sheet.persona_name else ""
        warning_prefix = (
            f"⚠️ 定制车卡 LLM 调用失败：{llm_error}\n"
            f"已自动回退为随机规则底稿，请检查主持人（{gm_short_label(rule_system)}）模型状态或稍后重新 `/trpg 车卡 定制` / `/trpg 微调 <描述>`。\n\n"
            if llm_error
            else ""
        )
        header = (
            f"{warning_prefix}{rule_notice}"
            f"✨ 定制车卡完成（本局《{prep.title}》）：{sheet.name}（{sheet.occupation}｜{rule_system_label(sheet.rule_system)}{persona_tip}）\n"
            "数值已按规则点数上限校验。发送 `/trpg 车卡 确认` 锁定此主角，或 `/trpg 微调 <描述>` 继续微调。"
        )
        return self._build_card_payload(header, sheet, img)

    async def tweak_character(
        self,
        group_umo: str,
        instruction: str,
        *,
        is_admin: bool = True,
    ) -> ReplyPayload:
        """按群友或模组需求，手动微调当前主角（草稿或活跃）的外貌、身份或背景（保留核心数值与人格）。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")
        if not instruction.strip():
            return ReplyPayload(
                text="请提供微调说明，例如：`/trpg 微调 换上复古侦探风衣，随身带一把黄铜手电`"
            )

        async with self._get_lock(group_umo):
            active_camp = await self._storage.get_active_campaign(group_umo)
            if active_camp is not None:
                if active_camp.phase == CampaignPhase.RESOLVING:
                    return ReplyPayload(
                        text=f"⏳ 当前回合正在 {gm_short_label(active_camp.rule_system)} 结算中，请等结算完成后再微调主角设定。"
                    )
                if self._config.restrict_sensitive_commands and not is_admin:
                    return ReplyPayload(text="⚠️ 为防跑团中途篡改主角设定，开团后仅管理员可执行 `/trpg 微调`。")
                char = await self._storage.get_character_by_id(active_camp.character_id)
            else:
                char = await self._storage.get_latest_character(group_umo, CharacterStatus.DRAFT)
                if char is None:
                    char = await self._storage.get_latest_character(group_umo, CharacterStatus.ACTIVE)
            if char is None:
                return ReplyPayload(text="⚠️ 暂无可微调的角色卡，请先 `/trpg 车卡 随机`。")

            prep = await self._storage.get_preparation(group_umo) if active_camp is None else None
            tweak_sc = (
                self._resolve_scenario_definition(title=active_camp.title)
                if active_camp is not None
                else (
                    self._resolve_scenario_definition(prep.scenario_slug, prep.title)
                    if prep is not None
                    else None
                )
            )
            try:
                adapted = await self._llm.adapt_character_to_scenario(
                    umo=group_umo,
                    character=char,
                    scenario_title=(
                        active_camp.title
                        if active_camp is not None
                        else (prep.title if prep is not None else "玩家手动微调")
                    ),
                    opening_scene=instruction.strip(),
                    scenario_summary=instruction.strip(),
                    user_instruction=instruction.strip(),
                    era_style=tweak_sc.era_style if tweak_sc else "",
                )
            except Exception as exc:
                err_desc = format_llm_error(exc)
                logger.warning("主角设定手动微调 LLM 调用失败（%s）", err_desc)
                return ReplyPayload(
                    text=f"⚠️ 角色设定微调失败：{err_desc}\n原角色卡未改动，请稍后重试 `/trpg 微调 <描述>`。"
                )
            if adapted:
                # 开团进行中仅允许外貌/背景润色，禁止中途更改职业或通过微调无限刷入背包物品
                if active_camp is None and adapted.get("occupation"):
                    char.occupation = str(adapted["occupation"]).strip()[:20]
                if adapted.get("appearance"):
                    char.appearance = str(adapted["appearance"]).strip()[:180]
                if adapted.get("background"):
                    char.background = str(adapted["background"]).strip()[:240]
                note = str(adapted.get("adaptation_note", "")).strip()[:140]
                char.scenario_adaptation = note or instruction.strip()[:120]
                if active_camp is None:
                    bonus_item = str(adapted.get("bonus_item", "")).strip()[:24]
                    if bonus_item and bonus_item not in char.inventory and len(char.inventory) < 16:
                        char.inventory.append(bonus_item)
            else:
                char.scenario_adaptation = instruction.strip()[:120]

            await self._storage.save_character(char)
            self._progress_brief_cache.pop(group_umo, None)
            img = await asyncio.to_thread(self._render_card_if_enabled, char)
            header = (
                f"🎨 已完成主角设定微调：{char.name}（{char.occupation}）\n"
                f"微调备注：{char.scenario_adaptation}"
            )
            return self._build_card_payload(header, char, img)

    async def start_wizard(self, group_umo: str) -> ReplyPayload:
        """为当前已选定模组开启交互式向导车卡（自动锁定模组规则，2 步完成）。"""
        async with self._get_lock(group_umo):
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
        async with self._get_lock(group_umo):
            if self._wizards.pop(group_umo, None) is None:
                return ReplyPayload(text="ℹ️ 当前没有进行中的车卡向导。")
            return ReplyPayload(text="已退出车卡向导。")

    async def handle_wizard_answer(self, group_umo: str, answer: str) -> ReplyPayload:
        """推进交互式向导车卡的下一步。"""
        ans = answer.strip()
        if not ans:
            return ReplyPayload(text="请在 `/trpg 车卡 答` 后输入你的回答。")

        async with self._get_lock(group_umo):
            wiz = self._wizards.get(group_umo)
            if wiz is None:
                return ReplyPayload(text="ℹ️ 当前未开启车卡向导，发送 `/trpg 车卡 向导` 开始。")

            if wiz.step == 2:
                if ans in ("继承", "默认", "人格"):
                    persona = await self._resolve_persona(group_umo)
                    wiz.name = persona.name[:20] if persona else ""
                    wiz.occupation = ""
                    wiz.personality = ""
                    wiz.inherit_persona = True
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
                wiz.inherit_persona = False
                wiz.step = 3
                return ReplyPayload(
                    text=(
                        f"✅ 已记录主角：{wiz.name}（{wiz.occupation}｜{wiz.personality}）\n"
                        "第 2 步：请发 `/trpg 车卡 答 <背景与擅长方向>`（或填 `自动` 由引擎生成），完成最终建卡！"
                    )
                )

            # Step 3: 校验筹备态后再消费向导状态，避免失败丢进度
            prep, err_payload = await self._require_preparation_for_protagonist(group_umo)
            if err_payload is not None or prep is None:
                return err_payload or ReplyPayload(text="⚠️ 请先 `/trpg 选团 <模组名或主题>`。")

            self._wizards.pop(group_umo, None)
            if ans in ("自动", "跳过", "skip"):
                scenario = self._resolve_scenario_definition(prep.scenario_slug, prep.title)
                sheet = generate_random_character(
                    group_umo=group_umo,
                    rule_system=prep.rule_system,
                    name_hint=wiz.name,
                    occupation_hint=wiz.occupation,
                    reroll_count=int(prep.reroll_count),
                    scenario=scenario,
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
                        scenario=scenario,
                    )
                    if wiz.name and not wiz.inherit_persona:
                        sheet.name = wiz.name
                if wiz.personality:
                    sheet.personality = wiz.personality
                await self._discard_unreferenced_drafts(group_umo)
                sheet = await self._storage.save_character(sheet)
                img = await asyncio.to_thread(self._render_card_if_enabled, sheet)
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
            return await self._create_custom_character_locked(group_umo, desc, wiz.rule_system.value)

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
            await self.auto_prune_archived_characters(group_umo)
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
        if ensure_character_abilities(char) and char.id is not None:
            async with self._get_lock(group_umo):
                fresh = await self._storage.get_character_by_id(int(char.id))
                if fresh is not None:
                    if ensure_character_abilities(fresh):
                        await self._storage.save_character(fresh)
                    char = fresh
        img = await asyncio.to_thread(self._render_card_if_enabled, char)
        header = f"📜 当前主角档案：{self._format_short_member_bar(char)}"
        return self._build_card_payload(header, char, img)
