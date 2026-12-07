"""编排器队友与小队管理模块：群友队友车卡、改名、入队/离队、阵容查询与锁队。"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from ..core.abilities import (
    ensure_character_abilities,
    format_abilities_sheet_text,
    rule_supports_abilities,
)
from ..core.models import (
    CampaignPhase,
    CharacterRole,
    CharacterSheet,
    CharacterStatus,
    PartyMember,
    PartyMemberStatus,
    RuleSystem,
    ScenarioDefinition,
)
from ..core.rules import (
    allocate_dnd_stat_points,
    dnd_level_progress_text,
    format_dnd_progression_text,
    generate_random_character,
    gm_short_label,
    rule_system_label,
    sanitize_custom_character,
)
from ..llm import format_llm_error
from .types import ForwardSegment, ReplyPayload

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)


class PartyMixin:
    """群友个人队友车卡、改名与小队队列管理能力。"""

    async def _resolve_companion_context(
        self, group_umo: str
    ) -> tuple[RuleSystem, str, str, str, ScenarioDefinition | None] | None:
        """确定群友车队友卡所绑定的本局规则、模组背景与模组定义（活跃团 > 筹备选团；均无则返回 None）。"""
        campaign = await self._storage.get_active_campaign(group_umo)
        if campaign is not None:
            sc = self._resolve_scenario_definition(title=campaign.title)
            return (
                campaign.rule_system,
                campaign.title,
                sc.summary if sc else "",
                campaign.world_state.current_narration,
                sc,
            )
        prep = await self._storage.get_preparation(group_umo)
        if prep is not None:
            sc = self._resolve_scenario_definition(prep.scenario_slug, prep.title)
            return (
                prep.rule_system,
                prep.title,
                prep.summary,
                prep.opening_scene,
                sc,
            )
        return None

    async def _ensure_character_abilities_locked(
        self, group_umo: str, char: CharacterSheet
    ) -> CharacterSheet:
        """若需惰性补齐旧存档主动技能，加群锁重读后持久化，避免无锁写库冲撞事务。"""
        if not ensure_character_abilities(char) or char.id is None:
            return char
        async with self._get_lock(group_umo):
            fresh = await self._storage.get_character_by_id(int(char.id))
            if fresh is not None:
                if ensure_character_abilities(fresh):
                    await self._storage.save_character(fresh)
                return fresh
        return char

    async def _is_user_in_active_campaign_party(
        self, group_umo: str, user_id: str
    ) -> tuple[bool, str]:
        """判断指定用户是否已处于当前进行中跑团的随行小队（含候补与待离队）。"""
        campaign = await self._storage.get_active_campaign(group_umo)
        if campaign is None:
            return False, ""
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
        for m in members:
            if m.owner_user_id == user_id:
                cname = m.character.name if m.character is not None else (m.owner_name or user_id)
                return True, cname
        return False, ""

    async def _collect_party_occupied_names(
        self,
        group_umo: str,
        *,
        campaign: Any = None,
        exclude_char_id: int | None = None,
    ) -> set[str]:
        """收集当前筹备队列或活跃团中已占用的角色名（小写集合），用于入队/改名防重名。"""
        occupied_names: set[str] = set()
        if campaign is not None:
            protag = await self._storage.get_character_by_id(campaign.character_id)
            if protag is not None and protag.id != exclude_char_id:
                occupied_names.add(protag.name.strip().lower())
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
            for m in members:
                if m.character is not None and m.character.id != exclude_char_id:
                    occupied_names.add(m.character.name.strip().lower())
        else:
            for st in (CharacterStatus.ACTIVE, CharacterStatus.DRAFT):
                protag = await self._storage.get_latest_character(
                    group_umo, st, role_type=CharacterRole.PROTAGONIST
                )
                if protag is not None and protag.id != exclude_char_id:
                    occupied_names.add(protag.name.strip().lower())
            waiting = await self._storage.list_party_members(
                group_umo,
                campaign_id=None,
                statuses=(PartyMemberStatus.READY,),
                with_characters=True,
            )
            for m in waiting:
                if m.character is not None and m.character.id != exclude_char_id:
                    occupied_names.add(m.character.name.strip().lower())
        return occupied_names

    async def create_user_random_character(
        self,
        group_umo: str,
        user_id: str,
        user_name: str,
        rule_text: str = "",
        occupation_hint: str = "",
        operator_name: str = "",
        operator_id: str = "",
        is_admin: bool = True,
    ) -> ReplyPayload:
        """群友为自己（或由管理员代其他群友）按当前已选/进行中模组随机车一张队友角色卡。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")
        if (
            self._config.restrict_sensitive_commands
            and not is_admin
            and operator_id
            and operator_id != user_id
        ):
            return ReplyPayload(text="⚠️ 为防篡改他人角色卡，仅本人或管理员可代其他群友车卡。")

        async with self._get_lock(group_umo):
            in_party, cur_name = await self._is_user_in_active_campaign_party(group_umo, user_id)
            if in_party:
                return ReplyPayload(
                    text=(
                        f"⚠️ [{user_name}] 的队友【{cur_name}】正在本局冒险小队中，不可中途重车覆盖！\n"
                        "如需调整外貌或姓名请使用 `/trpg 队友卡 微调` 或 `/trpg 队友卡 改名`；"
                        "如需彻底换角请先 `/trpg 离队` 待体面退场后再重车。"
                    )
                )
            ctx = await self._resolve_companion_context(group_umo)
            if ctx is None:
                return ReplyPayload(
                    text=(
                        "⚠️ 当前尚未选定本局模组，请先发 `/trpg 选团 <模组名或主题>`（例如 `/trpg 选团 星夜庭`），"
                        "锁定规则后再车队友卡！"
                    )
                )
            rule_system, scenario_title, scenario_summary, opening_scene, scenario = ctx
            sheet = generate_random_character(
                group_umo=group_umo,
                rule_system=rule_system,
                name_hint=user_name[:12] if user_name else "",
                occupation_hint=occupation_hint,
                scenario=scenario,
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
                    era_style=scenario.era_style if scenario else "",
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

            await self._storage.archive_characters_by_status(
                group_umo,
                CharacterStatus.ACTIVE,
                role_type=CharacterRole.COMPANION,
                owner_user_id=user_id,
            )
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
            await self.auto_prune_archived_characters(group_umo)

            img = await asyncio.to_thread(self._render_card_if_enabled, sheet)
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
        operator_id: str = "",
        is_admin: bool = True,
    ) -> ReplyPayload:
        """群友为自己（或由管理员代其他群友）按当前已选/进行中模组通过自然语言定制队友角色卡。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")
        if (
            self._config.restrict_sensitive_commands
            and not is_admin
            and operator_id
            and operator_id != user_id
        ):
            return ReplyPayload(text="⚠️ 为防篡改他人角色卡，仅本人或管理员可代其他群友定制队友卡。")
        if not description.strip():
            return ReplyPayload(
                text="请附上队友设定，例如：`/trpg 队友卡 [@群友] 定制 扛着大盾的社恐矮人牧师，特别会急救`"
            )

        async with self._get_lock(group_umo):
            in_party, cur_name = await self._is_user_in_active_campaign_party(group_umo, user_id)
            if in_party:
                return ReplyPayload(
                    text=(
                        f"⚠️ [{user_name}] 的队友【{cur_name}】正在本局冒险小队中，不可中途重车覆盖！\n"
                        "如需调整外貌或姓名请使用 `/trpg 队友卡 微调` 或 `/trpg 队友卡 改名`；"
                        "如需彻底换角请先 `/trpg 离队` 待体面退场后再重车。"
                    )
                )
            ctx = await self._resolve_companion_context(group_umo)
            if ctx is None:
                return ReplyPayload(
                    text=(
                        "⚠️ 当前尚未选定本局模组，请先发 `/trpg 选团 <模组名或主题>`（例如 `/trpg 选团 星夜庭`），"
                        "锁定规则后再定制队友卡！"
                    )
                )
            rule_system, scenario_title, scenario_summary, opening_scene, scenario = ctx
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
                    era_style=scenario.era_style if scenario else "",
                    recommended_occupations=(
                        [t.name for t in scenario.occupations]
                        if scenario and scenario.occupations
                        else None
                    ),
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
                scenario=scenario,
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
            await self.auto_prune_archived_characters(group_umo)

            img = await asyncio.to_thread(self._render_card_if_enabled, sheet)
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
        char = await self._ensure_character_abilities_locked(group_umo, char)
        img = await asyncio.to_thread(self._render_card_if_enabled, char)
        header = f"📜 [{user_name}] 的队友档案：{self._format_short_member_bar(char)}"
        return self._build_card_payload(header, char, img)

    async def get_abilities_payload(
        self,
        group_umo: str,
        *,
        requester_user_id: str,
        target_user_id: str,
        target_user_name: str,
        target_query: str = "",
        explicit_target: bool = False,
    ) -> ReplyPayload:
        """查看主角或指定群友队友的职业招牌主动技能栏与高阶觉醒进度。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="ℹ️ 本群尚未绑定跑团，发送 `/trpg 绑定` 即可启用。")

        campaign = await self._storage.get_active_campaign(group_umo)
        protag: CharacterSheet | None = None
        if campaign is not None:
            protag = await self._storage.get_character_by_id(campaign.character_id)
        if protag is None:
            protag = await self._storage.get_latest_character(
                group_umo, CharacterStatus.ACTIVE, role_type=CharacterRole.PROTAGONIST
            ) or await self._storage.get_latest_character(
                group_umo, CharacterStatus.DRAFT, role_type=CharacterRole.PROTAGONIST
            )

        q = target_query.strip()
        # 1) 显式 @ 了某位群友：查看其队友技能栏
        if explicit_target:
            comp = await self._storage.get_latest_character(
                group_umo,
                CharacterStatus.ACTIVE,
                role_type=CharacterRole.COMPANION,
                owner_user_id=target_user_id,
            )
            if comp is None:
                return ReplyPayload(
                    text=f"ℹ️ [{target_user_name}] 当前尚未拥有活跃队友角色卡，无法查看主动技能栏。"
                )
            comp = await self._ensure_character_abilities_locked(group_umo, comp)
            sender_lbl = (
                f"⚡ 技能栏 · {comp.name}"
                if rule_supports_abilities(comp.rule_system)
                else f"🎲 自由特质 · {comp.name}"
            )
            return ReplyPayload(
                segments=[
                    ForwardSegment(
                        sender=sender_lbl,
                        text=format_abilities_sheet_text(comp),
                    )
                ]
            )

        # 2) 按关键字指定查看主角或某位角色名
        if q in ("主角", "protag", "bot", "主卡"):
            if protag is None:
                return ReplyPayload(
                    text="ℹ️ 本群尚无主角角色卡，请先 `/trpg 选团` 并 `/trpg 车卡 随机`。"
                )
            protag = await self._ensure_character_abilities_locked(group_umo, protag)
            sender_lbl = (
                f"⚡ 主角技能栏 · {protag.name}"
                if rule_supports_abilities(protag.rule_system)
                else f"🎲 主角自由特质 · {protag.name}"
            )
            return ReplyPayload(
                segments=[
                    ForwardSegment(
                        sender=sender_lbl,
                        text=format_abilities_sheet_text(protag),
                    )
                ]
            )

        if q and campaign is not None:
            party_members = await self._storage.list_party_members(
                group_umo,
                campaign_id=int(campaign.id or 0),
                statuses=(PartyMemberStatus.ACTIVE, PartyMemberStatus.PENDING_JOIN),
                with_characters=True,
            )
            matched = next(
                (
                    m.character
                    for m in party_members
                    if m.character is not None
                    and (q == m.character.name or q in m.character.name or q == m.owner_name)
                ),
                None,
            )
            if matched is not None:
                matched = await self._ensure_character_abilities_locked(group_umo, matched)
                sender_lbl = (
                    f"⚡ 技能栏 · {matched.name}"
                    if rule_supports_abilities(matched.rule_system)
                    else f"🎲 自由特质 · {matched.name}"
                )
                return ReplyPayload(
                    segments=[
                        ForwardSegment(
                            sender=sender_lbl,
                            text=format_abilities_sheet_text(matched),
                        )
                    ]
                )

        # 3) 默认：展示请求者自己的队友卡（若有）以及本局主角的技能栏
        self_comp = await self._storage.get_latest_character(
            group_umo,
            CharacterStatus.ACTIVE,
            role_type=CharacterRole.COMPANION,
            owner_user_id=requester_user_id,
        )
        segments: list[ForwardSegment] = []
        if self_comp is not None:
            self_comp = await self._ensure_character_abilities_locked(group_umo, self_comp)
            sender_lbl = (
                f"⚡ 我的队友技能栏 · {self_comp.name}"
                if rule_supports_abilities(self_comp.rule_system)
                else f"🎲 我的队友特质 · {self_comp.name}"
            )
            segments.append(
                ForwardSegment(
                    sender=sender_lbl,
                    text=format_abilities_sheet_text(self_comp),
                )
            )
        if protag is not None:
            protag = await self._ensure_character_abilities_locked(group_umo, protag)
            sender_lbl = (
                f"👑 主角技能栏 · {protag.name}"
                if rule_supports_abilities(protag.rule_system)
                else f"🎲 主角自由特质 · {protag.name}"
            )
            segments.append(
                ForwardSegment(
                    sender=sender_lbl,
                    text=format_abilities_sheet_text(protag),
                )
            )
        if not segments:
            return ReplyPayload(
                text="ℹ️ 本群尚未创建角色卡。先发 `/trpg 选团 <模组名>` → `/trpg 车卡 随机` 即可自动解锁职业招牌技能！"
            )
        return ReplyPayload(segments=segments)

    async def rename_user_character(
        self,
        group_umo: str,
        user_id: str,
        user_name: str,
        new_name: str,
        operator_name: str = "",
        operator_id: str = "",
        is_admin: bool = True,
    ) -> ReplyPayload:
        """为群友的队友卡单独改名（不修改主角名，保留全部属性、队伍绑定与立绘）。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")
        if (
            self._config.restrict_sensitive_commands
            and not is_admin
            and operator_id
            and operator_id != user_id
        ):
            return ReplyPayload(text="⚠️ 为防篡改他人角色卡，仅本人或管理员可修改他人队友名。")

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
                    text=f"⏳ 当前回合正在 {gm_short_label(campaign.rule_system)} 结算中，请等本回合结算完成后再改名。"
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

            # 若处于活跃战斗中，同步更新先攻表里的角色名，避免面板显示旧名及下轮重掷先攻
            if (
                campaign is not None
                and campaign.world_state.combat is not None
                and campaign.world_state.combat.active
            ):
                combat_updated = False
                for entry in campaign.world_state.combat.initiative_order:
                    if entry.get("side") == "ally" and entry.get("name") == old_name:
                        entry["name"] = cleaned_name
                        combat_updated = True
                if combat_updated:
                    await self._storage.save_campaign(campaign)

            # 若该玩家在本回合 COLLECTING 阶段已有待结算队友发言，顺手同步新角色名
            pending_bucket = self._pending_whispers.get(group_umo)
            if pending_bucket and user_id in pending_bucket:
                w = pending_bucket[user_id]
                if w.is_companion:
                    w.character_name = cleaned_name
            self._progress_brief_cache.pop(group_umo, None)

            img = await asyncio.to_thread(self._render_card_if_enabled, char)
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

    async def tweak_user_character(
        self,
        group_umo: str,
        user_id: str,
        user_name: str,
        instruction: str,
        operator_name: str = "",
        operator_id: str = "",
        is_admin: bool = True,
    ) -> ReplyPayload:
        """微调群友队友卡的外貌装扮、性格细节或背景设定（不改动属性、技能、名字与立绘）。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")
        if (
            self._config.restrict_sensitive_commands
            and not is_admin
            and operator_id
            and operator_id != user_id
        ):
            return ReplyPayload(text="⚠️ 为防篡改他人角色卡，仅本人或管理员可微调他人队友卡。")
        cleaned_inst = instruction.strip()
        if not cleaned_inst:
            return ReplyPayload(
                text="请附上微调描述，例如：`/trpg 队友卡 [@群友] 微调 换上雪地狼皮大衣，腰间多挂一盏铜提灯`"
            )

        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            if campaign is not None and campaign.phase == CampaignPhase.RESOLVING:
                return ReplyPayload(
                    text=f"⏳ 当前回合正在 {gm_short_label(campaign.rule_system)} 结算中，请等本回合结算完成后再微调队友卡。"
                )

            char: CharacterSheet | None = None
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
                        f"⚠️ [{user_name}] 还没有队友卡，无法微调。\n"
                        "请先发送 `/trpg 队友卡 [@TA] 随机` 或 `/trpg 队友卡 [@TA] 定制 <设定描述>` 车卡。"
                    )
                )

            ctx = await self._resolve_companion_context(group_umo)
            scenario_title = ctx[1] if ctx else "自由冒险"
            scenario_summary = ctx[2] if ctx else ""
            tweak_sc = ctx[4] if ctx else None

            try:
                adapted = await self._llm.adapt_character_to_scenario(
                    umo=group_umo,
                    character=char,
                    scenario_title=scenario_title,
                    scenario_summary=scenario_summary,
                    user_instruction=cleaned_inst,
                    era_style=tweak_sc.era_style if tweak_sc else "",
                    is_companion=True,
                )
                if not adapted:
                    raise ValueError("模型未返回有效微调 JSON")
            except Exception as exc:
                err_desc = format_llm_error(exc)
                logger.warning("队友卡微调 LLM 调用失败（%s）", err_desc)
                return ReplyPayload(
                    text=f"⚠️ 队友卡微调失败：{err_desc}\n当前队友卡未改动，请稍后重试。"
                )

            # 开团进行中仅允许外观/背景润色，禁止中途改职业或无限刷入 bonus_item
            if campaign is None and adapted.get("occupation"):
                char.occupation = str(adapted["occupation"]).strip()[:20]
            if adapted.get("appearance"):
                char.appearance = str(adapted["appearance"]).strip()[:180]
            if adapted.get("background"):
                char.background = str(adapted["background"]).strip()[:240]
            if campaign is None:
                bonus_item = str(adapted.get("bonus_item", "")).strip()[:24]
                if bonus_item and bonus_item not in char.inventory and len(char.inventory) < 16:
                    char.inventory.append(bonus_item)
            note = str(adapted.get("adaptation_note", "")).strip()[:100]

            char = await self._storage.save_character(char)
            self._progress_brief_cache.pop(group_umo, None)
            img = await asyncio.to_thread(self._render_card_if_enabled, char)
            is_proxy = bool(operator_name and operator_name != (char.owner_name or user_name))
            who_prefix = (
                f"[{operator_name}] 已帮 [{char.owner_name or user_name}] 微调队友【{char.name}】"
                if is_proxy
                else f"已完成队友【{char.name}】设定微调"
            )
            note_line = f"\n调整摘要：{note}" if note else ""
            header = f"🎨 {who_prefix}（{char.occupation}）！{note_line}"
            return self._build_card_payload(header, char, img)

    async def join_party(
        self,
        group_umo: str,
        user_id: str,
        user_name: str,
        operator_name: str = "",
        operator_id: str = "",
        is_admin: bool = True,
    ) -> ReplyPayload:
        """群友携个人卡（或由管理员代为拉入）加入当前小队。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="⚠️ 本群尚未绑定跑团，请先由管理员发送 `/trpg 绑定`。")
        if (
            self._config.restrict_sensitive_commands
            and not is_admin
            and operator_id
            and operator_id != user_id
        ):
            return ReplyPayload(text="⚠️ 为防未经同意代拉入队，仅本人或管理员可代其他群友执行 `/trpg 入队`。")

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

                occupied_names = await self._collect_party_occupied_names(
                    group_umo, campaign=None, exclude_char_id=char.id
                )
                if char.name.strip().lower() in occupied_names:
                    return ReplyPayload(
                        text=(
                            f"⚠️ 队内已存在名为【{char.name}】的角色（含主角或已集结队友）。\n"
                            "为避免战斗先攻表与状态补丁串台，请先发 `/trpg 队友卡 改名 <新名字>` 后再入队。"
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
                at_hint = (
                    " 或 `@我`" if self._config.whisper_capture_mode == "command_and_at" else ""
                )
                return ReplyPayload(
                    text=(
                        "🔒 管理员已锁定本局小队，暂不开放中途入队。\n"
                        f"你依然可以通过 `/w <建议>`{at_hint} 作为脑内低语参谋团指挥主角！"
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
            effective_max = min(campaign.max_players, self._config.max_party_size)
            occupied = sum(
                1
                for m in current_members
                if m.status in (PartyMemberStatus.ACTIVE, PartyMemberStatus.PENDING_JOIN)
            )
            for m in current_members:
                if m.owner_user_id == user_id:
                    if m.status == PartyMemberStatus.PENDING_LEAVE:
                        if 1 + occupied >= effective_max:
                            return ReplyPayload(
                                text=(
                                    f"⚠️ 小队名额已被新候补占满（当前 {1 + occupied}/{effective_max} 人），"
                                    "无法撤销本次离队申请。"
                                )
                            )
                        m.status = PartyMemberStatus.ACTIVE
                        await self._storage.save_party_member(m)
                        return ReplyPayload(
                            text=f"🤝 已取消离队申请，【{char.name}】继续留在小队中同行！"
                        )
                    st = "已在队同行" if m.status == PartyMemberStatus.ACTIVE else "已登记候补，将在下一回合剧情合流"
                    return ReplyPayload(text=f"ℹ️ [{user_name}] 的队友【{char.name}】{st}。")

            if 1 + occupied >= effective_max:
                return ReplyPayload(
                    text=(
                        f"⚠️ 本局小队人数已满（当前 {1 + occupied}/{effective_max} 人，受本模组与全局上限限制）。\n"
                        "你依然可以随时发 `/w <建议>` 作为脑内低语参谋团左右主角命运！"
                    )
                )

            occupied_names = await self._collect_party_occupied_names(
                group_umo, campaign=campaign, exclude_char_id=char.id
            )
            if char.name.strip().lower() in occupied_names:
                return ReplyPayload(
                    text=(
                        f"⚠️ 队内已存在名为【{char.name}】的角色（含主角或队友）。\n"
                        "为避免战斗先攻表与状态补丁串台，请先发 `/trpg 队友卡 改名 <新名字>` 后再入队。"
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
                    f"下一回合结算时，{gm_short_label(campaign.rule_system)} 会结合当前环境安排自然合理的剧情合流切入点，随后本人发 `/w` 即可亲自驱动该队友行动，没空时也会由 AI 自动托管协同！{p_tip}"
                )
            )

    async def leave_party(
        self,
        group_umo: str,
        user_id: str,
        user_name: str,
        *,
        operator_name: str = "",
        operator_id: str = "",
        is_admin: bool = True,
        target_query: str = "",
    ) -> ReplyPayload:
        """群友退出当前小队（开团前直接移出；开团中登记下回合体面退场；移出他人需管理员权限）。"""
        query = target_query.strip().lstrip("@")

        def _check_proxy_permission(member_owner_id: str) -> ReplyPayload | None:
            if (
                self._config.restrict_sensitive_commands
                and not is_admin
                and operator_id
                and member_owner_id
                and operator_id != member_owner_id
            ):
                return ReplyPayload(
                    text="⚠️ 为防大群误踢队友，仅本人或管理员可将其他群友的队友移出小队。"
                )
            return None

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
                    denied = _check_proxy_permission(matched.owner_user_id)
                    if denied is not None:
                        return denied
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
                denied = _check_proxy_permission(matched.owner_user_id)
                if denied is not None:
                    return denied
                cname = matched.character.name if matched.character else matched.owner_name
                if matched.status == PartyMemberStatus.PENDING_JOIN:
                    matched.status = PartyMemberStatus.LEFT
                    await self._storage.save_party_member(matched)
                    return ReplyPayload(text=f"👋 已取消【{cname}】的中途入队候补。")
                matched.status = PartyMemberStatus.PENDING_LEAVE
                await self._storage.save_party_member(matched)
                return ReplyPayload(
                    text=f"👋 已登记【{cname}】离队，下一回合 {gm_short_label(campaign.rule_system)} 会安排 TA 留守或撤离体面退场。"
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
                f"{char.name}({dnd_level_progress_text(char)} · {char.occupation})"
                f"｜❤️ HP {char.hp}/{char.hp_max}"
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

    async def allocate_stat_points_payload(
        self,
        group_umo: str,
        *,
        requester_user_id: str,
        target_user_id: str,
        target_user_name: str,
        args_text: str = "",
        explicit_target: bool = False,
        is_admin: bool = False,
    ) -> ReplyPayload:
        """查看 D&D 5e 等级/XP 成长面板（升级属性点已自动按职业主属性分配，并自动结算历史遗留点数）。"""
        if not await self._storage.is_group_bound(group_umo):
            return ReplyPayload(text="ℹ️ 本群尚未绑定跑团，发送 `/trpg 绑定` 即可启用。")

        async with self._get_lock(group_umo):
            campaign = await self._storage.get_active_campaign(group_umo)
            protag: CharacterSheet | None = None
            if campaign is not None:
                protag = await self._storage.get_character_by_id(campaign.character_id)
            if protag is None:
                protag = await self._storage.get_latest_character(
                    group_umo, CharacterStatus.ACTIVE, role_type=CharacterRole.PROTAGONIST
                ) or await self._storage.get_latest_character(
                    group_umo, CharacterStatus.DRAFT, role_type=CharacterRole.PROTAGONIST
                )

            raw_args = args_text.strip()
            target_char: CharacterSheet | None = None

            # 1) 显式 @ 了群友：定位其队友卡
            if explicit_target:
                target_char = await self._storage.get_latest_character(
                    group_umo,
                    CharacterStatus.ACTIVE,
                    role_type=CharacterRole.COMPANION,
                    owner_user_id=target_user_id,
                )
                if target_char is None:
                    return ReplyPayload(
                        text=f"ℹ️ [{target_user_name}] 当前尚未拥有活跃队友角色卡。"
                    )
            else:
                # 2) 检查首词是否显式指定查询主角（例如 `/trpg 等级 主角`）
                parts = raw_args.split(maxsplit=1) if raw_args else []
                first_tok = parts[0].lower() if parts else ""
                if first_tok in ("主角", "protag", "bot", "主卡"):
                    target_char = protag
                else:
                    # 默认优先定位发言者自己的活跃队友卡，无队友卡则回退到主角卡
                    own_comp = await self._storage.get_latest_character(
                        group_umo,
                        CharacterStatus.ACTIVE,
                        role_type=CharacterRole.COMPANION,
                        owner_user_id=requester_user_id,
                    )
                    target_char = own_comp if own_comp is not None else protag

            if target_char is None:
                return ReplyPayload(
                    text="ℹ️ 本群尚未创建角色卡，请先 `/trpg 选团` 并完成车卡。"
                )
            if target_char.rule_system != RuleSystem.DND5E_LITE:
                return ReplyPayload(
                    text=(
                        f"ℹ️ 当前角色【{target_char.name}】采用「{rule_system_label(target_char.rule_system)}」，"
                        "不适用 D&D 5e XP 升级规则（COC/通用规则通过检定印记与长休结算成长）。"
                    )
                )

            # 若历史存档遗留有未分配属性点，自动按职业优先级顺手结算并持久化
            settled_notes: list[str] = []
            if target_char.unspent_stat_points > 0:
                asi_ok, auto_notes, _ = allocate_dnd_stat_points(target_char, auto=True)
                if asi_ok and auto_notes:
                    await self._storage.save_character(target_char)
                    settled_notes = auto_notes

            panel_text = format_dnd_progression_text(target_char)
            extra_heads: list[str] = []
            if settled_notes:
                extra_heads.append(
                    "✨ 已自动结算历史遗留属性点：\n"
                    + "\n".join(f"• {n}" for n in settled_notes)
                )
            elif raw_args and raw_args.split(maxsplit=1)[0].lower() not in (
                "主角",
                "protag",
                "bot",
                "主卡",
            ):
                extra_heads.append(
                    "ℹ️ D&D 5e 升级获得的属性提升（ASI）已改为自动按职业主属性优先级分配，无需手动加点。"
                )
            if extra_heads:
                panel_text = "\n\n".join(extra_heads) + "\n\n" + panel_text
            return ReplyPayload(
                segments=[
                    ForwardSegment(
                        sender=f"⭐ 等级成长 · {target_char.name}",
                        text=panel_text,
                    )
                ]
            )
