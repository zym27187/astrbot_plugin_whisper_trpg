"""GPT 生图接入层、偏日系立绘/场景 CG 提示词构造与关键节点三层判定器。"""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import aiohttp
from PIL import Image as PilImage

from ..core.models import (
    CampaignState,
    CharacterSheet,
    CheckOutcome,
    DiceResult,
    RuleSystem,
    StatePatch,
)

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)

_DATA_IMAGE_RE = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,([A-Za-z0-9+/=\s]+)")
_MD_URL_RE = re.compile(r"!\[[^\]]*\]\((https?://[^)\s]+)\)")
_HTTP_URL_RE = re.compile(r"https?://[^\s)）>]+")


class ImageBackend(Protocol):
    """抽象 GPT 生图后端，便于生产复用 AstrBot Provider 与单元测试 Mock。"""

    def is_available(self) -> bool:
        """当前是否已配置可用的生图 Provider。"""
        ...

    async def generate_image(
        self,
        *,
        prompt: str,
        reference_paths: list[str] | None = None,
    ) -> bytes | None:
        """根据文本提示词（及可选锁脸参考图）生成图片字节。"""
        ...


class AstrBotGptImageBackend:
    """复用 AstrBot 已配置的支持图片输出 LLM Provider 的生图后端。"""

    def __init__(
        self,
        context: Any,
        *,
        provider_ids: list[str] | None = None,
        timeout_seconds: int = 120,
    ) -> None:
        self._context = context
        self._provider_ids = [str(p).strip() for p in (provider_ids or []) if str(p).strip()]
        self._timeout_seconds = max(20, int(timeout_seconds))

    def is_available(self) -> bool:
        return bool(self._provider_ids)

    def _resolve_providers(self) -> list[Any]:
        providers: list[Any] = []
        for pid in self._provider_ids:
            provider = self._context.get_provider_by_id(pid)
            if provider is not None and hasattr(provider, "text_chat"):
                providers.append(provider)
            else:
                logger.warning("GPT 生图 Provider 不可用或未找到: %s", pid)
        return providers

    async def generate_image(
        self,
        *,
        prompt: str,
        reference_paths: list[str] | None = None,
    ) -> bytes | None:
        providers = self._resolve_providers()
        if not providers:
            return None

        valid_refs = [p for p in (reference_paths or []) if p and Path(p).is_file()]
        if valid_refs:
            request_prompt = (
                "请结合输入的角色参考图（严格保持各参考图角色的面部、发色、瞳色与关键外观特征），"
                "按以下要求绘制并返回一张高清图片。不要只返回文字说明。\n\n"
                f"{prompt}"
            )
        else:
            request_prompt = (
                "请严格按以下要求绘制并返回一张高清图片。不要只返回文字说明。\n\n"
                f"{prompt}"
            )

        for provider in providers:
            try:
                response = await asyncio.wait_for(
                    provider.text_chat(
                        prompt=request_prompt,
                        image_urls=valid_refs if valid_refs else None,
                    ),
                    timeout=self._timeout_seconds,
                )
                img_bytes = await self._extract_image_bytes(response)
                if img_bytes:
                    return img_bytes
                logger.warning("GPT 生图 Provider 未返回图片内容，尝试下一个备用 Provider。")
            except TimeoutError:
                logger.warning("GPT 生图调用超时（%ss），尝试下一个备用 Provider。", self._timeout_seconds)
            except Exception as exc:
                logger.warning("GPT 生图调用失败: %s", exc)
        return None

    async def _extract_image_bytes(self, response: Any) -> bytes | None:
        result_chain = getattr(response, "result_chain", None)
        components = getattr(result_chain, "chain", []) if result_chain else []
        for comp in components:
            comp_type = getattr(comp, "type", None)
            if str(comp_type).endswith("Image") or comp.__class__.__name__ == "Image":
                data = await self._component_to_bytes(comp)
                if data:
                    return data
            text = str(getattr(comp, "text", "") or "")
            if text:
                data = await self._extract_from_text(text)
                if data:
                    return data

        completion_text = str(getattr(response, "completion_text", "") or "")
        if completion_text:
            return await self._extract_from_text(completion_text)
        return None

    async def _component_to_bytes(self, comp: Any) -> bytes | None:
        source = str(getattr(comp, "url", "") or getattr(comp, "file", "") or "").strip()
        if source.startswith("base64://"):
            return _safe_b64decode(source.removeprefix("base64://"))
        if source.startswith("data:image/") and "," in source:
            return _safe_b64decode(source.split(",", 1)[1])
        if source.startswith(("http://", "https://")):
            return await _download_bytes(source)
        if source.startswith("file:///"):
            path = Path(source[8:])
            return path.read_bytes() if path.is_file() else None
        if source:
            path = Path(source)
            if path.is_file():
                return path.read_bytes()
        converter = getattr(comp, "convert_to_file_path", None)
        if callable(converter):
            try:
                local = await converter()
                if local and Path(local).is_file():
                    return Path(local).read_bytes()
            except Exception:
                return None
        return None

    async def _extract_from_text(self, text: str) -> bytes | None:
        m_data = _DATA_IMAGE_RE.search(text)
        if m_data:
            raw = _safe_b64decode(m_data.group(1))
            if raw:
                return raw
        m_md = _MD_URL_RE.search(text)
        url = m_md.group(1).strip() if m_md else None
        if not url:
            m_http = _HTTP_URL_RE.search(text)
            url = m_http.group(0).rstrip(".,，。;；:：!！?？\"'") if m_http else None
        if url:
            return await _download_bytes(url)
        return None


def _safe_b64decode(payload: str) -> bytes | None:
    cleaned = "".join(payload.split())
    try:
        return base64.b64decode(cleaned, validate=True)
    except binascii.Error:
        try:
            return base64.b64decode(cleaned)
        except Exception:
            return None


async def _download_bytes(url: str, timeout_seconds: int = 30) -> bytes | None:
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(
                url, timeout=aiohttp.ClientTimeout(total=timeout_seconds)
            ) as resp:
                if resp.status == 200:
                    return await resp.read()
    except Exception as exc:
        logger.warning("下载生图结果 URL 失败 (%s): %s", url, exc)
    return None


def save_validated_png(raw_bytes: bytes, dest_path: Path) -> Path | None:
    """校验并归一化为标准 RGB/RGBA PNG 落盘，防止损坏字节导致发图失败。"""
    try:
        with PilImage.open(io.BytesIO(raw_bytes)) as img:
            normalized = img.convert("RGB")
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            normalized.save(dest_path, format="PNG", optimize=True)
        return dest_path
    except Exception as exc:
        logger.warning("生图字节校验失败，跳过保存: %s", exc)
        return None


# ------------------------------------------------------------------
# 偏日系提示词构造器
# ------------------------------------------------------------------

_RULE_VISUAL_MOOD: dict[RuleSystem, str] = {
    RuleSystem.DND5E_LITE: "日系西幻轻小说厚涂插画风格，精致奇幻服饰与魔法光影，史诗冒险氛围",
    RuleSystem.COC7_LITE: "日系暗黑悬疑轻小说插画风格，柔和油灯与冷色调雨夜光影，神秘克苏鲁古典氛围",
    RuleSystem.FREEFORM: "日系高质感二次元轻小说厚涂插画风格，电影级光影与细腻人物神态",
}


def build_portrait_prompt(
    character: CharacterSheet,
    *,
    extra_hint: str = "",
    has_reference: bool = False,
) -> str:
    """构造偏日系角色半身立绘生图提示词。"""
    mood = _RULE_VISUAL_MOOD[character.rule_system]
    ref_rule = (
        "请严格保持参考图人物的脸型、发色、瞳色与核心气质，按下方设定重绘为精致日系半身立绘。\n"
        if has_reference
        else ""
    )
    items_text = "、".join(character.inventory[:3]) if character.inventory else "贴合身份的随身小道具"
    appearance = character.appearance or f"{character.race}{character.occupation}，神态生动有辨识度"
    extra_line = f"\n额外造型要求：{extra_hint.strip()}" if extra_hint.strip() else ""
    return (
        f"{ref_rule}"
        f"画风要求：{mood}，偏日系二次元角色立绘，半身像构图（胸像至腰部），眼神灵动有神，五官精致，服装材质、配饰与道具须严格契合当前规则世界观风格（避免混入违和的现代服饰），柔和简洁的氛围背景，画面中绝对不要出现任何文字、水印或边框。\n"
        f"角色姓名：{character.name}\n"
        f"种族与职业：{character.race} · {character.occupation}（约 {character.age} 岁）\n"
        f"外貌与着装：{appearance}\n"
        f"神态与性格：{character.personality}\n"
        f"手持或随身特征元素：{items_text}"
        f"{extra_line}"
    )


def build_scene_cg_prompt(
    *,
    campaign: CampaignState,
    character: CharacterSheet,
    companions: list[CharacterSheet],
    narration: str,
    trigger_reason: str,
    cg_hint: str = "",
    ref_labels: list[str] | None = None,
    extra_hint: str = "",
) -> str:
    """构造偏日系实况场景 CG 提示词（自动映射立绘参考图防换脸）。"""
    mood = _RULE_VISUAL_MOOD[campaign.rule_system]
    ws = campaign.world_state

    ref_section = ""
    if ref_labels:
        mapping_lines = "\n".join(
            f"- 参考图 {idx}: {label}" for idx, label in enumerate(ref_labels, start=1)
        )
        ref_section = (
            "【角色锁脸参考图对照（请严格保持对应角色的发色、瞳色、脸型与装扮一致）】\n"
            f"{mapping_lines}\n\n"
        )

    party_desc_lines = [
        f"- 主角 {character.name}（{character.race}{character.occupation}）：{character.appearance or character.personality}"
    ]
    for comp in companions[:3]:
        party_desc_lines.append(
            f"- 随行队友 {comp.name}（{comp.race}{comp.occupation}）：{comp.appearance or comp.personality}"
        )

    hint_line = f"镜头构图重点：{cg_hint.strip()}\n" if cg_hint.strip() else ""
    extra_line = f"群友指定视角补充：{extra_hint.strip()}\n" if extra_hint.strip() else ""

    return (
        f"{ref_section}"
        f"画风要求：{mood}，横屏电影感视觉小说 CG 插画，细腻日系光影与景深，富有戏剧张力，画面中严禁出现任何文字、对话框、UI 或水印。\n"
        f"剧本与高光节点：《{campaign.title}》 — {trigger_reason}\n"
        f"地点与时间：{ws.scene_location}（{ws.time_label}）｜场景：{ws.scene_title}\n"
        f"{hint_line}"
        f"{extra_line}"
        f"【在场角色外貌】\n" + "\n".join(party_desc_lines) + "\n\n"
        f"【当前剧情画面】\n{narration[:420]}"
    )


# ------------------------------------------------------------------
# 关键节点三层判定器（硬条件 + DM 提名 + 冷却与单局上限硬闸门）
# ------------------------------------------------------------------


@dataclass(frozen=True)
class KeyMomentDecision:
    """关键节点生图审批结论。"""

    should_draw: bool
    reason: str = ""
    high_priority: bool = False


def evaluate_key_moment(
    *,
    campaign: CampaignState,
    character: CharacterSheet,
    patch: StatePatch | None = None,
    dice_result: DiceResult | None = None,
    previous_location: str = "",
    joined_names: list[str] | None = None,
    combat_started: bool = False,
    combat_summary: str = "",
    is_opening: bool = False,
    ended: bool = False,
    cooldown_turns: int = 2,
    max_auto_cg: int = 8,
) -> KeyMomentDecision:
    """按三层标准审批本回合是否触发自动关键节点 CG 生图。

    1. 硬性必画（高优先级，可穿透冷却）：序幕、结局、大成功/大失败、新队友合流、濒死/失智；
    2. 常规触发（受冷却约束）：首次抵达新地点、DM 高光提名；
    3. 硬闸门：单局自动 CG 张数上限与冷却回合间隔。
    """
    ws = campaign.world_state

    # 第三层硬闸门 A：单局自动 CG 上限（0 表示不限）
    if max_auto_cg > 0 and ws.auto_cg_count >= max_auto_cg:
        return KeyMomentDecision(should_draw=False, reason="已达单局自动 CG 上限")

    reason = ""
    high_priority = False

    # 第一层：硬性必画条件（高优先级）
    if is_opening:
        reason = "开团序幕封面"
        high_priority = True
    elif ended:
        reason = "冒险终局纪念"
        high_priority = True
    elif character.hp <= 0 or (
        character.rule_system == RuleSystem.COC7_LITE and character.san <= 0
    ):
        reason = "主角绝境危机"
        high_priority = True
    elif joined_names:
        reason = f"新队友合流（{'、'.join(joined_names)}）"
        high_priority = True
    elif combat_started:
        reason = f"遭遇战爆发（{combat_summary[:24]}）" if combat_summary.strip() else "遭遇强敌开战"
        high_priority = True
    elif dice_result is not None and dice_result.outcome == CheckOutcome.CRITICAL_SUCCESS:
        reason = f"大成功高光（{dice_result.skill_or_stat}）"
        high_priority = True
    elif dice_result is not None and dice_result.outcome == CheckOutcome.FUMBLE:
        reason = f"大失败名场面（{dice_result.skill_or_stat}）"
        high_priority = True
    else:
        # 第二层：常规触发（首次抵达新地点 / DM 高光提名）
        cur_loc = ws.scene_location.strip()
        if (
            cur_loc
            and cur_loc != previous_location.strip()
            and cur_loc not in ws.visited_locations
        ):
            reason = f"抵达新场景（{cur_loc}）"
        elif patch is not None and patch.is_key_moment:
            reason = "DM 提名高光转折"

    if not reason:
        return KeyMomentDecision(should_draw=False)

    # 第三层硬闸门 B：非高优先级触发受回合冷却约束
    if not high_priority and cooldown_turns > 0:
        if campaign.turn_count - ws.last_cg_turn < cooldown_turns:
            return KeyMomentDecision(should_draw=False, reason="冷却保护跳过")

    return KeyMomentDecision(should_draw=True, reason=reason, high_priority=high_priority)
