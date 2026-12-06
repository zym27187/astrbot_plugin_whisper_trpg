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
                "请结合附带参考图，严格遵循下方提示词中的构图主体、景别比例与画风要求绘制并返回一张高清图片。"
                "不要只返回文字说明。\n\n"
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
# 统一画风预设与提示词构造器（默认碧蓝幻想系古典手绘厚涂水彩立绘风）
# ------------------------------------------------------------------

DEFAULT_IMAGE_STYLE_PRESET = "granblue_painterly"

_RULE_LIGHTING_MOOD: dict[RuleSystem, str] = {
    RuleSystem.DND5E_LITE: "柔和温润的暖象牙与淡灰青色温，哑光古铜金与典雅古典奇幻绘本氛围（严禁刺眼逆光与过曝强光）",
    RuleSystem.COC7_LITE: "克制清雅的灰蓝月色与柔和暖褐暗影色温，保持手绘水粉通透洁净感（严禁泥泞脏暗）",
    RuleSystem.FREEFORM: "柔和自然的淡雅漫射光与温润灰紫阴影过渡，画面轻盈通透、低反差耐看",
}

IMAGE_STYLE_PRESETS: dict[str, str] = {
    "granblue_painterly": (
        "正统古典日系奇幻手游手绘立绘风格（Classic Japanese fantasy RPG hand-inked watercolor & gouache character illustration）："
        "富有笔压粗细变化的深褐色/深赭色蘸水钢笔手绘墨线稿（organic hand-drawn dark sepia dip-pen ink lineart with varied line weight，"
        "外轮廓线条略粗灵动、内部发丝与荷叶边衣褶线条极细密），"
        "在衣褶暗部、发丝交叠处与轮廓阴面带有清晰细腻的手绘斜线排线阴影（visible delicate hand-drawn ink hatching in shadows）；"
        "柔和哑光的透明水彩与水粉晕染上色（soft matte translucent watercolor & gouache wash painting），"
        "发尾与飘逸衣摆边缘带轻盈半透明水彩羽化质感；"
        "典雅柔和、略带灰度的高级古典奇幻配色（象牙白、灰青蓝、灰紫、暖棕褐、温润哑光古铜金），"
        "阴影采用柔和灰紫与暖褐半透明过渡而非死黑，整体低反差温润耐看；"
        "柔和温润的日系古典童话奇幻美型五官（柔美微圆的清秀脸型、清澈柔和的温润水彩虹膜眼眸、纤细柔美眉眼、极简点状鼻尖与淡雅唇色）；"
        "严禁现代塑料感光滑赛璐璐平涂（no glossy modern anime cel-shading）、"
        "严禁刺眼强逆光白边过曝（no harsh rim-light bloom or glowing glare）、"
        "严禁高对比锐利宝石眼、严禁半写实人脸、严禁脏旧泛黄粗噪点纸纹"
    ),
    "classic_ln": (
        "日系高质感二次元轻小说厚涂插画风格，精致细腻的五官刻画与服装材质层次，"
        "柔和电影级光影与通透色彩表现"
    ),
    "cel_anime": (
        "日系剧场版动画清透赛璐璐插画风格，干净利落的纤细二次元线稿，明快通透的平涂与柔和渐变光影，"
        "层次清晰的空气透视与精致人物神态"
    ),
    "dark_gothic": (
        "日系暗黑哥特厚涂油画插画风格，极具戏剧性的明暗对照与古典华丽雕花质感，"
        "细腻丝绒、旧金属与神秘微光细节，沉静深邃的油画笔触肌理"
    ),
}


def resolve_image_style_prompt(
    rule_system: RuleSystem,
    *,
    style_preset: str = DEFAULT_IMAGE_STYLE_PRESET,
    custom_style_prompt: str = "",
) -> str:
    """根据画风预设、规则冷暖氛围与自定义补充词拼装统一画风描述。"""
    preset_key = (style_preset or DEFAULT_IMAGE_STYLE_PRESET).strip().lower()
    custom_clean = (custom_style_prompt or "").strip()
    lighting = _RULE_LIGHTING_MOOD[rule_system]

    if preset_key == "custom" and custom_clean:
        return f"{custom_clean}；光影色调：{lighting}"

    base_style = IMAGE_STYLE_PRESETS.get(
        preset_key, IMAGE_STYLE_PRESETS[DEFAULT_IMAGE_STYLE_PRESET]
    )
    if custom_clean:
        return f"{base_style}；额外画风强调：{custom_clean}；光影色调：{lighting}"
    return f"{base_style}；光影色调：{lighting}"


def build_portrait_prompt(
    character: CharacterSheet,
    *,
    extra_hint: str = "",
    has_reference: bool = False,
    has_style_reference: bool = False,
    style_preset: str = DEFAULT_IMAGE_STYLE_PRESET,
    custom_style_prompt: str = "",
) -> str:
    """构造统一画风的角色立绘生图提示词。"""
    style_desc = resolve_image_style_prompt(
        character.rule_system,
        style_preset=style_preset,
        custom_style_prompt=custom_style_prompt,
    )
    ref_lines: list[str] = []
    if has_style_reference and has_reference:
        ref_lines.append(
            "【参考图职责严格区分】参考图 1 仅作为画风锚点（只学习其手绘墨线粗细、水粉水彩笔触、排线阴影与柔和低反差色调，"
            "100% 禁止照搬参考图 1 中的任何人物长相、角、耳型、服装、道具或姿势）；"
            "参考图 2 为目标角色本人，请保持参考图 2 的脸型、发色、瞳色与核心特征，并以参考图 1 及下方画风重新绘制。\n"
        )
    elif has_style_reference:
        ref_lines.append(
            "【参考图 1 仅作画风锚点】请只学习参考图 1 的手绘蘸水笔墨线质感、哑光水彩水粉晕染、阴影排线与柔和低反差配色；"
            "100% 禁止复制参考图 1 中的人物长相、发型、发色、角/耳型、玩偶、服装或姿势，严格按下方角色设定绘制全新角色。\n"
        )
    elif has_reference:
        ref_lines.append(
            "请严格保持参考图人物的脸型、发色、瞳色与核心气质，并完全统一转化为下方指定手绘立绘画风重绘。\n"
        )
    ref_rule = "".join(ref_lines)

    preset_key = (style_preset or DEFAULT_IMAGE_STYLE_PRESET).strip().lower()
    if preset_key == "granblue_painterly":
        composition_rule = (
            "构图与背景要求：正统日系奇幻手游立绘（四分之三身至全身动态站姿立绘，3/4 body to full-body dynamic standing character art），"
            "人物完整舒展、长发与衣摆自然飘逸展开，周围可点缀极少量轻盈悬浮的淡彩魔法光片或星屑饰件；"
            "服装材质、配饰与道具须严格契合当前规则世界观风格（避免混入违和的现代服饰）；"
            "背景保持简洁柔和、不抢人物主体（可使用淡雅水彩晕染留白、柔和天空微光或极简虚化氛围底景，避免杂乱喧宾夺主的复杂建筑）；"
            "画面中绝对不要出现任何文字、UI 边框、属性条或水印。\n"
        )
    else:
        composition_rule = (
            "构图与背景要求：标准 JRPG 角色立绘（半身至四分之三身动态姿态，发丝与衣摆微扬），人物居中为主体；"
            "服装材质、配饰与道具须严格契合当前规则世界观风格（避免混入违和的现代服饰）；"
            "背景保持简洁柔和、突出人物主体（淡雅留白或轻柔氛围底景，避免杂乱建筑背景）；"
            "画面中绝对不要出现任何文字、UI 边框、属性条或水印。\n"
        )

    items_text = "、".join(character.inventory[:3]) if character.inventory else "贴合身份的随身小道具"
    appearance = character.appearance or f"{character.race}{character.occupation}，神态生动有辨识度"
    extra_line = f"\n额外造型要求：{extra_hint.strip()}" if extra_hint.strip() else ""
    return (
        f"{ref_rule}"
        f"画风要求：{style_desc}。\n"
        f"{composition_rule}"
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
    has_style_reference: bool = False,
    extra_hint: str = "",
    style_preset: str = DEFAULT_IMAGE_STYLE_PRESET,
    custom_style_prompt: str = "",
) -> str:
    """构造以场景环境与剧情氛围为主体的实况 CG 提示词（立绘仅作轻度角色辨识参考）。"""
    style_desc = resolve_image_style_prompt(
        campaign.rule_system,
        style_preset=style_preset,
        custom_style_prompt=custom_style_prompt,
    )
    ws = campaign.world_state

    hint_line = f"镜头构图重点：{cg_hint.strip()}\n" if cg_hint.strip() else ""
    extra_line = f"群友指定视角补充：{extra_hint.strip()}\n" if extra_hint.strip() else ""

    party_desc_lines = [
        f"- 主角 {character.name}（{character.race}{character.occupation}）：{(character.appearance or character.personality)[:90]}"
    ]
    for comp in companions[:3]:
        party_desc_lines.append(
            f"- 随行队友 {comp.name}（{comp.race}{comp.occupation}）：{(comp.appearance or comp.personality)[:80]}"
        )

    ref_blocks: list[str] = []
    start_idx = 1
    if has_style_reference:
        ref_blocks.append(
            "- 参考图 1（全局画风锚点）：仅学习其深褐手绘蘸水笔墨线、哑光水粉水彩晕染、斜线排线阴影与柔和低反差色调，"
            "严禁将参考图 1 中的角色或物品画入本场景。"
        )
        start_idx = 2
    if ref_labels:
        for idx, label in enumerate(ref_labels, start=start_idx):
            ref_blocks.append(f"- 参考图 {idx}: {label}")

    ref_section = ""
    if ref_blocks:
        ref_section = (
            "\n\n【附带参考图说明（仅作画风与轻度角色辨识对齐，切勿喧宾夺主）】\n"
            + "\n".join(ref_blocks)
            + "\n仅在自然的中远景场景构图下，参考对应角色立绘的发色、主要服装配色与轮廓特征以保持辨识度；"
            "绝不要为了看清五官或“锁脸”而放大人物、拉近景怼脸特写或把人物画成排排站海报。"
        )

    return (
        "【核心构图原则：以场景环境与氛围叙事为主体（Wide-angle environmental CG）】\n"
        "采用横屏广角或中远景电影感构图，让场景空间、建筑地貌、空气透视、光影纵深与环境细节占据画面 65%~80% 的绝对视觉主体；"
        "在场角色仅以自然比例融入场景中行动（侧影、背影、远景/中景动态互动皆可，完全服从剧情空间关系），"
        "严禁画成大头特写、半身怼脸照或背景虚化的人物立绘拼贴，画面中严禁出现任何文字、对话框、UI 或水印。\n\n"
        f"【场景与剧情画面（首要视觉重点）】\n"
        f"剧本与节点：《{campaign.title}》 — {trigger_reason}\n"
        f"地点与时间：{ws.scene_location}（{ws.time_label}）｜场景：{ws.scene_title}\n"
        f"{hint_line}"
        f"{extra_line}"
        f"画面内容：{narration[:460]}\n\n"
        f"【统一画风要求】\n{style_desc}。"
        "保持与角色立绘完全同源的深褐蘸水笔手绘墨线、哑光水粉水彩晕染质感、精细斜线排线阴影与典雅低反差色调，"
        "视觉重心聚焦于宏大细腻的绘本奇幻场景氛围与空间层次（避免光滑塑料赛璐璐与刺眼过曝逆光）。\n\n"
        f"【场景中自然融入的角色（配角式环境比例）】\n"
        + "\n".join(party_desc_lines)
        + ref_section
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
