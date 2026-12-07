"""GPT 生图接入层、偏日系立绘/场景 CG 提示词构造与关键节点三层判定器。"""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import ipaddress
import logging
import os
import re
import secrets
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import unquote, urljoin, urlparse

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
from ..core.rules import gm_short_label

MAX_IMAGE_BYTES = 15 * 1024 * 1024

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
        return bool(self._provider_ids) and bool(self._resolve_providers())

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
                if img_bytes and _is_valid_image_bytes(img_bytes):
                    return img_bytes
                logger.warning("GPT 生图 Provider 未返回有效图片内容，尝试下一个备用 Provider。")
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
        if source.startswith("file://"):
            path = resolve_file_uri_to_path(source)
            return read_local_image_bytes_safe(path) if path is not None else None
        if source:
            data = read_local_image_bytes_safe(Path(source))
            if data:
                return data
        converter = getattr(comp, "convert_to_file_path", None)
        if callable(converter):
            try:
                local = await converter()
                if local:
                    return read_local_image_bytes_safe(Path(local))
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


def resolve_file_uri_to_path(uri: str) -> Path | None:
    """安全解析 file:// URI（正确兼容 POSIX `/root/...` 与 Windows `C:/...` 及 URL 编码）。"""
    try:
        parsed = urlparse(uri)
        if parsed.scheme.lower() != "file":
            return None
        raw_path = unquote(parsed.path or "")
        if not raw_path:
            return None
        # Windows 形如 /C:/path 剥离前导 /
        if re.match(r"^/[A-Za-z]:/", raw_path):
            raw_path = raw_path[1:]
        return Path(raw_path)
    except Exception:
        return None


def _is_valid_image_bytes(raw_bytes: bytes) -> bool:
    """快速验证字节流是否为 Pillow 可识别的合法图像。"""
    if not raw_bytes or len(raw_bytes) > MAX_IMAGE_BYTES:
        return False
    try:
        with PilImage.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        return True
    except Exception:
        return False


def read_local_image_bytes_safe(path: Path) -> bytes | None:
    """带体积上限与图片有效性校验的本地图片读取，防止误读超大文件或非图片敏感文件。"""
    try:
        if not path.is_file():
            return None
        size = path.stat().st_size
        if size <= 0 or size > MAX_IMAGE_BYTES:
            return None
        data = path.read_bytes()
        return data if _is_valid_image_bytes(data) else None
    except OSError:
        return None


def _is_public_safe_url(url: str) -> bool:
    """校验 URL 协议与目标主机 IP，阻断回环、私网、链路本地与保留地址（防 SSRF）。"""
    try:
        parsed = urlparse(url)
        if parsed.scheme.lower() not in ("http", "https"):
            return False
        host = (parsed.hostname or "").strip().lower()
        if not host or host in ("localhost", "localhost.localdomain"):
            return False
        try:
            ip = ipaddress.ip_address(host)
            return ip.is_global
        except ValueError:
            pass
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
        if not infos:
            return False
        for info in infos:
            sockaddr = info[4]
            ip_str = str(sockaddr[0]).split("%", 1)[0]
            ip = ipaddress.ip_address(ip_str)
            if not ip.is_global:
                return False
        return True
    except Exception:
        return False


async def _download_bytes(url: str, timeout_seconds: int = 30) -> bytes | None:
    """安全下载远程图片字节（带 SSRF 校验、重定向复检、Content-Type 与流式体积上限）。"""
    try:
        current_url = url.strip()
        async with aiohttp.ClientSession() as session:
            for _ in range(4):
                if not await asyncio.to_thread(_is_public_safe_url, current_url):
                    logger.warning("拦截非公网或非法图片 URL: %s", current_url[:120])
                    return None
                async with session.get(
                    current_url,
                    timeout=aiohttp.ClientTimeout(total=timeout_seconds),
                    allow_redirects=False,
                ) as resp:
                    if resp.status in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("Location")
                        if not loc:
                            return None
                        current_url = urljoin(current_url, loc)
                        continue
                    if resp.status != 200:
                        return None
                    ctype = str(resp.headers.get("Content-Type", "") or "").lower()
                    if ctype and not (
                        ctype.startswith("image/")
                        or "octet-stream" in ctype
                        or "binary" in ctype
                    ):
                        logger.warning("拒绝非图片响应类型 (%s): %s", ctype, current_url[:120])
                        return None
                    clen = resp.headers.get("Content-Length")
                    if clen and clen.isdigit() and int(clen) > MAX_IMAGE_BYTES:
                        logger.warning("远程图片超过体积上限 (%s bytes): %s", clen, current_url[:120])
                        return None
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in resp.content.iter_chunked(65536):
                        total += len(chunk)
                        if total > MAX_IMAGE_BYTES:
                            logger.warning("远程图片流式读取超过体积上限，已中止下载")
                            return None
                        chunks.append(chunk)
                    data = b"".join(chunks)
                    return data or None
    except Exception as exc:
        logger.warning("下载生图结果 URL 失败 (%s): %s", url[:120], exc)
    return None


def save_validated_png(raw_bytes: bytes, dest_path: Path) -> Path | None:
    """校验并归一化为标准 RGB PNG 原子落盘（临时文件 + os.replace），防止半写损坏与透明黑底。"""
    try:
        if not raw_bytes or len(raw_bytes) > MAX_IMAGE_BYTES:
            return None
        with PilImage.open(io.BytesIO(raw_bytes)) as img:
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                bg = PilImage.new("RGBA", rgba.size, (245, 242, 236, 255))
                bg.alpha_composite(rgba)
                normalized = bg.convert("RGB")
            else:
                normalized = img.convert("RGB")
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = dest_path.with_name(f".{dest_path.name}.{secrets.token_hex(4)}.tmp")
            try:
                normalized.save(tmp_path, format="PNG", optimize=True)
                os.replace(tmp_path, dest_path)
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise
        return dest_path
    except Exception as exc:
        logger.warning("生图字节校验失败，跳过保存: %s", exc)
        return None


# ------------------------------------------------------------------
# 统一画风预设与提示词构造器（默认碧蓝幻想系古典手绘厚涂水彩立绘风）
# ------------------------------------------------------------------

DEFAULT_IMAGE_STYLE_PRESET = "granblue_painterly"

_RULE_LIGHTING_MOOD: dict[RuleSystem, str] = {
    RuleSystem.DND5E_LITE: "柔和典雅的暖金奇幻光影",
    RuleSystem.COC7_LITE: "清冷月色与柔和微光的古典悬疑光影",
    RuleSystem.FREEFORM: "柔和通透的自然奇幻光影",
}

IMAGE_STYLE_PRESETS: dict[str, str] = {
    "granblue_painterly": (
        "日系古典幻想 RPG 手游高清数字立绘风格（Japanese high-fantasy RPG digital illustration），"
        "精致细腻的深棕色细线稿搭配柔和数字厚涂上色，色彩典雅柔和、过渡顺滑通透，"
        "暗部带有轻柔细腻的笔触与微弱排线质感；青春轻快的经典日系动漫头身比（约 6~6.5 头身）、"
        "柔和圆润灵动的大眼与精致柔和脸型（除非外貌明确写明成熟或年长，否则避免画得过于成熟或御姐化），服饰层次华丽清晰"
    ),
    "classic_ln": (
        "日系高质感二次元轻小说厚涂插画风格，精致细腻的五官刻画与服装材质层次，柔和电影级光影"
    ),
    "cel_anime": (
        "日系剧场版动画清透赛璐璐插画风格，干净利落的纤细线稿，明快通透的平涂与柔和渐变光影"
    ),
    "dark_gothic": (
        "日系暗黑哥特厚涂油画插画风格，鲜明明暗对比与古典雕花质感，深邃华丽的材质刻画"
    ),
}


def resolve_image_style_prompt(
    rule_system: RuleSystem,
    *,
    style_preset: str = DEFAULT_IMAGE_STYLE_PRESET,
    custom_style_prompt: str = "",
) -> str:
    """根据画风预设、规则光影氛围与自定义补充词拼装简洁统一的画风描述。"""
    preset_key = (style_preset or DEFAULT_IMAGE_STYLE_PRESET).strip().lower()
    custom_clean = (custom_style_prompt or "").strip()
    lighting = _RULE_LIGHTING_MOOD[rule_system]

    if preset_key == "custom" and custom_clean:
        return f"{custom_clean}，{lighting}"

    base_style = IMAGE_STYLE_PRESETS.get(
        preset_key, IMAGE_STYLE_PRESETS[DEFAULT_IMAGE_STYLE_PRESET]
    )
    if custom_clean:
        return f"{base_style}，{custom_clean}，{lighting}"
    return f"{base_style}，{lighting}"


def build_portrait_prompt(
    character: CharacterSheet,
    *,
    extra_hint: str = "",
    has_reference: bool = False,
    has_style_reference: bool = False,
    style_preset: str = DEFAULT_IMAGE_STYLE_PRESET,
    custom_style_prompt: str = "",
) -> str:
    """构造简洁高完成度的角色立绘生图提示词。"""
    style_desc = resolve_image_style_prompt(
        character.rule_system,
        style_preset=style_preset,
        custom_style_prompt=custom_style_prompt,
    )
    ref_rule = ""
    if has_style_reference and has_reference:
        ref_rule = (
            "参考图 1 仅作画风与比例锚点（学习其线稿、笔触、色调与青春日系头身比例，不要复制图 1 的人物长相、发型、服装、武器或姿势）；"
            "参考图 2 为目标角色，请保持参考图 2 的长相与发色并按参考图 1 的画风重绘。\n"
        )
    elif has_style_reference:
        ref_rule = (
            "参考图 1 仅作画风与比例锚点（严格学习其线稿质感、笔触、上色、色彩氛围与青春日系头身比例，不要复制图 1 的人物长相、发型、服装、武器或姿势），"
            "请完全按下方角色设定绘制全新角色。\n"
        )
    elif has_reference:
        ref_rule = "请保持参考图人物的脸型、发色、瞳色与气质，按下方画风重绘。\n"

    items_text = "、".join(character.inventory[:2]) if character.inventory else "贴合身份的随身道具"
    appearance = character.appearance or f"{character.race}{character.occupation}，神态生动有辨识度"
    age_part = (
        f"，约 {character.age} 岁"
        if character.age and (character.age < 15 or character.age >= 45)
        else ""
    )
    extra_line = f"\n额外造型要求：{extra_hint.strip()}" if extra_hint.strip() else ""
    return (
        f"{ref_rule}"
        f"画风：{style_desc}。\n"
        "构图：日系角色立绘（半身至大半身自然优雅站姿，身体与双臂结构清晰自然、正常双臂与五指，避免伸手朝向镜头的夸张透视动作），"
        "服装道具契合当前世界观，简洁柔和的氛围背景，画面无文字无水印。\n"
        f"角色：{character.name}（{character.race} · {character.occupation}{age_part}）\n"
        f"外貌与着装：{appearance}\n"
        f"神态与性格：{character.personality}\n"
        f"随身元素（自然佩戴或单手轻握）：{items_text}"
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
    joined_names: list[str] | None = None,
    style_preset: str = DEFAULT_IMAGE_STYLE_PRESET,
    custom_style_prompt: str = "",
) -> str:
    """构造简洁且以场景环境为主体的实况 CG 提示词。"""
    style_desc = resolve_image_style_prompt(
        campaign.rule_system,
        style_preset=style_preset,
        custom_style_prompt=custom_style_prompt,
    )
    ws = campaign.world_state

    joined_clean = [str(n).strip() for n in (joined_names or []) if str(n).strip()]
    joined_set = set(joined_clean)
    hint_line = f"镜头重点：{cg_hint.strip()}\n" if cg_hint.strip() else ""
    extra_line = f"视角补充：{extra_hint.strip()}\n" if extra_hint.strip() else ""
    joined_focus_line = (
        f"本幕新合流登场：新队友 {'、'.join(joined_clean)} 正式与主角小队会合，请务必将其清晰画入画面并体现其标志性外貌、服饰与登场互动。\n"
        if joined_clean
        else ""
    )

    # 优先排列本幕新合流队友，确保中途入队队友不会被截断或边缘化（完整覆盖最多 7 名队友）
    ordered_companions = [
        *[c for c in companions if c.name in joined_set],
        *[c for c in companions if c.name not in joined_set],
    ]
    party_desc_lines = [
        f"- 主角 {character.name}（{character.race}{character.occupation}）：{(character.appearance or character.personality)[:80]}"
    ]
    for comp in ordered_companions[:7]:
        if comp.name in joined_set:
            party_desc_lines.append(
                f"- 新合流队友 {comp.name}（{comp.race}{comp.occupation}｜本幕新登场，务必清晰绘入画面）：{(comp.appearance or comp.personality)[:90]}"
            )
        else:
            party_desc_lines.append(
                f"- 队友 {comp.name}（{comp.race}{comp.occupation}）：{(comp.appearance or comp.personality)[:70]}"
            )

    ref_blocks: list[str] = []
    start_idx = 1
    if has_style_reference:
        ref_blocks.append(
            "- 参考图 1（画风锚点）：仅学习其线稿、笔触与上色画风，不要把图 1 中的人物或服饰画入场景。"
        )
        start_idx = 2
    if ref_labels:
        for idx, label in enumerate(ref_labels, start=start_idx):
            ref_blocks.append(f"- 参考图 {idx}: {label}")

    ref_section = ""
    if ref_blocks:
        ref_section = (
            "\n\n【附带参考图说明】\n"
            + "\n".join(ref_blocks)
            + "\n（在自然中远景下保持角色发色与服饰辨识度即可，不要为了露脸而拉近景大头特写。）"
        )

    return (
        "【核心构图：以场景环境为主体】\n"
        "横屏广角或中远景电影感场景 CG，场景建筑、空间纵深与氛围占画面主体，人物以自然比例融入场景之中（严禁画成大头特写），无文字无 UI 无水印。\n\n"
        f"【场景与剧情画面】\n"
        f"剧本：《{campaign.title}》 — {trigger_reason}\n"
        f"地点与时间：{ws.scene_location}（{ws.time_label}）｜{ws.scene_title}\n"
        f"{joined_focus_line}"
        f"{hint_line}"
        f"{extra_line}"
        f"剧情：{narration[:420]}\n\n"
        f"【画风】{style_desc}。\n\n"
        "【在场角色】\n"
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
            reason = f"{gm_short_label(campaign.rule_system)} 提名高光转折"

    if not reason:
        return KeyMomentDecision(should_draw=False)

    # 第三层硬闸门 B：非高优先级触发受回合冷却约束
    if not high_priority and cooldown_turns > 0:
        if campaign.turn_count - ws.last_cg_turn < cooldown_turns:
            return KeyMomentDecision(should_draw=False, reason="冷却保护跳过")

    return KeyMomentDecision(should_draw=True, reason=reason, high_priority=high_priority)
