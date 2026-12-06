"""Pillow 角色卡图片渲染器，支持多规则暗黑羊皮纸风格与中文字体自动探测。"""

from __future__ import annotations

import logging
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..core.abilities import ensure_character_abilities
from ..core.dice import dnd_ability_modifier, dnd_proficiency_bonus
from ..core.models import CharacterRole, CharacterSheet, CharacterStatus, RuleSystem
from ..core.rules import (
    attribute_comment_tier,
    dnd_next_level_xp,
    format_attribute_comment,
    format_attribute_label,
    rule_system_label,
)
from .manual_renderer import ManualRendererMixin

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _CardTheme:
    """不同规则体系的卡片配色主题。"""

    bg: tuple[int, int, int]
    panel: tuple[int, int, int]
    panel_alt: tuple[int, int, int]
    border: tuple[int, int, int]
    accent: tuple[int, int, int]
    accent_soft: tuple[int, int, int]
    text_primary: tuple[int, int, int]
    text_secondary: tuple[int, int, int]
    bar_bg: tuple[int, int, int]
    hp_color: tuple[int, int, int]
    san_color: tuple[int, int, int]
    mp_color: tuple[int, int, int]
    badge_text: str


_THEMES: dict[RuleSystem, _CardTheme] = {
    RuleSystem.COC7_LITE: _CardTheme(
        bg=(15, 22, 20),
        panel=(24, 34, 31),
        panel_alt=(31, 44, 40),
        border=(86, 108, 92),
        accent=(212, 175, 106),
        accent_soft=(66, 84, 71),
        text_primary=(239, 234, 220),
        text_secondary=(165, 176, 166),
        bar_bg=(41, 54, 49),
        hp_color=(196, 77, 77),
        san_color=(96, 149, 198),
        mp_color=(165, 122, 201),
        badge_text="COC 7e 调查员档案",
    ),
    RuleSystem.DND5E_LITE: _CardTheme(
        bg=(28, 20, 17),
        panel=(42, 30, 25),
        panel_alt=(54, 39, 32),
        border=(148, 107, 68),
        accent=(226, 177, 94),
        accent_soft=(112, 54, 44),
        text_primary=(245, 236, 222),
        text_secondary=(192, 172, 152),
        bar_bg=(66, 48, 40),
        hp_color=(198, 68, 63),
        san_color=(214, 158, 68),
        mp_color=(94, 150, 209),
        badge_text="D&D 5e 冒险者档案",
    ),
    RuleSystem.FREEFORM: _CardTheme(
        bg=(18, 22, 34),
        panel=(28, 35, 52),
        panel_alt=(37, 46, 68),
        border=(88, 114, 156),
        accent=(106, 209, 198),
        accent_soft=(62, 86, 124),
        text_primary=(236, 241, 248),
        text_secondary=(162, 178, 201),
        bar_bg=(47, 58, 84),
        hp_color=(222, 96, 104),
        san_color=(104, 174, 228),
        mp_color=(234, 185, 92),
        badge_text="自由叙事 · 主角档案",
    ),
}

_SYSTEM_FONT_CANDIDATES: tuple[str, ...] = (
    # AstrBot 容器中常见插件已带中文字体
    "/AstrBot/data/steam_status_monitor/fonts/MiSans-Regular.ttf",
    "/AstrBot/data/steam_status_monitor/fonts/NotoSansHans-Regular.otf",
    "/AstrBot/data/steam_status_monitor/fonts/NotoSansHans-Medium.otf",
    # Linux 常见中文字体
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansSC-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    # macOS 系统字体
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    # Windows 系统字体
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
)

_BOLD_FONT_CANDIDATES: tuple[str, ...] = (
    "/AstrBot/data/steam_status_monitor/fonts/MiSans-Bold.ttf",
    "/AstrBot/data/steam_status_monitor/fonts/NotoSansHans-Medium.otf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
)


class CharacterCardRenderer(ManualRendererMixin):
    """负责将 CharacterSheet 渲染为高颜值 PNG 角色卡图片。"""

    def __init__(self, output_dir: Path, custom_font_path: str = "") -> None:
        self._output_dir = output_dir
        self._custom_font_path = custom_font_path.strip()
        self._regular_font_path: str | None = None
        self._bold_font_path: str | None = None
        self._font_resolved = False
        self._font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def _font_supports_cjk(self, font_path: str) -> bool:
        """校验字体文件是否可加载且包含中文字形（避免渲染成豆腐块）。"""
        path = Path(font_path)
        if not path.is_file():
            return False
        try:
            font = ImageFont.truetype(str(path), 24)
            # 对比汉字与罕见缺字掩码，或确保汉字渲染具有非空墨迹区域
            mask_cn = font.getmask("脑")
            mask_missing = font.getmask("\uffff")
            if mask_cn.size[0] <= 0 or mask_cn.size[1] <= 0:
                return False
            if mask_cn.size == mask_missing.size and bytes(mask_cn) == bytes(mask_missing):
                return False
            return True
        except Exception:
            return False

    def _discover_fonts(self) -> tuple[str | None, str | None]:
        """按优先级探测可用的常规与粗体中文字体路径。"""
        if self._font_resolved:
            return self._regular_font_path, self._bold_font_path

        self._font_resolved = True
        candidates: list[str] = []
        if self._custom_font_path:
            if not self._font_supports_cjk(self._custom_font_path):
                logger.warning(
                    "配置的自定义中文字体无效或缺少中文字形，将自动回退探测系统字体: %s",
                    self._custom_font_path,
                )
            else:
                candidates.append(self._custom_font_path)

        # 插件自带 fonts/ 目录
        plugin_fonts = Path(__file__).resolve().parent.parent / "fonts"
        extra_font_files: list[str] = []
        if plugin_fonts.is_dir():
            for ext in ("*.ttf", "*.otf", "*.ttc"):
                extra_font_files.extend(str(p) for p in sorted(plugin_fonts.glob(ext)))

        # 动态推导 AstrBot 数据目录（兼容源码部署与 Docker 容器 /AstrBot/data）
        data_roots: list[Path] = []
        try:
            inferred_root = self._output_dir.resolve().parent.parent
            if inferred_root.is_dir():
                data_roots.append(inferred_root)
        except OSError:
            pass
        docker_data = Path("/AstrBot/data")
        if docker_data.is_dir() and docker_data not in data_roots:
            data_roots.append(docker_data)

        for root in data_roots:
            for font_dir in root.glob("*/fonts"):
                for ext in ("*.ttf", "*.otf", "*.ttc"):
                    extra_font_files.extend(str(p) for p in sorted(font_dir.glob(ext)))

        candidates.extend(extra_font_files)
        candidates.extend(_SYSTEM_FONT_CANDIDATES)

        for cand in candidates:
            if self._font_supports_cjk(cand):
                self._regular_font_path = cand
                break

        bold_candidates: list[str] = []
        if self._custom_font_path and self._font_supports_cjk(self._custom_font_path):
            bold_candidates.append(self._custom_font_path)
        bold_candidates.extend(
            f for f in extra_font_files if any(k in Path(f).name.lower() for k in ("bold", "medium", "heavy", "semi"))
        )
        bold_candidates.extend(_BOLD_FONT_CANDIDATES)
        for cand in bold_candidates:
            if self._font_supports_cjk(cand):
                self._bold_font_path = cand
                break
        if self._bold_font_path is None:
            self._bold_font_path = self._regular_font_path

        if self._regular_font_path is None:
            logger.warning("未找到可用中文字体，角色卡图片渲染将自动降级为纯文本。")
        return self._regular_font_path, self._bold_font_path

    def _load_font(self, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
        reg, bld = self._discover_fonts()
        path = bld if bold else reg
        if not path:
            raise RuntimeError("无可用中文字体")
        key = (path, size)
        cached = self._font_cache.get(key)
        if cached is None:
            cached = ImageFont.truetype(path, size)
            self._font_cache[key] = cached
        return cached

    def _fit_text(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        max_width: int,
        *,
        size: int,
        min_size: int = 12,
        bold: bool = False,
    ) -> tuple[str, ImageFont.FreeTypeFont]:
        """在指定最大像素宽度内自适应缩字号并在必要时加省略号截断，防止文本溢出边框。"""
        cur_size = size
        font = self._load_font(cur_size, bold=bold)
        while cur_size > min_size and draw.textlength(text, font=font) > max_width:
            cur_size = max(min_size, cur_size - 2)
            font = self._load_font(cur_size, bold=bold)
        if draw.textlength(text, font=font) <= max_width:
            return text, font
        trimmed = text
        while trimmed and draw.textlength(trimmed + "…", font=font) > max_width:
            trimmed = trimmed[:-1]
        return ((trimmed + "…") if trimmed else text[:1]), font

    def _wrap_text(
        self, draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int
    ) -> list[str]:
        """按像素宽度进行中英文混合自动换行。"""
        if not text:
            return []
        lines: list[str] = []
        for paragraph in text.splitlines():
            current = ""
            for ch in paragraph:
                candidate = current + ch
                bbox = draw.textbbox((0, 0), candidate, font=font)
                if bbox[2] - bbox[0] <= max_width or not current:
                    current = candidate
                else:
                    lines.append(current)
                    current = ch
            if current:
                lines.append(current)
        return lines

    def _draw_progress_bar(
        self,
        draw: ImageDraw.ImageDraw,
        x: int,
        y: int,
        w: int,
        label: str,
        current: int,
        maximum: int,
        bar_color: tuple[int, int, int],
        theme: _CardTheme,
        font_label: ImageFont.FreeTypeFont,
        font_val: ImageFont.FreeTypeFont,
    ) -> None:
        val_text = f"{current} / {maximum}"
        v_font = font_val
        l_font = font_label
        l_box = draw.textbbox((0, 0), label, font=l_font)
        v_box = draw.textbbox((0, 0), val_text, font=v_font)
        if (l_box[2] - l_box[0]) + (v_box[2] - v_box[0]) + 8 > w:
            l_font = self._load_font(16)
            v_font = self._load_font(16)
            l_box = draw.textbbox((0, 0), label, font=l_font)
            v_box = draw.textbbox((0, 0), val_text, font=v_font)
        if (l_box[2] - l_box[0]) + (v_box[2] - v_box[0]) + 6 > w:
            l_font = self._load_font(14)
            v_font = self._load_font(14)
            v_box = draw.textbbox((0, 0), val_text, font=v_font)
        draw.text((x, y), label, fill=theme.text_secondary, font=l_font)
        draw.text((x + w - (v_box[2] - v_box[0]), y), val_text, fill=theme.text_primary, font=v_font)

        bar_y = y + 30
        bar_h = 14
        draw.rounded_rectangle((x, bar_y, x + w, bar_y + bar_h), radius=7, fill=theme.bar_bg)
        ratio = max(0.0, min(1.0, current / max(1, maximum)))
        fill_w = int(w * ratio)
        if fill_w > 0:
            draw.rounded_rectangle(
                (x, bar_y, x + max(12, fill_w), bar_y + bar_h),
                radius=7,
                fill=bar_color,
            )

    def _draw_pills(
        self,
        draw: ImageDraw.ImageDraw,
        x: int,
        y: int,
        max_w: int,
        items: list[str],
        fill_color: tuple[int, int, int],
        border_color: tuple[int, int, int],
        text_color: tuple[int, int, int],
        font: ImageFont.FreeTypeFont,
        dry_run: bool = False,
    ) -> int:
        """绘制流式换行胶囊标签，返回占用的总高度。"""
        if not items:
            return 0
        cur_x = x
        cur_y = y
        pill_h = 34
        gap_x = 10
        gap_y = 10
        for item in items:
            disp_item = item
            t_box = draw.textbbox((0, 0), disp_item, font=font)
            tw = t_box[2] - t_box[0]
            if tw + 24 > max_w:
                trimmed = disp_item
                while trimmed and draw.textlength(trimmed + "…", font=font) + 24 > max_w:
                    trimmed = trimmed[:-1]
                disp_item = (trimmed + "…") if trimmed else disp_item[:1]
                t_box = draw.textbbox((0, 0), disp_item, font=font)
                tw = t_box[2] - t_box[0]
            pw = min(max_w, tw + 24)
            if cur_x > x and cur_x + pw > x + max_w:
                cur_x = x
                cur_y += pill_h + gap_y
            if not dry_run:
                draw.rounded_rectangle(
                    (cur_x, cur_y, cur_x + pw, cur_y + pill_h),
                    radius=12,
                    fill=fill_color,
                    outline=border_color,
                    width=1,
                )
                draw.text((cur_x + 12, cur_y + 6), disp_item, fill=text_color, font=font)
            cur_x += pw + gap_x
        return (cur_y - y) + pill_h

    def render(self, character: CharacterSheet, filename_prefix: str = "card") -> Path | None:
        """将角色卡渲染为 PNG 图片并保存到输出目录。

        Args:
            character: 要渲染的角色卡。
            filename_prefix: 输出文件名前缀。

        Returns:
            成功返回 PNG 文件路径；若无可用中文字体或渲染失败则返回 None。
        """
        reg, _ = self._discover_fonts()
        if not reg:
            return None

        theme = _THEMES[character.rule_system]
        width = 960
        pad = 36
        inner_w = width - pad * 2

        try:
            self._load_font(38, bold=True)
            f_sub = self._load_font(20, bold=False)
            f_badge = self._load_font(17, bold=True)
            f_section = self._load_font(22, bold=True)
            f_body = self._load_font(19, bold=False)
            f_stat_name = self._load_font(16, bold=True)
            f_stat_val = self._load_font(26, bold=True)
            f_stat_cmt = self._load_font(15, bold=False)
            f_stat_cmt_xs = self._load_font(13, bold=False)
            f_small = self._load_font(16, bold=False)
        except Exception as exc:
            logger.warning("加载角色卡字体失败，自动降级为纯文本: %s", exc)
            return None

        # 预测量文本与动态区块高度
        probe = Image.new("RGB", (width, 100), theme.bg)
        pdraw = ImageDraw.Draw(probe)

        appearance_lines = (
            self._wrap_text(pdraw, f"外貌：{character.appearance}", f_body, inner_w - 48)
            if character.appearance
            else []
        )
        personality_lines = self._wrap_text(
            pdraw, f"性格：{character.personality or '神秘莫测'}", f_body, inner_w - 48
        )
        background_lines = self._wrap_text(
            pdraw, f"背景：{character.background or '暂无详细背景记录。'}", f_body, inner_w - 48
        )
        adapt_lines = (
            self._wrap_text(
                pdraw, f"模组微调：{character.scenario_adaptation}", f_body, inner_w - 48
            )
            if character.scenario_adaptation
            else []
        )

        # 计算各区块高度
        header_h = 152
        bars_h = 128

        attr_items = list(character.attributes.items())
        attr_cols = 4 if len(attr_items) != 6 else 3
        attr_rows = (len(attr_items) + attr_cols - 1) // attr_cols if attr_items else 0
        attrs_h = (56 + attr_rows * 92 + 12) if attr_rows else 0

        top_skills = sorted(character.skills.items(), key=lambda kv: kv[1], reverse=True)[:12]
        skill_rows = (len(top_skills) + 1) // 2
        skills_h = (56 + skill_rows * 42 + 16) if skill_rows else 0

        # 主动技能 / 背包 / 特质 / 弱点 / 异常状态胶囊区
        ensure_character_abilities(character)
        ability_pills: list[str] = []
        is_coc_card = character.rule_system == RuleSystem.COC7_LITE
        for ab in character.abilities:
            san_tag = f"/-{ab.san_cost}SAN" if ab.san_cost > 0 else ""
            if not ab.unlocked:
                ability_pills.append(f"{'待领悟' if is_coc_card else '待觉醒'}·{ab.name}")
            elif ab.tier == "advanced":
                ability_pills.append(f"★{ab.name}({ab.kind_label_zh}/{ab.mp_cost}MP{san_tag})")
            else:
                ability_pills.append(f"{ab.name}({ab.kind_label_zh}/{ab.mp_cost}MP{san_tag})")

        tags_h = 56
        if ability_pills:
            tags_h += 30 + self._draw_pills(
                pdraw, pad + 24, 0, inner_w - 48, ability_pills,
                (52, 42, 74), (168, 134, 224), (242, 234, 255), f_small, dry_run=True
            ) + 14
        if character.inventory:
            tags_h += 30 + self._draw_pills(
                pdraw, pad + 24, 0, inner_w - 48, character.inventory,
                theme.panel_alt, theme.border, theme.text_primary, f_small, dry_run=True
            ) + 14
        if character.traits:
            tags_h += 30 + self._draw_pills(
                pdraw, pad + 24, 0, inner_w - 48, character.traits,
                theme.accent_soft, theme.accent, theme.text_primary, f_small, dry_run=True
            ) + 14
        if character.flaws or character.conditions:
            warn_items = [f"弱点·{x}" for x in character.flaws] + [
                f"状态·{x}" for x in character.conditions
            ]
            tags_h += 30 + self._draw_pills(
                pdraw, pad + 24, 0, inner_w - 48, warn_items,
                (92, 38, 42), (196, 86, 86), (255, 226, 226), f_small, dry_run=True
            ) + 14
        tags_h += 12

        bio_lines_count = (
            len(appearance_lines)
            + len(personality_lines)
            + len(background_lines)
            + len(adapt_lines)
        )
        bio_h = 56 + bio_lines_count * 30 + 26
        footer_h = 46

        gap = 18
        total_h = (
            pad
            + header_h
            + gap
            + bars_h
            + (gap + attrs_h if attrs_h else 0)
            + (gap + skills_h if skills_h else 0)
            + gap
            + tags_h
            + gap
            + bio_h
            + footer_h
            + pad
        )

        img = Image.new("RGB", (width, total_h), theme.bg)
        draw = ImageDraw.Draw(img)

        # 外框细装饰线
        draw.rounded_rectangle(
            (14, 14, width - 14, total_h - 14),
            radius=24,
            outline=theme.border,
            width=2,
        )

        y = pad

        # ---------------- 1. 顶部档案横幅（有立绘时左侧镶嵌精致圆角肖像） ----------------
        draw.rounded_rectangle(
            (pad, y, width - pad, y + header_h),
            radius=18,
            fill=theme.panel,
            outline=theme.border,
            width=1,
        )

        has_portrait = False
        portrait_path = Path(character.portrait_path) if character.portrait_path else None
        if portrait_path is not None and portrait_path.is_file():
            try:
                p_size = 120
                px = pad + 20
                py = y + (header_h - p_size) // 2
                with Image.open(portrait_path) as raw_p:
                    fitted = ImageOps.fit(
                        raw_p.convert("RGB"),
                        (p_size, p_size),
                        method=Image.Resampling.LANCZOS,
                        centering=(0.5, 0.25),
                    )
                mask = Image.new("L", (p_size, p_size), 0)
                ImageDraw.Draw(mask).rounded_rectangle(
                    (0, 0, p_size, p_size), radius=14, fill=255
                )
                img.paste(fitted, (px, py), mask)
                draw.rounded_rectangle(
                    (px - 1, py - 1, px + p_size + 1, py + p_size + 1),
                    radius=15,
                    outline=theme.accent,
                    width=2,
                )
                has_portrait = True
            except Exception as exc:
                logger.warning("角色卡内嵌立绘失败，自动跳过肖像框: %s", exc)

        text_left = pad + 158 if has_portrait else pad + 38
        if not has_portrait:
            # 左侧装饰金条
            draw.rounded_rectangle(
                (pad + 14, y + 18, pad + 21, y + header_h - 18),
                radius=4,
                fill=theme.accent,
            )

        # 规则徽章（D&D 5e 附带当前冒险等级 Lv.X）
        base_badge = (
            f"{theme.badge_text} · Lv.{character.level}"
            if character.rule_system == RuleSystem.DND5E_LITE
            else theme.badge_text
        )
        badge_str = (
            f"队友 · {base_badge}"
            if character.role_type == CharacterRole.COMPANION
            else base_badge
        )
        badge_box = draw.textbbox((0, 0), badge_str, font=f_badge)
        bw = badge_box[2] - badge_box[0] + 24
        draw.rounded_rectangle(
            (text_left, y + 20, text_left + bw, y + 50),
            radius=10,
            fill=theme.accent_soft,
            outline=theme.accent,
            width=1,
        )
        draw.text((text_left + 12, y + 25), badge_str, fill=theme.accent, font=f_badge)

        # 右上角状态徽章
        status_map: dict[CharacterStatus, tuple[str, tuple[int, int, int]]] = {
            CharacterStatus.DRAFT: ("草稿 · 待确认", (180, 140, 62)),
            CharacterStatus.ACTIVE: ("出战中", (64, 152, 108)),
            CharacterStatus.ARCHIVED: ("已归档", (110, 120, 130)),
            CharacterStatus.DEAD: ("已阵亡", (186, 62, 62)),
        }
        st_label, st_color = status_map[character.status]
        st_box = draw.textbbox((0, 0), st_label, font=f_badge)
        sw = st_box[2] - st_box[0] + 26
        draw.rounded_rectangle(
            (width - pad - 24 - sw, y + 20, width - pad - 24, y + 50),
            radius=10,
            fill=st_color,
        )
        draw.text((width - pad - 24 - sw + 13, y + 25), st_label, fill=(255, 255, 255), font=f_badge)

        # 姓名与副标题（防超长姓名溢出右边框）
        max_title_w = (width - pad - 24) - text_left
        fitted_name, name_font = self._fit_text(
            draw, character.name, max_title_w, size=38, min_size=22, bold=True
        )
        draw.text((text_left, y + 60), fitted_name, fill=theme.text_primary, font=name_font)
        extra_tag = ""
        if character.role_type == CharacterRole.COMPANION and (
            character.owner_name or character.owner_user_id
        ):
            extra_tag = f"  ｜  操控者：{character.owner_name or character.owner_user_id}"
        elif character.persona_name:
            extra_tag = f"  ｜  人格：{character.persona_name}"
        dnd_pb_tag = ""
        if character.rule_system == RuleSystem.DND5E_LITE:
            pb = dnd_proficiency_bonus(character.level)
            dnd_pb_tag = f"  ｜  熟练 +{pb}"
        subtitle = (
            f"{character.race}  ·  {character.occupation}  ·  {character.age}岁"
            f"  ｜  {rule_system_label(character.rule_system)}{dnd_pb_tag}{extra_tag}"
        )
        max_sub_w = (width - pad - 24) - text_left
        sub_font = f_sub
        if draw.textlength(subtitle, font=sub_font) > max_sub_w:
            sub_font = self._load_font(15)
        if draw.textlength(subtitle, font=sub_font) > max_sub_w:
            sub_font = self._load_font(13)
        if draw.textlength(subtitle, font=sub_font) > max_sub_w:
            trimmed = subtitle
            while trimmed and draw.textlength(trimmed + "…", font=sub_font) > max_sub_w:
                trimmed = trimmed[:-1]
            subtitle = (trimmed + "…") if trimmed else subtitle
        draw.text((text_left, y + 112), subtitle, fill=theme.text_secondary, font=sub_font)
        y += header_h + gap

        # ---------------- 2. 核心状态进度条 ----------------
        draw.rounded_rectangle(
            (pad, y, width - pad, y + bars_h),
            radius=18,
            fill=theme.panel,
            outline=theme.border,
            width=1,
        )
        col_gap = 28
        if character.rule_system == RuleSystem.COC7_LITE:
            bars: list[tuple[str, int, int, tuple[int, int, int]]] = [
                ("体力 HP", character.hp, character.hp_max, theme.hp_color),
                ("理智 SAN", character.san, character.san_max, theme.san_color),
                ("魔法 MP", character.mp, character.mp_max, theme.mp_color),
                ("幸运 LUCK", character.luck, 99, theme.accent),
            ]
        elif character.rule_system == RuleSystem.DND5E_LITE:
            next_xp = dnd_next_level_xp(character.level)
            xp_cur = character.xp
            xp_max = next_xp if next_xp is not None else max(1, character.xp)
            xp_label = "经验 XP" if next_xp is not None else "经验 MAX"
            bars = [
                ("生命 HP", character.hp, character.hp_max, theme.hp_color),
                ("护甲 AC", character.ac, 22, theme.san_color),
                ("精力 MP", character.mp, character.mp_max, theme.mp_color),
                (xp_label, xp_cur, xp_max, theme.accent),
            ]
        else:
            bars = [
                ("体力", character.hp, character.hp_max, theme.hp_color),
                ("精神", character.san, character.san_max, theme.san_color),
                ("灵感点", character.luck, 6, theme.accent),
            ]

        bar_w = (inner_w - 48 - col_gap * (len(bars) - 1)) // len(bars)
        for idx, (label, cur_v, max_v, color) in enumerate(bars):
            bx = pad + 24 + idx * (bar_w + col_gap)
            self._draw_progress_bar(
                draw, bx, y + 34, bar_w, label, cur_v, max_v, color, theme, f_sub, f_sub
            )
        y += bars_h + gap

        # ---------------- 3. 基础属性矩阵 ----------------
        if attrs_h:
            draw.rounded_rectangle(
                (pad, y, width - pad, y + attrs_h),
                radius=18,
                fill=theme.panel,
                outline=theme.border,
                width=1,
            )
            draw.text((pad + 24, y + 16), "基础属性", fill=theme.accent, font=f_section)
            cell_gap = 14
            cell_w = (inner_w - 48 - cell_gap * (attr_cols - 1)) // attr_cols
            cell_h = 78
            for idx, (k, v) in enumerate(attr_items):
                row_i = idx // attr_cols
                col_i = idx % attr_cols
                cx = pad + 24 + col_i * (cell_w + cell_gap)
                cy = y + 54 + row_i * (cell_h + 14)
                draw.rounded_rectangle(
                    (cx, cy, cx + cell_w, cy + cell_h),
                    radius=12,
                    fill=theme.panel_alt,
                    outline=theme.border,
                    width=1,
                )
                k_label = format_attribute_label(k, style="space")
                k_box = draw.textbbox((0, 0), k_label, font=f_stat_name)
                draw.text(
                    (cx + (cell_w - (k_box[2] - k_box[0])) // 2, cy + 10),
                    k_label,
                    fill=theme.text_secondary,
                    font=f_stat_name,
                )
                if character.rule_system == RuleSystem.DND5E_LITE:
                    val_str = f"{v} ({dnd_ability_modifier(v):+d})"
                elif character.rule_system == RuleSystem.FREEFORM:
                    val_str = f"{v:+d}"
                else:
                    val_str = str(v)
                cmt_text = format_attribute_comment(k, v, character.rule_system)
                cmt_str = f"· {cmt_text}" if cmt_text else ""
                tier = attribute_comment_tier(v, character.rule_system)
                cmt_color = (
                    theme.accent
                    if tier == "high"
                    else ((218, 122, 122) if tier == "low" else theme.text_secondary)
                )
                v_box = draw.textbbox((0, 0), val_str, font=f_stat_val)
                val_w = v_box[2] - v_box[0]
                val_h = v_box[3] - v_box[1]
                cmt_font = f_stat_cmt
                gap_vc = 8 if cmt_str else 0
                c_box = draw.textbbox((0, 0), cmt_str, font=cmt_font) if cmt_str else (0, 0, 0, 0)
                cmt_w = c_box[2] - c_box[0]
                if cmt_str and val_w + gap_vc + cmt_w > cell_w - 16:
                    cmt_font = f_stat_cmt_xs
                    gap_vc = 6
                    c_box = draw.textbbox((0, 0), cmt_str, font=cmt_font)
                    cmt_w = c_box[2] - c_box[0]
                if cmt_str and val_w + gap_vc + cmt_w > cell_w - 12:
                    avail_cmt = max(24, (cell_w - 12) - val_w - gap_vc)
                    cmt_str, cmt_font = self._fit_text(
                        draw, cmt_str, avail_cmt, size=13, min_size=11
                    )
                    c_box = draw.textbbox((0, 0), cmt_str, font=cmt_font)
                    cmt_w = c_box[2] - c_box[0]
                total_w = val_w + gap_vc + cmt_w
                start_x = max(cx + 6, cx + (cell_w - total_w) // 2)
                val_y = cy + 36
                draw.text(
                    (start_x, val_y),
                    val_str,
                    fill=theme.text_primary,
                    font=f_stat_val,
                )
                if cmt_str:
                    cmt_h = c_box[3] - c_box[1]
                    # 将评语按数值墨迹垂直居中略偏基线对齐，视觉更自然
                    val_center_y = val_y + v_box[1] + val_h / 2
                    cmt_y = int(round(val_center_y - (c_box[1] + cmt_h / 2) + 1))
                    draw.text(
                        (start_x + val_w + gap_vc, cmt_y),
                        cmt_str,
                        fill=cmt_color,
                        font=cmt_font,
                    )
            y += attrs_h + gap

        # ---------------- 4. 核心技能 / 专长 ----------------
        if skills_h:
            draw.rounded_rectangle(
                (pad, y, width - pad, y + skills_h),
                radius=18,
                fill=theme.panel,
                outline=theme.border,
                width=1,
            )
            sk_title = (
                f"核心技能与专长（展示前 {len(top_skills)} / 共 {len(character.skills)} 项）"
                if len(character.skills) > len(top_skills)
                else "核心技能与专长"
            )
            draw.text((pad + 24, y + 16), sk_title, fill=theme.accent, font=f_section)
            sk_col_w = (inner_w - 48 - 28) // 2
            for idx, (sk_name, sk_val) in enumerate(top_skills):
                col_i = idx % 2
                row_i = idx // 2
                sx = pad + 24 + col_i * (sk_col_w + 28)
                sy = y + 56 + row_i * 42
                draw.rounded_rectangle(
                    (sx, sy, sx + sk_col_w, sy + 32),
                    radius=8,
                    fill=theme.panel_alt,
                )
                v_str = (
                    f"{sk_val}%"
                    if character.rule_system == RuleSystem.COC7_LITE
                    else f"{sk_val:+d}"
                )
                vb = draw.textbbox((0, 0), v_str, font=f_body)
                sk_max_w = max(40, sk_col_w - 36 - (vb[2] - vb[0]))
                fitted_sk, sk_font = self._fit_text(draw, sk_name, sk_max_w, size=18, min_size=13)
                draw.text((sx + 14, sy + 5), fitted_sk, fill=theme.text_primary, font=sk_font)
                v_color = (
                    theme.accent
                    if (
                        (character.rule_system == RuleSystem.COC7_LITE and sk_val >= 50)
                        or (character.rule_system != RuleSystem.COC7_LITE and sk_val >= 2)
                    )
                    else theme.text_secondary
                )
                draw.text((sx + sk_col_w - 14 - (vb[2] - vb[0]), sy + 5), v_str, fill=v_color, font=f_body)
            y += skills_h + gap

        # ---------------- 5. 背包、特质与异常状态 ----------------
        draw.rounded_rectangle(
            (pad, y, width - pad, y + tags_h),
            radius=18,
            fill=theme.panel,
            outline=theme.border,
            width=1,
        )
        tags_section_title = "主动技能、行囊与状态" if ability_pills else "行囊、特质与状态"
        draw.text((pad + 24, y + 16), tags_section_title, fill=theme.accent, font=f_section)
        ty = y + 54
        if ability_pills:
            draw.text((pad + 24, ty), "职业主动技（发 /trpg 技能 查详情 · /w 用 <技能名> 释放）", fill=theme.text_secondary, font=f_small)
            ty += 26
            ty += self._draw_pills(
                draw, pad + 24, ty, inner_w - 48, ability_pills,
                (52, 42, 74), (168, 134, 224), (242, 234, 255), f_small
            ) + 14
        if character.inventory:
            draw.text((pad + 24, ty), "随身物品", fill=theme.text_secondary, font=f_small)
            ty += 26
            ty += self._draw_pills(
                draw, pad + 24, ty, inner_w - 48, character.inventory,
                theme.panel_alt, theme.border, theme.text_primary, f_small
            ) + 14
        if character.traits:
            draw.text((pad + 24, ty), "特质优势", fill=theme.text_secondary, font=f_small)
            ty += 26
            ty += self._draw_pills(
                draw, pad + 24, ty, inner_w - 48, character.traits,
                theme.accent_soft, theme.accent, theme.text_primary, f_small
            ) + 14
        if character.flaws or character.conditions:
            warn_items = [f"弱点·{x}" for x in character.flaws] + [
                f"状态·{x}" for x in character.conditions
            ]
            draw.text((pad + 24, ty), "弱点与异常", fill=theme.text_secondary, font=f_small)
            ty += 26
            self._draw_pills(
                draw, pad + 24, ty, inner_w - 48, warn_items,
                (92, 38, 42), (196, 86, 86), (255, 226, 226), f_small
            )
        y += tags_h + gap

        # ---------------- 6. 外貌、性格与背景档案 ----------------
        draw.rounded_rectangle(
            (pad, y, width - pad, y + bio_h),
            radius=18,
            fill=theme.panel,
            outline=theme.border,
            width=1,
        )
        footer_title = (
            "队友形象与档案备注"
            if character.role_type == CharacterRole.COMPANION
            else "主角形象与档案备注"
        )
        draw.text((pad + 24, y + 16), footer_title, fill=theme.accent, font=f_section)
        by = y + 54
        for line in appearance_lines:
            draw.text((pad + 24, by), line, fill=theme.accent, font=f_body)
            by += 30
        for line in personality_lines:
            draw.text((pad + 24, by), line, fill=theme.text_primary, font=f_body)
            by += 30
        for line in background_lines:
            draw.text((pad + 24, by), line, fill=theme.text_secondary, font=f_body)
            by += 30
        for line in adapt_lines:
            draw.text((pad + 24, by), line, fill=theme.text_secondary, font=f_body)
            by += 30
        y += bio_h

        # ---------------- 7. 底部水印 ----------------
        footer_text = "WHISPER TRPG · Whisper 实况跑团"
        fb = draw.textbbox((0, 0), footer_text, font=f_small)
        draw.text(
            ((width - (fb[2] - fb[0])) // 2, y + 16),
            footer_text,
            fill=theme.text_secondary,
            font=f_small,
        )

        self._output_dir.mkdir(parents=True, exist_ok=True)
        safe_id = str(character.id) if character.id is not None else f"draft_{secrets.token_hex(4)}"
        out_path = self._output_dir / f"{filename_prefix}_{safe_id}.png"
        tmp_path = out_path.with_name(f".{out_path.name}.{secrets.token_hex(4)}.tmp")
        try:
            img.save(tmp_path, format="PNG", optimize=True)
            os.replace(tmp_path, out_path)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise
        return out_path

