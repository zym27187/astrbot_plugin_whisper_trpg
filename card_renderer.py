"""Pillow 角色卡图片渲染器，支持多规则暗黑羊皮纸风格与中文字体自动探测。"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .dice import dnd_ability_modifier
from .models import CharacterRole, CharacterSheet, CharacterStatus, RuleSystem
from .rules import rule_system_label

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


class CharacterCardRenderer:
    """负责将 CharacterSheet 渲染为高颜值 PNG 角色卡图片。"""

    def __init__(self, output_dir: Path, custom_font_path: str = "") -> None:
        self._output_dir = output_dir
        self._custom_font_path = custom_font_path.strip()
        self._regular_font_path: str | None = None
        self._bold_font_path: str | None = None
        self._font_resolved = False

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
            candidates.append(self._custom_font_path)

        # 插件自带 fonts/ 目录
        plugin_fonts = Path(__file__).resolve().parent / "fonts"
        if plugin_fonts.is_dir():
            for ext in ("*.ttf", "*.otf", "*.ttc"):
                candidates.extend(str(p) for p in sorted(plugin_fonts.glob(ext)))

        # 扫描 /AstrBot/data/**/fonts 下已有字体（适配 Docker 容器复用）
        astrbot_data = Path("/AstrBot/data")
        if astrbot_data.is_dir():
            for font_dir in astrbot_data.glob("*/fonts"):
                for ext in ("*.ttf", "*.otf", "*.ttc"):
                    candidates.extend(str(p) for p in sorted(font_dir.glob(ext)))

        candidates.extend(_SYSTEM_FONT_CANDIDATES)

        for cand in candidates:
            if self._font_supports_cjk(cand):
                self._regular_font_path = cand
                break

        bold_candidates: list[str] = []
        if self._custom_font_path:
            bold_candidates.append(self._custom_font_path)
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
        return ImageFont.truetype(path, size)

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
        draw.text((x, y), label, fill=theme.text_secondary, font=font_label)
        val_text = f"{current} / {maximum}"
        v_box = draw.textbbox((0, 0), val_text, font=font_val)
        draw.text((x + w - (v_box[2] - v_box[0]), y), val_text, fill=theme.text_primary, font=font_val)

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
            t_box = draw.textbbox((0, 0), item, font=font)
            tw = t_box[2] - t_box[0]
            pw = tw + 24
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
                draw.text((cur_x + 12, cur_y + 6), item, fill=text_color, font=font)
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
            f_title = self._load_font(38, bold=True)
            f_sub = self._load_font(20, bold=False)
            f_badge = self._load_font(17, bold=True)
            f_section = self._load_font(22, bold=True)
            f_body = self._load_font(19, bold=False)
            f_stat_name = self._load_font(16, bold=True)
            f_stat_val = self._load_font(28, bold=True)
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

        # 背包 / 特质 / 弱点 / 异常状态胶囊区
        tags_h = 56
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

        # 规则徽章
        badge_str = (
            f"队友 · {theme.badge_text}"
            if character.role_type == CharacterRole.COMPANION
            else theme.badge_text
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

        # 姓名与副标题
        draw.text((text_left, y + 60), character.name, fill=theme.text_primary, font=f_title)
        extra_tag = ""
        if character.role_type == CharacterRole.COMPANION and (
            character.owner_name or character.owner_user_id
        ):
            extra_tag = f"  ｜  操控者：{character.owner_name or character.owner_user_id}"
        elif character.persona_name:
            extra_tag = f"  ｜  人格：{character.persona_name}"
        subtitle = (
            f"{character.race}  ·  {character.occupation}  ·  {character.age}岁"
            f"  ｜  {rule_system_label(character.rule_system)}{extra_tag}"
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
            bars = [
                ("生命 HP", character.hp, character.hp_max, theme.hp_color),
                ("护甲 AC", character.ac, 22, theme.san_color),
                ("精力 MP", character.mp, character.mp_max, theme.mp_color),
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
                k_box = draw.textbbox((0, 0), k, font=f_stat_name)
                draw.text(
                    (cx + (cell_w - (k_box[2] - k_box[0])) // 2, cy + 10),
                    k,
                    fill=theme.text_secondary,
                    font=f_stat_name,
                )
                if character.rule_system == RuleSystem.DND5E_LITE:
                    val_str = f"{v} ({dnd_ability_modifier(v):+d})"
                elif character.rule_system == RuleSystem.FREEFORM:
                    val_str = f"{v:+d}"
                else:
                    val_str = str(v)
                v_box = draw.textbbox((0, 0), val_str, font=f_stat_val)
                draw.text(
                    (cx + (cell_w - (v_box[2] - v_box[0])) // 2, cy + 34),
                    val_str,
                    fill=theme.text_primary,
                    font=f_stat_val,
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
            draw.text((pad + 24, y + 16), "核心技能与专长", fill=theme.accent, font=f_section)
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
                draw.text((sx + 14, sy + 5), sk_name, fill=theme.text_primary, font=f_body)
                v_str = (
                    f"{sk_val}%"
                    if character.rule_system == RuleSystem.COC7_LITE
                    else f"{sk_val:+d}"
                )
                v_color = (
                    theme.accent
                    if (
                        (character.rule_system == RuleSystem.COC7_LITE and sk_val >= 50)
                        or (character.rule_system != RuleSystem.COC7_LITE and sk_val >= 2)
                    )
                    else theme.text_secondary
                )
                vb = draw.textbbox((0, 0), v_str, font=f_body)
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
        draw.text((pad + 24, y + 16), "行囊与状态标签", fill=theme.accent, font=f_section)
        ty = y + 54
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
        footer_text = "WHISPER TRPG · 脑内低语第一视角跑团系统"
        fb = draw.textbbox((0, 0), footer_text, font=f_small)
        draw.text(
            ((width - (fb[2] - fb[0])) // 2, y + 16),
            footer_text,
            fill=theme.text_secondary,
            font=f_small,
        )

        self._output_dir.mkdir(parents=True, exist_ok=True)
        safe_id = character.id if character.id is not None else "draft"
        out_path = self._output_dir / f"{filename_prefix}_{safe_id}.png"
        img.save(out_path, format="PNG", optimize=True)
        return out_path

    def render_command_manual(self, *, force: bool = False) -> Path | None:
        """渲染固定缓存的《脑内低语 · 指令速查图》（常用命令高亮，内容不变直接复用缓存）。

        Args:
            force: 是否忽略已有缓存强制重新渲染。

        Returns:
            成功返回 PNG 图片路径；无可用中文字体或渲染失败返回 None。
        """
        reg, _ = self._discover_fonts()
        if not reg:
            return None

        # 1. 高频常用命令（顶部亮金高亮 2x4 卡片区）
        hot_commands: list[tuple[str, str, str]] = [
            ("/w 1~3 或 /w <内容>", "每回合必用", "选预设行动或自由低语；在队群友直接驱动队友行动"),
            ("/trpg 立即行动", "加速推进", "提前结束 35 秒低语收集倒计时，或让主角立刻行动"),
            ("/trpg 梗概 / 状态", "跟团速览", "梗概看零剧透前情提要；状态查倒计时、战况血条与线索"),
            ("/trpg 角色卡", "主角面板", "查看主角最新角色卡图片、背包物品、属性与状态"),
            ("/trpg 队友卡 [@群友]", "队友面板", "查队友卡；后接 随机/定制/改名 可车卡或改队友名"),
            ("/trpg 队伍", "阵容编制", "查看筹备集结或当前在团全员阵容与人数上限"),
            ("/trpg 暂停 / 继续", "随时启停", "挂起存档不打扰群聊；发继续或 /w 随时唤醒续跑"),
            ("/trpg 选团 <模组名>", "开团起点", "先选定本局剧本并锁定规则（发 /trpg 模组 看目录）"),
        ]

        # 2. 四步开团标准流程
        quick_steps: list[tuple[str, str, str]] = [
            ("STEP 1 · 绑定群聊", "/trpg 绑定", "管理员首次启用"),
            ("STEP 2 · 选定剧本", "/trpg 选团 <模组>", "锁定规则与世界观"),
            ("STEP 3 · 车卡锁定", "/trpg 车卡 随机 → 确认", "队友可 /trpg 入队"),
            ("STEP 4 · 正式启程", "/trpg 开团", "开启第一视角冒险"),
        ]

        # 3. 完整分类指令速查（2x2 象限，tuple 第 3 项为是否常用高亮）
        categories: list[tuple[str, str, list[tuple[str, str, bool]]]] = [
            (
                "选团筹备与主角车卡",
                "先选团 · 再车卡 · 一团一卡",
                [
                    ("/trpg 模组", "查看全部内置剧本与推荐人数", False),
                    ("/trpg 选团 <模组/主题> [规则]", "选定本局剧本（选团 取消 清空）", True),
                    ("/trpg 车卡 随机 [职业]", "按模组世界观本地化随机车卡", True),
                    ("/trpg 车卡 定制 <描述>", "结合当前人格与模组定制主角卡", False),
                    ("/trpg 车卡 向导", "2 步交互车卡（支持答 继承）", False),
                    ("/trpg 车卡 确认", "锁定本局主角卡并异步画立绘", True),
                    ("/trpg 微调 <描述>", "手动微调主角外貌、服饰或身份", False),
                ],
            ),
            (
                "群友队友与组队（支持 @TA 代操作）",
                "单团最多 5 人 · 在线自操 / 离线托管",
                [
                    ("/trpg 队友卡 [@TA] 随机 [职业]", "随机车队友卡并自动润色外貌背景", True),
                    ("/trpg 队友卡 [@TA] 定制 <描述>", "按自然语言定制独立随行队友", False),
                    ("/trpg 队友卡 [@TA] 改名 <新名>", "修改队友名，保留属性与立绘（别名 队友改名）", False),
                    ("/trpg 入队 [@TA]", "开团前集结；开团中候补剧情合流", True),
                    ("/trpg 退队 [@TA / 角色名]", "开团前直接移出；开团中体面退场", False),
                    ("/trpg 锁队 / 解锁", "管理员开关本局中途入队权限", False),
                    ("/trpg 立绘 / 队友立绘 [@TA]", "异步绘制或重画日系半身立绘", False),
                    ("/trpg 设主角立绘 / 设立绘 [@TA]", "附带或引用图片零成本设立绘", False),
                ],
            ),
            (
                "实况跑团与互动查询",
                "低语 35 秒汇总 · 遇敌自动先攻战斗 · 濒死 2 回合抢救",
                [
                    ("/w 1~3 或 /w <内容>", "脑内低语或队友行动（别名 /低语 /行动）", True),
                    ("/trpg 立即行动", "立刻汇总结算，不等倒计时结束", True),
                    ("/trpg 梗概（进度 / 前情提要）", "一分钟零剧透前情提要与快速跟团指引", True),
                    ("/trpg 状态", "查进度、战斗先攻/敌方血条、倒计时与全队状态", True),
                    ("/trpg 队伍", "查全队成员血量、编制与在队状态", True),
                    ("/trpg 角色卡 / 队友卡 [@TA]", "查看主角或群友最新角色卡图片", False),
                    ("/trpg 画图 [补充视角]", "随时为当前剧情补画一张场景 CG", False),
                ],
            ),
            (
                "团务控制与历史存档",
                "连 3 回合无人自动休眠 · 结团自动归档",
                [
                    ("/trpg 开团 [变体/原版]", "正式启程（二周目起自动启用词缀）", True),
                    ("/trpg 暂停 / 继续", "挂起存档（默认限管理）或随时恢复", True),
                    ("/trpg 回溯", "撤回上一回合快照（默认限管理防误触）", False),
                    ("/trpg 战报", "导出当前或上一局的精彩跑团战报", False),
                    ("/trpg 结束", "管理员强制结团并自动归档本局卡", False),
                    ("/trpg 绑定 / 解绑", "管理员启用或解除本群跑团监听", False),
                ],
            ),
        ]

        # 基于内容与布局版本生成稳定哈希，内容不变时直接复用固定渲染图
        spec_payload = {
            "v": 1,
            "hot": hot_commands,
            "steps": quick_steps,
            "cats": categories,
        }
        digest = hashlib.sha256(
            json.dumps(spec_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:10]
        self._output_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._output_dir / f"command_manual_{digest}.png"
        if not force and out_path.is_file() and out_path.stat().st_size > 10_000:
            return out_path

        # 暗黑羊皮纸烫金视觉配色（与角色卡同源风格）
        bg = (22, 16, 14)
        panel = (34, 25, 21)
        hot_bg = (49, 34, 25)
        hot_card_bg = (58, 40, 28)
        border = (128, 92, 58)
        border_gold = (224, 174, 90)
        accent = (234, 184, 98)
        accent_bright = (252, 216, 138)
        badge_hot_bg = (168, 66, 48)
        badge_gold_bg = (156, 110, 48)
        text_primary = (246, 238, 224)
        text_secondary = (194, 174, 152)
        text_muted = (152, 134, 116)
        step_bg = (42, 31, 25)
        cmd_pill_bg = (64, 46, 33)

        width = 1080
        pad = 36
        inner_w = width - pad * 2
        gap = 20

        try:
            f_title = self._load_font(38, bold=True)
            f_sub = self._load_font(17)
            f_sec = self._load_font(22, bold=True)
            f_sec_sub = self._load_font(15)
            f_hot_cmd = self._load_font(20, bold=True)
            f_hot_desc = self._load_font(15)
            f_badge = self._load_font(13, bold=True)
            f_step_no = self._load_font(14, bold=True)
            f_step_cmd = self._load_font(16, bold=True)
            f_step_desc = self._load_font(14)
            f_cat_title = self._load_font(20, bold=True)
            f_cmd = self._load_font(16, bold=True)
            f_cmd_desc = self._load_font(15)
            f_footer = self._load_font(14)
        except Exception as exc:
            logger.warning("加载指令速查图字体失败: %s", exc)
            return None

        probe = Image.new("RGB", (width, 120), bg)
        pdraw = ImageDraw.Draw(probe)

        # ---- 预计算各区块高度 ----
        header_h = 136

        # 区块 1：高频常用命令（2 列 × 4 行）
        hot_cols = 2
        hot_gap = 14
        hot_card_w = (inner_w - 40 - hot_gap) // hot_cols
        hot_card_heights: list[int] = []
        hot_wrapped: list[list[str]] = []
        for _, _, desc in hot_commands:
            lines = self._wrap_text(pdraw, desc, f_hot_desc, hot_card_w - 34)
            hot_wrapped.append(lines)
            hot_card_heights.append(54 + len(lines) * 23 + 12)
        hot_row_heights: list[int] = []
        for r in range(0, len(hot_commands), hot_cols):
            hot_row_heights.append(max(hot_card_heights[r : r + hot_cols]))
        hot_panel_h = 66 + sum(hot_row_heights) + hot_gap * (len(hot_row_heights) - 1) + 22

        # 区块 2：4 步开团流程
        steps_panel_h = 148

        # 区块 3：2×2 分类完整指令速查
        cat_gap = 16
        cat_col_w = (inner_w - cat_gap) // 2
        cat_item_layouts: list[list[tuple[str, list[str], bool, int]]] = []
        cat_panel_heights: list[int] = []
        for _, _, items in categories:
            item_rows: list[tuple[str, list[str], bool, int]] = []
            body_h = 0
            for cmd, desc, is_hot in items:
                d_lines = self._wrap_text(pdraw, desc, f_cmd_desc, cat_col_w - 44)
                row_h = 28 + len(d_lines) * 22 + 12
                item_rows.append((cmd, d_lines, is_hot, row_h))
                body_h += row_h
            cat_item_layouts.append(item_rows)
            cat_panel_heights.append(74 + body_h + 14)

        cat_row0_h = max(cat_panel_heights[0], cat_panel_heights[1])
        cat_row1_h = max(cat_panel_heights[2], cat_panel_heights[3])
        footer_h = 54

        total_h = (
            pad
            + header_h
            + gap
            + hot_panel_h
            + gap
            + steps_panel_h
            + gap
            + cat_row0_h
            + cat_gap
            + cat_row1_h
            + footer_h
            + pad
        )

        # ---- 正式绘制 ----
        img = Image.new("RGB", (width, total_h), bg)
        draw = ImageDraw.Draw(img)

        # 外框双层古铜金装饰边
        draw.rounded_rectangle(
            (14, 14, width - 14, total_h - 14),
            radius=26,
            outline=border,
            width=2,
        )
        draw.rounded_rectangle(
            (20, 20, width - 20, total_h - 20),
            radius=22,
            outline=(74, 54, 38),
            width=1,
        )

        y = pad

        # ---------------- 1. 顶部 Hero 标题卡 ----------------
        draw.rounded_rectangle(
            (pad, y, width - pad, y + header_h),
            radius=20,
            fill=panel,
            outline=border_gold,
            width=2,
        )
        draw.rounded_rectangle(
            (pad + 18, y + 20, pad + 26, y + header_h - 20),
            radius=4,
            fill=accent,
        )
        badge_txt = "WHISPER TRPG · 脑内低语指令速查"
        bb = draw.textbbox((0, 0), badge_txt, font=f_badge)
        bw = (bb[2] - bb[0]) + 24
        draw.rounded_rectangle(
            (pad + 42, y + 18, pad + 42 + bw, y + 44),
            radius=10,
            fill=badge_gold_bg,
        )
        draw.text((pad + 54, y + 23), badge_txt, fill=(255, 248, 232), font=f_badge)

        # 右上角常用高亮徽章
        rt_txt = "★ 常用高频指令已置顶高亮"
        rb = draw.textbbox((0, 0), rt_txt, font=f_badge)
        rw = (rb[2] - rb[0]) + 26
        draw.rounded_rectangle(
            (width - pad - 22 - rw, y + 18, width - pad - 22, y + 44),
            radius=10,
            fill=badge_hot_bg,
        )
        draw.text(
            (width - pad - 22 - rw + 13, y + 23),
            rt_txt,
            fill=(255, 244, 236),
            font=f_badge,
        )

        draw.text((pad + 42, y + 52), "脑内低语 · 跑团命令一览", fill=text_primary, font=f_title)
        draw.text(
            (pad + 42, y + 102),
            "Bot 第一视角主角  ·  群友脑内低语参谋  ·  随行队友并肩作战  ·  先选团再车卡（一团一卡）",
            fill=text_secondary,
            font=f_sub,
        )
        y += header_h + gap

        # ---------------- 2. 高频常用命令（亮金突出区） ----------------
        draw.rounded_rectangle(
            (pad, y, width - pad, y + hot_panel_h),
            radius=20,
            fill=hot_bg,
            outline=border_gold,
            width=2,
        )
        draw.text((pad + 22, y + 18), "★ 高频常用命令（日常跑团最常用）", fill=accent_bright, font=f_sec)
        sub_tip = "记住这 8 条即可顺畅游玩"
        sb = draw.textbbox((0, 0), sub_tip, font=f_sec_sub)
        draw.text(
            (width - pad - 22 - (sb[2] - sb[0]), y + 23),
            sub_tip,
            fill=text_secondary,
            font=f_sec_sub,
        )

        hy = y + 60
        for r_idx, row_h in enumerate(hot_row_heights):
            for c_idx in range(hot_cols):
                idx = r_idx * hot_cols + c_idx
                if idx >= len(hot_commands):
                    break
                cmd_text, tag_text, _ = hot_commands[idx]
                desc_lines = hot_wrapped[idx]
                cx = pad + 20 + c_idx * (hot_card_w + hot_gap)
                draw.rounded_rectangle(
                    (cx, hy, cx + hot_card_w, hy + row_h),
                    radius=14,
                    fill=hot_card_bg,
                    outline=border_gold,
                    width=1,
                )
                # 左侧亮金高亮条
                draw.rounded_rectangle(
                    (cx + 8, hy + 12, cx + 13, hy + row_h - 12),
                    radius=3,
                    fill=accent_bright,
                )
                # 指令名（亮金加粗）
                draw.text((cx + 22, hy + 13), cmd_text, fill=accent_bright, font=f_hot_cmd)
                # 右上角功能角标
                tb = draw.textbbox((0, 0), tag_text, font=f_badge)
                tw = (tb[2] - tb[0]) + 16
                draw.rounded_rectangle(
                    (cx + hot_card_w - 12 - tw, hy + 13, cx + hot_card_w - 12, hy + 36),
                    radius=8,
                    fill=badge_hot_bg if idx in (0, 1) else (88, 62, 38),
                )
                draw.text(
                    (cx + hot_card_w - 12 - tw + 8, hy + 17),
                    tag_text,
                    fill=(255, 244, 232),
                    font=f_badge,
                )
                dy = hy + 46
                for line in desc_lines:
                    draw.text((cx + 22, dy), line, fill=text_primary, font=f_hot_desc)
                    dy += 23
            hy += row_h + hot_gap
        y += hot_panel_h + gap

        # ---------------- 3. 4 步开团标准流程 ----------------
        draw.rounded_rectangle(
            (pad, y, width - pad, y + steps_panel_h),
            radius=18,
            fill=panel,
            outline=border,
            width=1,
        )
        draw.text((pad + 22, y + 16), "四步快速开团流程", fill=accent, font=f_sec)
        arrow_w = 24
        step_w = (inner_w - 44 - arrow_w * 3) // 4
        sy = y + 54
        step_h = 78
        for idx, (st_no, st_cmd, st_desc) in enumerate(quick_steps):
            sx = pad + 22 + idx * (step_w + arrow_w)
            draw.rounded_rectangle(
                (sx, sy, sx + step_w, sy + step_h),
                radius=12,
                fill=step_bg,
                outline=(104, 76, 50),
                width=1,
            )
            draw.text((sx + 12, sy + 9), st_no, fill=accent, font=f_step_no)
            draw.text((sx + 12, sy + 30), st_cmd, fill=text_primary, font=f_step_cmd)
            draw.text((sx + 12, sy + 53), st_desc, fill=text_muted, font=f_step_desc)
            if idx < 3:
                ax = sx + step_w + 2
                draw.text((ax, sy + 24), "→", fill=accent, font=f_sec)
        y += steps_panel_h + gap

        # ---------------- 4. 完整分类指令速查（2x2 象限） ----------------
        def _draw_category_panel(cat_idx: int, px: int, py: int, ph: int) -> None:
            cat_title, cat_sub, _ = categories[cat_idx]
            rows = cat_item_layouts[cat_idx]
            draw.rounded_rectangle(
                (px, py, px + cat_col_w, py + ph),
                radius=18,
                fill=panel,
                outline=border,
                width=1,
            )
            draw.text((px + 20, py + 16), cat_title, fill=accent, font=f_cat_title)
            draw.text((px + 20, py + 43), cat_sub, fill=text_muted, font=f_sec_sub)
            draw.line((px + 20, py + 66, px + cat_col_w - 20, py + 66), fill=(72, 54, 40), width=1)

            iy = py + 76
            for cmd, d_lines, is_hot, row_h in rows:
                if is_hot:
                    # 常用命令在完整列表里加浅金底胶囊提示
                    cmd_label = f"★ {cmd}"
                    cb = draw.textbbox((0, 0), cmd_label, font=f_cmd)
                    cw = min(cat_col_w - 40, (cb[2] - cb[0]) + 18)
                    draw.rounded_rectangle(
                        (px + 18, iy - 4, px + 18 + cw, iy + 24),
                        radius=8,
                        fill=cmd_pill_bg,
                        outline=(152, 112, 62),
                        width=1,
                    )
                    draw.text((px + 26, iy), cmd_label, fill=accent_bright, font=f_cmd)
                else:
                    draw.text((px + 22, iy), cmd, fill=text_primary, font=f_cmd)
                dy = iy + 28
                for line in d_lines:
                    draw.text((px + 22, dy), line, fill=text_secondary, font=f_cmd_desc)
                    dy += 22
                iy += row_h

        _draw_category_panel(0, pad, y, cat_row0_h)
        _draw_category_panel(1, pad + cat_col_w + cat_gap, y, cat_row0_h)
        y += cat_row0_h + cat_gap
        _draw_category_panel(2, pad, y, cat_row1_h)
        _draw_category_panel(3, pad + cat_col_w + cat_gap, y, cat_row1_h)
        y += cat_row1_h

        # ---------------- 5. 底部提示水印 ----------------
        footer_text = "随时发送 /trpg 帮助 或 /跑团说明 呼出本图  ｜  默认合并转发防刷屏  ｜  WHISPER TRPG"
        fb = draw.textbbox((0, 0), footer_text, font=f_footer)
        draw.text(
            ((width - (fb[2] - fb[0])) // 2, y + 18),
            footer_text,
            fill=text_muted,
            font=f_footer,
        )

        # 顺手清理旧版本缓存图避免堆积
        for old in self._output_dir.glob("command_manual_*.png"):
            if old != out_path:
                try:
                    old.unlink()
                except OSError:
                    pass

        img.save(out_path, format="PNG", optimize=True)
        return out_path
