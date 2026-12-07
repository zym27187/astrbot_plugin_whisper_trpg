"""《Whisper 实况跑团 · 高清指令速查图》固定缓存渲染 Mixin。"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
from pathlib import Path

from PIL import Image, ImageDraw

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)


class ManualRendererMixin:
    """负责绘制带高频高亮与哈希缓存的《Whisper 实况跑团 · 指令速查图》。"""

    def render_command_manual(self, *, force: bool = False) -> Path | None:
        """渲染固定缓存的《Whisper 实况跑团 · 指令速查图》（常用命令高亮，内容不变直接复用缓存）。

        Args:
            force: 是否忽略已有缓存强制重新渲染。

        Returns:
            成功返回 PNG 图片路径；无可用中文字体或渲染失败返回 None。
        """
        reg, _ = self._discover_fonts()
        if not reg:
            return None

        # 0. 简易游玩概述（3 列并排卡片：玩法核心 / 怎么控制人物 / 回合与主动技）
        overview_cards: list[tuple[str, str, list[str]]] = [
            (
                "玩法核心 · 谁在冒险",
                "第一视角 + 真随机引擎",
                [
                    "• Bot 化身第一视角主角推进剧情，独立主持人（CoC 称 KP / D&D 称 DM）主持世界与隐秘主线。",
                    "• 所有检定、先攻战斗、伤害与治疗均由真随机骰子引擎权威结算。",
                    "• 严格「先选团再车卡 · 一团一卡」，结团后角色卡与战报自动归档。",
                ],
            ),
            (
                "怎么控制人物（两种身份）",
                "参谋低语 / 亲操队友",
                [
                    "• 【未入队 · 脑内低语】发 /w 1~3 或 /w <建议> 给主角支招，主角会按性格综合拍板。",
                    "• 【已入队 · 亲操队友】先车队友卡并 /trpg 入队，之后你的 /w 直接驱动自己队友行动，他人低语无法覆盖！",
                    "• 队友离线时自动由 AI 托管配合，不卡团也不送死。",
                ],
            ),
            (
                "回合节奏与主动技能",
                "随时可插手 · 不刷屏",
                [
                    "• 首条 /w 默认 35 秒汇总（/trpg 立即行动 可秒推）；默认 120 秒无人干预自动推进，连 3 轮无人自动休眠。",
                    "• D&D/CoC 职业自带招牌技与高阶觉醒：/trpg 技能 查看，/w 用 <技能名> 释放；Freeform 按特质自由发挥。",
                    "• 战斗濒死留 2 回合抢救窗口；非战斗可发 /trpg 休整 回血回蓝清冷却（长休有冷却与次数上限）。",
                ],
            ),
        ]

        # 1. 高频常用命令（顶部亮金高亮 2x4 卡片区）
        hot_commands: list[tuple[str, str, str]] = [
            ("/w 1~3 / /w 用 <技能名>", "每回合必用", "选预设、自由低语或主动释放职业招牌/高阶技"),
            ("/trpg 技能 [@群友]", "主动技能", "查看 D&D/CoC 职业招牌技与觉醒条件（Freeform 查特质）"),
            ("/trpg 立即行动", "加速推进", "提前结束 35 秒低语收集倒计时，或让主角立刻行动"),
            ("/trpg 梗概 / 状态", "跟团速览", "梗概看零剧透前情提要；状态查倒计时、战况血条与线索"),
            ("/trpg 角色卡 / 队友卡", "角色面板", "查看主角或 @TA 队友卡面、主动技、背包与属性"),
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
                    ("/trpg 车卡 向导", "2 步交互车卡（/trpg 车卡 答 <内容> / 继承 / 取消）", False),
                    ("/trpg 车卡 确认", "锁定本局主角卡并异步画立绘", True),
                    ("/trpg 微调 <描述>", "手动微调主角外貌、服饰或身份", False),
                ],
            ),
            (
                "群友队友与组队（支持 @TA 代操作）",
                "默认单团最多 5 人 · 在线自操 / 离线托管",
                [
                    ("/trpg 队友卡 [@TA] 随机 [职业]", "随机车队友卡并自动润色外貌背景", True),
                    ("/trpg 队友卡 [@TA] 定制 <描述>", "按自然语言定制独立随行队友", False),
                    ("/trpg 队友卡 [@TA] 改名 <新名>", "修改队友名，保留属性与立绘（别名 队友改名）", False),
                    ("/trpg 队友卡 [@TA] 微调 <描述>", "微调队友外貌、装扮或背景，不改属性", False),
                    ("/trpg 入队 [@TA]", "开团前集结；开团中候补剧情合流", True),
                    ("/trpg 退队 [@TA / 角色名]", "开团前直接移出；开团中体面退场", False),
                    ("/trpg 锁队 / 解锁", "管理员开关本局中途入队权限", False),
                    ("/trpg 立绘 / 队友立绘 [@TA]", "异步绘制或重画日系半身立绘", False),
                    ("/trpg 设主角立绘 / 设立绘 [@TA]", "附带或引用图片零成本设立绘", False),
                ],
            ),
            (
                "实况跑团与互动查询",
                "默认 35 秒汇总 · 遇敌自动先攻战斗 · 濒死 2 回合抢救",
                [
                    ("/w 1~3 或 /w 用 <技能名>", "低语/队友行动或施放技能（/w 撤回 可撤回本人待结算低语）", True),
                    ("/trpg 技能 [@TA / 主角]", "查看职业招牌技、蓝耗冷却与高阶技觉醒条件", True),
                    ("/trpg 立即行动", "立刻汇总结算，不等倒计时结束", True),
                    ("/trpg 梗概（进度 / 前情提要）", "一分钟零剧透前情提要与快速跟团指引", True),
                    ("/trpg 状态", "查进度、战斗先攻/敌方血条、倒计时与全队状态", True),
                    ("/trpg 队伍", "查全队成员血量、编制与在队状态", True),
                    ("/trpg 角色卡 / 队友卡 [@TA]", "查看主角或群友最新角色卡图片与主动技", False),
                    ("/trpg 休整 [短休/长休]", "扎营回血回蓝清 CD，长休结算成长（管理/在队队友可用）", False),
                    ("/trpg 等级 [@TA / 主角]", "查看 D&D 冒险等级、XP 进度与下级预告（升级自动加点）", False),
                    ("/trpg 掷骰 [1d100 / 技能]", "自由娱乐掷骰或自主过检定（别名 检定/r）", False),
                    ("/trpg 画图 [补充视角]", "随时为当前剧情补画一张场景 CG", False),
                ],
            ),
            (
                "团务控制与历史存档",
                "连 3 回合无人自动休眠 · 结团自动归档",
                [
                    ("/trpg 开团 [变体/原版]", "正式启程（二周目起自动启用词缀）", True),
                    ("/trpg 暂停 / 继续", "挂起存档（默认限管理）或随时恢复", True),
                    ("/trpg 回溯 / 清空低语", "撤回上一回合或清空待结算低语队列（默认限管理）", False),
                    ("/trpg 战报 [列表 / 序号]", "查看最近或历届跑团战报目录与详情", False),
                    ("/trpg 档案 [序号 / 清理 / 删除]", "翻看历代归档卡面，管理可安全清理未参团废卡", False),
                    ("/trpg 结束 / 结束战斗", "管理员强制结团或纠偏结束当前战斗轮", False),
                    ("/trpg 绑定 / 解绑", "管理员启用或解除本群跑团监听", False),
                ],
            ),
        ]

        # 基于内容与布局版本生成稳定哈希，内容不变时直接复用固定渲染图
        spec_payload = {
            "v": 5,
            "overview": overview_cards,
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
            f_hot_desc = self._load_font(15)
            f_badge = self._load_font(13, bold=True)
            f_step_no = self._load_font(14, bold=True)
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

        # 区块 0：简易游玩概述与人物控制指南（3 列卡片）
        ov_cols = 3
        ov_gap = 14
        ov_card_w = (inner_w - 40 - ov_gap * (ov_cols - 1)) // ov_cols
        ov_wrapped: list[list[list[str]]] = []
        ov_card_heights: list[int] = []
        for _, _, bullets in overview_cards:
            bullet_lines = [
                self._wrap_text(pdraw, b, f_step_desc, ov_card_w - 28) for b in bullets
            ]
            ov_wrapped.append(bullet_lines)
            total_lines = sum(len(lines) for lines in bullet_lines)
            bullet_gaps = max(0, len(bullet_lines) - 1) * 6
            ov_card_heights.append(66 + total_lines * 21 + bullet_gaps + 14)
        ov_card_h = max(ov_card_heights)
        overview_panel_h = 62 + ov_card_h + 20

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
            + overview_panel_h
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
        badge_txt = "WHISPER TRPG · 实况跑团指令速查"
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

        draw.text((pad + 42, y + 52), "Whisper 实况跑团 · 命令一览", fill=text_primary, font=f_title)
        draw.text(
            (pad + 42, y + 102),
            "Bot 第一视角主角  ·  群友脑内低语参谋  ·  随行队友并肩作战  ·  先选团再车卡（一团一卡）",
            fill=text_secondary,
            font=f_sub,
        )
        y += header_h + gap

        # ---------------- 1.5 简易游玩概述（怎么玩 & 怎么控制人物） ----------------
        draw.rounded_rectangle(
            (pad, y, width - pad, y + overview_panel_h),
            radius=20,
            fill=panel,
            outline=border,
            width=1,
        )
        draw.text((pad + 22, y + 18), "简易游玩概述 · 怎么玩 & 怎么控制人物", fill=accent, font=f_sec)
        ov_tip = "10 秒上手核心机制"
        ov_tb = draw.textbbox((0, 0), ov_tip, font=f_sec_sub)
        draw.text(
            (width - pad - 22 - (ov_tb[2] - ov_tb[0]), y + 23),
            ov_tip,
            fill=text_muted,
            font=f_sec_sub,
        )

        ovy = y + 58
        for idx, (ov_title, ov_sub, _) in enumerate(overview_cards):
            ox = pad + 20 + idx * (ov_card_w + ov_gap)
            is_ctrl = idx == 1
            draw.rounded_rectangle(
                (ox, ovy, ox + ov_card_w, ovy + ov_card_h),
                radius=14,
                fill=(48, 34, 26) if is_ctrl else step_bg,
                outline=border_gold if is_ctrl else (104, 76, 50),
                width=1,
            )
            # 顶部短装饰条
            draw.rounded_rectangle(
                (ox + 14, ovy + 12, ox + 52, ovy + 16),
                radius=2,
                fill=accent_bright if is_ctrl else accent,
            )
            draw.text(
                (ox + 14, ovy + 22),
                ov_title,
                fill=accent_bright if is_ctrl else text_primary,
                font=f_cmd,
            )
            draw.text((ox + 14, ovy + 44), ov_sub, fill=accent if is_ctrl else text_muted, font=f_badge)
            by = ovy + 66
            for b_idx, lines in enumerate(ov_wrapped[idx]):
                for line in lines:
                    draw.text((ox + 14, by), line, fill=text_primary if is_ctrl else text_secondary, font=f_step_desc)
                    by += 21
                if b_idx < len(ov_wrapped[idx]) - 1:
                    by += 6
        y += overview_panel_h + gap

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
                # 右上角功能角标（先算角标宽度，避免长指令名撞上角标）
                tb = draw.textbbox((0, 0), tag_text, font=f_badge)
                tw = (tb[2] - tb[0]) + 16
                cmd_max_w = max(80, hot_card_w - 22 - 12 - tw - 10)
                fitted_cmd, hot_cmd_font = self._fit_text(
                    draw, cmd_text, cmd_max_w, size=18, min_size=13, bold=True
                )
                draw.text((cx + 22, hy + 13), fitted_cmd, fill=accent_bright, font=hot_cmd_font)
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
            fitted_st_cmd, st_cmd_font = self._fit_text(
                draw, st_cmd, step_w - 24, size=16, min_size=12, bold=True
            )
            draw.text((sx + 12, sy + 30), fitted_st_cmd, fill=text_primary, font=st_cmd_font)
            fitted_st_desc, st_desc_font = self._fit_text(
                draw, st_desc, step_w - 24, size=13, min_size=11
            )
            draw.text((sx + 12, sy + 53), fitted_st_desc, fill=text_muted, font=st_desc_font)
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
                    # 常用命令在完整列表里加浅金底胶囊提示（同步限制文字与胶囊宽度）
                    cmd_label = f"★ {cmd}"
                    fitted_lbl, lbl_font = self._fit_text(
                        draw, cmd_label, cat_col_w - 58, size=17, min_size=13, bold=True
                    )
                    cb = draw.textbbox((0, 0), fitted_lbl, font=lbl_font)
                    cw = min(cat_col_w - 40, (cb[2] - cb[0]) + 18)
                    draw.rounded_rectangle(
                        (px + 18, iy - 4, px + 18 + cw, iy + 24),
                        radius=8,
                        fill=cmd_pill_bg,
                        outline=(152, 112, 62),
                        width=1,
                    )
                    draw.text((px + 26, iy), fitted_lbl, fill=accent_bright, font=lbl_font)
                else:
                    fitted_cmd, cmd_font = self._fit_text(
                        draw, cmd, cat_col_w - 44, size=17, min_size=13, bold=True
                    )
                    draw.text((px + 22, iy), fitted_cmd, fill=text_primary, font=cmd_font)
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
