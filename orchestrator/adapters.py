"""AstrBot 平台消息转发适配器、人格读取适配器与使用手册载荷构造器。"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from astrbot.api import logger
from astrbot.api.event import MessageChain
from astrbot.api.message_components import Image, Node, Nodes, Plain
from astrbot.api.star import Context

from ..core.models import BotPersonaProfile
from .types import ForwardSegment, ReplyPayload


def build_forward_nodes(payload: ReplyPayload, bot_self_id: str = "") -> list[Node]:
    """将 ReplyPayload 转换为 QQ 合并转发 Node 列表（文本与图片分别独立成节点确保兼容性）。"""
    segments = list(payload.segments)
    if not segments:
        if payload.text:
            segments.append(ForwardSegment(sender="🎭 Whisper 实况跑团", text=payload.text))
        if payload.image_path is not None and payload.image_path.is_file():
            segments.append(
                ForwardSegment(sender="🖼️ 角色卡面", image_path=payload.image_path)
            )

    nodes: list[Node] = []
    uid = bot_self_id.strip() if bot_self_id and str(bot_self_id).strip() != "0" else ""

    def _make_node(content: list[Any], sender_name: str) -> Node:
        if uid:
            return Node(content=content, name=sender_name, uin=uid)
        return Node(content=content, name=sender_name)

    for seg in segments:
        name = seg.sender.strip() or "🎭 Whisper 实况跑团"
        if seg.text.strip():
            nodes.append(_make_node([Plain(seg.text.strip())], name))
        if seg.image_path is not None and seg.image_path.is_file():
            nodes.append(_make_node([Image.fromFileSystem(str(seg.image_path))], name))

    if not nodes:
        nodes.append(_make_node([Plain("（无内容）")], "🎭 Whisper 实况跑团"))
    return nodes


class AstrBotGroupMessenger:
    """基于 AstrBot Context.send_message 的群聊主动推送适配器（默认多分段合并转发）。"""

    def __init__(
        self,
        context: Context,
        *,
        use_forward: bool = True,
        self_id_getter: Any = None,
    ) -> None:
        self._context = context
        self._use_forward = use_forward
        self._self_id_getter = self_id_getter

    async def send(self, group_umo: str, payload: ReplyPayload) -> None:
        if self._use_forward:
            bot_uid = self._self_id_getter(group_umo) if callable(self._self_id_getter) else ""
            nodes = build_forward_nodes(payload, bot_self_id=bot_uid)
            try:
                chain = MessageChain([Nodes(nodes=nodes)]).use_t2i(False)
                ok = await self._context.send_message(group_umo, chain)
                if ok is not False:
                    return
                logger.warning("合并转发主动推送返回 False，自动降级为普通消息: umo=%s", group_umo)
            except Exception as exc:
                logger.warning("合并转发主动推送异常，自动降级为普通消息: %s", exc)

        chain = MessageChain().use_t2i(False)
        has_content = False
        if payload.text:
            chain.message(payload.text)
            has_content = True
        seen_imgs: set[str] = set()
        img_candidates: list[Path] = []
        if payload.segments:
            for seg in payload.segments:
                if seg.image_path is not None and seg.image_path.is_file():
                    img_candidates.append(seg.image_path)
        elif payload.image_path is not None and payload.image_path.is_file():
            img_candidates.append(payload.image_path)
        for img_p in img_candidates:
            key = str(img_p)
            if key in seen_imgs:
                continue
            seen_imgs.add(key)
            chain.file_image(key)
            has_content = True
        if not has_content:
            chain.message("（无内容）")
        await self._context.send_message(group_umo, chain)


class AstrBotPersonaProvider:
    """读取 AstrBot 当前会话正在使用人格（含外貌与性格提示词）的适配器。"""

    def __init__(self, context: Context, override_persona_id: str = "") -> None:
        self._context = context
        self._override_persona_id = override_persona_id.strip()

    @staticmethod
    def _extract_profile(persona: Any, fallback_id: str = "") -> BotPersonaProfile | None:
        if persona is None:
            return None
        if isinstance(persona, dict):
            raw_name = str(persona.get("name") or persona.get("persona_id") or "").strip()
            prompt = str(persona.get("prompt") or persona.get("system_prompt") or "").strip()
        else:
            raw_name = str(
                getattr(persona, "name", None)
                or getattr(persona, "persona_id", None)
                or ""
            ).strip()
            prompt = str(
                getattr(persona, "prompt", None) or getattr(persona, "system_prompt", None) or ""
            ).strip()
        # 必须从 persona 对象本身实际提取出名称或提示词，避免空对象凭 fallback_id 伪造有效人格
        if not raw_name and not prompt:
            return None
        name = raw_name or fallback_id
        return BotPersonaProfile(
            persona_id=fallback_id or name,
            name=name,
            system_prompt=prompt,
        )

    async def get_active_persona(self, group_umo: str) -> BotPersonaProfile | None:
        pm = getattr(self._context, "persona_manager", None)
        if pm is None:
            return None

        if self._override_persona_id:
            getter = getattr(pm, "get_persona_v3_by_id", None)
            if callable(getter):
                try:
                    raw_override = getter(self._override_persona_id)
                    if inspect.isawaitable(raw_override):
                        raw_override = await raw_override
                    profile = self._extract_profile(
                        raw_override,
                        fallback_id=self._override_persona_id,
                    )
                    if profile is not None:
                        return profile
                except Exception as exc:
                    logger.debug(
                        "读取指定覆盖人格 %s 失败，将回退至会话人格: %s",
                        self._override_persona_id,
                        exc,
                    )

        conv_persona_id: str | None = None
        cm = getattr(self._context, "conversation_manager", None)
        if cm is not None:
            try:
                curr_cid = await cm.get_curr_conversation_id(group_umo)
                if curr_cid:
                    conv = await cm.get_conversation(group_umo, curr_cid)
                    if conv is not None:
                        conv_persona_id = getattr(conv, "persona_id", None)
            except Exception as exc:
                logger.debug("读取会话 conversation_persona_id 失败: %s", exc)

        resolver = getattr(pm, "resolve_selected_persona", None)
        if callable(resolver):
            try:
                platform_name = group_umo.split(":", 1)[0] if ":" in group_umo else ""
                selected_id, persona_obj, _, _ = await resolver(
                    umo=group_umo,
                    conversation_persona_id=conv_persona_id,
                    platform_name=platform_name,
                )
                profile = self._extract_profile(
                    persona_obj, fallback_id=str(selected_id or "")
                )
                if profile is not None:
                    return profile
            except Exception as exc:
                logger.debug("resolve_selected_persona 调用失败，尝试回退默认人格: %s", exc)

        default_getter = getattr(pm, "get_default_persona_v3", None)
        if callable(default_getter):
            try:
                persona_obj = await default_getter(group_umo)
                return self._extract_profile(persona_obj)
            except Exception as exc:
                logger.debug("get_default_persona_v3 调用失败: %s", exc)
        return None


def build_manual_payload(manual_img: Path | None) -> ReplyPayload:
    """构建《Whisper 实况跑团 · 指令速查》载荷：优先返回高清指令图，无字体时优雅降级为分段文字。"""
    if manual_img is not None and manual_img.is_file():
        return ReplyPayload(
            segments=[
                ForwardSegment(
                    sender="📖 Whisper 实况跑团 · 指令速查图",
                    text=(
                        "🎭 【Whisper 实况跑团 · 指令速查】\n"
                        "★ 高频常用：`/w 1~3` 或 `/w 用 <技能名>`｜`/trpg 技能`｜`/trpg 立即行动`｜`/trpg 梗概`｜`/trpg 状态`｜`/trpg 角色卡`｜`/trpg 队伍`\n"
                        "🚀 开团 4 步：`/trpg 选团 <模组>` → `/trpg 车卡 随机` → `/trpg 车卡 确认` → `/trpg 开团`"
                    ),
                ),
                ForwardSegment(
                    sender="🖼️ 完整指令速查卡（点击放大查看）",
                    image_path=manual_img,
                ),
            ]
        )
    return ReplyPayload(
        segments=[
            ForwardSegment(
                sender="📖 1/5 · 玩法简介（Whisper 实况跑团）",
                text=(
                    "🎭 【Whisper 实况跑团 · 第一视角冒险】\n"
                    "• Bot 本体作为【第一视角主角】深入冒险（自动继承当前群聊生效的 AstrBot 人格与外貌设定）。\n"
                    "• 独立主持人 LLM（CoC 称 KP、D&D 称 DM、通用称 GM）负责世界推演与隐藏剧情，所有检定与遇敌半战术先攻战斗均由 Python 真随机骰子引擎权威结算。\n"
                    "• 主角 HP 归零后保留 2 回合濒死抢救窗口，队友可急救/治疗拉起，避免突发秒杀结团。\n"
                    "• 群友既可作为【脑内低语参谋团】指挥主角，也可车卡【入队当随行队友 NPC】并肩作战！\n"
                    "• 所有消息均采用多分段聊天记录折叠展示，彻底防刷屏。"
                ),
            ),
            ForwardSegment(
                sender="🚀 2/5 · 4 步快速开团流程（先选团，再车卡）",
                text=(
                    "本系统采用【先选团再车卡 · 严格一团一卡】流程（结团后角色卡自动归档留念）：\n"
                    "1️⃣ 管理员绑定本群：`/trpg 绑定`\n"
                    "2️⃣ 先选本局模组：`/trpg 选团 <模组名或自定义主题> [dnd/coc/free] [变体/原版]`\n"
                    "   （先发 `/trpg 模组` 查看内置剧本；同模组二周目起自动启用逻辑自洽扭曲词缀）\n"
                    "3️⃣ 为本局车卡并确认：`/trpg 车卡 随机 [职业]`（或 `定制 <描述>` / `向导`）→ `/trpg 车卡 确认`\n"
                    "4️⃣ 正式启程：`/trpg 开团`"
                ),
            ),
            ForwardSegment(
                sender="📜 3/5 · 主角车卡、本地化与微调",
                text=(
                    "选团后系统会自动锁定该模组规则（`dnd` / `coc` / `free`）并将原人格按模组世界观本地化：\n"
                    "• `/trpg 选团 <模组名或主题>` — 选定或切换本局模组（`/trpg 选团 取消` 清空筹备）\n"
                    "• `/trpg 车卡 随机 [职业]` — 为当前模组随机车卡（D&D 13 职业 / COC 12 职业 / Freeform 12 模板）\n"
                    "• `/trpg 车卡 定制 <描述>` — 基于当前人格与模组世界观定制车卡\n"
                    "• `/trpg 车卡 向导` — 2 步交互车卡（第 1 步可回 `继承` 本地化沿用当前人格）\n"
                    "• `/trpg 微调 <外貌/身份描述>` — 手动微调服饰、外貌或身份\n"
                    "• `/trpg 车卡 确认` — 锁定草稿为本局主角卡\n"
                    "• `/trpg 角色卡` — 查看当前主角档案与角色卡图片\n"
                    "• `/trpg 立绘 [补充描述]` / `/trpg 设主角立绘` + 附带图片 — 生成或直接设置主角立绘"
                ),
            ),
            ForwardSegment(
                sender="🛡️ 4/5 · 群友队友 NPC 与代车卡",
                text=(
                    "单团全局上限 5 人（1 主角 + 最多 4 位群友队友，受模组推荐人数适配），选团后或开团中均可车队友卡，支持 `@其他群友` 代操作：\n"
                    "• `/trpg 队友卡 [@群友] 随机 [职业]`（别名 `/trpg 我的卡`，自动锁定本局规则）\n"
                    "• `/trpg 队友卡 [@群友] 定制 <设定描述>` — 按本局模组定制队友卡\n"
                    "• `/trpg 队友卡 [@群友] 改名 <新名字>`（别名 `/trpg 队友改名`）— 修改队友角色名，保留属性与立绘\n"
                    "• `/trpg 队友卡 [@群友] 微调 <描述>` — 微调队友外貌、装扮或背景设定\n"
                    "• `/trpg 队友卡 [@群友]` — 查看自己或对方队友卡面\n"
                    "• `/trpg 队友立绘 [@群友] [补充描述]` / `/trpg 设立绘 [@群友]` + 附带图片 — 绘制或上传队友立绘\n"
                    "• `/trpg 入队 [@群友]` — 开团前直接集结；开团中登记候补，下回合由主持人（KP/DM）剧情合流\n"
                    "• `/trpg 离队 [@群友]` — 开团前直接退队；开团中由主持人（KP/DM）安排体面退场\n"
                    "• `/trpg 队伍` — 查看筹备/在团阵容与人数上限\n"
                    "• `/trpg 锁队` / `/trpg 解锁` — 管理员控制是否允许中途入队"
                ),
            ),
            ForwardSegment(
                sender="🌀 5/5 · 实况干预、休整成长与团控",
                text=(
                    "【每回合互动方式】\n"
                    "• `/w 1~3`（或 `/w 选1`）— 选择主角拟定的预设行动\n"
                    "• `/w 用 <技能名> [目标]` — 主动释放职业招牌技或高阶觉醒技（含伤害/群攻/治疗/增益/控场/护盾，引擎扣蓝算 CD）\n"
                    "• `/w <自定义内容>` — 自由干预（别名 `/低语`、`/行动`；`/w 撤回` 撤回本人待结算低语；`@Bot` 默认保留给日常主聊天不冲突）\n"
                    "  · 在队群友发言自动作为其队友角色的亲自行动；离线时自动托管为活人感 AI 队友\n"
                    "  · 未入队群友发言作为主角的脑内低语参谋团\n"
                    "• `/trpg 技能 [@群友]`（别名 `招式`/`法术`）— 查看职业主动技能栏、蓝耗冷却与高阶技觉醒条件\n"
                    "• `/trpg 等级 [@群友 / 主角]`（别名 `经验`/`成长`）— 查看 D&D 5e 等级与经验成长面板\n"
                    "• 无人干预超过倒计时（默认 180 秒）主角将自主择一推进；连续 3 回合无人理会自动休眠存档（休眠/暂停期间每个工作日 10:00 自动推进一次）\n"
                    "• `/trpg 立即行动` — 提前结算低语；无低语时让主角立刻自主走下一步\n"
                    "• `/trpg 掷骰 [1d100 / 技能名]`（别名 `检定` / `roll`）— 自由娱乐掷骰或自主过检定\n\n"
                    "【日系实况 CG、休整成长与团务管理】\n"
                    "• `/trpg 画图 [视角补充]` — 随时手动为当前场景补画一张日系剧场 CG\n"
                    "• `/trpg 梗概`（别名 `进度` / `前情提要`）— 一分钟零剧透前情提要与跟团指引\n"
                    "• `/trpg 休整 [短休/长休]` — 非战斗扎营回血回蓝与清理异常（两次长休间限短休 2 次；长休冷却 4 回合并有单局次数上限，结算幕间成长且会增加危机时钟压力）\n"
                    "• `/trpg 状态` / `/trpg 模组` / `/trpg 档案 [序号/清理/删除]` / `/trpg 战报 [列表/序号]`\n"
                    "• `/trpg 回溯`（限管理）/ `/trpg 清空低语`（限管理）/ `/trpg 结束战斗`（管理纠偏）/ `/trpg 暂停` / `/trpg 继续` / `/trpg 结束`（管理）\n"
                    "• 随时发 `/trpg 使用说明` 或 `/跑团说明` 呼出本手册"
                ),
            ),
        ]
    )
