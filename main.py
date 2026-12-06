"""astrbot_plugin_whisper_trpg（脑内低语）AstrBot 插件入口。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.message_components import At, Image, Node, Nodes, Plain, Reply
from astrbot.api.star import Context, Star, StarTools, register

from .core.models import BotPersonaProfile, RuleSystem
from .core.rules import parse_rule_system
from .core.scenarios import ScenarioRepository
from .core.storage import TrpgStorage
from .llm import AstrBotLlmBackend, TrpgLlmService, format_llm_error
from .orchestrator import (
    ForwardSegment,
    OrchestratorConfig,
    ReplyPayload,
    TrpgOrchestrator,
)
from .render.card_renderer import CharacterCardRenderer
from .render.image_gen import AstrBotGptImageBackend, _download_bytes, _safe_b64decode


def _build_forward_nodes(payload: ReplyPayload, bot_self_id: str = "") -> list[Node]:
    """将 ReplyPayload 转换为 QQ 合并转发 Node 列表（文本与图片分别独立成节点确保兼容性）。"""
    segments = list(payload.segments)
    if not segments:
        if payload.text:
            segments.append(ForwardSegment(sender="🎭 脑内低语 · 跑团实况", text=payload.text))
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
        name = seg.sender.strip() or "🎭 脑内低语"
        if seg.text.strip():
            nodes.append(_make_node([Plain(seg.text.strip())], name))
        if seg.image_path is not None and seg.image_path.is_file():
            nodes.append(_make_node([Image.fromFileSystem(str(seg.image_path))], name))

    if not nodes:
        nodes.append(_make_node([Plain("（无内容）")], "🎭 脑内低语"))
    return nodes


class _AstrBotGroupMessenger:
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
            nodes = _build_forward_nodes(payload, bot_self_id=bot_uid)
            try:
                chain = MessageChain([Nodes(nodes=nodes)]).use_t2i(False)
                ok = await self._context.send_message(group_umo, chain)
                if ok is not False:
                    return
                logger.warning("合并转发主动推送返回 False，自动降级为普通消息: umo=%s", group_umo)
            except Exception as exc:
                logger.warning("合并转发主动推送异常，自动降级为普通消息: %s", exc)

        chain = MessageChain().use_t2i(False)
        if payload.text:
            chain.message(payload.text)
        if payload.image_path is not None and payload.image_path.is_file():
            chain.file_image(str(payload.image_path))
        await self._context.send_message(group_umo, chain)


class _AstrBotPersonaProvider:
    """读取 AstrBot 当前会话正在使用人格（含外貌与性格提示词）的适配器。"""

    def __init__(self, context: Context, override_persona_id: str = "") -> None:
        self._context = context
        self._override_persona_id = override_persona_id.strip()

    @staticmethod
    def _extract_profile(persona: Any, fallback_id: str = "") -> BotPersonaProfile | None:
        if persona is None:
            return None
        if isinstance(persona, dict):
            name = str(persona.get("name") or fallback_id or "").strip()
            prompt = str(persona.get("prompt") or persona.get("system_prompt") or "").strip()
        else:
            name = str(getattr(persona, "name", None) or getattr(persona, "persona_id", None) or fallback_id or "").strip()
            prompt = str(getattr(persona, "prompt", None) or getattr(persona, "system_prompt", None) or "").strip()
        if not name and not prompt:
            return None
        return BotPersonaProfile(
            persona_id=fallback_id or name,
            name=name or fallback_id,
            system_prompt=prompt,
        )

    async def get_active_persona(self, group_umo: str) -> BotPersonaProfile | None:
        pm = getattr(self._context, "persona_manager", None)
        if pm is None:
            return None

        # 1. 若插件配置中显式指定了覆盖人格，优先按 ID 获取
        if self._override_persona_id:
            getter = getattr(pm, "get_persona_v3_by_id", None)
            if callable(getter):
                profile = self._extract_profile(
                    getter(self._override_persona_id),
                    fallback_id=self._override_persona_id,
                )
                if profile is not None:
                    return profile

        # 2. 解析当前会话对话绑定的人格 ID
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

        # 3. 优先调用 AstrBot 4.x PersonaManager.resolve_selected_persona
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

        # 4. 兜底使用 get_default_persona_v3
        default_getter = getattr(pm, "get_default_persona_v3", None)
        if callable(default_getter):
            try:
                persona_obj = await default_getter(group_umo)
                return self._extract_profile(persona_obj)
            except Exception as exc:
                logger.debug("get_default_persona_v3 调用失败: %s", exc)
        return None


@register(
    "astrbot_plugin_whisper_trpg",
    "zym27187",
    "以 Bot 为第一视角主角、DM LLM 主持、群友既可脑内低语又可车卡入队当队友 NPC 的沉浸式 TRPG 跑团插件",
    "0.2.0",
    "https://github.com/zym27187/astrbot_plugin_whisper_trpg",
)
class WhisperTrpgPlugin(Star):
    """脑内低语（Whisper TRPG）主插件类。"""

    def __init__(self, context: Context, config: AstrBotConfig) -> None:
        super().__init__(context)
        self.config = config
        self._initialized = False
        self._admin_users: set[str] = {
            str(u).strip() for u in (config.get("admin_users") or []) if str(u).strip()
        }

        data_dir = Path(StarTools.get_data_dir("astrbot_plugin_whisper_trpg"))
        data_dir.mkdir(parents=True, exist_ok=True)
        user_scenarios_dir = data_dir / "scenarios"
        user_scenarios_dir.mkdir(parents=True, exist_ok=True)
        renders_dir = data_dir / "renders"
        renders_dir.mkdir(parents=True, exist_ok=True)

        plugin_dir = Path(__file__).resolve().parent
        storage = TrpgStorage(data_dir / "whisper_trpg.db")
        scenarios = ScenarioRepository(
            builtin_dir=plugin_dir / "scenarios",
            user_dir=user_scenarios_dir,
        )
        renderer = CharacterCardRenderer(
            output_dir=renders_dir,
            custom_font_path=str(config.get("card_font_path", "") or ""),
        )
        backend = AstrBotLlmBackend(
            context,
            dm_provider_id=str(config.get("dm_provider_id", "") or ""),
            pov_provider_id=str(config.get("pov_provider_id", "") or ""),
            timeout_seconds=int(config.get("llm_timeout_seconds", 180) or 180),
        )
        llm_service = TrpgLlmService(
            backend=backend,
            bot_persona_hint=str(config.get("bot_persona_hint", "") or ""),
        )
        raw_idle = config.get("idle_auto_advance_seconds", 120)
        raw_auto_limit = config.get("max_consecutive_auto_turns", 3)
        raw_party_size = config.get("max_party_size", 5)
        orch_cfg = OrchestratorConfig(
            pov_mode=str(config.get("pov_mode", "dual_llm") or "dual_llm"),
            default_rule_system=parse_rule_system(
                str(config.get("default_rule_system", RuleSystem.DND5E_LITE.value)),
                default=RuleSystem.DND5E_LITE,
            ),
            default_target_umo=str(config.get("default_target_umo", "") or ""),
            max_party_size=max(
                1, min(8, int(5 if raw_party_size is None else raw_party_size))
            ),
            use_astrbot_persona=bool(config.get("use_astrbot_persona", True)),
            adapt_persona_to_scenario=bool(config.get("adapt_persona_to_scenario", True)),
            enable_replay_mutator=bool(config.get("enable_replay_mutator", True)),
            whisper_collect_seconds=max(
                5, int(config.get("whisper_collect_seconds", 35) or 35)
            ),
            idle_auto_advance_seconds=max(
                0, int(120 if raw_idle is None else raw_idle)
            ),
            max_consecutive_auto_turns=max(
                0, int(3 if raw_auto_limit is None else raw_auto_limit)
            ),
            max_whispers_per_turn=max(
                1, int(config.get("max_whispers_per_turn", 12) or 12)
            ),
            whisper_capture_mode=str(
                config.get("whisper_capture_mode", "strict_command") or "strict_command"
            ),
            suppress_default_chat=bool(config.get("suppress_default_chat", True)),
            enable_card_image=bool(config.get("enable_card_image", True)),
            enable_gpt_image=bool(config.get("enable_gpt_image", False)),
            cg_cooldown_turns=max(
                0,
                int(
                    2
                    if config.get("cg_cooldown_turns") is None
                    else config.get("cg_cooldown_turns")
                ),
            ),
            max_auto_cg_per_campaign=max(
                0,
                int(
                    8
                    if config.get("max_auto_cg_per_campaign") is None
                    else config.get("max_auto_cg_per_campaign")
                ),
            ),
            summary_interval_turns=max(
                2, int(config.get("summary_interval_turns", 5) or 5)
            ),
            recent_turns_window=max(
                2, int(config.get("recent_turns_window", 6) or 6)
            ),
            max_reroll_count=max(0, int(config.get("max_reroll_count", 3) or 3)),
            restrict_sensitive_commands=bool(
                config.get("restrict_sensitive_commands", True)
            ),
        )
        self._orch_cfg = orch_cfg
        self._restrict_sensitive_commands = orch_cfg.restrict_sensitive_commands
        self._use_forward = bool(config.get("use_forward_message", True))
        self._group_self_ids: dict[str, str] = {}
        self._fallback_self_id: str = ""
        persona_provider = _AstrBotPersonaProvider(
            context,
            override_persona_id=str(config.get("override_persona_id", "") or ""),
        )
        raw_img_pids = config.get("image_provider_ids") or []
        image_backend = AstrBotGptImageBackend(
            context,
            provider_ids=[str(x).strip() for x in raw_img_pids if str(x).strip()],
            timeout_seconds=int(config.get("image_request_timeout_seconds", 120) or 120),
        )
        self.orchestrator = TrpgOrchestrator(
            storage=storage,
            llm_service=llm_service,
            scenarios=scenarios,
            renderer=renderer,
            messenger=_AstrBotGroupMessenger(
                context,
                use_forward=self._use_forward,
                self_id_getter=self._get_cached_self_id,
            ),
            config=orch_cfg,
            persona_provider=persona_provider,
            image_backend=image_backend,
            media_dir=data_dir / "media",
        )

    async def initialize(self) -> None:
        """AstrBot 插件异步初始化钩子。"""
        await self._ensure_initialized()

    async def terminate(self) -> None:
        """AstrBot 插件卸载与清理钩子。"""
        await self.orchestrator.shutdown()
        self._initialized = False
        logger.info("astrbot_plugin_whisper_trpg 已安全关闭。")

    async def _ensure_initialized(self) -> None:
        if not self._initialized:
            await self.orchestrator.initialize()
            self._initialized = True

    def _is_manager(self, event: AstrMessageEvent) -> bool:
        return bool(event.is_admin()) or str(event.get_sender_id()) in self._admin_users

    def _remember_self_id(self, event: AstrMessageEvent) -> str:
        sid = str(event.get_self_id() or "").strip()
        if sid and sid != "0":
            self._group_self_ids[event.unified_msg_origin] = sid
            self._fallback_self_id = sid
        return self._get_cached_self_id(event.unified_msg_origin)

    def _get_cached_self_id(self, group_umo: str) -> str:
        return self._group_self_ids.get(group_umo, self._fallback_self_id)

    def _build_event_result(self, event: AstrMessageEvent, payload: ReplyPayload) -> Any:
        bot_uid = self._remember_self_id(event)
        if self._use_forward:
            nodes = _build_forward_nodes(payload, bot_self_id=bot_uid)
            return event.chain_result([Nodes(nodes=nodes)]).use_t2i(False)
        components: list[Any] = []
        if payload.text:
            components.append(Plain(payload.text))
        if payload.image_path is not None and payload.image_path.is_file():
            components.append(Image.fromFileSystem(str(payload.image_path)))
        if not components:
            return event.plain_result("（无内容）")
        return event.chain_result(components).use_t2i(False)

    def _plain_forward_result(self, event: AstrMessageEvent, text: str, sender: str = "🎭 脑内低语") -> Any:
        """将简短提示或拦截消息也包装为合并转发卡片，统一防止刷屏。"""
        return self._build_event_result(
            event,
            ReplyPayload(segments=[ForwardSegment(sender=sender, text=text)]),
        )

    def _extract_command_args(self, raw_msg: str, prefixes: tuple[str, ...]) -> str:
        """从原始消息文本中剥离命令名，保留完整参数字符串。"""
        text = raw_msg.strip()
        if text.startswith("/"):
            text = text[1:].strip()
        for prefix in prefixes:
            if text.lower().startswith(prefix.lower()):
                rest = text[len(prefix) :]
                if not rest or rest[0].isspace():
                    return rest.strip()
        return ""

    def _is_at_bot(self, event: AstrMessageEvent) -> bool:
        self_id = str(event.get_self_id() or "")
        if not self_id:
            return False
        for seg in event.get_messages():
            if isinstance(seg, At) and str(seg.qq) == self_id:
                return True
        return False

    def _resolve_target_member(
        self, event: AstrMessageEvent, rest: str
    ) -> tuple[str, str, str, str]:
        """解析命令目标群友：若消息中 @ 了其他群友则支持代车/代查/代拉入队，否则默认为发言者本人。

        兼容 OneBot `[At:qq]`、`[CQ:at,qq=...]`、`@群名片` 及纯文本 `@自己 随机` 等多种消息格式，
        确保清理后的参数不会残留 `@` 文本而误触发快捷定制分支。

        Returns:
            (target_user_id, target_user_name, operator_name, cleaned_rest)
        """
        sender_id = str(event.get_sender_id())
        sender_name = str(event.get_sender_name() or sender_id)
        self_id = str(event.get_self_id() or "")

        target_id = sender_id
        target_name = sender_name
        cleaned = rest.strip()
        has_at_segment = False

        # 先剥离所有平台序列化出的 [At:xxx] / [CQ:at,qq=xxx] 占位符
        cleaned = re.sub(r"\[(?:At|CQ:at)[^\]]*\]", " ", cleaned, flags=re.IGNORECASE)

        for seg in event.get_messages():
            if not isinstance(seg, At):
                continue
            qq = str(seg.qq or "").strip()
            if not qq or qq == self_id or qq.lower() == "all":
                continue
            has_at_segment = True
            target_id = qq
            raw_at_name = str(getattr(seg, "name", "") or "").strip().lstrip("@")
            if qq == sender_id:
                target_name = raw_at_name or sender_name
            else:
                target_name = raw_at_name or qq
            for token in (f"@{raw_at_name}", f"@{qq}", f"@{sender_name}"):
                if token and token != "@":
                    cleaned = cleaned.replace(token, " ")
            break

        cleaned = " ".join(cleaned.split())
        # 兜底清理：若带了 At 组件但群名片与 At.name 不一致，或用户手打了 `@昵称 随机/定制`
        if cleaned.startswith("@"):
            parts = cleaned.split(maxsplit=1)
            at_token = parts[0]
            tail = parts[1].strip() if len(parts) > 1 else ""
            tail_head = tail.split(maxsplit=1)[0].lower() if tail else ""
            known_actions = {
                "随机",
                "random",
                "roll",
                "定制",
                "自定义",
                "custom",
                "查看",
                "show",
            }
            if (
                has_at_segment
                or at_token in (f"@{sender_name}", f"@{sender_id}")
                or tail_head in known_actions
                or not tail
            ):
                cleaned = tail

        return target_id, target_name, sender_name, cleaned

    async def _extract_event_image_bytes(self, event: AstrMessageEvent) -> bytes | None:
        """从当前消息或被引用消息中提取第一张图片的字节（供设立绘或参考图二创）。"""
        current_imgs: list[Image] = []
        reply_imgs: list[Image] = []
        for seg in event.get_messages():
            if isinstance(seg, Image):
                current_imgs.append(seg)
            elif isinstance(seg, Reply) and getattr(seg, "chain", None):
                for sub in seg.chain:
                    if isinstance(sub, Image):
                        reply_imgs.append(sub)

        for img_seg in current_imgs or reply_imgs:
            source = str(getattr(img_seg, "url", "") or getattr(img_seg, "file", "") or "").strip()
            if source.startswith("base64://"):
                data = _safe_b64decode(source.removeprefix("base64://"))
                if data:
                    return data
            elif source.startswith("data:image/") and "," in source:
                data = _safe_b64decode(source.split(",", 1)[1])
                if data:
                    return data
            elif source.startswith(("http://", "https://")):
                data = await _download_bytes(source)
                if data:
                    return data
            elif source.startswith("file:///"):
                p = Path(source[8:])
                if p.is_file():
                    return p.read_bytes()
            elif source and Path(source).is_file():
                return Path(source).read_bytes()

            converter = getattr(img_seg, "convert_to_file_path", None)
            if callable(converter):
                try:
                    local = await converter()
                    if local and Path(local).is_file():
                        return Path(local).read_bytes()
                except Exception:
                    continue
        return None

    def _build_manual_payload(self) -> ReplyPayload:
        """构建《脑内低语 · 指令速查》载荷：优先返回固定渲染的高清指令图，无字体时优雅降级为分段文字。"""
        manual_img = self.orchestrator.render_manual_image()
        if manual_img is not None and manual_img.is_file():
            return ReplyPayload(
                segments=[
                    ForwardSegment(
                        sender="📖 脑内低语 · 指令速查图",
                        text=(
                            "🎭 【脑内低语 · 跑团指令速查】\n"
                            "★ 高频常用：`/w 1~3` 或 `/w <内容>`｜`/trpg 立即行动`｜`/trpg 梗概`｜`/trpg 状态`｜`/trpg 角色卡`｜`/trpg 队伍`｜`/trpg 暂停` / `继续`\n"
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
                    sender="📖 1/5 · 玩法简介（脑内低语）",
                    text=(
                        "🎭 【脑内低语 · 第一视角实况跑团】\n"
                        "• Bot 本体作为【第一视角主角】深入冒险（自动继承当前群聊生效的 AstrBot 人格与外貌设定）。\n"
                        "• 独立 DM LLM 负责世界推演与隐藏剧情，所有检定与遇敌半战术先攻战斗均由 Python 真随机骰子引擎权威结算。\n"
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
                        "• `/trpg 车卡 随机 [职业]` — 为当前模组随机车卡（D&D 13 职业 / COC 12 职业 / Freeform 8 模板）\n"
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
                        "• `/trpg 入队 [@群友]` — 开团前直接集结；开团中登记候补，下回合由 DM 剧情合流\n"
                        "• `/trpg 离队 [@群友]` — 开团前直接退队；开团中由 DM 安排体面退场\n"
                        "• `/trpg 队伍` — 查看筹备/在团阵容与人数上限\n"
                        "• `/trpg 锁队` / `/trpg 解锁` — 管理员控制是否允许中途入队"
                    ),
                ),
                ForwardSegment(
                    sender="🌀 5/5 · 实况干预、关键节点 CG 与团控",
                    text=(
                        "【每回合互动方式】\n"
                        "• `/w 1~3`（或 `/w 选1`）— 选择主角拟定的预设行动\n"
                        "• `/w <自定义内容>` — 自由干预（别名 `/低语`、`/行动`；`@Bot` 默认保留给日常主聊天不冲突）\n"
                        "  · 在队群友发言自动作为其队友角色的亲自行动；离线时自动托管为活人感 AI 队友\n"
                        "  · 未入队群友发言作为主角的脑内低语参谋团\n"
                        "• 无人干预超过倒计时（默认 120 秒）主角将自主择一推进；连续 3 回合无人理会自动休眠存档（随时发 `/w` 或 `/trpg 继续` 唤醒）\n"
                        "• `/trpg 立即行动` — 提前结算低语；无低语时让主角立刻自主走下一步\n\n"
                        "【日系实况 CG 与团务管理】\n"
                        "• `/trpg 画图 [视角补充]` — 随时手动为当前场景补画一张日系剧场 CG\n"
                        "• `/trpg 梗概`（别名 `进度` / `前情提要`）— 一分钟零剧透前情提要与跟团指引\n"
                        "• `/trpg 休整 [短休/长休]` — 非战斗扎营回血回蓝与清理轻度异常状态\n"
                        "• `/trpg 状态` / `/trpg 模组` / `/trpg 档案 [序号]` / `/trpg 战报 [列表/序号]`\n"
                        "• `/trpg 回溯`（限管理员）/ `/trpg 结束战斗`（管理员纠偏）/ `/trpg 暂停` / `/trpg 继续` / `/trpg 结束`（管理员）\n"
                        "• 随时发 `/trpg 使用说明` 或 `/跑团说明` 呼出本手册"
                    ),
                ),
            ]
        )

    @filter.command("跑团说明", alias={"跑团帮助", "跑团指南", "trpg说明", "脑内低语说明"})
    async def cmd_trpg_manual(self, event: AstrMessageEvent) -> Any:
        """快捷呼出《脑内低语》多分段使用说明。"""
        await self._ensure_initialized()
        yield self._build_event_result(event, self._build_manual_payload())

    @filter.command("trpg", alias={"跑团", "脑内低语"})
    async def cmd_trpg(self, event: AstrMessageEvent) -> Any:
        """主指令入口：统一路由群聊管理、车卡、队友与开团控制。"""
        await self._ensure_initialized()
        self._remember_self_id(event)
        args_str = self._extract_command_args(
            event.get_message_str(), ("trpg", "跑团", "脑内低语")
        )
        if not args_str or args_str.lower() in (
            "help",
            "帮助",
            "?",
            "？",
            "说明",
            "使用说明",
            "说明书",
            "指南",
            "玩法",
            "手册",
            "manual",
            "guide",
        ):
            yield self._build_event_result(event, self._build_manual_payload())
            return

        if event.is_private_chat():
            yield self._plain_forward_result(
                event,
                "⚠️ 请在目标群聊中使用跑团指令，以便群友共同参与脑内低语与队友协同。",
            )
            return

        umo = event.unified_msg_origin
        parts = args_str.split(maxsplit=1)
        sub = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        try:
            payload = await self._dispatch_trpg_subcommand(event, umo, sub, rest)
        except Exception as exc:
            err_desc = format_llm_error(exc)
            logger.exception("处理 `/trpg %s` 指令异常: %s", sub, err_desc)
            yield self._plain_forward_result(
                event,
                f"⚠️ 执行 `/trpg {sub}` 时发生异常：{err_desc}\n请稍后重试或检查模型配置与后台日志。",
                sender="⚠️ 脑内低语 · 异常提示",
            )
            return

        if payload is not None:
            yield self._build_event_result(event, payload)

    async def _dispatch_trpg_subcommand(
        self, event: AstrMessageEvent, umo: str, sub: str, rest: str
    ) -> ReplyPayload | None:
        """分发 `/trpg <subcommand>` 具体业务逻辑并返回待发送载荷。"""
        if sub in ("绑定", "bind"):
            if not self._is_manager(event):
                return ReplyPayload(text="⚠️ 仅管理员可执行 `/trpg 绑定`。")
            return await self.orchestrator.bind_group(umo, str(event.get_sender_id()))

        if sub in ("解绑", "unbind"):
            if not self._is_manager(event):
                return ReplyPayload(text="⚠️ 仅管理员可执行 `/trpg 解绑`。")
            return await self.orchestrator.unbind_group(umo)

        if sub in ("模组", "模组列表", "scenarios", "modules"):
            return self.orchestrator.list_scenarios_payload()

        if sub in ("选团", "筹备", "选模组", "建团", "select", "prepare"):
            if (
                rest.strip().lower() in ("取消", "清空", "reset", "cancel")
                and self._restrict_sensitive_commands
                and not self._is_manager(event)
            ):
                return ReplyPayload(text="⚠️ 为防误触清空筹备，仅管理员可执行 `/trpg 选团 取消`。")
            return await self.orchestrator.select_scenario(umo, rest)

        if sub in ("取消选团", "取消筹备", "cancel_prepare"):
            if self._restrict_sensitive_commands and not self._is_manager(event):
                return ReplyPayload(text="⚠️ 为防误触清空筹备，仅管理员可执行 `/trpg 取消选团`。")
            return await self.orchestrator.cancel_preparation(umo)

        if sub in ("车卡", "card", "char", "create"):
            return await self._handle_char_subcommand(umo, rest)

        if sub in ("角色卡", "人物卡", "sheet", "卡面"):
            return await self.orchestrator.get_character_payload(umo)

        if sub in ("微调", "tweak", "adapt"):
            return await self.orchestrator.tweak_character(umo, rest)

        if sub in ("立绘", "主角立绘", "portrait"):
            ref_bytes = await self._extract_event_image_bytes(event)
            return await self.orchestrator.request_portrait_command(
                umo,
                is_protagonist=True,
                extra_hint=rest,
                reference_bytes=ref_bytes,
            )

        if sub in ("设主角立绘", "设置主角立绘"):
            img_bytes = await self._extract_event_image_bytes(event)
            return await self.orchestrator.set_portrait_from_bytes(
                umo,
                is_protagonist=True,
                raw_bytes=img_bytes,
            )

        if sub in ("队友立绘", "我的立绘"):
            target_id, target_name, _, cleaned_rest = self._resolve_target_member(event, rest)
            ref_bytes = await self._extract_event_image_bytes(event)
            return await self.orchestrator.request_portrait_command(
                umo,
                is_protagonist=False,
                user_id=target_id,
                user_name=target_name,
                extra_hint=cleaned_rest,
                reference_bytes=ref_bytes,
            )

        if sub in ("设立绘", "设置立绘", "上传立绘"):
            target_id, target_name, _, _ = self._resolve_target_member(event, rest)
            img_bytes = await self._extract_event_image_bytes(event)
            return await self.orchestrator.set_portrait_from_bytes(
                umo,
                is_protagonist=False,
                user_id=target_id,
                user_name=target_name,
                raw_bytes=img_bytes,
            )

        if sub in ("画图", "插画", "cg", "看一眼", "draw"):
            return await self.orchestrator.draw_current_scene_command(umo, extra_hint=rest)

        if sub in ("我的卡", "队友卡", "mycard", "mychar"):
            target_id, target_name, operator_name, cleaned_rest = (
                self._resolve_target_member(event, rest)
            )
            return await self._handle_user_char_subcommand(
                umo,
                user_id=target_id,
                user_name=target_name,
                operator_name=operator_name,
                rest=cleaned_rest,
            )

        if sub in ("队友改名", "改队友名"):
            target_id, target_name, operator_name, cleaned_rest = (
                self._resolve_target_member(event, rest)
            )
            return await self.orchestrator.rename_user_character(
                umo,
                user_id=target_id,
                user_name=target_name,
                new_name=cleaned_rest,
                operator_name=operator_name,
            )

        if sub in ("入队", "加入", "join"):
            target_id, target_name, operator_name, _ = self._resolve_target_member(
                event, rest
            )
            return await self.orchestrator.join_party(
                umo,
                user_id=target_id,
                user_name=target_name,
                operator_name=operator_name,
            )

        if sub in ("离队", "退队", "退出", "移出", "踢出", "leave", "kick"):
            target_id, target_name, operator_name, cleaned_rest = self._resolve_target_member(
                event, rest
            )
            return await self.orchestrator.leave_party(
                umo,
                user_id=target_id,
                user_name=target_name,
                operator_name=operator_name,
                target_query=cleaned_rest,
            )

        if sub in ("队伍", "小队", "party", "team"):
            return await self.orchestrator.get_party_payload(umo)

        if sub in ("锁队", "lock"):
            if not self._is_manager(event):
                return ReplyPayload(text="⚠️ 仅管理员可执行 `/trpg 锁队`。")
            return await self.orchestrator.set_party_lock(umo, True)

        if sub in ("解锁", "unlock"):
            if not self._is_manager(event):
                return ReplyPayload(text="⚠️ 仅管理员可执行 `/trpg 解锁`。")
            return await self.orchestrator.set_party_lock(umo, False)

        if sub in ("开团", "start", "begin"):
            return await self.orchestrator.start_campaign(umo, rest)

        if sub in ("状态", "status", "info"):
            return await self.orchestrator.get_status_payload(umo)

        if sub in ("梗概", "进度", "前情", "前情提要", "剧情", "剧情梗概", "摘要", "summary", "brief"):
            return await self.orchestrator.get_progress_brief_payload(umo)

        if sub in ("暂停", "pause"):
            if self._restrict_sensitive_commands and not self._is_manager(event):
                return ReplyPayload(text="⚠️ 为防大群误触，仅管理员可执行 `/trpg 暂停`。")
            return await self.orchestrator.pause_campaign(umo)

        if sub in ("继续", "恢复", "resume"):
            return await self.orchestrator.resume_campaign(umo)

        if sub in ("回溯", "撤回", "rollback", "undo"):
            if self._restrict_sensitive_commands and not self._is_manager(event):
                return ReplyPayload(text="⚠️ 为防大群误触撤销剧情，仅管理员可执行 `/trpg 回溯`。")
            return await self.orchestrator.rollback_last_turn(umo)

        if sub in ("休整", "扎营", "休息", "rest"):
            return await self.orchestrator.rest_party(
                umo,
                mode=rest or "short",
                operator_id=str(event.get_sender_id()),
                is_admin=self._is_manager(event),
            )

        if sub in ("结束战斗", "脱离战斗", "强制离战", "end_combat"):
            if not self._is_manager(event):
                return ReplyPayload(text="⚠️ 仅管理员可执行 `/trpg 结束战斗` 强制纠偏。")
            return await self.orchestrator.force_end_combat(umo)

        if sub in ("档案", "归档", "历史卡", "档案馆", "archive"):
            return await self.orchestrator.get_archive_payload(umo, query=rest)

        if sub in ("历届战报", "历史战报"):
            return await self.orchestrator.generate_report_payload(umo, query="列表")

        if sub in ("战报", "report", "recap"):
            return await self.orchestrator.generate_report_payload(umo, query=rest)

        if sub in ("结束", "结团", "end", "stop"):
            if not self._is_manager(event):
                return ReplyPayload(text="⚠️ 仅管理员可执行强制 `/trpg 结束`。")
            return await self.orchestrator.end_campaign(umo)

        if sub in ("立即行动", "行动", "结算", "go", "resolve"):
            return await self.orchestrator.trigger_resolve_now(
                umo,
                operator_id=str(event.get_sender_id()),
                is_admin=self._is_manager(event),
            )

        return ReplyPayload(
            text=f"❓ 未知子命令 `{sub}`，发送 `/trpg 使用说明` 或 `/跑团说明` 查看完整指南。"
        )

    async def _handle_char_subcommand(self, group_umo: str, rest: str) -> ReplyPayload:
        """分发 `/trpg 车卡 ...` 子命令。"""
        if not rest:
            return ReplyPayload(
                text=(
                    "📜 车卡子命令用法（需先 `/trpg 选团 <模组名或主题>` 锁定本局模组与规则）：\n"
                    "- `/trpg 车卡 随机 [职业]`\n"
                    "- `/trpg 车卡 定制 <角色自然语言描述>`\n"
                    "- `/trpg 车卡 向导`（随后用 `/trpg 车卡 答 <内容>` 推进）\n"
                    "- `/trpg 车卡 确认`（锁定当前草稿卡）"
                )
            )
        tokens = rest.split(maxsplit=1)
        action = tokens[0].lower()
        body = tokens[1].strip() if len(tokens) > 1 else ""

        if action in ("随机", "random", "roll"):
            sub_tokens = body.split(maxsplit=1)
            rule_arg = ""
            occ_arg = ""
            if sub_tokens:
                if sub_tokens[0].lower() in (
                    "coc",
                    "coc7",
                    "coc7_lite",
                    "克苏鲁",
                    "dnd",
                    "dnd5e",
                    "dnd5e_lite",
                    "西幻",
                    "free",
                    "freeform",
                    "自由",
                    "通用",
                ):
                    rule_arg = sub_tokens[0]
                    occ_arg = sub_tokens[1] if len(sub_tokens) > 1 else ""
                else:
                    occ_arg = body
            return await self.orchestrator.create_random_character(
                group_umo, rule_text=rule_arg, occupation_hint=occ_arg
            )

        if action in ("定制", "自定义", "custom"):
            # 支持 `/trpg 车卡 定制 [coc/dnd/free] <描述>`
            sub_tokens = body.split(maxsplit=1)
            rule_arg = ""
            desc = body
            if len(sub_tokens) == 2 and sub_tokens[0].lower() in (
                "coc",
                "coc7",
                "coc7_lite",
                "克苏鲁",
                "dnd",
                "dnd5e",
                "dnd5e_lite",
                "西幻",
                "free",
                "freeform",
                "自由",
                "通用",
            ):
                rule_arg, desc = sub_tokens[0], sub_tokens[1]
            return await self.orchestrator.create_custom_character(
                group_umo, description=desc, rule_text=rule_arg
            )

        if action in ("向导", "引导", "wizard"):
            return await self.orchestrator.start_wizard(group_umo)

        if action in ("答", "回复", "next", "answer"):
            return await self.orchestrator.handle_wizard_answer(group_umo, body)

        if action in ("取消", "退出", "cancel"):
            return await self.orchestrator.cancel_wizard(group_umo)

        if action in ("确认", "锁定", "confirm"):
            return await self.orchestrator.confirm_character(group_umo)

        return ReplyPayload(text=f"❓ 未知车卡子命令 `{action}`，可选：随机 / 定制 / 向导 / 确认。")

    async def _handle_user_char_subcommand(
        self,
        group_umo: str,
        *,
        user_id: str,
        user_name: str,
        operator_name: str,
        rest: str,
    ) -> ReplyPayload:
        """分发 `/trpg 我的卡 ...` / `/trpg 队友卡 [@群友] ...` 子命令。"""
        if not rest:
            return await self.orchestrator.get_user_character_payload(
                group_umo, user_id=user_id, user_name=user_name
            )
        tokens = rest.split(maxsplit=1)
        action = tokens[0].lower()
        body = tokens[1].strip() if len(tokens) > 1 else ""
        rule_aliases = {
            "coc",
            "coc7",
            "coc7_lite",
            "克苏鲁",
            "dnd",
            "dnd5e",
            "dnd5e_lite",
            "西幻",
            "free",
            "freeform",
            "自由",
            "通用",
        }

        if action in ("随机", "random", "roll"):
            sub_tokens = body.split(maxsplit=1)
            rule_arg = ""
            occ_arg = ""
            if sub_tokens:
                if sub_tokens[0].lower() in rule_aliases:
                    rule_arg = sub_tokens[0]
                    occ_arg = sub_tokens[1] if len(sub_tokens) > 1 else ""
                else:
                    occ_arg = body
            return await self.orchestrator.create_user_random_character(
                group_umo,
                user_id=user_id,
                user_name=user_name,
                rule_text=rule_arg,
                occupation_hint=occ_arg,
                operator_name=operator_name,
            )

        if action in ("定制", "自定义", "custom"):
            sub_tokens = body.split(maxsplit=1)
            rule_arg = ""
            desc = body
            if len(sub_tokens) == 2 and sub_tokens[0].lower() in rule_aliases:
                rule_arg, desc = sub_tokens[0], sub_tokens[1]
            return await self.orchestrator.create_user_custom_character(
                group_umo,
                user_id=user_id,
                user_name=user_name,
                description=desc,
                rule_text=rule_arg,
                operator_name=operator_name,
            )

        if action in ("改名", "重命名", "rename"):
            return await self.orchestrator.rename_user_character(
                group_umo,
                user_id=user_id,
                user_name=user_name,
                new_name=body,
                operator_name=operator_name,
            )

        if action in ("微调", "tweak", "adapt"):
            return await self.orchestrator.tweak_user_character(
                group_umo,
                user_id=user_id,
                user_name=user_name,
                instruction=body,
                operator_name=operator_name,
            )

        # 允许群友直接 `/trpg 队友卡 [@群友] 扛着大盾的矮人牧师` 快捷定制
        return await self.orchestrator.create_user_custom_character(
            group_umo,
            user_id=user_id,
            user_name=user_name,
            description=rest,
            rule_text="",
            operator_name=operator_name,
        )

    @filter.command("w", alias={"低语", "行动", "whisper"})
    async def cmd_whisper(self, event: AstrMessageEvent) -> Any:
        """群友显式发送脑内低语指令。"""
        await self._ensure_initialized()
        self._remember_self_id(event)
        if event.is_private_chat():
            return
        umo = event.unified_msg_origin
        if not await self.orchestrator.is_group_bound(umo):
            return
        content = self._extract_command_args(
            event.get_message_str(), ("w", "低语", "行动", "whisper")
        )
        try:
            payload = await self.orchestrator.submit_whisper(
                group_umo=umo,
                user_id=str(event.get_sender_id()),
                user_name=str(event.get_sender_name() or event.get_sender_id()),
                content=content,
                auto_resume_from_pause=True,
            )
        except Exception as exc:
            err_desc = format_llm_error(exc)
            logger.exception("处理 `/w` 低语指令异常: %s", err_desc)
            if self._orch_cfg.suppress_default_chat:
                event.stop_event()
            yield self._plain_forward_result(
                event,
                f"⚠️ 处理脑内低语时发生异常：{err_desc}\n请稍后重试。",
                sender="⚠️ 脑内低语 · 异常提示",
            )
            return
        if self._orch_cfg.suppress_default_chat:
            event.stop_event()
        if payload is not None:
            yield self._build_event_result(event, payload)

    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE, priority=10)
    async def on_group_message_whisper(self, event: AstrMessageEvent) -> Any:
        """按配置监听绑定群聊中的快捷前缀或 @Bot 脑内低语（默认 strict_command 不抢占 @Bot 主聊天）。"""
        await self._ensure_initialized()
        self._remember_self_id(event)
        mode = self._orch_cfg.whisper_capture_mode
        if mode not in ("prefix_enabled", "command_and_at"):
            return

        raw_text = (event.get_message_str() or "").strip()
        if not raw_text:
            return
        # 放行所有标准命令，避免与 /trpg、/w 或其他插件指令冲突
        if raw_text.startswith("/"):
            return

        umo = event.unified_msg_origin
        if not await self.orchestrator.can_capture_whisper(umo):
            return

        captured_content = ""
        if mode == "command_and_at" and self._is_at_bot(event):
            captured_content = raw_text
        elif mode == "prefix_enabled" and raw_text.startswith((">", "＞", "！", "!")):
            captured_content = raw_text[1:].strip()

        if not captured_content:
            return

        payload = await self.orchestrator.submit_whisper(
            group_umo=umo,
            user_id=str(event.get_sender_id()),
            user_name=str(event.get_sender_name() or event.get_sender_id()),
            content=captured_content,
        )
        if self._orch_cfg.suppress_default_chat:
            event.stop_event()
        if payload is not None:
            yield self._build_event_result(event, payload)
