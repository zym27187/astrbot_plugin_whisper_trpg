"""astrbot_plugin_whisper_trpg（Whisper 实况跑团）AstrBot 插件入口。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import At, Image, Nodes, Plain, Reply
from astrbot.api.star import Context, Star, StarTools, register

from .core.models import RuleSystem
from .core.rules import parse_rule_system
from .core.scenarios import ScenarioRepository
from .core.storage import TrpgStorage
from .llm import (
    DEFAULT_POV_PROACTIVITY,
    AstrBotLlmBackend,
    TrpgLlmService,
    format_llm_error,
    normalize_pov_proactivity,
)
from .orchestrator import (
    ForwardSegment,
    OrchestratorConfig,
    ReplyPayload,
    TrpgOrchestrator,
)
from .orchestrator.adapters import (
    AstrBotGroupMessenger,
    AstrBotPersonaProvider,
    build_forward_nodes,
    build_manual_payload,
)
from .render.card_renderer import CharacterCardRenderer
from .render.image_gen import (
    DEFAULT_IMAGE_STYLE_PRESET,
    AstrBotGptImageBackend,
    _download_bytes,
    _safe_b64decode,
    read_local_image_bytes_safe,
    resolve_file_uri_to_path,
)


@register(
    "astrbot_plugin_whisper_trpg",
    "zym27187",
    "以 Bot 为第一视角主角、独立主持人 LLM（CoC 称 KP / D&D 称 DM）主持、群友既可脑内低语又可车卡入队当队友 NPC 的沉浸式 TRPG 跑团插件",
    "0.3.21",
    "https://github.com/zym27187/astrbot_plugin_whisper_trpg",
)
class WhisperTrpgPlugin(Star):
    """Whisper 实况跑团（Whisper TRPG）主插件类。"""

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
        pov_proactivity = normalize_pov_proactivity(
            str(config.get("pov_proactivity", DEFAULT_POV_PROACTIVITY) or DEFAULT_POV_PROACTIVITY)
        )
        llm_service = TrpgLlmService(
            backend=backend,
            bot_persona_hint=str(config.get("bot_persona_hint", "") or ""),
            pov_proactivity=pov_proactivity,
        )
        raw_idle = config.get("idle_auto_advance_seconds", 180)
        raw_auto_limit = config.get("max_consecutive_auto_turns", 3)
        raw_party_size = config.get("max_party_size", 5)
        raw_reroll = config.get("max_reroll_count", 3)
        orch_cfg = OrchestratorConfig(
            pov_mode=str(config.get("pov_mode", "dual_llm") or "dual_llm"),
            pov_proactivity=pov_proactivity,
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
                5, int(config.get("whisper_collect_seconds", 90) or 90)
            ),
            idle_auto_advance_seconds=max(
                0, int(180 if raw_idle is None else raw_idle)
            ),
            max_consecutive_auto_turns=max(
                0, int(3 if raw_auto_limit is None else raw_auto_limit)
            ),
            enable_workday_auto_advance=bool(
                config.get("enable_workday_auto_advance", True)
            ),
            workday_auto_advance_time=str(
                config.get("workday_auto_advance_time", "10:00") or "10:00"
            ),
            workday_auto_advance_timezone=str(
                config.get("workday_auto_advance_timezone", "Asia/Shanghai")
                or "Asia/Shanghai"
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
            image_style_preset=str(
                config.get("image_style_preset", DEFAULT_IMAGE_STYLE_PRESET)
                or DEFAULT_IMAGE_STYLE_PRESET
            ),
            image_style_custom_prompt=str(
                config.get("image_style_custom_prompt", "") or ""
            ),
            image_style_reference_path=str(
                config.get("image_style_reference_path", "") or ""
            ),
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
            max_reroll_count=max(
                0, min(10, int(3 if raw_reroll is None else raw_reroll))
            ),
            max_archived_characters=max(
                0,
                int(
                    30
                    if config.get("max_archived_characters") is None
                    else config.get("max_archived_characters")
                ),
            ),
            restrict_sensitive_commands=bool(
                config.get("restrict_sensitive_commands", True)
            ),
        )
        self._orch_cfg = orch_cfg
        self._restrict_sensitive_commands = orch_cfg.restrict_sensitive_commands
        self._use_forward = bool(config.get("use_forward_message", True))
        self._group_self_ids: dict[str, str] = {}
        self._fallback_self_id: str = ""
        persona_provider = AstrBotPersonaProvider(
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
            messenger=AstrBotGroupMessenger(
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
            nodes = build_forward_nodes(payload, bot_self_id=bot_uid)
            return event.chain_result([Nodes(nodes=nodes)]).use_t2i(False)
        components: list[Any] = []
        if payload.text:
            components.append(Plain(payload.text))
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
            components.append(Image.fromFileSystem(key))
        if not components:
            return event.plain_result("（无内容）")
        return event.chain_result(components).use_t2i(False)

    def _plain_forward_result(self, event: AstrMessageEvent, text: str, sender: str = "🎭 Whisper 实况跑团") -> Any:
        """将简短提示或拦截消息也包装为合并转发卡片，统一防止刷屏。"""
        return self._build_event_result(
            event,
            ReplyPayload(segments=[ForwardSegment(sender=sender, text=text)]),
        )

    def _extract_command_args(self, raw_msg: str, prefixes: tuple[str, ...]) -> str:
        """从原始消息文本中剥离前导 @ 占位符与命令名，保留完整参数字符串。"""
        text = raw_msg.strip()
        # 兼容 OneBot 先 `@Bot /trpg ...` 时序列化的前导 [At:xxx] / [CQ:at,...] 占位符
        text = re.sub(r"^(?:\[(?:At|CQ:at)[^\]]*\]\s*)+", "", text, flags=re.IGNORECASE).strip()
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
                "改名",
                "重命名",
                "rename",
                "微调",
                "tweak",
                "adapt",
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
            elif source.startswith("file://"):
                p = resolve_file_uri_to_path(source)
                if p is not None:
                    data = read_local_image_bytes_safe(p)
                    if data:
                        return data
            elif source:
                data = read_local_image_bytes_safe(Path(source))
                if data:
                    return data

            converter = getattr(img_seg, "convert_to_file_path", None)
            if callable(converter):
                try:
                    local = await converter()
                    if local:
                        data = read_local_image_bytes_safe(Path(local))
                        if data:
                            return data
                except Exception:
                    continue
        return None

    def _build_manual_payload(self) -> ReplyPayload:
        """构建《Whisper 实况跑团 · 指令速查》载荷：优先返回固定渲染的高清指令图，无字体时优雅降级为分段文字。"""
        return build_manual_payload(self.orchestrator.render_manual_image())

    @filter.command("跑团说明", alias={"跑团帮助", "跑团指南", "trpg说明", "脑内低语说明"})
    async def cmd_trpg_manual(self, event: AstrMessageEvent) -> Any:
        """快捷呼出《Whisper 实况跑团》多分段使用说明。"""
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
                sender="⚠️ Whisper 实况跑团 · 异常提示",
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
            return await self.orchestrator.select_scenario(
                umo, rest, is_admin=self._is_manager(event)
            )

        if sub in ("取消选团", "取消筹备", "cancel_prepare"):
            if self._restrict_sensitive_commands and not self._is_manager(event):
                return ReplyPayload(text="⚠️ 为防误触清空筹备，仅管理员可执行 `/trpg 取消选团`。")
            return await self.orchestrator.cancel_preparation(umo)

        if sub in ("车卡", "card", "char", "create"):
            return await self._handle_char_subcommand(umo, rest)

        if sub in ("角色卡", "人物卡", "sheet", "卡面"):
            return await self.orchestrator.get_character_payload(umo)

        if sub in ("技能", "招式", "法术", "技能栏", "skills", "abilities"):
            sender_id = str(event.get_sender_id())
            target_id, target_name, _, cleaned_rest = self._resolve_target_member(event, rest)
            explicit_at = target_id != sender_id or any(
                isinstance(seg, At) and str(seg.qq or "").strip() not in ("", str(event.get_self_id() or ""), "all")
                for seg in event.get_messages()
            )
            return await self.orchestrator.get_abilities_payload(
                umo,
                requester_user_id=sender_id,
                target_user_id=target_id,
                target_user_name=target_name,
                target_query=cleaned_rest,
                explicit_target=explicit_at,
            )

        if sub in ("等级", "经验", "成长", "升级", "加点", "属性加点", "levelup", "level", "xp", "asi"):
            sender_id = str(event.get_sender_id())
            target_id, target_name, _, cleaned_rest = self._resolve_target_member(event, rest)
            explicit_at = target_id != sender_id or any(
                isinstance(seg, At) and str(seg.qq or "").strip() not in ("", str(event.get_self_id() or ""), "all")
                for seg in event.get_messages()
            )
            return await self.orchestrator.allocate_stat_points_payload(
                umo,
                requester_user_id=sender_id,
                target_user_id=target_id,
                target_user_name=target_name,
                args_text=cleaned_rest,
                explicit_target=explicit_at,
                is_admin=self._is_manager(event),
            )

        if sub in ("微调", "tweak", "adapt"):
            return await self.orchestrator.tweak_character(
                umo, rest, is_admin=self._is_manager(event)
            )

        if sub in ("立绘", "主角立绘", "portrait"):
            ref_bytes = await self._extract_event_image_bytes(event)
            return await self.orchestrator.request_portrait_command(
                umo,
                is_protagonist=True,
                extra_hint=rest,
                reference_bytes=ref_bytes,
                operator_id=str(event.get_sender_id()),
                is_admin=self._is_manager(event),
            )

        if sub in ("设主角立绘", "设置主角立绘"):
            img_bytes = await self._extract_event_image_bytes(event)
            return await self.orchestrator.set_portrait_from_bytes(
                umo,
                is_protagonist=True,
                raw_bytes=img_bytes,
                operator_id=str(event.get_sender_id()),
                is_admin=self._is_manager(event),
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
                operator_id=str(event.get_sender_id()),
                is_admin=self._is_manager(event),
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
                operator_id=str(event.get_sender_id()),
                is_admin=self._is_manager(event),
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
                operator_id=str(event.get_sender_id()),
                is_admin=self._is_manager(event),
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
                operator_id=str(event.get_sender_id()),
                is_admin=self._is_manager(event),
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
                operator_id=str(event.get_sender_id()),
                is_admin=self._is_manager(event),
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
                operator_id=str(event.get_sender_id()),
                is_admin=self._is_manager(event),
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
            return await self.orchestrator.get_archive_payload(
                umo,
                query=rest,
                is_admin=self._is_manager(event),
            )

        if sub in ("历届战报", "历史战报"):
            return await self.orchestrator.generate_report_payload(umo, query="列表")

        if sub in ("战报", "report", "recap"):
            return await self.orchestrator.generate_report_payload(umo, query=rest)

        if sub in ("掷骰", "检定", "投骰", "roll", "dice", "r"):
            return await self.orchestrator.free_roll_payload(
                umo,
                user_id=str(event.get_sender_id()),
                user_name=event.get_sender_name() or str(event.get_sender_id()),
                query=rest,
            )

        if sub in ("结束", "结团", "end", "stop"):
            if not self._is_manager(event):
                return ReplyPayload(text="⚠️ 仅管理员可执行强制 `/trpg 结束`。")
            return await self.orchestrator.end_campaign(umo)

        if sub in ("清空低语", "清理低语", "清空队列", "clear_whispers"):
            if self._restrict_sensitive_commands and not self._is_manager(event):
                return ReplyPayload(text="⚠️ 为防大群误触，仅管理员可执行 `/trpg 清空低语`。")
            return await self.orchestrator.clear_pending_whispers(umo)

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
        operator_id: str = "",
        is_admin: bool = True,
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
        if action in ("查看", "show"):
            return await self.orchestrator.get_user_character_payload(
                group_umo, user_id=user_id, user_name=user_name
            )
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
                operator_id=operator_id,
                is_admin=is_admin,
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
                operator_id=operator_id,
                is_admin=is_admin,
            )

        if action in ("改名", "重命名", "rename"):
            return await self.orchestrator.rename_user_character(
                group_umo,
                user_id=user_id,
                user_name=user_name,
                new_name=body,
                operator_name=operator_name,
                operator_id=operator_id,
                is_admin=is_admin,
            )

        if action in ("微调", "tweak", "adapt"):
            return await self.orchestrator.tweak_user_character(
                group_umo,
                user_id=user_id,
                user_name=user_name,
                instruction=body,
                operator_name=operator_name,
                operator_id=operator_id,
                is_admin=is_admin,
            )

        # 允许群友直接 `/trpg 队友卡 [@群友] 扛着大盾的矮人牧师` 快捷定制
        return await self.orchestrator.create_user_custom_character(
            group_umo,
            user_id=user_id,
            user_name=user_name,
            description=rest,
            rule_text="",
            operator_name=operator_name,
            operator_id=operator_id,
            is_admin=is_admin,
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
                sender="⚠️ Whisper 实况跑团 · 异常提示",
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
            cleaned_at = re.sub(
                r"\[(?:At|CQ:at)[^\]]*\]", " ", raw_text, flags=re.IGNORECASE
            )
            self_id = str(event.get_self_id() or "").strip()
            for seg in event.get_messages():
                if isinstance(seg, At) and str(seg.qq or "").strip() == self_id:
                    at_name = str(getattr(seg, "name", "") or "").strip().lstrip("@")
                    for tok in (f"@{at_name}", f"@{self_id}"):
                        if tok and tok != "@":
                            cleaned_at = cleaned_at.replace(tok, " ")
            captured_content = " ".join(cleaned_at.split()).strip()
        elif mode == "prefix_enabled" and raw_text.startswith((">", "＞", "！", "!")):
            captured_content = raw_text[1:].strip()

        if not captured_content:
            return

        try:
            payload = await self.orchestrator.submit_whisper(
                group_umo=umo,
                user_id=str(event.get_sender_id()),
                user_name=str(event.get_sender_name() or event.get_sender_id()),
                content=captured_content,
            )
        except Exception as exc:
            err_desc = format_llm_error(exc)
            logger.exception("处理群快捷低语异常: %s", err_desc)
            if self._orch_cfg.suppress_default_chat:
                event.stop_event()
            yield self._plain_forward_result(
                event,
                f"⚠️ 处理脑内低语时发生异常：{err_desc}\n请稍后重试。",
                sender="⚠️ Whisper 实况跑团 · 异常提示",
            )
            return
        if self._orch_cfg.suppress_default_chat:
            event.stop_event()
        if payload is not None:
            yield self._build_event_result(event, payload)
