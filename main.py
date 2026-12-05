"""astrbot_plugin_whisper_trpg（脑内低语）AstrBot 插件入口。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.message_components import At, Image, Plain
from astrbot.api.star import Context, Star, StarTools, register

from .card_renderer import CharacterCardRenderer
from .llm_client import AstrBotLlmBackend, TrpgLlmService
from .models import BotPersonaProfile, RuleSystem
from .orchestrator import OrchestratorConfig, ReplyPayload, TrpgOrchestrator
from .rules import parse_rule_system
from .scenarios import ScenarioRepository
from .storage import TrpgStorage


class _AstrBotGroupMessenger:
    """基于 AstrBot Context.send_message 的群聊主动推送适配器。"""

    def __init__(self, context: Context) -> None:
        self._context = context

    async def send(self, group_umo: str, payload: ReplyPayload) -> None:
        chain = MessageChain()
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
            timeout_seconds=int(config.get("llm_timeout_seconds", 90) or 90),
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
                config.get("whisper_capture_mode", "command_only") or "command_only"
            ),
            suppress_default_chat=bool(config.get("suppress_default_chat", True)),
            enable_card_image=bool(config.get("enable_card_image", True)),
            summary_interval_turns=max(
                2, int(config.get("summary_interval_turns", 5) or 5)
            ),
            recent_turns_window=max(
                2, int(config.get("recent_turns_window", 6) or 6)
            ),
            max_reroll_count=max(0, int(config.get("max_reroll_count", 3) or 3)),
        )
        self._orch_cfg = orch_cfg
        persona_provider = _AstrBotPersonaProvider(
            context,
            override_persona_id=str(config.get("override_persona_id", "") or ""),
        )
        self.orchestrator = TrpgOrchestrator(
            storage=storage,
            llm_service=llm_service,
            scenarios=scenarios,
            renderer=renderer,
            messenger=_AstrBotGroupMessenger(context),
            config=orch_cfg,
            persona_provider=persona_provider,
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

    def _build_event_result(self, event: AstrMessageEvent, payload: ReplyPayload) -> Any:
        components: list[Any] = []
        if payload.text:
            components.append(Plain(payload.text))
        if payload.image_path is not None and payload.image_path.is_file():
            components.append(Image.fromFileSystem(str(payload.image_path)))
        if not components:
            return event.plain_result("（无内容）")
        return event.chain_result(components)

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

        Returns:
            (target_user_id, target_user_name, operator_name, cleaned_rest)
        """
        sender_id = str(event.get_sender_id())
        sender_name = str(event.get_sender_name() or sender_id)
        self_id = str(event.get_self_id() or "")

        target_id = sender_id
        target_name = sender_name
        cleaned = rest.strip()

        for seg in event.get_messages():
            if not isinstance(seg, At):
                continue
            qq = str(seg.qq or "").strip()
            if not qq or qq == self_id or qq.lower() == "all":
                continue
            target_id = qq
            raw_at_name = str(getattr(seg, "name", "") or "").strip().lstrip("@")
            target_name = raw_at_name or qq
            # 清理纯文本参数里可能附带的 @昵称 或 @QQ，避免干扰后续规则/职业/描述解析
            for token in (f"@{raw_at_name}", f"@{qq}"):
                if token and token != "@":
                    cleaned = cleaned.replace(token, " ")
            cleaned = " ".join(cleaned.split())
            break

        return target_id, target_name, sender_name, cleaned

    def _help_text(self) -> str:
        return (
            "🎭 【脑内低语 · 第一视角跑团】指令手册\n"
            "────────────────────────\n"
            "📌 群聊与开团（绑定/解绑/结束需管理员）：\n"
            "  /trpg 绑定        绑定本群为跑团实况群\n"
            "  /trpg 解绑        解绑本群跑团监听\n"
            "  /trpg 模组        查看可用内置与自定义剧本\n"
            "  /trpg 开团 [主题或模组名]  开启一场新冒险\n"
            "  /trpg 状态        查看当前场景、主角与低语进度\n"
            "  /trpg 暂停 / 继续  暂停或恢复本群跑团\n"
            "  /trpg 回溯        撤回上一回合（防翻车读档）\n"
            "  /trpg 战报        生成本局精彩战报回顾\n"
            "  /trpg 结束        结束当前跑团并归档战报\n\n"
            "📜 主角车卡（默认 D&D 5e，自动关联 AstrBot 当前人格与外貌）：\n"
            "  /trpg 车卡 随机 [dnd/coc/free] [职业]  基于当前人格一键随机车卡\n"
            "  /trpg 车卡 定制 <自然语言描述>          基于当前人格定制微调车卡\n"
            "  /trpg 车卡 向导                        3 步交互向导车卡（支持直接继承人格）\n"
            "  /trpg 微调 <外貌/身份微调描述>          按模组需求微调当前主角设定\n"
            "  /trpg 车卡 确认                        锁定草稿为主角卡\n"
            "  /trpg 角色卡                           查看当前主角角色卡\n\n"
            "🛡️ 群友队友 NPC（最多 5 人小队，支持 @其他群友 代车/拉入队）：\n"
            "  /trpg 队友卡 [@群友] [随机/定制 <描述>]  给自己或帮其他群友车队友卡/查卡\n"
            "  /trpg 入队 [@群友] / /trpg 离队 [@群友]  加入或退出小队（途中入队由 DM 剧情合流）\n"
            "  /trpg 队伍                             查看当前全队阵容与血量状态\n"
            "  /trpg 锁队 / 解锁                      管理员控制是否允许中途入队\n\n"
            "🌀 群友脑内低语指挥与实况干预：\n"
            "  /w 1~3 或 /w <自定义行动>（别名：/低语、/行动，或直接 @我 <内容>）\n"
            "  /trpg 立即行动    提前结算低语；若无人低语则让主角立刻自主行动\n"
            "  （每回合主角会自动给出 3 个预设行动，无人干预超时则由主角自主择一推进）"
        )

    @filter.command("trpg", alias={"跑团", "脑内低语"})
    async def cmd_trpg(self, event: AstrMessageEvent) -> Any:
        """主指令入口：统一路由群聊管理、车卡与开团控制。"""
        await self._ensure_initialized()
        if event.is_private_chat():
            yield event.plain_result("⚠️ 请在目标群聊中使用跑团指令，以便群友共同参与脑内低语指挥。")
            return

        umo = event.unified_msg_origin
        args_str = self._extract_command_args(
            event.get_message_str(), ("trpg", "跑团", "脑内低语")
        )
        if not args_str or args_str in ("help", "帮助", "?"):
            yield event.plain_result(self._help_text())
            return

        parts = args_str.split(maxsplit=1)
        sub = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if sub in ("绑定", "bind"):
            if not self._is_manager(event):
                yield event.plain_result("⚠️ 仅管理员可执行 `/trpg 绑定`。")
                return
            payload = await self.orchestrator.bind_group(umo, str(event.get_sender_id()))
            yield self._build_event_result(event, payload)
            return

        if sub in ("解绑", "unbind"):
            if not self._is_manager(event):
                yield event.plain_result("⚠️ 仅管理员可执行 `/trpg 解绑`。")
                return
            payload = await self.orchestrator.unbind_group(umo)
            yield self._build_event_result(event, payload)
            return

        if sub in ("模组", "模组列表", "scenarios", "modules"):
            yield self._build_event_result(event, self.orchestrator.list_scenarios_payload())
            return

        if sub in ("车卡", "card", "char", "create"):
            payload = await self._handle_char_subcommand(umo, rest)
            yield self._build_event_result(event, payload)
            return

        if sub in ("角色卡", "人物卡", "sheet", "卡面"):
            payload = await self.orchestrator.get_character_payload(umo)
            yield self._build_event_result(event, payload)
            return

        if sub in ("微调", "tweak", "adapt"):
            payload = await self.orchestrator.tweak_character(umo, rest)
            yield self._build_event_result(event, payload)
            return

        if sub in ("我的卡", "队友卡", "mycard", "mychar"):
            target_id, target_name, operator_name, cleaned_rest = (
                self._resolve_target_member(event, rest)
            )
            payload = await self._handle_user_char_subcommand(
                umo,
                user_id=target_id,
                user_name=target_name,
                operator_name=operator_name,
                rest=cleaned_rest,
            )
            yield self._build_event_result(event, payload)
            return

        if sub in ("入队", "加入", "join"):
            target_id, target_name, operator_name, _ = self._resolve_target_member(
                event, rest
            )
            payload = await self.orchestrator.join_party(
                umo,
                user_id=target_id,
                user_name=target_name,
                operator_name=operator_name,
            )
            yield self._build_event_result(event, payload)
            return

        if sub in ("离队", "退队", "leave"):
            target_id, target_name, _, _ = self._resolve_target_member(event, rest)
            payload = await self.orchestrator.leave_party(
                umo,
                user_id=target_id,
                user_name=target_name,
            )
            yield self._build_event_result(event, payload)
            return

        if sub in ("队伍", "小队", "party", "team"):
            payload = await self.orchestrator.get_party_payload(umo)
            yield self._build_event_result(event, payload)
            return

        if sub in ("锁队", "lock"):
            if not self._is_manager(event):
                yield event.plain_result("⚠️ 仅管理员可执行 `/trpg 锁队`。")
                return
            payload = await self.orchestrator.set_party_lock(umo, True)
            yield self._build_event_result(event, payload)
            return

        if sub in ("解锁", "unlock"):
            if not self._is_manager(event):
                yield event.plain_result("⚠️ 仅管理员可执行 `/trpg 解锁`。")
                return
            payload = await self.orchestrator.set_party_lock(umo, False)
            yield self._build_event_result(event, payload)
            return

        if sub in ("开团", "start", "begin"):
            payload = await self.orchestrator.start_campaign(umo, rest)
            yield self._build_event_result(event, payload)
            return

        if sub in ("状态", "status", "info"):
            payload = await self.orchestrator.get_status_payload(umo)
            yield self._build_event_result(event, payload)
            return

        if sub in ("暂停", "pause"):
            payload = await self.orchestrator.pause_campaign(umo)
            yield self._build_event_result(event, payload)
            return

        if sub in ("继续", "恢复", "resume"):
            payload = await self.orchestrator.resume_campaign(umo)
            yield self._build_event_result(event, payload)
            return

        if sub in ("回溯", "撤回", "rollback", "undo"):
            payload = await self.orchestrator.rollback_last_turn(umo)
            yield self._build_event_result(event, payload)
            return

        if sub in ("战报", "report", "recap"):
            payload = await self.orchestrator.generate_report_payload(umo)
            yield self._build_event_result(event, payload)
            return

        if sub in ("结束", "结团", "end", "stop"):
            if not self._is_manager(event):
                yield event.plain_result("⚠️ 仅管理员可执行强制 `/trpg 结束`。")
                return
            payload = await self.orchestrator.end_campaign(umo)
            yield self._build_event_result(event, payload)
            return

        if sub in ("立即行动", "行动", "结算", "go", "resolve"):
            payload = await self.orchestrator.trigger_resolve_now(umo)
            if payload is not None:
                yield self._build_event_result(event, payload)
            return

        yield event.plain_result(f"❓ 未知子命令 `{sub}`，发送 `/trpg 帮助` 查看完整指令。")

    async def _handle_char_subcommand(self, group_umo: str, rest: str) -> ReplyPayload:
        """分发 `/trpg 车卡 ...` 子命令。"""
        if not rest:
            return ReplyPayload(
                text=(
                    "📜 车卡子命令用法：\n"
                    "- `/trpg 车卡 随机 [coc/dnd/free] [职业]`\n"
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
        if event.is_private_chat():
            return
        umo = event.unified_msg_origin
        if not await self.orchestrator.is_group_bound(umo):
            return
        content = self._extract_command_args(
            event.get_message_str(), ("w", "低语", "行动", "whisper")
        )
        payload = await self.orchestrator.submit_whisper(
            group_umo=umo,
            user_id=str(event.get_sender_id()),
            user_name=str(event.get_sender_name() or event.get_sender_id()),
            content=content,
        )
        if self._orch_cfg.suppress_default_chat:
            event.stop_event()
        if payload is not None:
            yield self._build_event_result(event, payload)

    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE, priority=10)
    async def on_group_message_whisper(self, event: AstrMessageEvent) -> Any:
        """监听绑定群聊中 @Bot（或开启前缀模式时的 > / ！ 开头）的脑内低语。"""
        await self._ensure_initialized()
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
        if self._is_at_bot(event):
            captured_content = raw_text
        elif self._orch_cfg.whisper_capture_mode == "prefix_enabled":
            if raw_text.startswith((">", "＞", "！", "!")):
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
