"""DM LLM 与 Bot 第一视角（POV）LLM 服务入口（组合车卡与实况推演子模块）。"""

from __future__ import annotations

import logging
from typing import Any

from ..core.models import CharacterSheet
from .backend import (
    DEFAULT_POV_PROACTIVITY,
    POV_PROACTIVITY_LEVELS,
    SCENARIO_MUTATOR_POOL,
    AstrBotLlmBackend,
    DmAdjudicationResult,
    DmResolutionResult,
    LlmBackend,
    LlmSafetyBlockedError,
    PovDecisionResult,
    PovSceneProposal,
    clean_fallback_text,
    extract_json_object,
    format_llm_error,
    is_safety_error,
    is_safety_refusal_text,
    normalize_pov_proactivity,
    pick_pov_mood_seed,
    pick_random_mutator,
    strip_thinking_blocks,
)
from .creation_prompts import CreationLlmMixin
from .play_prompts import PlayLlmMixin

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)

__all__ = [
    "AstrBotLlmBackend",
    "DEFAULT_POV_PROACTIVITY",
    "DmAdjudicationResult",
    "DmResolutionResult",
    "LlmBackend",
    "LlmSafetyBlockedError",
    "POV_PROACTIVITY_LEVELS",
    "PovDecisionResult",
    "PovSceneProposal",
    "SCENARIO_MUTATOR_POOL",
    "TrpgLlmService",
    "clean_fallback_text",
    "extract_json_object",
    "format_llm_error",
    "is_safety_error",
    "is_safety_refusal_text",
    "normalize_pov_proactivity",
    "pick_pov_mood_seed",
    "pick_random_mutator",
    "strip_thinking_blocks",
]


class TrpgLlmService(CreationLlmMixin, PlayLlmMixin):
    """封装车卡、第一视角主角决策、DM 裁定与战报生成的业务 LLM 服务。"""

    def __init__(
        self,
        backend: LlmBackend,
        bot_persona_hint: str = "",
        pov_proactivity: str = DEFAULT_POV_PROACTIVITY,
    ) -> None:
        self._backend = backend
        self._bot_persona_hint = (
            bot_persona_hint.strip()
            or "你是一名身处未知冒险现场、行动力果断的吐槽役主角，脑海里总回响着一群吵闹但偶尔靠谱的神秘低语。"
        )
        self._pov_proactivity = normalize_pov_proactivity(pov_proactivity)

    @property
    def pov_proactivity(self) -> str:
        """当前主角第一视角推进积极度（bold / balanced / cautious）。"""
        return self._pov_proactivity

    async def _complete_text(
        self,
        *,
        role: str,
        umo: str,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """执行纯文本补全：自动剥离 <think> 思考块并拦截模型软拒答文本。"""
        raw = await self._backend.complete(
            role=role,
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        cleaned = strip_thinking_blocks(raw)
        if is_safety_refusal_text(cleaned or raw):
            logger.warning("纯文本 LLM 返回内容安全软拒绝文本（role=%s），已拦截避免落库", role)
            raise LlmSafetyBlockedError(
                f"模型安全策略拒绝响应（role={role}）",
                role=role,
                reason=(cleaned or raw)[:160],
            )
        return cleaned

    async def _complete_json(
        self,
        *,
        role: str,
        umo: str,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[dict[str, Any] | None, str]:
        """调用 LLM 并提取 JSON，解析失败时自动保留原上下文并带纠错指令重试 1 次。"""
        raw = await self._backend.complete(
            role=role,
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        parsed = extract_json_object(raw)
        if parsed is not None:
            return parsed, raw
        if is_safety_refusal_text(raw):
            logger.warning("LLM 返回内容安全软拒绝文本（role=%s），已拦截避免落库", role)
            raise LlmSafetyBlockedError(
                f"模型安全策略拒绝响应（role={role}）",
                role=role,
                reason=raw[:160],
            )

        tail_preview = strip_thinking_blocks(raw)[-800:] or raw[-800:]
        retry_prompt = (
            f"{user_prompt[:3000]}\n\n"
            "【格式纠错】你上一次的输出不是合法 JSON。请严格只输出一个合法 JSON 对象，不要包含 Markdown 围栏或多余解释。\n"
            f"上一次失败输出片段：\n{tail_preview}"
        )
        raw_retry = await self._backend.complete(
            role=role,
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=retry_prompt,
        )
        parsed_retry = extract_json_object(raw_retry)
        if parsed_retry is None and is_safety_refusal_text(raw_retry):
            logger.warning("LLM 重试后仍返回内容安全软拒绝文本（role=%s），已拦截避免落库", role)
            raise LlmSafetyBlockedError(
                f"模型安全策略拒绝响应（role={role}）",
                role=role,
                reason=raw_retry[:160],
            )
        return parsed_retry, raw_retry

    def _build_pov_persona_prefix(
        self,
        character: CharacterSheet,
        *,
        include_whisper_hint: bool = True,
    ) -> str:
        """构建注入给 Bot 第一视角 LLM 的人格与本地化外貌基座提示词。"""
        parts: list[str] = []
        if character.persona_prompt.strip():
            persona_title = character.persona_name or character.name
            parts.append(
                f"【你当前的本体人格设定（{persona_title}）】\n"
                "注意：以下本体人格仅用于保持你的【说话口吻、性格底色、称呼习惯与思维风格】；"
                "你的外貌着装、职业身份、世界观常识与随身物品一律以【下方本地化角色卡与本局模组设定】为准，"
                "严禁在跑团入戏时照搬与当前世界观冲突的现代穿搭、聊天群元设定或 AI 助手指令。\n"
                f"{character.persona_prompt.strip()[:2000]}"
            )
        if include_whisper_hint and self._bot_persona_hint:
            parts.append(f"【跑团第一视角补充基调】\n{self._bot_persona_hint}")
        elif not include_whisper_hint:
            if self._bot_persona_hint and "低语" not in self._bot_persona_hint:
                parts.append(f"【跑团第一视角补充基调】\n{self._bot_persona_hint}")
            elif not character.persona_prompt.strip():
                parts.append(
                    "【跑团第一视角补充基调】\n"
                    "你是一名身处未知冒险现场的第一视角主角，性格鲜明、反应敏锐，始终立足当下局势做出判断。"
                )
        if character.appearance.strip():
            parts.append(f"【你当前世界观本地化后的外貌与着装】{character.appearance.strip()}")
        if character.scenario_adaptation.strip():
            parts.append(f"【本局模组适配微调】{character.scenario_adaptation.strip()}")
        return "\n\n".join(parts)

