"""DM LLM 与 Bot 第一视角（POV）LLM 服务入口（组合车卡与实况推演子模块）。"""

from __future__ import annotations

import logging
from typing import Any

from .llm_backend import (
    SCENARIO_MUTATOR_POOL,
    AstrBotLlmBackend,
    DmAdjudicationResult,
    DmResolutionResult,
    LlmBackend,
    PovDecisionResult,
    PovSceneProposal,
    extract_json_object,
    format_llm_error,
    pick_random_mutator,
)
from .llm_prompts_creation import CreationLlmMixin
from .llm_prompts_play import PlayLlmMixin
from .models import CharacterSheet

try:
    from astrbot.api import logger
except ImportError:  # pragma: no cover - 单元测试脱离 AstrBot 运行时兜底
    logger = logging.getLogger(__name__)

__all__ = [
    "AstrBotLlmBackend",
    "DmAdjudicationResult",
    "DmResolutionResult",
    "LlmBackend",
    "PovDecisionResult",
    "PovSceneProposal",
    "SCENARIO_MUTATOR_POOL",
    "TrpgLlmService",
    "extract_json_object",
    "format_llm_error",
    "pick_random_mutator",
]


class TrpgLlmService(CreationLlmMixin, PlayLlmMixin):
    """封装车卡、第一视角主角决策、DM 裁定与战报生成的业务 LLM 服务。"""

    def __init__(self, backend: LlmBackend, bot_persona_hint: str = "") -> None:
        self._backend = backend
        self._bot_persona_hint = (
            bot_persona_hint.strip()
            or "你是一名被迫卷入未知冒险的吐槽役主角，脑海里总回响着一群吵闹但偶尔靠谱的神秘低语。"
        )

    async def _complete_json(
        self,
        *,
        role: str,
        umo: str,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[dict[str, Any] | None, str]:
        """调用 LLM 并提取 JSON，解析失败时自动带纠错指令重试 1 次。"""
        raw = await self._backend.complete(
            role=role,
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        parsed = extract_json_object(raw)
        if parsed is not None:
            return parsed, raw

        retry_prompt = (
            "你上一次的输出不是合法 JSON。请严格只输出一个合法 JSON 对象，不要包含多余解释。\n"
            f"上一次输出：\n{raw[:1200]}"
        )
        raw_retry = await self._backend.complete(
            role=role,
            umo=umo,
            system_prompt=system_prompt,
            user_prompt=retry_prompt,
        )
        return extract_json_object(raw_retry), raw_retry

    def _build_pov_persona_prefix(self, character: CharacterSheet) -> str:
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
        if self._bot_persona_hint:
            parts.append(f"【跑团第一视角补充基调】\n{self._bot_persona_hint}")
        if character.appearance.strip():
            parts.append(f"【你当前世界观本地化后的外貌与着装】{character.appearance.strip()}")
        if character.scenario_adaptation.strip():
            parts.append(f"【本局模组适配微调】{character.scenario_adaptation.strip()}")
        return "\n\n".join(parts)

