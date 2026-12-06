"""LLM 后端适配与分领域 Prompt 服务。"""

from .backend import (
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
    pick_random_mutator,
    strip_thinking_blocks,
)
from .client import TrpgLlmService

__all__ = [
    "AstrBotLlmBackend",
    "DmAdjudicationResult",
    "DmResolutionResult",
    "LlmBackend",
    "LlmSafetyBlockedError",
    "PovDecisionResult",
    "PovSceneProposal",
    "SCENARIO_MUTATOR_POOL",
    "TrpgLlmService",
    "clean_fallback_text",
    "extract_json_object",
    "format_llm_error",
    "is_safety_error",
    "is_safety_refusal_text",
    "pick_random_mutator",
    "strip_thinking_blocks",
]
