"""LLM 后端适配与分领域 Prompt 服务。"""

from .backend import (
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
from .client import TrpgLlmService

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
