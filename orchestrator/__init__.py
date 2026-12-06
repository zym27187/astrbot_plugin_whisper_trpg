"""跑团编排状态机入口：导出 TrpgOrchestrator 与共享载荷/配置类型。"""

from .engine import TrpgOrchestrator
from .types import (
    ForwardSegment,
    GroupMessenger,
    OrchestratorConfig,
    PersonaProvider,
    ReplyPayload,
)

__all__ = [
    "ForwardSegment",
    "GroupMessenger",
    "OrchestratorConfig",
    "PersonaProvider",
    "ReplyPayload",
    "TrpgOrchestrator",
]
