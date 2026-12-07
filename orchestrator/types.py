"""编排器共享载荷类型、配置与外部适配器协议。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..core.models import BotPersonaProfile, RuleSystem
from ..llm.backend import DEFAULT_POV_PROACTIVITY
from ..render.image_gen import DEFAULT_IMAGE_STYLE_PRESET


@dataclass
class ForwardSegment:
    """合并转发聊天记录中的单个分段节点（支持自定义角色显示名、文本与图片）。"""

    sender: str
    text: str = ""
    image_path: Path | None = None


@dataclass
class ReplyPayload:
    """统一消息载荷（支持多分段合并转发防刷屏，同时保留拼接纯文本便于日志与降级）。"""

    text: str = ""
    image_path: Path | None = None
    segments: list[ForwardSegment] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.segments and not self.text:
            self.text = "\n\n".join(s.text for s in self.segments if s.text)
        if self.segments and self.image_path is None:
            for seg in self.segments:
                if seg.image_path is not None:
                    self.image_path = seg.image_path
                    break


@dataclass
class OrchestratorConfig:
    """编排器运行期配置。"""

    pov_mode: str = "dual_llm"
    pov_proactivity: str = DEFAULT_POV_PROACTIVITY
    default_rule_system: RuleSystem = RuleSystem.DND5E_LITE
    default_target_umo: str = ""
    max_party_size: int = 5
    use_astrbot_persona: bool = True
    adapt_persona_to_scenario: bool = True
    enable_replay_mutator: bool = True
    whisper_collect_seconds: int = 90
    idle_auto_advance_seconds: int = 180
    max_consecutive_auto_turns: int = 3
    enable_workday_auto_advance: bool = True
    workday_auto_advance_time: str = "10:00"
    workday_auto_advance_timezone: str = "Asia/Shanghai"
    max_whispers_per_turn: int = 12
    whisper_capture_mode: str = "strict_command"
    suppress_default_chat: bool = True
    enable_card_image: bool = True
    enable_gpt_image: bool = False
    image_style_preset: str = DEFAULT_IMAGE_STYLE_PRESET
    image_style_custom_prompt: str = ""
    image_style_reference_path: str = ""
    cg_cooldown_turns: int = 2
    max_auto_cg_per_campaign: int = 8
    summary_interval_turns: int = 5
    recent_turns_window: int = 6
    max_reroll_count: int = 3
    max_archived_characters: int = 30
    restrict_sensitive_commands: bool = True


class GroupMessenger(Protocol):
    """主动向指定群聊推送消息的传输抽象。"""

    async def send(self, group_umo: str, payload: ReplyPayload) -> None:
        """发送消息到目标群聊。"""
        ...


class PersonaProvider(Protocol):
    """获取当前会话生效 AstrBot 人格的抽象接口。"""

    async def get_active_persona(self, group_umo: str) -> BotPersonaProfile | None:
        """返回指定群聊当前生效的人格配置，不可用时返回 None。"""
        ...
