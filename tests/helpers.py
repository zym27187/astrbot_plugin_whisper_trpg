"""测试公共替身（Mock LLM / Messenger / Persona / Image）与样例素材。"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image as PilImage

from astrbot_plugin_whisper_trpg.core.models import BotPersonaProfile
from astrbot_plugin_whisper_trpg.orchestrator import ReplyPayload

_PROJECT_DIR = Path(__file__).resolve().parent.parent


class FakeLlmBackend:
    """可编排返回值的 Mock LLM 后端。"""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, str]] = []

    async def complete(
        self,
        *,
        role: str,
        umo: str,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        self.calls.append(
            {
                "role": role,
                "umo": umo,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )
        if not self._responses:
            return "{}"
        return self._responses.pop(0)


class FakeMessenger:
    """记录主动推送消息的 Mock Messenger。"""

    def __init__(self) -> None:
        self.sent: list[tuple[str, ReplyPayload]] = []

    async def send(self, group_umo: str, payload: ReplyPayload) -> None:
        self.sent.append((group_umo, payload))


class FakePersonaProvider:
    """模拟 AstrBot 当前会话生效人格的测试替身。"""

    def __init__(self, profile: BotPersonaProfile | None) -> None:
        self._profile = profile

    async def get_active_persona(self, group_umo: str) -> BotPersonaProfile | None:
        return self._profile


def _make_sample_png_bytes(color: tuple[int, int, int] = (120, 160, 220)) -> bytes:
    buf = io.BytesIO()
    PilImage.new("RGB", (256, 256), color).save(buf, format="PNG")
    return buf.getvalue()


class FakeImageBackend:
    """可记录调用提示词与锁脸参考图的 Mock GPT 生图后端。"""

    def __init__(self, available: bool = True) -> None:
        self._available = available
        self.calls: list[dict[str, object]] = []

    def is_available(self) -> bool:
        return self._available

    async def generate_image(
        self, *, prompt: str, reference_paths: list[str] | None = None
    ) -> bytes | None:
        self.calls.append({"prompt": prompt, "reference_paths": list(reference_paths or [])})
        return _make_sample_png_bytes()
