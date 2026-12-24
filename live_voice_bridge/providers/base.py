from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ProviderEvent:
    """Normalized event emitted by any AI voice provider."""

    kind: str  # "audio" | "interrupted" | "transcript" | "tool_call" | "turn_complete"
    data: bytes = b""
    role: str = ""
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class AIProvider(ABC):
    """Abstract real-time speech-to-speech provider interface."""

    input_sample_rate: int = 16000
    output_sample_rate: int = 24000

    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def send_audio(self, pcm16_bytes: bytes) -> None: ...

    @abstractmethod
    async def send_text(self, text: str) -> None: ...

    @abstractmethod
    async def send_tool_responses(self, responses: list[dict[str, Any]]) -> None: ...

    @abstractmethod
    def events(self) -> AsyncIterator[ProviderEvent]: ...

    @abstractmethod
    async def close(self) -> None: ...
