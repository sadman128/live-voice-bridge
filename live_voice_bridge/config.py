import os
from dataclasses import dataclass, field
from typing import Any


def _env_str(name: str, default: str) -> str:
    val = os.getenv(name)
    return default if val is None or val == "" else val


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    try:
        return int(val.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer for env var {name}: {val!r}") from exc


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    try:
        return float(val.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid float for env var {name}: {val!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    norm = val.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean for env var {name}: {val!r} (expected true/false)")


@dataclass(frozen=True)
class AudioFormat:
    """PCM signed 16-bit little-endian audio format."""

    sample_rate: int = 16000
    channels: int = 1
    frame_ms: int = 20

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.channels not in (1, 2):
            raise ValueError(f"channels must be 1 or 2, got {self.channels}")
        if self.frame_ms <= 0:
            raise ValueError(f"frame_ms must be positive, got {self.frame_ms}")
        if self.samples_per_frame <= 0:
            raise ValueError(
                f"frame_ms={self.frame_ms} at sample_rate={self.sample_rate} yields 0 samples/frame"
            )

    @property
    def samples_per_frame(self) -> int:
        return int(self.sample_rate * self.frame_ms / 1000)

    @property
    def frame_bytes(self) -> int:
        return self.samples_per_frame * self.channels * 2  # int16 = 2 bytes


@dataclass(frozen=True)
class VadConfig:
    silence_duration_ms: int = 250
    high_end_sensitivity: bool = True
    high_start_sensitivity: bool = False  # LOW resists horns/traffic bursts interrupting the AI
    prefix_padding_ms: int = 200  # Protects first consonant/syllable from clipping

    def __post_init__(self) -> None:
        if self.silence_duration_ms < 0:
            raise ValueError(f"silence_duration_ms must be >= 0, got {self.silence_duration_ms}")
        if self.prefix_padding_ms < 0:
            raise ValueError(f"prefix_padding_ms must be >= 0, got {self.prefix_padding_ms}")


@dataclass(frozen=True)
class ToolDef:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class SessionConfig:
    provider: str = "gemini_live"
    model: str = "gemini-live-1"
    voice: str = "Aoede"
    api_key: str = ""
    api_version: str = "v1beta"
    base_url: str = "https://generativelanguage.googleapis.com"
    system_prompt: str = "You are a helpful, concise voice assistant."
    greeting: str = ""
    input_audio: AudioFormat = field(default_factory=lambda: AudioFormat(sample_rate=16000, channels=1))
    output_audio: AudioFormat = field(default_factory=lambda: AudioFormat(sample_rate=24000, channels=1))
    vad: VadConfig = field(default_factory=VadConfig)
    tools: list[ToolDef] = field(default_factory=list)
    max_duration_sec: float = 300.0
    connect_timeout_sec: float = 10.0
    max_pacer_frames: int = 0  # 0 = unlimited; >0 drops oldest frames on overflow
    silence_timeout_sec: float = 0.0  # 0 = disabled
    silence_nudge_text: str = (
        "The caller has been silent. Politely ask in one short sentence if they can still hear you."
    )
    max_silence_nudges: int = 1
    silence_energy_threshold: int = 200  # int16 RMS amplitude to count as speech
    highpass_cutoff_hz: float = 90.0  # 0 ms delay IIR HPF (0 = disabled)
    enable_transcription: bool = True
    thinking_minimal: bool = True
    pace_output: bool = True

    def __post_init__(self) -> None:
        if self.max_duration_sec <= 0:
            raise ValueError(f"max_duration_sec must be positive, got {self.max_duration_sec}")
        if self.connect_timeout_sec <= 0:
            raise ValueError(f"connect_timeout_sec must be positive, got {self.connect_timeout_sec}")
        if self.max_pacer_frames < 0:
            raise ValueError(f"max_pacer_frames must be >= 0, got {self.max_pacer_frames}")
        if self.silence_timeout_sec < 0:
            raise ValueError(f"silence_timeout_sec must be >= 0, got {self.silence_timeout_sec}")
        if self.max_silence_nudges < 0:
            raise ValueError(f"max_silence_nudges must be >= 0, got {self.max_silence_nudges}")
        if self.silence_energy_threshold < 0:
            raise ValueError(
                f"silence_energy_threshold must be >= 0, got {self.silence_energy_threshold}"
            )
        if self.highpass_cutoff_hz < 0:
            raise ValueError(f"highpass_cutoff_hz must be >= 0, got {self.highpass_cutoff_hz}")

    @classmethod
    def from_env(
        cls,
        *,
        input_audio: AudioFormat | None = None,
        output_audio: AudioFormat | None = None,
        tools: list[ToolDef] | None = None,
    ) -> "SessionConfig":
        """Build a validated SessionConfig from environment variables."""
        in_fmt = input_audio or AudioFormat(
            sample_rate=_env_int("INPUT_SAMPLE_RATE", 16000),
            channels=_env_int("INPUT_CHANNELS", 1),
            frame_ms=_env_int("INPUT_FRAME_MS", 20),
        )
        out_fmt = output_audio or AudioFormat(
            sample_rate=_env_int("OUTPUT_SAMPLE_RATE", 24000),
            channels=_env_int("OUTPUT_CHANNELS", 1),
            frame_ms=_env_int("OUTPUT_FRAME_MS", 20),
        )
        vad_cfg = VadConfig(
            silence_duration_ms=_env_int("VAD_SILENCE_DURATION_MS", 250),
            high_end_sensitivity=_env_bool("VAD_HIGH_END_SENSITIVITY", True),
            high_start_sensitivity=_env_bool("VAD_HIGH_START_SENSITIVITY", False),
            prefix_padding_ms=_env_int("VAD_PREFIX_PADDING_MS", 200),
        )
        return cls(
            provider=_env_str("VOICE_PROVIDER", "gemini_live"),
            model=_env_str("GEMINI_LIVE_MODEL", "gemini-live-1"),
            voice=_env_str("GEMINI_VOICE", "Aoede"),
            api_key=_env_str("GEMINI_API_KEY", ""),
            api_version=_env_str("GEMINI_API_VERSION", "v1beta"),
            base_url=_env_str("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com"),
            system_prompt=_env_str("SYSTEM_PROMPT", "You are a helpful, concise voice assistant."),
            greeting=_env_str("GREETING_PROMPT", ""),
            input_audio=in_fmt,
            output_audio=out_fmt,
            vad=vad_cfg,
            tools=list(tools) if tools else [],
            max_duration_sec=_env_float("MAX_DURATION_SEC", 300.0),
            connect_timeout_sec=_env_float("CONNECT_TIMEOUT_SEC", 10.0),
            max_pacer_frames=_env_int("MAX_PACER_FRAMES", 0),
            silence_timeout_sec=_env_float("SILENCE_TIMEOUT_SEC", 0.0),
            silence_nudge_text=_env_str(
                "SILENCE_NUDGE_TEXT",
                "The caller has been silent. Politely ask in one short sentence if they can still hear you.",
            ),
            max_silence_nudges=_env_int("MAX_SILENCE_NUDGES", 1),
            silence_energy_threshold=_env_int("SILENCE_ENERGY_THRESHOLD", 200),
            highpass_cutoff_hz=_env_float("HIGHPASS_CUTOFF_HZ", 90.0),
            enable_transcription=_env_bool("ENABLE_TRANSCRIPTION", True),
            thinking_minimal=_env_bool("THINKING_MINIMAL", True),
            pace_output=_env_bool("PACE_OUTPUT", True),
        )


@dataclass
class SessionMetrics:
    duration_sec: float = 0.0
    turns: int = 0
    interruptions: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    silence_nudges: int = 0
    input_bytes: int = 0
    output_bytes: int = 0
    dropped_frames: int = 0
    first_audio_latency_ms: float | None = None
    end_reason: str = ""
