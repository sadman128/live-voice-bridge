import asyncio
import inspect
import time
from collections.abc import Callable, Sequence
from typing import Any

from .audio.filters import AudioFilter, FilterChain, HighPassFilter, rms_energy
from .audio.pacer import FramePacer
from .audio.resampler import convert_pcm16
from .config import SessionConfig, SessionMetrics
from .providers.base import AIProvider
from .providers.gemini_live import GeminiLiveProvider

AudioCallback = Callable[[bytes], Any]
InterruptCallback = Callable[[], Any]
TranscriptCallback = Callable[[str, str], Any]
ToolCallback = Callable[[str, dict[str, Any]], Any]
RecordCallback = Callable[[str, bytes], Any]
EndCallback = Callable[[str, SessionMetrics], Any]
ErrorCallback = Callable[[Exception], Any]


def _has_voice_energy(pcm_bytes: bytes, threshold: int) -> bool:
    """Return True if PCM16 RMS amplitude meets the threshold (resists single spikes)."""
    if threshold <= 0:
        return True
    return rms_energy(pcm_bytes) >= threshold


async def _maybe_await(result: Any) -> Any:
    if inspect.isawaitable(result):
        return await result
    return result


def _build_provider(config: SessionConfig) -> AIProvider:
    if config.provider == "gemini_live":
        return GeminiLiveProvider(config)
    raise ValueError(f"Unsupported provider: {config.provider}")


class VoiceSession:
    """Transport-agnostic real-time AI voice session."""

    def __init__(
        self,
        config: SessionConfig,
        *,
        provider: AIProvider | None = None,
        audio_filters: Sequence[AudioFilter] | None = None,
        on_audio: AudioCallback,
        on_interrupt: InterruptCallback | None = None,
        on_transcript: TranscriptCallback | None = None,
        on_tool_call: ToolCallback | None = None,
        on_record_frame: RecordCallback | None = None,
        on_end: EndCallback | None = None,
        on_error: ErrorCallback | None = None,
    ) -> None:
        self.config = config
        self._provider = provider or _build_provider(config)
        self._on_audio = on_audio
        self._on_interrupt = on_interrupt
        self._on_transcript = on_transcript
        self._on_tool_call = on_tool_call
        self._on_record_frame = on_record_frame
        self._on_end = on_end
        self._on_error = on_error

        filters: list[AudioFilter] = []
        if config.highpass_cutoff_hz > 0:
            filters.append(HighPassFilter(config.highpass_cutoff_hz))
        if audio_filters:
            filters.extend(audio_filters)
        self._filter_chain = FilterChain(filters)

        self._pacer = FramePacer(
            config.output_audio.frame_bytes,
            max_frames=config.max_pacer_frames,
        )
        self._stop = asyncio.Event()
        self._close_done = asyncio.Event()
        self._close_task: asyncio.Task[None] | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._started_at = 0.0
        self._last_activity_at = 0.0
        self._silence_nudges_sent = 0
        self._started = False
        self._closing = False
        self._first_audio_recorded = False
        self.metrics = SessionMetrics()

    async def __aenter__(self) -> "VoiceSession":
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close(reason="error" if exc else "closed")

    async def start(self) -> None:
        """Connect to the AI provider and start streaming loops."""
        if self._started:
            raise RuntimeError("VoiceSession has already been started")
        if self._closing:
            raise RuntimeError("VoiceSession is already closed")
        self._started = True
        now = time.monotonic()
        self._started_at = now
        self._last_activity_at = now

        try:
            await asyncio.wait_for(
                self._provider.connect(),
                timeout=self.config.connect_timeout_sec,
            )

            self._tasks.append(asyncio.create_task(self._recv_loop(), name="live_voice_bridge.recv"))
            if self.config.pace_output:
                self._tasks.append(asyncio.create_task(self._pace_loop(), name="live_voice_bridge.pace"))
            self._tasks.append(
                asyncio.create_task(self._duration_guard(), name="live_voice_bridge.duration_guard")
            )
            if self.config.silence_timeout_sec > 0:
                self._tasks.append(
                    asyncio.create_task(self._silence_guard(), name="live_voice_bridge.silence_guard")
                )

            if self.config.greeting:
                self._last_activity_at = time.monotonic()
                await self._provider.send_text(self.config.greeting)
        except Exception:
            await self.close(reason="start_failed")
            raise

    async def push_audio(self, pcm_bytes: bytes) -> None:
        """Feed live PCM16 audio from any source (mic, Asterisk, Discord, WebRTC)."""
        if self._stop.is_set() or not pcm_bytes:
            return
        await self._record("in", pcm_bytes)
        processed = pcm_bytes
        if self._filter_chain:
            try:
                processed = self._filter_chain.process(
                    pcm_bytes,
                    sample_rate=self.config.input_audio.sample_rate,
                    channels=self.config.input_audio.channels,
                )
            except Exception as exc:
                await self._emit_error(exc)
                processed = pcm_bytes
        if not processed or self._stop.is_set():
            return
        if _has_voice_energy(processed, self.config.silence_energy_threshold):
            self._touch_activity(reset_nudges=True)
        converted = convert_pcm16(
            processed,
            src_rate=self.config.input_audio.sample_rate,
            dst_rate=self._provider.input_sample_rate,
            src_channels=self.config.input_audio.channels,
            dst_channels=1,
        )
        if not converted or self._stop.is_set():
            return
        self.metrics.input_bytes += len(pcm_bytes)
        try:
            await self._provider.send_audio(converted)
        except Exception as exc:
            if not self._stop.is_set():
                await self._emit_error(exc)
                await self.close(reason="send_error")

    async def send_text(self, text: str) -> None:
        """Inject live text/context into the active voice session."""
        if self._stop.is_set() or not text:
            return
        try:
            await self._provider.send_text(text)
        except Exception as exc:
            if not self._stop.is_set():
                await self._emit_error(exc)
                await self.close(reason="send_error")

    async def wait_until_closed(self) -> None:
        await self._close_done.wait()

    @property
    def is_closed(self) -> bool:
        return self._stop.is_set()

    async def close(self, reason: str = "closed") -> None:
        """Idempotently stop all tasks, close the provider, and emit on_end once.

        Runs cleanup inside a shielded task so even if the first caller of
        ``close()`` is cancelled mid-teardown (e.g. a hangup timer cancelled by a
        TCP disconnect handler), ``_on_end`` still runs and concurrent callers
        never deadlock waiting on ``_close_done``.
        """
        if self._close_task is None:
            self._closing = True
            self._close_task = asyncio.create_task(
                self._do_close(reason),
                name="live_voice_bridge.close",
            )
        if asyncio.current_task() is self._close_task:
            return
        await asyncio.shield(self._close_task)

    async def _do_close(self, reason: str) -> None:
        try:
            self.metrics.end_reason = reason
            self.metrics.dropped_frames = self._pacer.dropped_frames
            self.metrics.duration_sec = (
                round(time.monotonic() - self._started_at, 3) if self._started_at else 0.0
            )
            self._stop.set()
            self._pacer.clear()
            self._filter_chain.reset()

            current = asyncio.current_task()
            to_cancel = [t for t in self._tasks if t is not current]
            self._tasks.clear()
            for task in to_cancel:
                task.cancel()
            if to_cancel:
                await asyncio.gather(*to_cancel, return_exceptions=True)

            try:
                await self._provider.close()
            except Exception:
                pass

            try:
                if self._on_end:
                    await _maybe_await(self._on_end(reason, self.metrics))
            except Exception as exc:
                await self._emit_error(exc)
        finally:
            self._close_done.set()

    async def _emit_error(self, exc: Exception) -> None:
        if self._on_error:
            try:
                await _maybe_await(self._on_error(exc))
            except Exception:
                pass

    async def _record(self, direction: str, pcm_bytes: bytes) -> None:
        if self._on_record_frame and pcm_bytes:
            try:
                await _maybe_await(self._on_record_frame(direction, pcm_bytes))
            except Exception as exc:
                await self._emit_error(exc)

    def _touch_activity(self, *, reset_nudges: bool = False) -> None:
        self._last_activity_at = time.monotonic()
        if reset_nudges:
            self._silence_nudges_sent = 0

    def _record_first_audio(self) -> None:
        if not self._first_audio_recorded and self._started_at:
            self._first_audio_recorded = True
            self.metrics.first_audio_latency_ms = round(
                (time.monotonic() - self._started_at) * 1000.0, 1
            )

    async def _recv_loop(self) -> None:
        try:
            async for event in self._provider.events():
                if self._stop.is_set():
                    return
                if event.kind == "interrupted":
                    self._touch_activity(reset_nudges=True)
                    self.metrics.interruptions += 1
                    self._pacer.clear()
                    if self._on_interrupt:
                        try:
                            await _maybe_await(self._on_interrupt())
                        except Exception as exc:
                            await self._emit_error(exc)
                elif event.kind == "audio" and event.data:
                    self._touch_activity()
                    converted = convert_pcm16(
                        event.data,
                        src_rate=self._provider.output_sample_rate,
                        dst_rate=self.config.output_audio.sample_rate,
                        src_channels=1,
                        dst_channels=self.config.output_audio.channels,
                    )
                    if not converted:
                        continue
                    self._record_first_audio()
                    if self.config.pace_output:
                        dropped = self._pacer.push(converted)
                        if dropped:
                            self.metrics.dropped_frames = self._pacer.dropped_frames
                    else:
                        self.metrics.output_bytes += len(converted)
                        await self._record("out", converted)
                        await _maybe_await(self._on_audio(converted))
                elif event.kind == "transcript" and self._on_transcript:
                    self._touch_activity(reset_nudges=(event.role == "user"))
                    try:
                        await _maybe_await(self._on_transcript(event.role, event.text))
                    except Exception as exc:
                        await self._emit_error(exc)
                elif event.kind == "turn_complete":
                    self._touch_activity()
                    self.metrics.turns += 1
                    if self.config.pace_output:
                        self._pacer.flush(pad_silence=True)
                elif event.kind == "tool_call":
                    self._touch_activity()
                    responses = []
                    for tc in event.tool_calls:
                        self.metrics.tool_calls += 1
                        result: dict[str, Any] = {"status": "ok"}
                        if self._on_tool_call:
                            try:
                                out = await _maybe_await(
                                    self._on_tool_call(tc["name"], tc.get("args", {}))
                                )
                                if isinstance(out, dict):
                                    result = out
                            except Exception as exc:
                                self.metrics.tool_errors += 1
                                await self._emit_error(exc)
                                result = {"status": "error", "error": str(exc)}
                        responses.append(
                            {"id": tc.get("id"), "name": tc["name"], "response": result}
                        )
                    if not self._stop.is_set() and responses:
                        await self._provider.send_tool_responses(responses)

            if not self._stop.is_set():
                await self.close(reason="provider_closed")
        except asyncio.CancelledError:
            return
        except Exception as exc:
            await self._emit_error(exc)
            await self.close(reason="error")

    async def _pace_loop(self) -> None:
        interval = self.config.output_audio.frame_ms / 1000.0
        next_tick = time.monotonic()
        try:
            while not self._stop.is_set():
                frame = self._pacer.pop()
                if frame is not None:
                    self.metrics.output_bytes += len(frame)
                    await self._record("out", frame)
                    await _maybe_await(self._on_audio(frame))
                next_tick += interval
                sleep_for = next_tick - time.monotonic()
                if sleep_for > 0:
                    await asyncio.sleep(sleep_for)
                else:
                    next_tick = time.monotonic()
        except asyncio.CancelledError:
            return
        except Exception as exc:
            await self._emit_error(exc)
            await self.close(reason="output_error")

    async def _duration_guard(self) -> None:
        try:
            await asyncio.sleep(self.config.max_duration_sec)
            if not self._stop.is_set():
                await self.close(reason="max_duration")
        except asyncio.CancelledError:
            return

    async def _silence_guard(self) -> None:
        timeout = self.config.silence_timeout_sec
        poll = min(0.25, max(0.01, timeout / 4.0))
        try:
            while not self._stop.is_set():
                await asyncio.sleep(poll)
                if self._stop.is_set():
                    return
                if time.monotonic() - self._last_activity_at < timeout:
                    continue
                if self._silence_nudges_sent < self.config.max_silence_nudges:
                    self._silence_nudges_sent += 1
                    self.metrics.silence_nudges += 1
                    self._last_activity_at = time.monotonic()
                    if self.config.silence_nudge_text:
                        try:
                            await self._provider.send_text(self.config.silence_nudge_text)
                        except Exception as exc:
                            await self._emit_error(exc)
                            await self.close(reason="send_error")
                            return
                else:
                    await self.close(reason="silence_timeout")
                    return
        except asyncio.CancelledError:
            return
