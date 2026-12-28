import asyncio
import importlib.util
import struct
import sys
import unittest
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from live_voice_bridge import AudioFilter, AudioFormat, SessionConfig, SessionMetrics, VoiceSession
from live_voice_bridge.providers.base import AIProvider, ProviderEvent
from live_voice_bridge.providers.gemini_live import GeminiLiveProvider

# Load adapters/audiosocket.py cleanly for loopback TCP simulation tests
_ADAPTER_PATH = Path(__file__).resolve().parent.parent / "adapters" / "audiosocket.py"
_spec = importlib.util.spec_from_file_location("audiosocket_adapter", _ADAPTER_PATH)
assert _spec and _spec.loader
audiosocket_adapter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audiosocket_adapter)


class MockAIProvider(AIProvider):
    """Deterministic in-memory AIProvider for testing and call simulations."""

    input_sample_rate = 16000
    output_sample_rate = 24000

    def __init__(
        self,
        *,
        connect_delay: float = 0.0,
        fail_greeting: bool = False,
        event_error: Exception | None = None,
    ) -> None:
        self.connect_delay = connect_delay
        self.fail_greeting = fail_greeting
        self.event_error = event_error
        self.connected = False
        self.closed = False
        self.sent_audio: list[bytes] = []
        self.sent_texts: list[str] = []
        self.tool_responses: list[list[dict[str, Any]]] = []
        self._queue: asyncio.Queue[ProviderEvent | None] = asyncio.Queue()

    async def connect(self) -> None:
        if self.connect_delay:
            await asyncio.sleep(self.connect_delay)
        self.connected = True

    async def send_audio(self, pcm16_bytes: bytes) -> None:
        self.sent_audio.append(pcm16_bytes)

    async def send_text(self, text: str) -> None:
        if self.fail_greeting:
            raise RuntimeError("greeting send failed")
        self.sent_texts.append(text)

    async def send_tool_responses(self, responses: list[dict[str, Any]]) -> None:
        self.tool_responses.append(responses)

    async def emit(self, event: ProviderEvent | None) -> None:
        await self._queue.put(event)

    async def events(self) -> AsyncIterator[ProviderEvent]:
        while True:
            item = await self._queue.get()
            if item is None:
                if self.event_error is not None:
                    raise self.event_error
                return
            yield item

    async def close(self) -> None:
        self.closed = True
        await self._queue.put(None)


class TestVoiceSessionSimulations(unittest.IsolatedAsyncioTestCase):
    async def test_happy_path_turn_and_latency_metric(self) -> None:
        provider = MockAIProvider()
        received_audio: list[bytes] = []
        transcripts: list[tuple[str, str]] = []
        end_events: list[tuple[str, SessionMetrics]] = []

        cfg = SessionConfig(
            greeting="Hello!",
            input_audio=AudioFormat(8000, 1, 20),
            output_audio=AudioFormat(8000, 1, 20),
            pace_output=True,
        )
        session = VoiceSession(
            cfg,
            provider=provider,
            on_audio=received_audio.append,
            on_transcript=lambda r, t: transcripts.append((r, t)),
            on_end=lambda r, m: end_events.append((r, m)),
        )

        async with session:
            self.assertTrue(provider.connected)
            self.assertEqual(provider.sent_texts, ["Hello!"])

            # Push 8kHz phone audio -> must be resampled to 16kHz (2x bytes)
            await session.push_audio(b"\x01\x02" * 160)
            self.assertEqual(len(provider.sent_audio[0]), 640)

            # AI emits 24kHz audio (enough for 2.5 frames at 8kHz) + turn_complete
            await provider.emit(ProviderEvent(kind="transcript", role="assistant", text="Ji, hello"))
            await provider.emit(ProviderEvent(kind="audio", data=b"\x05\x00" * 1200))  # 2400B -> 800B @8k
            await provider.emit(ProviderEvent(kind="turn_complete"))
            await asyncio.sleep(0.12)

        self.assertTrue(provider.closed)
        self.assertEqual(len(end_events), 1)
        reason, metrics = end_events[0]
        self.assertEqual(reason, "closed")
        self.assertEqual(metrics.turns, 1)
        self.assertIsNotNone(metrics.first_audio_latency_ms)
        self.assertEqual(transcripts, [("assistant", "Ji, hello")])
        # 800B resampled => 2 full 320B frames + 1 flushed padded 320B frame = 3 frames (960B)
        self.assertEqual(len(received_audio), 3)
        self.assertTrue(all(len(f) == 320 for f in received_audio))

    async def test_barge_in_clears_pacer_immediately(self) -> None:
        provider = MockAIProvider()
        received: list[bytes] = []
        interrupted = 0

        def on_int() -> None:
            nonlocal interrupted
            interrupted += 1

        cfg = SessionConfig(output_audio=AudioFormat(8000, 1, 20), pace_output=True)
        session = VoiceSession(cfg, provider=provider, on_audio=received.append, on_interrupt=on_int)
        await session.start()

        # Emit 1 second of audio (50 frames @ 20ms)
        await provider.emit(ProviderEvent(kind="audio", data=b"\x01\x00" * 24000))
        await asyncio.sleep(0.05)
        await provider.emit(ProviderEvent(kind="interrupted"))
        await asyncio.sleep(0.06)
        await session.close("done")

        self.assertEqual(interrupted, 1)
        self.assertEqual(session.metrics.interruptions, 1)
        # Should stop well before all 50 frames play out
        self.assertLess(len(received), 10)

    async def test_tool_call_exception_does_not_crash_session(self) -> None:
        provider = MockAIProvider()
        errors: list[Exception] = []

        async def bad_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
            raise ValueError("db timeout")

        session = VoiceSession(
            SessionConfig(),
            provider=provider,
            on_audio=lambda _: None,
            on_tool_call=bad_tool,
            on_error=errors.append,
        )
        await session.start()
        await provider.emit(
            ProviderEvent(
                kind="tool_call",
                tool_calls=[{"id": "tc-1", "name": "confirm_order", "args": {"order_id": 1}}],
            )
        )
        await asyncio.sleep(0.05)
        self.assertFalse(session.is_closed)
        self.assertEqual(session.metrics.tool_calls, 1)
        self.assertEqual(session.metrics.tool_errors, 1)
        self.assertEqual(len(errors), 1)
        self.assertEqual(provider.tool_responses[0][0]["response"]["status"], "error")
        await session.close("ok")

    async def test_provider_eof_closes_session(self) -> None:
        provider = MockAIProvider()
        session = VoiceSession(SessionConfig(), provider=provider, on_audio=lambda _: None)
        await session.start()
        await provider.emit(None)  # Clean EOF without exception
        await asyncio.wait_for(session.wait_until_closed(), timeout=1.0)
        self.assertEqual(session.metrics.end_reason, "provider_closed")

    async def test_provider_error_closes_session(self) -> None:
        provider = MockAIProvider(event_error=RuntimeError("ws dropped"))
        errors: list[Exception] = []
        session = VoiceSession(
            SessionConfig(),
            provider=provider,
            on_audio=lambda _: None,
            on_error=errors.append,
        )
        await session.start()
        await provider.emit(None)
        await asyncio.wait_for(session.wait_until_closed(), timeout=1.0)
        self.assertEqual(session.metrics.end_reason, "error")
        self.assertEqual(len(errors), 1)

    async def test_paced_on_audio_crash_closes_cleanly(self) -> None:
        provider = MockAIProvider()
        errors: list[Exception] = []

        def boom(_: bytes) -> None:
            raise BrokenPipeError("socket gone")

        session = VoiceSession(
            SessionConfig(output_audio=AudioFormat(8000, 1, 20), pace_output=True),
            provider=provider,
            on_audio=boom,
            on_error=errors.append,
        )
        await session.start()
        await provider.emit(ProviderEvent(kind="audio", data=b"\x01\x00" * 1000))
        await asyncio.wait_for(session.wait_until_closed(), timeout=1.0)
        self.assertEqual(session.metrics.end_reason, "output_error")
        self.assertEqual(len(errors), 1)

    async def test_connect_timeout_and_greeting_failure_cleanup(self) -> None:
        slow = MockAIProvider(connect_delay=1.0)
        s1 = VoiceSession(
            SessionConfig(connect_timeout_sec=0.05),
            provider=slow,
            on_audio=lambda _: None,
        )
        with self.assertRaises(asyncio.TimeoutError):
            await s1.start()
        self.assertTrue(slow.closed)
        self.assertTrue(s1.is_closed)

        bad_greet = MockAIProvider(fail_greeting=True)
        s2 = VoiceSession(
            SessionConfig(greeting="hi"),
            provider=bad_greet,
            on_audio=lambda _: None,
        )
        with self.assertRaises(RuntimeError):
            await s2.start()
        self.assertTrue(bad_greet.closed)
        self.assertTrue(s2.is_closed)

    async def test_double_start_and_concurrent_close(self) -> None:
        provider = MockAIProvider()
        end_count = 0

        async def on_end(_: str, __: SessionMetrics) -> None:
            nonlocal end_count
            await asyncio.sleep(0.03)
            end_count += 1

        session = VoiceSession(
            SessionConfig(),
            provider=provider,
            on_audio=lambda _: None,
            on_end=on_end,
        )
        await session.start()
        with self.assertRaises(RuntimeError):
            await session.start()

        await asyncio.gather(
            session.close("a"),
            session.close("b"),
            session.close("c"),
        )
        self.assertEqual(end_count, 1)

    async def test_cancelled_first_closer_does_not_deadlock(self) -> None:
        provider = MockAIProvider()
        end_count = 0

        async def slow_on_end(_: str, __: SessionMetrics) -> None:
            nonlocal end_count
            await asyncio.sleep(0.06)
            end_count += 1

        session = VoiceSession(
            SessionConfig(),
            provider=provider,
            on_audio=lambda _: None,
            on_end=slow_on_end,
        )
        await session.start()

        # Simulate soft_hangup() starting close() and being cancelled mid-teardown
        first_closer = asyncio.create_task(session.close("tool_end_call"))
        await asyncio.sleep(0.01)
        first_closer.cancel()
        await asyncio.gather(first_closer, return_exceptions=True)

        # Second caller (e.g. finally block on TCP disconnect) must NOT deadlock
        await asyncio.wait_for(session.close("tcp_disconnect"), timeout=1.0)
        self.assertEqual(end_count, 1)
        self.assertTrue(provider.closed)
        self.assertEqual(session.metrics.end_reason, "tool_end_call")

    async def test_max_duration_guard(self) -> None:
        provider = MockAIProvider()
        session = VoiceSession(
            SessionConfig(max_duration_sec=0.08),
            provider=provider,
            on_audio=lambda _: None,
        )
        await session.start()
        await asyncio.wait_for(session.wait_until_closed(), timeout=1.0)
        self.assertEqual(session.metrics.end_reason, "max_duration")

    async def test_silence_watchdog_nudges_then_closes(self) -> None:
        provider = MockAIProvider()
        session = VoiceSession(
            SessionConfig(
                silence_timeout_sec=0.06,
                silence_nudge_text="Ji, shunte pachchen?",
                max_silence_nudges=1,
                silence_energy_threshold=200,
                max_duration_sec=5.0,
            ),
            provider=provider,
            on_audio=lambda _: None,
        )
        await session.start()
        # Push pure silence (amplitude 0) — must NOT reset silence timer
        await session.push_audio(b"\x00\x00" * 160)
        await asyncio.wait_for(session.wait_until_closed(), timeout=1.0)
        self.assertEqual(session.metrics.end_reason, "silence_timeout")
        self.assertEqual(session.metrics.silence_nudges, 1)
        self.assertEqual(provider.sent_texts, ["Ji, shunte pachchen?"])

    async def test_silence_watchdog_resets_on_voice_energy(self) -> None:
        provider = MockAIProvider()
        session = VoiceSession(
            SessionConfig(
                silence_timeout_sec=0.08,
                max_silence_nudges=0,
                silence_energy_threshold=200,
                max_duration_sec=5.0,
            ),
            provider=provider,
            on_audio=lambda _: None,
        )
        await session.start()
        loud_frame = struct.pack("<160h", *([1500] * 160))
        for _ in range(3):
            await asyncio.sleep(0.04)
            await session.push_audio(loud_frame)
            self.assertFalse(session.is_closed)
        await session.close("done")
        self.assertEqual(session.metrics.end_reason, "done")

    async def test_record_frame_hook_and_error_isolation(self) -> None:
        provider = MockAIProvider()
        recorded: list[tuple[str, int]] = []
        session = VoiceSession(
            SessionConfig(
                input_audio=AudioFormat(8000, 1, 20),
                output_audio=AudioFormat(8000, 1, 20),
                pace_output=True,
            ),
            provider=provider,
            on_audio=lambda _: None,
            on_record_frame=lambda direction, data: recorded.append((direction, len(data))),
        )
        async with session:
            await session.push_audio(b"\x01\x02" * 160)  # 320B in
            await provider.emit(ProviderEvent(kind="audio", data=b"\x03\x00" * 480))  # 960B@24k -> 320B@8k
            await asyncio.sleep(0.06)

        self.assertIn(("in", 320), recorded)
        self.assertIn(("out", 320), recorded)

        # Crashing recorder must NOT kill live call
        p2 = MockAIProvider()
        errors: list[Exception] = []

        def broken_recorder(direction: str, data: bytes) -> None:
            raise OSError("disk full")

        s2 = VoiceSession(
            SessionConfig(input_audio=AudioFormat(8000, 1, 20), output_audio=AudioFormat(8000, 1, 20)),
            provider=p2,
            on_audio=lambda _: None,
            on_record_frame=broken_recorder,
            on_error=errors.append,
        )
        async with s2:
            await s2.push_audio(b"\x01\x02" * 160)
            self.assertFalse(s2.is_closed)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], OSError)

    async def test_gemini_provider_empty_receive_breaks_cleanly(self) -> None:
        class EmptyFakeSession:
            async def receive(self) -> AsyncIterator[Any]:
                if False:
                    yield None

        p = GeminiLiveProvider(SessionConfig(api_key="fake"))
        p._session = EmptyFakeSession()
        events = [e async for e in p.events()]
        self.assertEqual(events, [])

    async def test_inline_audio_filter_and_error_fallback(self) -> None:
        class DoubleFilter(AudioFilter):
            def process(self, pcm_bytes: bytes, sample_rate: int, channels: int = 1) -> bytes:
                import numpy as np
                arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.int32) * 2
                return np.clip(arr, -32768, 32767).astype(np.int16).tobytes()

        class BrokenFilter(AudioFilter):
            def process(self, pcm_bytes: bytes, sample_rate: int, channels: int = 1) -> bytes:
                raise RuntimeError("filter boom")

        # Valid filter runs transparently inside push_audio()
        p1 = MockAIProvider()
        recorded_raw: list[bytes] = []
        s1 = VoiceSession(
            SessionConfig(
                input_audio=AudioFormat(16000, 1, 20),
                highpass_cutoff_hz=0.0,
            ),
            provider=p1,
            audio_filters=[DoubleFilter()],
            on_audio=lambda _: None,
            on_record_frame=lambda d, b: recorded_raw.append(b) if d == "in" else None,
        )
        raw = struct.pack("<4h", 100, -100, 200, -200)
        async with s1:
            await s1.push_audio(raw)
        # Raw recording stays untouched; provider receives filtered audio
        self.assertEqual(recorded_raw[0], raw)
        self.assertEqual(struct.unpack("<4h", p1.sent_audio[0]), (200, -200, 400, -400))

        # Crashing filter emits on_error and falls back cleanly without killing the call
        p2 = MockAIProvider()
        errors: list[Exception] = []
        s2 = VoiceSession(
            SessionConfig(input_audio=AudioFormat(16000, 1, 20), highpass_cutoff_hz=0.0),
            provider=p2,
            audio_filters=[BrokenFilter()],
            on_audio=lambda _: None,
            on_error=errors.append,
        )
        async with s2:
            await s2.push_audio(raw)
            self.assertFalse(s2.is_closed)
        self.assertEqual(len(errors), 1)
        self.assertEqual(p2.sent_audio[0], raw)

    async def test_silence_watchdog_ignores_single_horn_spike(self) -> None:
        provider = MockAIProvider()
        session = VoiceSession(
            SessionConfig(
                silence_timeout_sec=0.07,
                max_silence_nudges=0,
                silence_energy_threshold=200,
                highpass_cutoff_hz=0.0,
                max_duration_sec=5.0,
            ),
            provider=provider,
            on_audio=lambda _: None,
        )
        spike_vals = [0] * 160
        spike_vals[5] = 2000  # High peak, low RMS (~158 < 200)
        spike_frame = struct.pack("<160h", *spike_vals)
        await session.start()
        await session.push_audio(spike_frame)
        await asyncio.wait_for(session.wait_until_closed(), timeout=1.0)
        self.assertEqual(session.metrics.end_reason, "silence_timeout")


class TestAudioSocketLoopbackSimulation(unittest.IsolatedAsyncioTestCase):
    async def _run_server(self, providers: list[MockAIProvider]):
        async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            def make_provider(_: SessionConfig) -> AIProvider:
                p = MockAIProvider()
                providers.append(p)
                return p

            await audiosocket_adapter.handle_call(
                reader,
                writer,
                config_factory=lambda _: SessionConfig(
                    greeting="Hello",
                    input_audio=AudioFormat(8000, 1, 20),
                    output_audio=AudioFormat(8000, 1, 20),
                    max_duration_sec=10,
                ),
                provider_factory=make_provider,
                hangup_delay_sec=0.05,
            )

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        return server, port

    async def test_abrupt_tcp_disconnect_closes_provider(self) -> None:
        providers: list[MockAIProvider] = []
        server, port = await self._run_server(providers)
        async with server:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(audiosocket_adapter.pack_frame(0x01, uuid.uuid4().bytes))
            writer.write(audiosocket_adapter.pack_frame(0x10, b"\x00" * 320))
            await writer.drain()
            await asyncio.sleep(0.05)
            writer.close()
            await writer.wait_closed()
            await asyncio.sleep(0.08)

        self.assertEqual(len(providers), 1)
        self.assertTrue(providers[0].closed)

    async def test_end_call_tool_sends_hangup_frame(self) -> None:
        providers: list[MockAIProvider] = []
        server, port = await self._run_server(providers)
        async with server:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(audiosocket_adapter.pack_frame(0x01, uuid.uuid4().bytes))
            await writer.drain()
            await asyncio.sleep(0.05)
            self.assertEqual(len(providers), 1)
            await providers[0].emit(
                ProviderEvent(
                    kind="tool_call",
                    tool_calls=[{"id": "1", "name": "end_call", "args": {"outcome": "confirmed"}}],
                )
            )
            hdr = await asyncio.wait_for(reader.readexactly(3), timeout=1.0)
            ftype, flen = struct.unpack(">BH", hdr)
            self.assertEqual(ftype, audiosocket_adapter.TYPE_HANGUP)
            self.assertEqual(flen, 0)
            writer.close()
            await writer.wait_closed()
            await asyncio.sleep(0.05)
            self.assertTrue(providers[0].closed)

    async def test_concurrent_calls_isolation(self) -> None:
        providers: list[MockAIProvider] = []
        server, port = await self._run_server(providers)

        async def one_call() -> None:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(audiosocket_adapter.pack_frame(0x01, uuid.uuid4().bytes))
            for _ in range(3):
                writer.write(audiosocket_adapter.pack_frame(0x10, b"\x01\x02" * 160))
            writer.write(audiosocket_adapter.pack_frame(0x00))
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with server:
            await asyncio.gather(*(one_call() for _ in range(10)))
            await asyncio.sleep(0.1)

        self.assertEqual(len(providers), 10)
        self.assertTrue(all(p.closed for p in providers))

    async def test_oversized_initial_frame_rejected(self) -> None:
        providers: list[MockAIProvider] = []
        server, port = await self._run_server(providers)
        async with server:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(struct.pack(">BH", 0x01, 5000))
            await writer.drain()
            data = await asyncio.wait_for(reader.read(), timeout=1.0)
            self.assertEqual(data, b"")
            writer.close()
            await writer.wait_closed()
        self.assertEqual(len(providers), 0)


if __name__ == "__main__":
    unittest.main()
