"""Minimal laptop mic & speaker adapter for live_voice_bridge."""

import asyncio
import threading

import sounddevice as sd
from dotenv import load_dotenv

from live_voice_bridge import SessionConfig, ToolDef, VoiceSession

load_dotenv(override=True)


class SpeakerBuffer:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buf = bytearray()

    def write(self, data: bytes) -> None:
        with self._lock:
            self._buf.extend(data)

    def read(self, n: int) -> bytes:
        with self._lock:
            if len(self._buf) >= n:
                out = bytes(self._buf[:n])
                del self._buf[:n]
                return out
            out = bytes(self._buf) + b"\x00" * (n - len(self._buf))
            self._buf.clear()
            return out

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()


async def main() -> None:
    loop = asyncio.get_running_loop()
    mic_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=100)
    speaker = SpeakerBuffer()

    end_call = ToolDef(
        name="end_call",
        description="End the voice session after saying a brief goodbye.",
        parameters={
            "type": "OBJECT",
            "properties": {
                "reason": {"type": "STRING", "description": "Short reason for ending the session."},
                "summary": {"type": "STRING", "description": "Brief summary of the conversation."},
            },
            "required": ["reason"],
        },
    )

    cfg = SessionConfig.from_env(tools=[end_call])
    in_fmt = cfg.input_audio
    out_fmt = cfg.output_audio

    session = VoiceSession(
        config=cfg,
        on_audio=speaker.write,
        on_interrupt=speaker.clear,
        on_transcript=lambda role, text: print(f"[{role.upper()}] {text}", flush=True),
        on_tool_call=lambda name, args: print(f"\n[TOOL] {name}: {args}\n"),
        on_end=lambda reason, m: print(f"\n[END] reason={reason} metrics={m}\n"),
        on_error=lambda exc: print(f"\n[ERROR] {exc}\n"),
    )

    def mic_cb(indata, frames, time_info, status) -> None:
        try:
            loop.call_soon_threadsafe(mic_queue.put_nowait, bytes(indata))
        except asyncio.QueueFull:
            pass

    def spk_cb(outdata, frames, time_info, status) -> None:
        outdata[:] = speaker.read(frames * out_fmt.channels * 2)

    await session.start()
    print("live-voice-bridge mic adapter active. Speak in Bangla or English. Ctrl+C to quit.")

    async def pump_mic() -> None:
        while True:
            chunk = await mic_queue.get()
            await session.push_audio(chunk)

    with sd.RawInputStream(
        samplerate=in_fmt.sample_rate,
        channels=in_fmt.channels,
        dtype="int16",
        blocksize=in_fmt.samples_per_frame,
        callback=mic_cb,
    ), sd.RawOutputStream(
        samplerate=out_fmt.sample_rate,
        channels=out_fmt.channels,
        dtype="int16",
        blocksize=out_fmt.samples_per_frame,
        callback=spk_cb,
    ):
        pump = asyncio.create_task(pump_mic())
        try:
            await session.wait_until_closed()
        finally:
            pump.cancel()
            await session.close("user_exit")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped.")
