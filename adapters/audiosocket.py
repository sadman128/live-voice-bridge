"""Minimal Asterisk 20 AudioSocket TCP adapter for live_voice_bridge."""

import asyncio
import os
import struct
import uuid
from collections.abc import Callable
from typing import Any

from dotenv import load_dotenv

from live_voice_bridge import AudioFormat, SessionConfig, ToolDef, VoiceSession
from live_voice_bridge.providers.base import AIProvider

load_dotenv(override=True)

# AudioSocket framing: [1 byte type][2 bytes big-endian length][payload]
TYPE_HANGUP = 0x00
TYPE_UUID = 0x01
TYPE_AUDIO = 0x10
TYPE_ERROR = 0xFF

MAX_UUID_FRAME_LEN = int(os.getenv("AUDIOSOCKET_MAX_UUID_FRAME_LEN", "64"))
MAX_AUDIO_FRAME_LEN = int(os.getenv("AUDIOSOCKET_MAX_AUDIO_FRAME_LEN", "16000"))

HOST = os.getenv("AUDIOSOCKET_HOST", "0.0.0.0")
PORT = int(os.getenv("AUDIOSOCKET_PORT", "9092"))
HANGUP_DELAY_SEC = float(os.getenv("AUDIOSOCKET_HANGUP_DELAY_SEC", "3.0"))

# Asterisk AudioSocket uses 8kHz mono signed 16-bit PCM, 20ms = 320 bytes
PHONE_FMT = AudioFormat(
    sample_rate=int(os.getenv("AUDIOSOCKET_SAMPLE_RATE", "8000")),
    channels=1,
    frame_ms=int(os.getenv("AUDIOSOCKET_FRAME_MS", "20")),
)

END_CALL_TOOL = ToolDef(
    name="end_call",
    description="End the phone call after saying a brief, polite goodbye.",
    parameters={
        "type": "OBJECT",
        "properties": {
            "outcome": {
                "type": "STRING",
                "enum": ["confirmed", "cancelled", "pending", "wrong_number", "no_response"],
            },
            "requests": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": ["outcome", "requests"],
    },
)


def pack_frame(frame_type: int, payload: bytes = b"") -> bytes:
    if len(payload) > 0xFFFF:
        raise ValueError(f"AudioSocket payload too large: {len(payload)} bytes")
    return struct.pack(">BH", frame_type, len(payload)) + payload


async def handle_call(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    config_factory: Callable[[str], SessionConfig] | None = None,
    provider_factory: Callable[[SessionConfig], AIProvider] | None = None,
    hangup_delay_sec: float = HANGUP_DELAY_SEC,
) -> None:
    peer = writer.get_extra_info("peername")
    call_uuid = str(uuid.uuid4())
    session: VoiceSession | None = None
    hangup_task: asyncio.Task[None] | None = None
    close_reason = "disconnect"
    print(f"[ASTERISK] Connected from {peer}")

    try:
        # 1. Read the initial 0x01 UUID frame sent by Asterisk
        header = await asyncio.wait_for(reader.readexactly(3), timeout=5.0)
        ftype, flen = struct.unpack(">BH", header)
        if flen > MAX_UUID_FRAME_LEN:
            raise ValueError(f"Invalid initial frame length: {flen}")
        payload = await asyncio.wait_for(reader.readexactly(flen), timeout=5.0) if flen else b""
        if ftype == TYPE_HANGUP:
            print(f"[CALL {call_uuid}] Hung up before start")
            return
        if ftype == TYPE_UUID and len(payload) == 16:
            call_uuid = str(uuid.UUID(bytes=payload))
        print(f"[CALL {call_uuid}] Started")

        async def send_audio(pcm8k: bytes) -> None:
            if writer.is_closing():
                return
            writer.write(pack_frame(TYPE_AUDIO, pcm8k))
            await writer.drain()

        async def on_tool_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
            nonlocal hangup_task
            print(f"[CALL {call_uuid}] [TOOL] {name}: {args}")
            if name == "end_call" and hangup_task is None:
                async def delayed_hangup() -> None:
                    try:
                        await asyncio.sleep(hangup_delay_sec)
                        if not writer.is_closing():
                            writer.write(pack_frame(TYPE_HANGUP))
                            await writer.drain()
                    except asyncio.CancelledError:
                        return
                    except Exception:
                        pass
                    if session is not None:
                        await session.close("tool_end_call")

                hangup_task = asyncio.create_task(delayed_hangup())
            return {"status": "ok"}

        if config_factory is not None:
            cfg = config_factory(call_uuid)
        else:
            cfg = SessionConfig.from_env(
                input_audio=PHONE_FMT,
                output_audio=PHONE_FMT,
                tools=[END_CALL_TOOL],
            )

        provider = provider_factory(cfg) if provider_factory is not None else None

        # 2. Plug Asterisk straight into the reusable VoiceSession
        session = VoiceSession(
            config=cfg,
            provider=provider,
            on_audio=send_audio,
            on_transcript=lambda role, text: print(f"[{call_uuid}] [{role.upper()}] {text}", flush=True),
            on_tool_call=on_tool_call,
            on_end=lambda reason, m: print(f"[CALL {call_uuid}] Ended reason={reason} metrics={m}"),
            on_error=lambda exc: print(f"[CALL {call_uuid}] Error: {exc}"),
        )

        await session.start()

        # 3. Stream incoming 8kHz PCM frames from Asterisk into VoiceSession
        while not session.is_closed:
            hdr = await reader.readexactly(3)
            t, length = struct.unpack(">BH", hdr)
            if length > MAX_AUDIO_FRAME_LEN:
                raise ValueError(f"Frame too large: {length}")
            data = await reader.readexactly(length) if length else b""
            if t == TYPE_HANGUP:
                close_reason = "remote_hangup"
                break
            if t == TYPE_ERROR:
                print(f"[CALL {call_uuid}] AudioSocket error: {data!r}")
                close_reason = "audiosocket_error"
                break
            if t == TYPE_AUDIO and data:
                await session.push_audio(data)

    except asyncio.IncompleteReadError:
        close_reason = "tcp_disconnect"
        print(f"[CALL {call_uuid}] Asterisk disconnected")
    except Exception as exc:
        close_reason = "fatal_error"
        print(f"[CALL {call_uuid}] Fatal error: {exc}")
    finally:
        if hangup_task is not None and not hangup_task.done():
            hangup_task.cancel()
            await asyncio.gather(hangup_task, return_exceptions=True)
        if session is not None:
            await session.close(close_reason)
        if not writer.is_closing():
            writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


async def main() -> None:
    server = await asyncio.start_server(handle_call, HOST, PORT)
    print(f"AudioSocket adapter listening on {HOST}:{PORT}")
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped.")
