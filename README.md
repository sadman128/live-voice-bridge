# `live-voice-bridge`

Reusable, **transport-agnostic** Python module for real-time speech-to-speech AI voice agents (powered by **Gemini Live** by default).

Plug it into **any** Python project — Asterisk/Dialyra telephony, WebSocket apps, laptop mic tools, or custom voice platforms — without rewriting your audio loop, pacing, barge-in, or error handling.

---

## Features
- **Full-duplex real-time streaming** — live voice in, live voice out (no slow STT → LLM → TTS chain).
- **Instant barge-in (interruption)** — strict `20ms` frame pacer with instant `clear()` when the user talks over the AI.
- **In-memory PCM16 resampling** — converts `8kHz / 16kHz / 24kHz / 48kHz` and mono/stereo in memory with exact-ratio anti-alias decimation (no `ffmpeg`, no disk files).
- **Smart silence watchdog** — ignores digital silence, nudges politely after `SILENCE_TIMEOUT_SEC`, and ends cleanly with `reason="silence_timeout"`.
- **Safe tool/function calling** — crashing tool callbacks return an error JSON to the AI instead of dropping the call.
- **Live transcripts & call recording hook** — `on_transcript(role, text)` and fault-isolated `on_record_frame(direction, pcm_bytes)`.
- **Resilient lifecycle & metrics** — `async with VoiceSession(...)`, idempotent concurrent `close()`, `max_duration_sec` kill switch, and `SessionMetrics` (`first_audio_latency_ms`, `turns`, `interruptions`, `tool_errors`, `dropped_frames`, `silence_nudges`).
- **100% `.env`-driven config** — typed `SessionConfig.from_env()` with clear validation errors.
- **Open-source ready** — MIT license, `py.typed` marker, and 35 passing tests.

---

## 1. Installation (Any Project)

### Option A — From a Local Folder
```bash
pip install /path/to/live_voice_bridge
# Or editable while developing:
pip install -e /path/to/live_voice_bridge
```

### Option B — From GitHub
```bash
pip install git+https://github.com/sadman128/live-voice-bridge.git
```

### Option C — With Optional Extras
```bash
pip install -e ".[mic]"   # Adds sounddevice for laptop mic/speaker testing
pip install -e ".[api]"   # Adds FastAPI + uvicorn + httpx
pip install -e ".[dev]"   # Adds pytest
```

> **Requirement:** Python `3.10+`

---

## 2. Environment Setup (`.env`)

Copy `.env.example` into your project root as `.env`:

```bash
# Linux / macOS
cp /path/to/live_voice_bridge/.env.example .env

# Windows PowerShell
Copy-Item f:\TriZync\ai-voice-agent\live_voice_bridge\.env.example .env
```

Fill in at minimum your API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

See [`.env.example`](.env.example) for every documented option (model, voice, prompt, greeting, sample rates, VAD sensitivity, max duration, silence watchdog, and Asterisk AudioSocket settings).

---

## 3. Minimal Setup (Works in Any Async Python Project)

```python
import asyncio
from dotenv import load_dotenv
from live_voice_bridge import SessionConfig, ToolDef, VoiceSession

load_dotenv()

async def main() -> None:
    cfg = SessionConfig.from_env(
        tools=[
            ToolDef(
                name="confirm_order",
                description="Confirm the customer's order.",
                parameters={
                    "type": "OBJECT",
                    "properties": {"order_id": {"type": "STRING"}},
                    "required": ["order_id"],
                },
            )
        ]
    )

    async def on_audio(pcm_chunk: bytes) -> None:
        # Send raw PCM16 bytes to your speaker, socket, WebRTC track, or phone bridge
        pass

    def on_interrupt() -> None:
        # Immediately stop/clear any buffered outbound audio
        pass

    async def on_tool_call(name: str, args: dict) -> dict:
        print(f"Tool called: {name}({args})")
        return {"status": "confirmed"}

    async with VoiceSession(
        config=cfg,
        on_audio=on_audio,
        on_interrupt=on_interrupt,
        on_transcript=lambda role, text: print(f"[{role}] {text}"),
        on_tool_call=on_tool_call,
        on_record_frame=lambda direction, pcm: None,  # "in" or "out" PCM16 bytes
        on_end=lambda reason, metrics: print(f"Ended ({reason}): {metrics}"),
        on_error=lambda exc: print(f"Error: {exc}"),
    ) as session:
        # Feed live PCM16 audio chunks from your transport:
        # await session.push_audio(pcm_bytes)
        await session.wait_until_closed()

asyncio.run(main())
```

---

## 4. Setup by Project Type

### A. Laptop Mic & Speaker (Local Testing)
```powershell
cd live_voice_bridge
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[mic]"
# Ensure .env has GEMINI_API_KEY
py adapters\mic.py
```

### B. Asterisk 20 / Dialyra (Phone Calls via AudioSocket)
1. Set phone audio format in `.env`:
   ```env
   AUDIOSOCKET_HOST=0.0.0.0
   AUDIOSOCKET_PORT=9092
   AUDIOSOCKET_SAMPLE_RATE=8000
   AUDIOSOCKET_FRAME_MS=20
   ```
2. Add the entry block in Asterisk `extensions.conf`:
   ```ini
   [ai-agent-entry]
   exten => s,1,Answer()
    same => n,AudioSocket(${ARG1},127.0.0.1:9092)
    same => n,Hangup()
   ```
3. Run the adapter (or import `handle_call` directly into your backend):
   ```powershell
   py adapters\audiosocket.py
   ```
   For multi-tenant/dynamic calls, pass `config_factory=lambda call_uuid: SessionConfig(...)` to `handle_call()`.

### C. WebSocket App (Browser / Mobile / FastAPI)
```python
from fastapi import FastAPI, WebSocket
from live_voice_bridge import AudioFormat, SessionConfig, VoiceSession

app = FastAPI()

@app.websocket("/ws/voice")
async def voice_ws(ws: WebSocket) -> None:
    await ws.accept()
    cfg = SessionConfig.from_env(
        input_audio=AudioFormat(sample_rate=16000, channels=1, frame_ms=20),
        output_audio=AudioFormat(sample_rate=16000, channels=1, frame_ms=20),
    )
    async with VoiceSession(
        config=cfg,
        on_audio=ws.send_bytes,
        on_interrupt=lambda: ws.send_json({"type": "clear"}),
    ) as session:
        try:
            while True:
                await session.push_audio(await ws.receive_bytes())
        except Exception:
            await session.close("ws_disconnect")
```

### D. Stereo / 48kHz Platforms (WebRTC, Discord, etc.)
Just set the audio format — `live-voice-bridge` automatically converts `48kHz` stereo ↔ `16kHz`/`24kHz` mono in memory:
```env
INPUT_SAMPLE_RATE=48000
INPUT_CHANNELS=2
OUTPUT_SAMPLE_RATE=48000
OUTPUT_CHANNELS=2
```

### E. Call Recording (Optional)
Pass `on_record_frame(direction, pcm_bytes)` where `direction` is `"in"` or `"out"`. Errors inside your recorder emit `on_error` and **never** drop the live call.

### F. Swapping AI Providers
Subclass `AIProvider` from `live_voice_bridge.providers.base` and pass `provider=YourProvider()` to `VoiceSession(...)`.

---

## 5. Run Tests
```powershell
py -m unittest discover -s tests -v
```

---

## 6. Package Structure
```text
live_voice_bridge/
├── LICENSE                  # MIT License
├── .env.example             # Fully commented environment configuration template
├── .gitignore               # Ignores .env, .venv/, caches, build artifacts
├── pyproject.toml           # Installable package metadata
├── live_voice_bridge/
│   ├── __init__.py          # Public exports
│   ├── py.typed             # PEP 561 typing marker
│   ├── config.py            # Validated configs + SessionConfig.from_env()
│   ├── session.py           # VoiceSession orchestrator
│   ├── audio/
│   │   ├── resampler.py     # In-memory PCM16 rate + channel converter (anti-alias)
│   │   └── pacer.py         # Fixed frame pacer + clear() + flush() + backpressure
│   └── providers/
│       ├── base.py          # Abstract AIProvider interface
│       └── gemini_live.py   # Gemini Live 1 implementation
├── adapters/
│   ├── mic.py               # Laptop mic & speaker adapter
│   └── audiosocket.py       # Asterisk 20 AudioSocket TCP adapter
└── tests/
    ├── test_config.py
    ├── test_pacer.py
    ├── test_resampler.py
    └── test_session_and_sim.py
```

---

## License
MIT — see [LICENSE](LICENSE).
