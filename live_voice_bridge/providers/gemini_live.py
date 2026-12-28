from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from typing import Any

from google import genai
from google.genai import types

from ..config import SessionConfig
from .base import AIProvider, ProviderEvent


class GeminiLiveProvider(AIProvider):
    """Gemini Live 1 (BidiGenerateContent WebSocket) provider."""

    input_sample_rate = 16000
    output_sample_rate = 24000

    def __init__(self, config: SessionConfig) -> None:
        self._config = config
        self._stack = AsyncExitStack()
        self._session: Any = None

    async def connect(self) -> None:
        if not self._config.api_key:
            raise ValueError("SessionConfig.api_key is required for GeminiLiveProvider")

        client = genai.Client(
            api_key=self._config.api_key,
            http_options=types.HttpOptions(
                api_version=self._config.api_version,
                base_url=self._config.base_url,
            ),
        )

        tools = None
        if self._config.tools:
            tools = [
                {
                    "function_declarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                        for t in self._config.tools
                    ]
                }
            ]

        vad_start_sensitivity = (
            types.StartSensitivity.START_SENSITIVITY_HIGH
            if self._config.vad.high_start_sensitivity
            else types.StartSensitivity.START_SENSITIVITY_LOW
        )
        vad_end_sensitivity = (
            types.EndSensitivity.END_SENSITIVITY_HIGH
            if self._config.vad.high_end_sensitivity
            else types.EndSensitivity.END_SENSITIVITY_LOW
        )

        live_cfg = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=types.Content(
                parts=[types.Part.from_text(text=self._config.system_prompt)]
            ),
            tools=tools,
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=self._config.voice
                    )
                )
            ),
            thinking_config=(
                types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)
                if self._config.thinking_minimal
                else None
            ),
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    start_of_speech_sensitivity=vad_start_sensitivity,
                    end_of_speech_sensitivity=vad_end_sensitivity,
                    prefix_padding_ms=self._config.vad.prefix_padding_ms,
                    silence_duration_ms=self._config.vad.silence_duration_ms,
                )
            ),
            input_audio_transcription=(
                types.AudioTranscriptionConfig() if self._config.enable_transcription else None
            ),
            output_audio_transcription=(
                types.AudioTranscriptionConfig() if self._config.enable_transcription else None
            ),
        )

        self._session = await self._stack.enter_async_context(
            client.aio.live.connect(model=self._config.model, config=live_cfg)
        )

    async def send_audio(self, pcm16_bytes: bytes) -> None:
        if self._session is None:
            return
        await self._session.send_realtime_input(
            audio=types.Blob(
                data=pcm16_bytes,
                mime_type=f"audio/pcm;rate={self.input_sample_rate}",
            )
        )

    async def send_text(self, text: str) -> None:
        if self._session is None:
            return
        await self._session.send_client_content(
            turns=types.Content(role="user", parts=[types.Part.from_text(text=text)]),
            turn_complete=True,
        )

    async def send_tool_responses(self, responses: list[dict[str, Any]]) -> None:
        if self._session is None or not responses:
            return
        fn_responses = [
            types.FunctionResponse(
                id=r.get("id"),
                name=r["name"],
                response=r.get("response", {"status": "ok"}),
            )
            for r in responses
        ]
        await self._session.send_tool_response(function_responses=fn_responses)

    async def events(self) -> AsyncIterator[ProviderEvent]:
        if self._session is None:
            return
        # session.receive() yields one turn at a time; break cleanly on empty EOF
        # so we never spin in a 100% CPU loop if the WebSocket closes normally.
        while self._session is not None:
            got_any = False
            async for response in self._session.receive():
                got_any = True
                sc = response.server_content
                if sc:
                    if sc.interrupted:
                        yield ProviderEvent(kind="interrupted")
                        continue
                    if sc.input_transcription and sc.input_transcription.text:
                        yield ProviderEvent(
                            kind="transcript", role="user", text=sc.input_transcription.text
                        )
                    if sc.output_transcription and sc.output_transcription.text:
                        yield ProviderEvent(
                            kind="transcript", role="assistant", text=sc.output_transcription.text
                        )
                    if sc.model_turn and sc.model_turn.parts:
                        for part in sc.model_turn.parts:
                            if part.inline_data and part.inline_data.data:
                                yield ProviderEvent(kind="audio", data=part.inline_data.data)
                    if sc.turn_complete:
                        yield ProviderEvent(kind="turn_complete")
                if response.tool_call and response.tool_call.function_calls:
                    calls = [
                        {
                            "id": fc.id,
                            "name": fc.name,
                            "args": dict(fc.args) if fc.args else {},
                        }
                        for fc in response.tool_call.function_calls
                    ]
                    yield ProviderEvent(kind="tool_call", tool_calls=calls)
            if not got_any:
                break

    async def close(self) -> None:
        await self._stack.aclose()
        self._session = None
