import os
import unittest
from unittest.mock import patch

from live_voice_bridge import AudioFormat, SessionConfig, VadConfig


class TestConfigValidation(unittest.TestCase):
    def test_audio_format_frame_bytes(self) -> None:
        self.assertEqual(AudioFormat(8000, 1, 20).frame_bytes, 320)
        self.assertEqual(AudioFormat(16000, 1, 20).frame_bytes, 640)
        self.assertEqual(AudioFormat(24000, 1, 20).frame_bytes, 960)
        self.assertEqual(AudioFormat(48000, 2, 20).frame_bytes, 3840)

    def test_invalid_audio_format(self) -> None:
        with self.assertRaises(ValueError):
            AudioFormat(sample_rate=0)
        with self.assertRaises(ValueError):
            AudioFormat(sample_rate=-8000)
        with self.assertRaises(ValueError):
            AudioFormat(channels=3)
        with self.assertRaises(ValueError):
            AudioFormat(frame_ms=0)
        with self.assertRaises(ValueError):
            AudioFormat(sample_rate=100, frame_ms=1)  # 0 samples/frame

    def test_invalid_vad_config(self) -> None:
        with self.assertRaises(ValueError):
            VadConfig(silence_duration_ms=-1)
        with self.assertRaises(ValueError):
            VadConfig(prefix_padding_ms=-1)
        self.assertEqual(VadConfig(silence_duration_ms=0, prefix_padding_ms=0).silence_duration_ms, 0)
        self.assertFalse(VadConfig().high_start_sensitivity)
        self.assertEqual(VadConfig().prefix_padding_ms, 200)

    def test_invalid_session_config(self) -> None:
        with self.assertRaises(ValueError):
            SessionConfig(max_duration_sec=0)
        with self.assertRaises(ValueError):
            SessionConfig(connect_timeout_sec=0)
        with self.assertRaises(ValueError):
            SessionConfig(max_pacer_frames=-5)
        with self.assertRaises(ValueError):
            SessionConfig(silence_timeout_sec=-1.0)
        with self.assertRaises(ValueError):
            SessionConfig(max_silence_nudges=-1)
        with self.assertRaises(ValueError):
            SessionConfig(silence_energy_threshold=-10)
        with self.assertRaises(ValueError):
            SessionConfig(highpass_cutoff_hz=-5.0)

    def test_from_env_defaults_and_overrides(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = SessionConfig.from_env()
            self.assertEqual(cfg.provider, "gemini_live")
            self.assertEqual(cfg.input_audio.sample_rate, 16000)
            self.assertEqual(cfg.output_audio.sample_rate, 24000)
            self.assertTrue(cfg.pace_output)
            self.assertEqual(cfg.silence_timeout_sec, 0.0)

        env = {
            "GEMINI_API_KEY": "test-key",
            "GEMINI_VOICE": "Kore",
            "INPUT_SAMPLE_RATE": "8000",
            "OUTPUT_SAMPLE_RATE": "8000",
            "MAX_DURATION_SEC": "90.5",
            "SILENCE_TIMEOUT_SEC": "8",
            "MAX_SILENCE_NUDGES": "2",
            "PACE_OUTPUT": "false",
            "THINKING_MINIMAL": "0",
            "VAD_HIGH_END_SENSITIVITY": "no",
            "VAD_HIGH_START_SENSITIVITY": "true",
            "VAD_PREFIX_PADDING_MS": "300",
            "HIGHPASS_CUTOFF_HZ": "120.5",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = SessionConfig.from_env()
            self.assertEqual(cfg.api_key, "test-key")
            self.assertEqual(cfg.voice, "Kore")
            self.assertEqual(cfg.input_audio.sample_rate, 8000)
            self.assertEqual(cfg.output_audio.sample_rate, 8000)
            self.assertEqual(cfg.max_duration_sec, 90.5)
            self.assertEqual(cfg.silence_timeout_sec, 8.0)
            self.assertEqual(cfg.max_silence_nudges, 2)
            self.assertFalse(cfg.pace_output)
            self.assertFalse(cfg.thinking_minimal)
            self.assertFalse(cfg.vad.high_end_sensitivity)
            self.assertTrue(cfg.vad.high_start_sensitivity)
            self.assertEqual(cfg.vad.prefix_padding_ms, 300)
            self.assertEqual(cfg.highpass_cutoff_hz, 120.5)

    def test_from_env_invalid_values(self) -> None:
        with patch.dict(os.environ, {"INPUT_SAMPLE_RATE": "not_an_int"}, clear=True):
            with self.assertRaises(ValueError):
                SessionConfig.from_env()
        with patch.dict(os.environ, {"PACE_OUTPUT": "maybe"}, clear=True):
            with self.assertRaises(ValueError):
                SessionConfig.from_env()
        with patch.dict(os.environ, {"MAX_DURATION_SEC": "abc"}, clear=True):
            with self.assertRaises(ValueError):
                SessionConfig.from_env()


if __name__ == "__main__":
    unittest.main()
