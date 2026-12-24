import unittest

import numpy as np

from live_voice_bridge.audio.resampler import convert_pcm16


def _sine_pcm16(freq: float, sample_rate: int, duration_ms: int, amp: float = 10000.0) -> bytes:
    n = int(sample_rate * duration_ms / 1000)
    t = np.arange(n, dtype=np.float32) / sample_rate
    sig = amp * np.sin(2.0 * np.pi * freq * t)
    return np.clip(sig, -32768, 32767).astype(np.int16).tobytes()


class TestResampler(unittest.TestCase):
    def test_empty_and_passthrough(self) -> None:
        self.assertEqual(convert_pcm16(b"", 16000, 8000), b"")
        raw = _sine_pcm16(440, 16000, 20)
        self.assertIs(convert_pcm16(raw, 16000, 16000, 1, 1), raw)

    def test_odd_byte_lengths_do_not_crash(self) -> None:
        self.assertEqual(convert_pcm16(b"\x01", 16000, 8000), b"")
        raw = _sine_pcm16(440, 16000, 20) + b"\xab"
        out = convert_pcm16(raw, 16000, 8000)
        self.assertEqual(len(out) % 2, 0)
        self.assertGreater(len(out), 0)

        # Even passthrough trims dangling odd byte
        out_same = convert_pcm16(b"\x01\x02\x03", 16000, 16000)
        self.assertEqual(out_same, b"\x01\x02")

    def test_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            convert_pcm16(b"\x00\x00", 0, 16000)
        with self.assertRaises(ValueError):
            convert_pcm16(b"\x00\x00", 16000, -1)
        with self.assertRaises(ValueError):
            convert_pcm16(b"\x00\x00", 16000, 8000, src_channels=3)
        with self.assertRaises(ValueError):
            convert_pcm16(b"\x00\x00", 16000, 8000, dst_channels=0)

    def test_sample_rate_sizes(self) -> None:
        pcm24 = _sine_pcm16(440, 24000, 20)  # 960 bytes
        pcm8 = convert_pcm16(pcm24, 24000, 8000)
        self.assertEqual(len(pcm8), 320)

        pcm16 = convert_pcm16(pcm8, 8000, 16000)
        self.assertEqual(len(pcm16), 640)

        pcm48_st = convert_pcm16(pcm16, 16000, 48000, 1, 2)
        self.assertEqual(len(pcm48_st), 3840)

        pcm16_back = convert_pcm16(pcm48_st, 48000, 16000, 2, 1)
        self.assertEqual(len(pcm16_back), 640)

    def test_odd_stereo_sample_count(self) -> None:
        # 3 int16 samples = 1.5 stereo frames
        raw = np.array([1000, 2000, 3000], dtype=np.int16).tobytes()
        out_mono = convert_pcm16(raw, 16000, 16000, 2, 1)
        self.assertEqual(np.frombuffer(out_mono, dtype=np.int16).tolist(), [1500])

        out_stereo = convert_pcm16(raw, 16000, 8000, 2, 2)
        self.assertEqual(len(out_stereo) % 4, 0)

    def test_single_sample_upsample(self) -> None:
        one = np.array([1234], dtype=np.int16).tobytes()
        out = convert_pcm16(one, 8000, 24000)
        self.assertEqual(np.frombuffer(out, dtype=np.int16).tolist(), [1234, 1234, 1234])

    def test_exact_ratio_decimation_preserves_frequency_and_reduces_aliasing(self) -> None:
        # 500 Hz tone should survive 24kHz -> 8kHz cleanly
        pcm24 = _sine_pcm16(500, 24000, 100, amp=12000.0)
        pcm8 = convert_pcm16(pcm24, 24000, 8000)
        arr = np.frombuffer(pcm8, dtype=np.int16).astype(np.float32)
        fft = np.abs(np.fft.rfft(arr))
        freqs = np.fft.rfftfreq(arr.size, d=1.0 / 8000)
        peak_freq = freqs[int(np.argmax(fft))]
        self.assertAlmostEqual(peak_freq, 500.0, delta=20.0)

        # High-frequency tone near 8kHz (exact integer multiple of 8kHz) should be attenuated heavily
        hf24 = _sine_pcm16(8000, 24000, 100, amp=12000.0)
        hf8 = convert_pcm16(hf24, 24000, 8000)
        hf_rms = float(np.sqrt(np.mean(np.frombuffer(hf8, dtype=np.int16).astype(np.float32) ** 2)))
        self.assertLess(hf_rms, 50.0)

    def test_saturation_bounds(self) -> None:
        loud = np.array([32767, -32768, 32767, -32768], dtype=np.int16).tobytes()
        out = convert_pcm16(loud, 8000, 24000)
        arr = np.frombuffer(out, dtype=np.int16)
        self.assertEqual(arr.size, 12)


if __name__ == "__main__":
    unittest.main()
