import unittest

import numpy as np

from live_voice_bridge.audio.filters import (
    AudioFilter,
    FilterChain,
    HighPassFilter,
    rms_energy,
)


def _sine(freq: float, sr: int, duration_ms: int, amp: float = 10000.0) -> bytes:
    n = int(sr * duration_ms / 1000)
    t = np.arange(n, dtype=np.float32) / sr
    return np.clip(amp * np.sin(2.0 * np.pi * freq * t), -32768, 32767).astype(np.int16).tobytes()


class TestAudioFilters(unittest.TestCase):
    def test_hpf_validation_and_bypass(self) -> None:
        with self.assertRaises(ValueError):
            HighPassFilter(-10.0)
        hpf = HighPassFilter(90.0)
        with self.assertRaises(ValueError):
            hpf.process(b"\x00\x00", sample_rate=0)
        with self.assertRaises(ValueError):
            hpf.process(b"\x00\x00", sample_rate=16000, channels=3)

        bypass = HighPassFilter(0.0)
        raw = _sine(30, 8000, 20)
        self.assertIs(bypass.process(raw, 8000), raw)
        self.assertEqual(hpf.process(b"", 8000), b"")
        self.assertEqual(hpf.process(b"\x01", 8000), b"")

    def test_hpf_cuts_rumble_preserves_speech_and_zero_delay(self) -> None:
        hpf = HighPassFilter(90.0)

        # Low-frequency rumble (25 Hz) should be heavily attenuated
        rumble = _sine(25, 16000, 400, amp=12000.0)
        out_rumble = hpf.process(rumble, 16000)
        self.assertEqual(len(out_rumble), len(rumble))
        # Measure tail (after filter settles)
        tail_in = rms_energy(rumble[len(rumble) // 2 :])
        tail_out = rms_energy(out_rumble[len(out_rumble) // 2 :])
        self.assertLess(tail_out / tail_in, 0.35)

        # Speech-band tone (1000 Hz) should pass cleanly at almost full level
        hpf.reset()
        speech = _sine(1000, 16000, 200, amp=12000.0)
        out_speech = hpf.process(speech, 16000)
        self.assertEqual(len(out_speech), len(speech))
        self.assertGreater(rms_energy(out_speech[len(out_speech) // 2 :]) / rms_energy(speech[len(speech) // 2 :]), 0.95)

    def test_hpf_stateful_chunk_equivalence(self) -> None:
        raw = _sine(120, 8000, 100, amp=8000.0)
        whole = HighPassFilter(90.0).process(raw, 8000)

        chunked_hpf = HighPassFilter(90.0)
        parts = []
        chunk_bytes = 320  # 20 ms @ 8 kHz
        for i in range(0, len(raw), chunk_bytes):
            parts.append(chunked_hpf.process(raw[i : i + chunk_bytes], 8000))
        self.assertEqual(b"".join(parts), whole)

    def test_hpf_stereo_and_odd_bytes(self) -> None:
        hpf = HighPassFilter(90.0)
        left = np.full(160, 5000, dtype=np.int16)  # DC offset on L
        right = np.full(160, -5000, dtype=np.int16)  # opposite DC on R
        stereo = np.column_stack((left, right)).reshape(-1).tobytes()
        out = hpf.process(stereo + b"\xff", 8000, channels=2)
        self.assertEqual(len(out), len(stereo))
        arr = np.frombuffer(out, dtype=np.int16).reshape(-1, 2)
        # DC should decay toward zero independently on both channels
        self.assertLess(abs(int(arr[-1, 0])), abs(int(arr[0, 0])))
        self.assertLess(abs(int(arr[-1, 1])), abs(int(arr[0, 1])))

    def test_filter_chain_order_and_rms_spike_rejection(self) -> None:
        class ScaleFilter(AudioFilter):
            def __init__(self, gain: float) -> None:
                self.gain = gain
                self.reset_called = False

            def process(self, pcm_bytes: bytes, sample_rate: int, channels: int = 1) -> bytes:
                arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) * self.gain
                return np.clip(arr, -32768, 32767).astype(np.int16).tobytes()

            def reset(self) -> None:
                self.reset_called = True

        f1, f2 = ScaleFilter(0.5), ScaleFilter(0.5)
        chain = FilterChain([f1, f2])
        inp = np.array([4000, -4000], dtype=np.int16).tobytes()
        out = np.frombuffer(chain.process(inp, 8000), dtype=np.int16).tolist()
        self.assertEqual(out, [1000, -1000])
        chain.reset()
        self.assertTrue(f1.reset_called and f2.reset_called)

        # Single horn/pop spike of 1500 in 160-sample silent frame -> RMS < 200
        spike = np.zeros(160, dtype=np.int16)
        spike[10] = 1500
        self.assertLess(rms_energy(spike.tobytes()), 200.0)


if __name__ == "__main__":
    unittest.main()
