import math
from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np


def rms_energy(pcm_bytes: bytes) -> float:
    """Compute RMS amplitude (0..32768) of PCM16 bytes. Immune to single-sample spikes."""
    usable = (len(pcm_bytes) // 2) * 2
    if usable == 0:
        return 0.0
    samples = np.frombuffer(pcm_bytes[:usable], dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))


class AudioFilter(ABC):
    """Pluggable PCM16 audio filter applied inline before sending to the AI provider."""

    @abstractmethod
    def process(self, pcm_bytes: bytes, sample_rate: int, channels: int = 1) -> bytes: ...

    def reset(self) -> None:
        """Reset any internal filter state between calls."""


class HighPassFilter(AudioFilter):
    """Stateful 1st-order IIR high-pass filter with 0 ms buffering delay.

    Attenuates wind, traffic rumble, and engine bass below ``cutoff_hz`` while
    preserving speech clarity. Pure NumPy with cached block coefficients.
    """

    def __init__(self, cutoff_hz: float = 90.0) -> None:
        if cutoff_hz < 0:
            raise ValueError(f"cutoff_hz must be >= 0, got {cutoff_hz}")
        self.cutoff_hz = float(cutoff_hz)
        self._state: dict[int, tuple[float, float]] = {}  # channel -> (prev_x, prev_y)
        self._coeff_cache: dict[int, tuple[float, int, np.ndarray, np.ndarray]] = {}

    def reset(self) -> None:
        self._state.clear()

    def _coeffs(self, sample_rate: int) -> tuple[float, int, np.ndarray, np.ndarray]:
        cached = self._coeff_cache.get(sample_rate)
        if cached is not None:
            return cached
        rc = 1.0 / (2.0 * math.pi * self.cutoff_hz)
        dt = 1.0 / sample_rate
        alpha = rc / (rc + dt)
        # Keep alpha^block_size >= 1e-4 so float64 scaling never overflows or loses precision.
        if alpha <= 0.0:
            bs = 1
        elif alpha >= 0.9999:
            bs = 64
        else:
            bs = max(1, min(64, int(math.log(1e-4) / math.log(alpha))))
        pows = alpha ** np.arange(bs, dtype=np.float64)
        inv_pows = 1.0 / pows
        cached = (alpha, bs, pows, inv_pows)
        self._coeff_cache[sample_rate] = cached
        return cached

    def _filter_1d(self, x: np.ndarray, ch: int, alpha: float, bs: int, pows: np.ndarray, inv_pows: np.ndarray) -> np.ndarray:
        n = x.size
        if n == 0:
            return x
        prev_x, prev_y = self._state.get(ch, (0.0, 0.0))
        dx = np.empty(n, dtype=np.float64)
        dx[0] = x[0] - prev_x
        if n > 1:
            dx[1:] = x[1:] - x[:-1]

        out = np.empty(n, dtype=np.float64)
        py = prev_y
        for start in range(0, n, bs):
            end = min(start + bs, n)
            m = end - start
            p = pows[:m]
            ip = inv_pows[:m]
            blk = alpha * p * (py + np.cumsum(dx[start:end] * ip))
            out[start:end] = blk
            py = float(blk[-1])

        self._state[ch] = (float(x[-1]), py)
        return out

    def process(self, pcm_bytes: bytes, sample_rate: int, channels: int = 1) -> bytes:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if channels not in (1, 2):
            raise ValueError(f"channels must be 1 or 2, got {channels}")
        if self.cutoff_hz == 0.0 or not pcm_bytes:
            return pcm_bytes

        usable_bytes = (len(pcm_bytes) // 2) * 2
        if usable_bytes == 0:
            return b""
        if usable_bytes != len(pcm_bytes):
            pcm_bytes = pcm_bytes[:usable_bytes]

        samples = np.frombuffer(pcm_bytes, dtype=np.int16)
        if channels > 1:
            usable_samples = (samples.size // channels) * channels
            if usable_samples == 0:
                return b""
            samples = samples[:usable_samples]

        alpha, bs, pows, inv_pows = self._coeffs(sample_rate)
        x = samples.astype(np.float64)

        if channels == 1:
            y = self._filter_1d(x, 0, alpha, bs, pows, inv_pows)
        else:
            frames = x.reshape(-1, channels)
            out_cols = [
                self._filter_1d(frames[:, c], c, alpha, bs, pows, inv_pows)
                for c in range(channels)
            ]
            y = np.column_stack(out_cols).reshape(-1)

        return np.clip(y, -32768, 32767).astype(np.int16).tobytes()


class FilterChain:
    """Runs an ordered sequence of AudioFilter stages on incoming PCM16 audio."""

    def __init__(self, filters: Sequence[AudioFilter] = ()) -> None:
        self._filters: list[AudioFilter] = list(filters)

    def __bool__(self) -> bool:
        return bool(self._filters)

    def process(self, pcm_bytes: bytes, sample_rate: int, channels: int = 1) -> bytes:
        out = pcm_bytes
        for flt in self._filters:
            if not out:
                return out
            out = flt.process(out, sample_rate, channels)
        return out

    def reset(self) -> None:
        for flt in self._filters:
            flt.reset()
