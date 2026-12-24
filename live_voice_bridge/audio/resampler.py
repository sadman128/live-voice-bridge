import numpy as np


def _resample_1d(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample a 1D float32 array with simple anti-alias averaging on integer downsampling."""
    src_len = samples.size
    if src_len == 0 or src_rate == dst_rate:
        return samples

    # Fast exact-ratio boxcar anti-alias decimation (e.g. 24kHz -> 8kHz = 3, 48kHz -> 16kHz = 3)
    if src_rate > dst_rate and src_rate % dst_rate == 0:
        factor = src_rate // dst_rate
        usable = (src_len // factor) * factor
        if usable > 0:
            return samples[:usable].reshape(-1, factor).mean(axis=1)

    dst_len = max(1, int(round(src_len * dst_rate / src_rate)))
    if src_len == 1:
        return np.repeat(samples, dst_len)
    src_x = np.linspace(0.0, 1.0, num=src_len, endpoint=False)
    dst_x = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(dst_x, src_x, samples)


def convert_pcm16(
    pcm_bytes: bytes,
    src_rate: int,
    dst_rate: int,
    src_channels: int = 1,
    dst_channels: int = 1,
) -> bytes:
    """Fast in-memory PCM16 converter (sample rate + mono/stereo). Zero disk/ffmpeg."""
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError(f"Sample rates must be positive, got src={src_rate}, dst={dst_rate}")
    if src_channels not in (1, 2) or dst_channels not in (1, 2):
        raise ValueError(f"Channels must be 1 or 2, got src={src_channels}, dst={dst_channels}")
    if not pcm_bytes:
        return b""

    # Trim dangling odd byte so np.frombuffer(..., int16) never crashes on fragmented streams.
    usable_bytes = (len(pcm_bytes) // 2) * 2
    if usable_bytes == 0:
        return b""
    if usable_bytes != len(pcm_bytes):
        pcm_bytes = pcm_bytes[:usable_bytes]

    if src_rate == dst_rate and src_channels == dst_channels:
        return pcm_bytes

    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    if samples.size == 0:
        return b""

    # Trim incomplete multi-channel frame if present.
    if src_channels > 1:
        usable_samples = (samples.size // src_channels) * src_channels
        if usable_samples == 0:
            return b""
        samples = samples[:usable_samples]

    # Channel conversion
    if src_channels == 2 and dst_channels == 1:
        samples_f = samples.reshape(-1, 2).mean(axis=1).astype(np.float32)
    elif src_channels == 1 and dst_channels == 2:
        samples_f = np.repeat(samples.astype(np.float32), 2)
    else:
        samples_f = samples.astype(np.float32)

    # Sample rate conversion (per channel if multi-channel)
    if src_rate != dst_rate:
        if dst_channels == 1:
            samples_f = _resample_1d(samples_f, src_rate, dst_rate)
        else:
            frames = samples_f.reshape(-1, dst_channels)
            out_cols = [_resample_1d(frames[:, c], src_rate, dst_rate) for c in range(dst_channels)]
            samples_f = np.column_stack(out_cols).reshape(-1)

    return np.clip(samples_f, -32768, 32767).astype(np.int16).tobytes()
