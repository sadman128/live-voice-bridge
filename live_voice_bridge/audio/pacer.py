from collections import deque


class FramePacer:
    """Fixed-size PCM output queue supporting instant clear() for barge-in."""

    def __init__(self, frame_bytes: int, max_frames: int = 0) -> None:
        if frame_bytes <= 0:
            raise ValueError(f"frame_bytes must be positive, got {frame_bytes}")
        if max_frames < 0:
            raise ValueError(f"max_frames must be >= 0, got {max_frames}")
        self.frame_bytes = frame_bytes
        self.max_frames = max_frames
        self.dropped_frames = 0
        self._buf = bytearray()
        self._frames: deque[bytes] = deque()

    def push(self, pcm_bytes: bytes) -> int:
        """Append PCM bytes, slice into fixed frames, and return count of dropped frames."""
        if not pcm_bytes:
            return 0
        self._buf.extend(pcm_bytes)
        fb = self.frame_bytes
        total = len(self._buf)
        offset = 0
        dropped = 0
        while offset + fb <= total:
            if self.max_frames and len(self._frames) >= self.max_frames:
                self._frames.popleft()
                dropped += 1
            self._frames.append(bytes(self._buf[offset : offset + fb]))
            offset += fb
        if offset:
            del self._buf[:offset]
        if dropped:
            self.dropped_frames += dropped
        return dropped

    def flush(self, pad_silence: bool = True) -> None:
        """Promote any partial tail buffer into a queued frame (padded with zero silence)."""
        if not self._buf:
            return
        if pad_silence:
            frame = bytes(self._buf) + b"\x00" * (self.frame_bytes - len(self._buf))
        else:
            frame = bytes(self._buf)
        self._buf.clear()
        if self.max_frames and len(self._frames) >= self.max_frames:
            self._frames.popleft()
            self.dropped_frames += 1
        self._frames.append(frame)

    def pop(self) -> bytes | None:
        return self._frames.popleft() if self._frames else None

    def clear(self) -> None:
        self._buf.clear()
        self._frames.clear()

    def pending_frames(self) -> int:
        return len(self._frames)
