import unittest

from live_voice_bridge.audio.pacer import FramePacer


class TestFramePacer(unittest.TestCase):
    def test_invalid_init(self) -> None:
        with self.assertRaises(ValueError):
            FramePacer(0)
        with self.assertRaises(ValueError):
            FramePacer(-320)
        with self.assertRaises(ValueError):
            FramePacer(320, max_frames=-1)

    def test_fragmented_push_and_pop(self) -> None:
        p = FramePacer(10)
        p.push(b"1234")
        self.assertEqual(p.pending_frames(), 0)
        self.assertIsNone(p.pop())
        p.push(b"567890ab")
        self.assertEqual(p.pending_frames(), 1)
        self.assertEqual(p.pop(), b"1234567890")
        self.assertIsNone(p.pop())
        p.flush(pad_silence=True)
        self.assertEqual(p.pop(), b"ab" + b"\x00" * 8)

    def test_burst_push_and_clear(self) -> None:
        p = FramePacer(320)
        p.push(b"\x01" * (320 * 5 + 100))
        self.assertEqual(p.pending_frames(), 5)
        p.clear()
        self.assertEqual(p.pending_frames(), 0)
        p.flush()
        self.assertEqual(p.pending_frames(), 0)

    def test_max_frames_backpressure_drops_oldest(self) -> None:
        p = FramePacer(4, max_frames=3)
        dropped = p.push(b"AAAA" + b"BBBB" + b"CCCC" + b"DDDD" + b"EEEE")
        self.assertEqual(dropped, 2)
        self.assertEqual(p.dropped_frames, 2)
        self.assertEqual(p.pending_frames(), 3)
        self.assertEqual(p.pop(), b"CCCC")
        self.assertEqual(p.pop(), b"DDDD")
        self.assertEqual(p.pop(), b"EEEE")


if __name__ == "__main__":
    unittest.main()
