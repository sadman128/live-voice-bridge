"""Interactive mic test to hear your voice before and after live-voice-bridge filtering.

Usage:
    py tests/hear_audio_filter.py                  # Record 5s, play RAW then FILTERED
    py tests/hear_audio_filter.py --seconds 8      # Record 8s
    py tests/hear_audio_filter.py --cutoff 120     # Try a stronger high-pass cutoff
    py tests/hear_audio_filter.py --phone          # Simulate Asterisk 8kHz -> filter -> 16kHz
    py tests/hear_audio_filter.py --save           # Also save raw.wav & filtered.wav
    py tests/hear_audio_filter.py --live           # Live real-time mic -> filter -> speaker (use headphones!)
"""

import argparse
import os
import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv

from live_voice_bridge.audio.filters import HighPassFilter, rms_energy
from live_voice_bridge.audio.resampler import convert_pcm16

load_dotenv(override=True)


def _save_wav(path: Path, pcm_bytes: bytes, sample_rate: int, channels: int = 1) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # int16
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def _process_chunked(
    raw_pcm: bytes,
    *,
    src_rate: int,
    cutoff_hz: float,
    phone_sim: bool,
    frame_ms: int = 20,
) -> tuple[bytes, int]:
    """Process audio in 20 ms chunks exactly like VoiceSession.push_audio()."""
    if phone_sim:
        work_pcm = convert_pcm16(raw_pcm, src_rate=src_rate, dst_rate=8000)
        work_rate = 8000
    else:
        work_pcm = raw_pcm
        work_rate = src_rate

    chunk_bytes = int(work_rate * frame_ms / 1000) * 2
    hpf = HighPassFilter(cutoff_hz) if cutoff_hz > 0 else None

    out_parts: list[bytes] = []
    for i in range(0, len(work_pcm), chunk_bytes):
        chunk = work_pcm[i : i + chunk_bytes]
        if hpf is not None:
            chunk = hpf.process(chunk, sample_rate=work_rate, channels=1)
        out_parts.append(chunk)

    processed = b"".join(out_parts)
    if phone_sim:
        processed = convert_pcm16(processed, src_rate=8000, dst_rate=16000)
        return processed, 16000
    return processed, work_rate


def _run_record_compare(args: argparse.Namespace) -> None:
    sr = args.rate
    duration = args.seconds
    n_samples = int(sr * duration)

    print(f"\nRecording {duration:.1f}s @ {sr} Hz... Speak normally (or play street noise in background)!")
    audio = sd.rec(n_samples, samplerate=sr, channels=1, dtype="int16")
    sd.wait()
    raw_pcm = audio.tobytes()

    t0 = time.perf_counter()
    filtered_pcm, out_rate = _process_chunked(
        raw_pcm,
        src_rate=sr,
        cutoff_hz=args.cutoff,
        phone_sim=args.phone,
    )
    proc_ms = (time.perf_counter() - t0) * 1000.0

    raw_rms = rms_energy(raw_pcm)
    filt_rms = rms_energy(filtered_pcm)
    diff_pct = ((filt_rms - raw_rms) / raw_rms * 100.0) if raw_rms > 0 else 0.0

    mode = "phone 8kHz->HPF->16kHz" if args.phone else f"HPF({args.cutoff:g} Hz)"
    print(f"\nProcessed {duration:.1f}s with [{mode}] in {proc_ms:.2f} ms (0 ms buffering delay)")
    print(f"RMS before: {raw_rms:.1f} | RMS after: {filt_rms:.1f} ({diff_pct:+.1f}%)")

    if args.save:
        raw_path = Path("raw.wav").resolve()
        filt_path = Path("filtered.wav").resolve()
        _save_wav(raw_path, raw_pcm, sr)
        _save_wav(filt_path, filtered_pcm, out_rate)
        print(f"Saved: {raw_path}")
        print(f"Saved: {filt_path}")

    print("\n1) Playing RAW audio...")
    sd.play(np.frombuffer(raw_pcm, dtype=np.int16), samplerate=sr)
    sd.wait()

    time.sleep(0.5)

    print(f"2) Playing FILTERED audio ({mode})...")
    sd.play(np.frombuffer(filtered_pcm, dtype=np.int16), samplerate=out_rate)
    sd.wait()
    print("\nDone!")


def _run_live(args: argparse.Namespace) -> None:
    sr = 8000 if args.phone else args.rate
    blocksize = int(sr * 20 / 1000)
    hpf = HighPassFilter(args.cutoff) if args.cutoff > 0 else None

    print(
        f"\nLIVE loopback active @ {sr} Hz | HPF={args.cutoff:g} Hz"
        + (" | phone 8kHz mode" if args.phone else "")
    )
    print("Use HEADPHONES to avoid feedback echo. Press Ctrl+C to quit.\n")

    def callback(indata, outdata, frames, time_info, status) -> None:
        pcm = bytes(indata)
        if hpf is not None:
            pcm = hpf.process(pcm, sample_rate=sr, channels=1)
        outdata[:] = pcm

    with sd.RawStream(
        samplerate=sr,
        channels=1,
        dtype="int16",
        blocksize=blocksize,
        callback=callback,
    ):
        try:
            while True:
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\nStopped.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hear your voice before & after live-voice-bridge filtering.")
    parser.add_argument(
        "--cutoff",
        type=float,
        default=float(os.getenv("HIGHPASS_CUTOFF_HZ", "90")),
        help="High-pass filter cutoff in Hz (0 = disabled). Defaults to HIGHPASS_CUTOFF_HZ env.",
    )
    parser.add_argument(
        "--rate",
        type=int,
        default=int(os.getenv("INPUT_SAMPLE_RATE", "16000")),
        help="Mic sample rate in Hz. Defaults to INPUT_SAMPLE_RATE env.",
    )
    parser.add_argument("--seconds", type=float, default=5.0, help="Recording length in seconds.")
    parser.add_argument("--phone", action="store_true", help="Simulate 8kHz Asterisk phone audio.")
    parser.add_argument("--save", action="store_true", help="Save raw.wav and filtered.wav.")
    parser.add_argument("--live", action="store_true", help="Real-time mic -> filter -> speaker (use headphones).")
    args = parser.parse_args()

    if args.live:
        _run_live(args)
    else:
        _run_record_compare(args)


if __name__ == "__main__":
    main()
