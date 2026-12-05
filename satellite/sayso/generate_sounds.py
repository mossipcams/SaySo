#!/usr/bin/env python3
from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

NOTIFICATION_VOLUME = 0.6
WAKE_NOTES = [(783.99, 0.0), (1046.50, 0.11)]
WAKE_DURATION = 0.75
FAILURE_FREQS = [220.0, 180.0]
FAILURE_DURATION = 0.8
UNAVAILABLE_FREQS = [330.0]
UNAVAILABLE_DURATION = 0.71


def write_tone(
    path: Path, freqs: list[float], duration: float, volume: float = NOTIFICATION_VOLUME
) -> None:
    rate = 22050
    n = int(rate * duration)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        for i in range(n):
            t = i / rate
            env = min(1.0, i / (rate * 0.01), (n - i) / (rate * 0.04))
            sample = sum(math.sin(2 * math.pi * f * t) for f in freqs) / len(freqs)
            val = int(max(-1.0, min(1.0, sample * volume * env)) * 32767)
            wf.writeframes(struct.pack("<h", val))


def write_chime(
    path: Path,
    notes: list[tuple[float, float]],
    duration: float,
    volume: float = NOTIFICATION_VOLUME,
) -> None:
    rate = 22050
    n = int(rate * duration)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = [0.0] * n
    for freq, start in notes:
        s0 = int(start * rate)
        for i in range(s0, n):
            t = (i - s0) / rate
            attack = 0.5 - 0.5 * math.cos(math.pi * min(1.0, t / 0.008))
            v = (
                math.sin(2 * math.pi * freq * t) * math.exp(-t / 0.18)
                + 0.25 * math.sin(2 * math.pi * 2 * freq * t) * math.exp(-t / 0.06)
                + 0.08 * math.sin(2 * math.pi * 3 * freq * t) * math.exp(-t / 0.03)
            )
            buf[i] += attack * v
    fade = int(0.03 * rate)
    for i in range(fade):
        buf[n - 1 - i] *= i / fade
    scale = volume / max(abs(x) for x in buf)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"".join(struct.pack("<h", int(x * scale * 32767)) for x in buf))


def main() -> None:
    root = Path("/opt/sayso-satellite/sounds")
    write_chime(root / "wake.wav", WAKE_NOTES, WAKE_DURATION, NOTIFICATION_VOLUME)
    write_tone(root / "failure.wav", FAILURE_FREQS, FAILURE_DURATION)
    write_tone(root / "unavailable.wav", UNAVAILABLE_FREQS, UNAVAILABLE_DURATION)
    print("wrote", root)


if __name__ == "__main__":
    main()
