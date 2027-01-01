"""Recordings as arrays: one channel, 16,000 samples per second, values between -1 and 1."""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile
from scipy.signal import butter, resample_poly, sosfiltfilt

RATE = 16_000
_FRAME = 320  # 20 ms


def resample(wave: np.ndarray, rate: int, new_rate: int = RATE) -> np.ndarray:
    if rate == new_rate:
        return wave
    common = gcd(rate, new_rate)
    return resample_poly(wave, new_rate // common, rate // common).astype(np.float32)


def widen(wave: np.ndarray, rate: int, decibels: float = -10.0) -> np.ndarray:
    """Resample to a higher rate and fill the band above 8 kHz with a quiet mirror image of the one below.

    At 16,000 samples per second there is nothing above 8 kHz. A network that was trained on fuller sound
    is not used to that silence.
    """
    high = 3 * RATE
    wave = resample(wave, RATE, high)
    mirror = 2 * wave * np.cos(2 * np.pi * np.arange(len(wave)) / 3)  # 8 kHz - f becomes 8 kHz + f
    band = butter(8, [RATE / 2, 11_000], "bandpass", fs=high, output="sos")
    filled = wave + 10 ** (decibels / 20) * sosfiltfilt(band, mirror)
    return resample(filled.astype(np.float32), high, rate)


def load(path: Path | str) -> np.ndarray:
    wave, rate = soundfile.read(path, dtype="float32", always_2d=True)
    return resample(wave.mean(axis=1), rate)


def save(path: Path | str, wave: np.ndarray) -> None:
    """The ending of the file name decides the format: .wav, .flac, .mp3 or .ogg (Opus)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    subtype = "OPUS" if str(path).endswith(".ogg") else None
    soundfile.write(path, np.clip(wave, -1, 1), RATE, subtype=subtype)


def _levels(wave: np.ndarray) -> np.ndarray:
    """Loudness of every 20 ms in decibels."""
    frames = wave[: len(wave) // _FRAME * _FRAME].reshape(-1, _FRAME)
    return 10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-10)


def is_speech(wave: np.ndarray, below: float = 35.0) -> np.ndarray:
    """For every 20 ms: is it louder than the loudest parts minus `below` decibels?"""
    levels = _levels(wave)
    return levels > np.percentile(levels, 98) - below if len(levels) else np.zeros(0, bool)


def trim(wave: np.ndarray, margin: int = 5) -> np.ndarray:
    """Cut off the silence at both ends, except for a margin of 0.1 seconds."""
    loud = np.flatnonzero(is_speech(wave))
    if len(loud) == 0:
        return wave
    return wave[max(loud[0] - margin, 0) * _FRAME : (loud[-1] + 1 + margin) * _FRAME]


def parts(wave: np.ndarray, longest: float = 20.0) -> list[np.ndarray]:
    """Cut a long recording at quiet moments. No part is longer than `longest` seconds."""
    found = []
    most = int(longest * RATE / _FRAME)
    while len(wave) > most * _FRAME:
        levels = np.convolve(_levels(wave[: most * _FRAME]), np.ones(10) / 10, "same")
        cut = (most // 3 + int(np.argmin(levels[most // 3 :]))) * _FRAME
        found.append(wave[:cut])
        wave = wave[cut:]
    return [trim(part) for part in (*found, wave) if len(part) >= RATE // 4 and is_speech(part).any()]


def match_loudness(wave: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Make the speech as loud as in the reference, without clipping. Silence doesn't count."""

    def level(x: np.ndarray) -> float:
        return float(_levels(x)[is_speech(x)].mean()) if is_speech(x).any() else -25.0

    gain = 10 ** ((level(reference) - level(wave)) / 20)
    return wave * min(gain, 0.95 / max(float(np.abs(wave).max()), 1e-6))
