"""An inaudible mark in synthetic speech, and a test that finds it.

The sound is divided into cells: 20 ms long and 200 Hz high. A key decides for every cell whether it
becomes a little louder or softer (0.8 dB). Nobody hears that, but over thousands of cells the pattern
stands out clearly, even after the speech was compressed, cut or made louder. It doesn't stand up to
someone who knows the key, or who changes the speed or the pitch.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import istft, stft
from scipy.special import log_ndtr

from transvoice.audio import RATE

WINDOW, HOP = 320, 160  # 20 ms and 10 ms
HOPS_PER_CELL, CELLS = 2, 256  # the pattern repeats after 256 cells, which is 5 seconds
BINS_PER_BAND, LOWEST, BANDS = 4, 8, 34  # bands of 200 Hz, from 400 to 7200 Hz
ROWS = slice(LOWEST, LOWEST + BANDS * BINS_PER_BAND)
STRENGTH = 0.8  # decibels
CHANCE = 1e-6  # how often unmarked sound may be taken for marked


def default_key() -> str:
    """Everybody can find the mark of the default key. Set your own if the mark has to stay secret."""
    return os.environ.get("TRANSVOICE_WATERMARK_KEY", "transvoice")


def _pattern(key: str) -> np.ndarray:
    """Louder (+1) or softer (-1) for every cell."""
    digest = hashlib.shake_256(key.encode()).digest(CELLS * BANDS // 8)
    return 2.0 * np.unpackbits(np.frombuffer(digest, np.uint8)).reshape(CELLS, BANDS) - 1


def _spectrum(wave: np.ndarray) -> np.ndarray:
    return stft(np.asarray(wave, np.float64), RATE, nperseg=WINDOW, noverlap=WINDOW - HOP)[2]


def mark(wave: np.ndarray, key: str | None = None, strength: float = STRENGTH) -> np.ndarray:
    spectrum = _spectrum(wave)
    cells = np.arange(spectrum.shape[1]) // HOPS_PER_CELL % CELLS
    signs = np.repeat(_pattern(key or default_key())[cells].T, BINS_PER_BAND, axis=0)
    spectrum[ROWS] *= 10 ** (signs * strength / 20)
    _, marked = istft(spectrum, RATE, nperseg=WINDOW, noverlap=WINDOW - HOP)
    marked = np.pad(marked, (0, max(len(wave) - len(marked), 0)))[: len(wave)]
    return (marked / max(1.0, float(np.abs(marked).max(initial=0)))).astype(np.float32)


def chance(evidence: float) -> float:
    """How likely unmarked sound gives this much evidence at one of the possible starting points."""
    return float(min(1.0, HOPS_PER_CELL * CELLS * np.exp(log_ndtr(-evidence))))


@dataclass(frozen=True)
class Finding:
    evidence: float  # standard deviations above the average of unmarked sound
    chance: float  # the probability that unmarked sound looks like this

    @property
    def marked(self) -> bool:
        return self.chance < CHANCE


def find(wave: np.ndarray, key: str | None = None) -> Finding:
    """Look for the pattern at every possible starting point, because the sound may have been cut."""
    power = np.abs(_spectrum(wave)[ROWS]) ** 2
    levels = 10 * np.log10(power.reshape(BANDS, BINS_PER_BAND, -1).mean(axis=1).T + 1e-12)  # time x band
    if len(levels) < 100:
        return Finding(0.0, 1.0)
    # Speech changes far more than 0.8 dB from cell to cell. Take off what the neighbours in time and then
    # in frequency have in common, and limit what sticks out.
    rest = levels - uniform_filter1d(levels, 4 * HOPS_PER_CELL + 1, axis=0)
    rest -= uniform_filter1d(rest, 5, axis=1)
    rest = np.clip(rest / (np.median(np.abs(rest)) + 1e-9), -3, 3) * (levels > levels.max() - 50)

    pattern = np.fft.rfft(_pattern(key or default_key()), axis=0)
    best = 0.0
    for start in range(HOPS_PER_CELL):
        hops = (len(rest) - start) // HOPS_PER_CELL * HOPS_PER_CELL
        cells = rest[start : start + hops].reshape(-1, HOPS_PER_CELL, BANDS).sum(axis=1)
        folded = np.zeros((CELLS, BANDS))
        np.add.at(folded, np.arange(len(cells)) % CELLS, cells)
        # The sum of cell · sign for all shifts of the pattern at once. If the signs have nothing to do
        # with the sound, its variance is the sum of the squared cells.
        agreement = np.fft.irfft((np.fft.rfft(folded, axis=0).conj() * pattern).sum(axis=1), CELLS)
        best = max(best, float(agreement.max() / np.sqrt((folded**2).sum() + 1e-12)))
    return Finding(best, chance(best))
