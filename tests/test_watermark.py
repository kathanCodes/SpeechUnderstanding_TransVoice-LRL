import numpy as np
import pytest
from scipy.signal import lfilter

from transvoice import audio, watermark


def speechlike(seconds, seed=0):
    """Noise with changing loudness and resonances, which varies as much as speech does."""
    rng = np.random.default_rng(seed)
    wave = rng.normal(size=int(seconds * audio.RATE))
    for frequency in (500, 1500, 2500):
        angle = 2 * np.pi * frequency / audio.RATE
        wave = lfilter([1], [1, -1.9 * np.cos(angle), 0.9], wave)
    loudness = np.repeat(rng.uniform(0.05, 1, len(wave) // 1600 + 1), 1600)[: len(wave)]
    return (0.3 * wave * loudness / np.abs(wave).max()).astype(np.float32)


@pytest.mark.parametrize("seed", range(4))
def test_marked_sound_is_found_and_unmarked_sound_is_not(seed):
    wave = speechlike(8, seed)
    assert not watermark.find(wave).marked
    assert watermark.find(watermark.mark(wave)).marked


def test_the_mark_survives_cutting_and_compression(tmp_path):
    marked = watermark.mark(speechlike(10))[30_123:]
    audio.save(tmp_path / "message.ogg", marked)
    assert watermark.find(audio.load(tmp_path / "message.ogg")).marked


def test_the_mark_needs_the_right_key():
    marked = watermark.mark(speechlike(8), key="mine")
    assert watermark.find(marked, key="mine").marked
    assert not watermark.find(marked, key="another").marked


def test_the_mark_changes_the_sound_very_little():
    wave = speechlike(5)
    change = watermark.mark(wave) - wave
    assert 10 * np.log10(np.sum(wave**2) / np.sum(change**2)) > 20  # decibels


def test_evidence_in_unmarked_sound_follows_the_stated_probability():
    chances = np.array([watermark.find(speechlike(4, seed)).chance for seed in range(100, 160)])
    assert np.mean(chances < 0.1) < 0.25


def test_very_short_sound_gives_no_verdict():
    assert not watermark.find(speechlike(0.5)).marked
