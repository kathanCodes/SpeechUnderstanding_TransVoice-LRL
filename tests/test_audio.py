import numpy as np
import pytest

from transvoice import audio


def tone(seconds, loudness=0.3, pitch=220):
    time = np.arange(int(seconds * audio.RATE)) / audio.RATE
    return (loudness * np.sin(2 * np.pi * pitch * time)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * audio.RATE), np.float32)


def test_silence_at_both_ends_is_cut_off():
    wave = audio.trim(np.concatenate([silence(1), tone(2), silence(1)]))
    assert len(wave) / audio.RATE == pytest.approx(2.2, abs=0.05)


def test_long_recordings_are_cut_in_the_pauses():
    wave = np.concatenate([tone(8), silence(0.6), tone(9), silence(0.6), tone(7)])
    parts = audio.parts(wave, longest=12)
    assert [round(len(part) / audio.RATE) for part in parts] == [8, 9, 7]


def test_a_recording_without_speech_has_no_parts():
    assert audio.parts(silence(0.1)) == []


def test_quiet_and_loud_speech_become_equally_loud():
    quiet, loud = (audio.normal_loudness(tone(1, loudness)) for loudness in (0.001, 0.9))
    np.testing.assert_allclose(quiet, loud, atol=1e-4)
    assert np.abs(audio.normal_loudness(tone(1), decibels=0)).max() <= 0.951  # no clipping
    assert not audio.normal_loudness(silence(1)).any()


@pytest.mark.parametrize("ending", ["wav", "flac", "mp3", "ogg"])
def test_files_can_be_saved_and_loaded(tmp_path, ending):
    wave = tone(1)
    audio.save(tmp_path / f"tone.{ending}", wave)
    loaded = audio.load(tmp_path / f"tone.{ending}")
    assert abs(len(loaded) - len(wave)) < 2000  # compressed formats add a little silence
    assert np.abs(loaded).max() == pytest.approx(0.3, abs=0.05)


def test_the_upper_band_gets_a_quiet_mirror_image():
    wave = tone(1, pitch=6_000)
    spectrum = np.abs(np.fft.rfft(audio.widen(wave, 22_050)))
    frequencies = np.fft.rfftfreq(22_050, 1 / 22_050)
    above = frequencies > 8_200
    assert frequencies[np.argmax(spectrum)] == pytest.approx(6_000, abs=2)
    assert frequencies[above][np.argmax(spectrum[above])] == pytest.approx(10_000, abs=2)
    assert 20 * np.log10(spectrum[above].max() / spectrum.max()) == pytest.approx(-10, abs=1)
