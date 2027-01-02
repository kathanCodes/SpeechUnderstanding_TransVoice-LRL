import numpy as np
import pytest

from transvoice import audio, cli, pipeline, watermark
from transvoice.ctc import Hypothesis
from transvoice.languages import LANGUAGES, get
from transvoice.pipeline import Guess, Speaker, TransVoice, vote


class Listener:
    """Hears two versions of a sentence, and nothing in the last part."""

    def __init__(self):
        self.calls = 0

    def hear(self, wave, best):
        self.calls += 1
        texts = ["good day", "good bay"] if self.calls < 3 else [""]
        return [Hypothesis(text, -1.0, -1.0, -float(i)) for i, text in enumerate(texts)]


class Translator:
    def translate(self, sentences, source, target, beams=4, best=1):
        return [[(f"{s} {source.code}-{target.code}", -0.1 * i) for i in range(best)] for s in sentences]


class Synthesiser:
    def speak(self, sentence):
        return np.random.default_rng(0).normal(0, 0.01, 5 * audio.RATE).astype(np.float32)


class Converter:
    def describe(self, wave):
        return "voice"

    def convert(self, speech, voice):
        assert voice == "voice"
        assert np.sqrt(np.mean(speech**2)) == pytest.approx(0.1, rel=0.1)  # quiet speech confuses it
        return speech[::-1].copy()


@pytest.fixture
def interpreter():
    made = TransVoice.__new__(TransVoice)
    made.source, made.target = get("asm"), get("hin")
    made.listener, made.translator = Listener(), Translator()
    made.speaker = Speaker.__new__(Speaker)
    made.speaker.synthesiser, made.speaker.converter = Synthesiser(), Converter()
    return made


def recording(parts):
    tone = (0.3 * np.sin(np.arange(12 * audio.RATE) / 10)).astype(np.float32)
    return np.concatenate([x for _ in range(parts) for x in (tone, np.zeros(audio.RATE, np.float32))])


def test_every_part_of_a_long_recording_is_translated(interpreter):
    result = interpreter(recording(2))
    assert result.transcript == "good day good day"
    assert result.translation == "good day asm-hin good day asm-hin"
    assert len(result.speech()) == pytest.approx(10.25 * audio.RATE, abs=2)
    assert set(result.seconds) == {"listening", "translating", "speaking", "changing the voice"}


def test_parts_without_words_are_left_out(interpreter):
    assert len(interpreter(recording(3)).parts) == 2


def test_both_voices_carry_the_mark(interpreter):
    result = interpreter(recording(1))
    assert watermark.find(result.speech()).marked
    assert watermark.find(result.speech(own_voice=False)).marked
    assert not np.allclose(result.speech(), result.speech(own_voice=False))


def test_the_voice_is_only_changed_on_request(interpreter):
    result = interpreter(recording(1), own_voice=False)
    assert result.parts[0].own is None
    assert "changing the voice" not in result.seconds


def test_the_vote_prefers_what_most_guesses_share():
    candidates = [
        Guess("the sea is calm today", -1.0, -0.5),
        Guess("the sheep is calm today", -1.1, -0.5),
        Guess("the sheep is calm now", -1.1, -0.6),
        Guess("the sheep was calm today", -1.2, -0.6),
    ]
    assert vote(candidates, transcripts=5, translations=5) == "the sheep is calm today"
    # If only the best transcript counts, it wins
    assert vote(candidates, transcripts=0.01, translations=5) == "the sea is calm today"


def test_the_settings_cover_the_evaluated_languages():
    tuned = pipeline.settings()
    assert set(tuned["listening"]) == {code for code in LANGUAGES if LANGUAGES[code].fleurs}
    assert set(tuned["voting"]) == {"transcripts", "translations"}


def test_check_tells_synthetic_speech_from_a_recording(tmp_path, capsys, interpreter):
    audio.save(tmp_path / "made.wav", interpreter(recording(1)).speech())
    audio.save(tmp_path / "real.wav", Synthesiser().speak(""))
    cli.main(["check", str(tmp_path / "made.wav"), str(tmp_path / "real.wav")])
    made, real = capsys.readouterr().out.splitlines()
    assert "synthetic speech of this project" in made
    assert "no mark found" in real


def test_unknown_languages_and_missing_files_end_with_a_message():
    with pytest.raises(SystemExit, match="Unknown language"):
        cli.main(["translate", "x.wav", "--from", "latin", "--to", "hindi"])
    with pytest.raises(SystemExit, match="Name one language"):
        cli.main(["evaluate", "listening", "hindi", "odia"])
