"""The whole way: speech in one language goes in, the same voice in another language comes out."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np
import torch

from transvoice import audio, data, mbr, models, watermark
from transvoice.ctc import Hypothesis, beam_search
from transvoice.languages import Language
from transvoice.lm import CharacterLM
from transvoice.recogniser import Recogniser
from transvoice.synthesiser import Synthesiser
from transvoice.translator import Translator
from transvoice.voice import VoiceConverter

FOLDER = Path("data/models")  # for what is made from the downloads: language models, the 8-bit translator
TRANSCRIPTS, TRANSLATIONS = 8, 4  # how many transcripts are translated, and into how many versions


def settings() -> dict:
    """What was tuned on the development recordings."""
    return json.loads(resources.files("transvoice").joinpath("settings.json").read_text(encoding="utf-8"))


def language_model(language: Language, alphabet: str, folder: Path = FOLDER) -> CharacterLM | None:
    """Learned from Wikipedia at the first use, which takes about a minute. Some languages have none."""
    if language.wikipedia is None:
        return None
    path = folder / f"lm-{language.code}.npz"
    if not path.exists():
        CharacterLM.train(data.encyclopedia(language), alphabet).save(path)
    return CharacterLM.load(path)


class Listener:
    """Recogniser and language model of one language."""

    def __init__(self, language: Language, folder: Path = FOLDER, adapter: Path | None = None):
        self.recogniser = Recogniser(language, adapter)
        self.alphabet = self.recogniser.alphabet
        self.lm = language_model(language, self.alphabet, folder)
        tuned = settings()["listening"]
        self.tuned = tuned.get(language.code, tuned["hin"])

    def hear(self, wave: np.ndarray, best: int = 1) -> list[Hypothesis]:
        return self.decode(self.recogniser.emissions(wave), best)

    def decode(self, emissions: np.ndarray, best: int = 1) -> list[Hypothesis]:
        if self.lm is None:
            return beam_search(emissions, self.alphabet, best=best)
        return beam_search(emissions, self.alphabet, self.lm, **self.tuned, best=best)


class Speaker:
    """Synthesiser of one language, and the network that changes its voice."""

    def __init__(self, language: Language):
        self.synthesiser = Synthesiser(language)
        weights = models.file(models.CONVERTER, "converter/checkpoint.pth")
        self.converter = VoiceConverter().load_published(
            torch.load(weights, map_location="cpu", weights_only=True)["model"]
        )

    def say(self, words: str) -> np.ndarray:
        """In the standard voice, which is that of the synthesiser."""
        return watermark.mark(audio.normal_loudness(self.synthesiser.speak(words)))

    def change_voice(self, speech: np.ndarray, voice: torch.Tensor) -> np.ndarray:
        return watermark.mark(self.converter.convert(speech, voice))


@dataclass(frozen=True)
class Guess:
    """One possible translation, with the scores of the transcript and of the translation."""

    text: str
    heard: float
    translated: float


def guesses(
    translator: Translator, heard: Sequence[Hypothesis], source: Language, target: Language, each: int
) -> list[Guess]:
    """Translate every transcript in several ways."""
    lists = translator.translate([h.text for h in heard], source, target, best=each)
    return [Guess(t, h.score, s) for h, versions in zip(heard, lists, strict=True) for t, s in versions]


def vote(candidates: Sequence[Guess], transcripts: float, translations: float) -> str:
    """The guess that agrees most with the others. High temperatures give the unlikely ones more weight."""
    p = mbr.posterior([g.heard for g in candidates], transcripts)
    q = mbr.posterior([g.translated for g in candidates], translations)
    return candidates[mbr.choose([g.text for g in candidates], p * q / (p @ q))].text


@dataclass
class Part:
    """A stretch of speech between two pauses."""

    transcript: str
    translation: str
    standard: np.ndarray  # the translation in the voice of the synthesiser
    own: np.ndarray | None  # and in the voice of the speaker


@dataclass
class Result:
    parts: list[Part] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)  # time that each step took

    @property
    def transcript(self) -> str:
        return " ".join(part.transcript for part in self.parts)

    @property
    def translation(self) -> str:
        return " ".join(part.translation for part in self.parts)

    def speech(self, own_voice: bool = True) -> np.ndarray:
        pause = np.zeros(audio.RATE // 4, np.float32)
        pieces = [x for part in self.parts for x in (part.own if own_voice else part.standard, pause)]
        return np.concatenate(pieces[:-1]) if pieces else pause

    @contextmanager
    def timed(self, step: str):
        start = time.perf_counter()
        yield
        self.seconds[step] = self.seconds.get(step, 0.0) + time.perf_counter() - start


class TransVoice:
    def __init__(
        self, source: Language, target: Language, folder: Path = FOLDER, adapter: Path | None = None
    ):
        self.source, self.target = source, target
        self.listener = Listener(source, folder, adapter)
        self.translator = Translator(folder / "nllb-int8")
        self.speaker = Speaker(target)

    def __call__(self, wave: np.ndarray, own_voice: bool = True) -> Result:
        """Translate a recording of any length. All speech that is made here carries the watermark."""
        result = Result()
        voice = self.speaker.converter.describe(audio.trim(wave))
        for part in audio.parts(wave):
            with result.timed("listening"):
                heard = self.listener.hear(part, TRANSCRIPTS)
            if not heard[0].text:
                continue
            with result.timed("translating"):
                found = guesses(self.translator, heard, self.source, self.target, TRANSLATIONS)
                translation = vote(found, **settings()["voting"])
            with result.timed("speaking"):
                standard, own = self.speaker.say(translation), None
            if own_voice:
                with result.timed("changing the voice"):
                    own = self.speaker.change_voice(standard, voice)
            result.parts.append(Part(heard[0].text, translation, standard, own))
        return result
