"""Step 3: does the voice survive the translation, and can the speech still be understood?

"Understood" is measured with a recogniser that writes down the synthetic speech.
"""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO

import numpy as np
import soundfile
import torch

from transvoice import audio, data, models, watermark
from transvoice.ctc import greedy
from transvoice.experiments.translating import elect, tune
from transvoice.languages import get
from transvoice.pipeline import Listener, Speaker
from transvoice.speaker import SpeakerEncoder

STRENGTHS = (0.0, 0.5, 1.0, 1.5)  # how far the voice is moved towards the speaker
SAMPLES = (2.0, 4.0, 8.0)  # seconds of the speaker's voice
DEV_CLIPS = 30


def load_judge() -> SpeakerEncoder:
    judge = SpeakerEncoder()
    path = models.file(models.SPEAKER_JUDGE, "embedding_model.ckpt")
    judge.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return judge.eval()


def _through_codec(wave: np.ndarray, **options: str) -> np.ndarray:
    buffer = BytesIO()
    soundfile.write(buffer, wave, audio.RATE, **options)
    buffer.seek(0)
    decoded, rate = soundfile.read(buffer, dtype="float32")
    return audio.resample(decoded, rate)


def _noise(wave: np.ndarray, decibels: float) -> np.ndarray:
    size = np.sqrt(np.mean(wave**2)) * 10 ** (-decibels / 20)
    return wave + np.random.default_rng(0).normal(0, size, len(wave)).astype(np.float32)


# What can happen to a recording on its way through the internet
TREATMENTS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "none": lambda wave: wave,
    "opus": lambda wave: _through_codec(wave, format="OGG", subtype="OPUS"),
    "mp3": lambda wave: _through_codec(wave, format="MP3"),
    "telephone": lambda wave: audio.resample(audio.resample(wave, 16_000, 8_000), 8_000, 16_000),
    "cut": lambda wave: wave[20_123:],
    "noise": lambda wave: _noise(wave, 20),
    "faster": lambda wave: audio.resample(wave, 102, 100),
}


class Laboratory:
    def __init__(self, source: str, target: str):
        self.source, self.target = get(source), get(target)
        self.speaker = Speaker(self.target)
        self.converter = self.speaker.converter
        self.judge = load_judge()
        self.listener = Listener(self.target)

    def examine(self, speech: np.ndarray) -> dict:
        """Whose voice is it, and what does a listener write down?"""
        emissions = self.listener.recogniser.emissions(speech)
        return {
            "voice": self.vector(speech),
            "greedy": greedy(emissions, self.listener.alphabet),
            "heard": self.listener.decode(emissions)[0].text,
        }

    def vector(self, wave: np.ndarray) -> list[float]:
        return [round(float(value), 4) for value in self.judge.embed(wave)]

    def voices(self, wave: np.ndarray) -> dict:
        """The voice as a whole, and as known from shorter samples."""
        samples = {n: wave[: int(n * audio.RATE)] for n in SAMPLES if len(wave) > n * audio.RATE}
        return {"all": self.converter.describe(wave)} | {
            n: self.converter.describe(sample) for n, sample in samples.items()
        }

    def dev(self, item: dict, wave: np.ndarray, words: str) -> dict:
        """One sentence in many variants, to choose the settings."""
        speech, voices = self.speaker.say(words), self.voices(wave)
        variants = {"synthetic": speech}
        for strength in STRENGTHS:
            variants[f"strength {strength}"] = self.converter.convert(speech, voices["all"], strength)
        variants["without the upper band"] = self.converter.convert(speech, voices["all"], full_band=False)
        for n in SAMPLES:
            if n in voices:
                variants[f"sample {n}"] = self.converter.convert(speech, voices[n])
        examined = {name: self.examine(variant) for name, variant in variants.items()}
        return {"sentence": item["sentence"], "said": words, "recording": self.vector(wave), **examined}

    def test(self, item: dict, wave: np.ndarray, words: str) -> dict:
        """One sentence as users get it."""
        speech = self.speaker.say(words)
        own = self.speaker.change_voice(speech, self.converter.describe(wave))
        middle = len(wave) // 2
        return {
            "sentence": item["sentence"],
            "gender": item["gender"],
            "said": words,
            "unspeakable": self.speaker.synthesiser.unspeakable(words),
            "seconds": [round(len(wave) / audio.RATE, 2), round(len(speech) / audio.RATE, 2)],
            "recording": self.vector(wave),
            "halves": [self.vector(half) for half in (wave[:middle], wave[middle:])],
            "synthetic": self.examine(speech),
            "own": self.examine(own),
            "mark": {
                name: round(watermark.find(treat(own)).evidence, 2) for name, treat in TREATMENTS.items()
            },
            "mark_in_recording": round(watermark.find(wave).evidence, 2),
        }


def run(source: str, target: str, translating: list[dict], limit: int | None = None) -> dict:
    """`translating` are the results of step 2 for all directions."""
    voting, _ = tune(translating, "several")
    (items,) = (r["clips"] for r in translating if (r["source"], r["target"]) == (source, target))
    laboratory = Laboratory(source, target)
    results = {}
    for split, examine in (("dev", laboratory.dev), ("test", laboratory.test)):
        chosen = items[split][: limit or (DEV_CLIPS if split == "dev" else None)]
        words = elect(chosen, "several", **voting)
        waves = data.recordings(laboratory.source, split, [item["file"] for item in chosen])
        results[split] = [
            examine(item, audio.trim(waves[item["file"]]), line)
            for item, line in zip(chosen, words, strict=True)
        ]
    return {"source": source, "target": target, "voting": voting, "clips": results}
