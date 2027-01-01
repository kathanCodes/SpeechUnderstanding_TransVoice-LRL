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
from transvoice.experiments import SPLITS
from transvoice.experiments.translating import elect, tune
from transvoice.languages import get
from transvoice.pipeline import Listener, load_converter
from transvoice.speaker import SpeakerEncoder
from transvoice.synthesiser import Synthesiser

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
        self.synthesiser = Synthesiser(self.target)
        self.converter = load_converter()
        self.judge = load_judge()
        self.listener = Listener(self.target)

    def examine(self, speech: np.ndarray, speaker: np.ndarray) -> dict:
        """How much does it sound like the speaker, and what does a listener write down?"""
        emissions = self.listener.recogniser.emissions(speech)
        return {
            "similarity": round(float(self.judge.embed(speech) @ speaker), 4),
            "greedy": greedy(emissions, self.listener.alphabet),
            "heard": self.listener.decode(emissions)[0].text,
        }

    def voices(self, wave: np.ndarray) -> dict:
        """The voice as a whole, and as known from shorter samples."""
        samples = {n: wave[: int(n * audio.RATE)] for n in SAMPLES if len(wave) > n * audio.RATE}
        return {"all": self.converter.describe(wave)} | {
            n: self.converter.describe(sample) for n, sample in samples.items()
        }

    def dev(self, item: dict, wave: np.ndarray, words: str) -> dict:
        """One sentence in many variants, to choose the settings."""
        speaker, speech, voices = self.judge.embed(wave), self.synthesiser.speak(words), self.voices(wave)
        variants = {"synthetic": speech}
        for strength in STRENGTHS:
            variants[f"strength {strength}"] = self.converter.convert(speech, voices["all"], strength)
        variants["without the upper band"] = self.converter.convert(speech, voices["all"], full_band=False)
        for n in SAMPLES:
            if n in voices:
                variants[f"sample {n}"] = self.converter.convert(speech, voices[n])
        examined = {name: self.examine(variant, speaker) for name, variant in variants.items()}
        return {"sentence": item["sentence"], "said": words, **examined}

    def test(self, item: dict, wave: np.ndarray, other: np.ndarray | None, words: str) -> dict:
        """One sentence as users get it, with everything that it is compared with."""
        speaker, speech = self.judge.embed(wave), self.synthesiser.speak(words)
        own = watermark.mark(self.converter.convert(speech, self.converter.describe(wave)))
        middle = len(wave) // 2
        halves = [self.judge.embed(half) for half in (wave[:middle], wave[middle:])]
        return {
            "sentence": item["sentence"],
            "said": words,
            "unspeakable": self.synthesiser.unspeakable(words),
            "seconds": [round(len(wave) / audio.RATE, 2), round(len(speech) / audio.RATE, 2)],
            "synthetic": self.examine(speech, speaker),
            "own": self.examine(own, speaker),
            "same_speaker": round(float(halves[0] @ halves[1]), 4),
            "other_speaker": None if other is None else round(float(self.judge.embed(other) @ speaker), 4),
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
    for split in SPLITS:
        chosen = items[split][: limit or (DEV_CLIPS if split == "dev" else None)]
        words = elect(chosen, "several", **voting)
        everyone = data.clips(laboratory.source, split)
        mine = {clip.file: clip for clip in everyone}
        others = {item["file"]: data.other_reader(mine[item["file"]], everyone) for item in chosen}
        files = [*others, *(other.file for other in others.values() if other)]
        waves = {
            name: audio.trim(wave) for name, wave in data.recordings(laboratory.source, split, files).items()
        }
        results[split] = []
        for item, line in zip(chosen, words, strict=True):
            wave, other = waves[item["file"]], others[item["file"]]
            if split == "dev":
                results[split].append(laboratory.dev(item, wave, line))
            else:
                second = waves[other.file] if other else None
                results[split].append(laboratory.test(item, wave, second, line))
    return {"source": source, "target": target, "voting": voting, "clips": results}
