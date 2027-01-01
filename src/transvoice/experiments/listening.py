"""Step 1: how much does the recogniser mishear, and how much does a language model help?"""

from __future__ import annotations

import time
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import numpy as np

from transvoice import data, text
from transvoice.audio import RATE
from transvoice.ctc import greedy
from transvoice.experiments import SPLITS, clips, errors
from transvoice.experiments.decoding import decode
from transvoice.languages import Language
from transvoice.lm import CharacterLM
from transvoice.metrics import error_rate
from transvoice.pipeline import FOLDER, TRANSCRIPTS
from transvoice.recogniser import Recogniser

WEIGHTS, BONUSES = (0.3, 0.5, 0.7, 0.9, 1.2, 1.5), (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
TEXT_SIZES = (100_000, 1_000_000, 10_000_000)  # letters
ORDERS = (2, 3, 4, 5, 6, 7)


def run(language: Language, limit: int | None = None, jobs: int = 4, adapter: Path | None = None) -> dict:
    recogniser = Recogniser(language, adapter)
    alphabet = recogniser.alphabet
    chosen = {split: clips(language, split, limit) for split in SPLITS}
    heard, took, lasted = {}, 0.0, 0.0
    for split, items in chosen.items():
        waves = data.recordings(language, split, [clip.file for clip in items])
        start = time.perf_counter()
        heard[split] = [recogniser.emissions(waves[clip.file]) for clip in items]
        took += time.perf_counter() - start
        lasted += sum(len(wave) for wave in waves.values()) / RATE
    del recogniser

    sentences = data.encyclopedia(language)
    lm = CharacterLM.train(sentences, alphabet)
    lm.save(FOLDER / f"lm-{language.code}.npz")
    written = {split: [clip.written for clip in items] for split, items in chosen.items()}

    def dev_errors(model: CharacterLM, settings: Sequence[dict]) -> list[float]:
        found = decode(heard["dev"], alphabet, model, settings, jobs)
        texts = ([h[0].text for h in each] for each in found)
        return [error_rate(errors(written["dev"], each, language)) for each in texts]

    settings = [{"lm_weight": weight, "bonus": bonus} for weight, bonus in product(WEIGHTS, BONUSES)]
    tried = dev_errors(lm, settings)
    tuned = settings[int(np.argmin(tried))]

    def less_text(letters: int) -> dict:
        """How good is the language model if there is less text to learn from?"""
        part = CharacterLM.train(mixed[: int(np.searchsorted(sizes, letters)) + 1], alphabet)
        bits = part.bits_per_letter(dev_text)
        return {"letters": letters, "bits": bits, "letter_errors": dev_errors(part, [tuned])[0]}

    dev_text = readable(written["dev"], alphabet)
    mixed = [sentences[i] for i in np.random.default_rng(0).permutation(len(sentences))]
    sizes = np.cumsum([len(sentence) for sentence in mixed])
    known = set(sentences)
    return {
        "language": language.code,
        "tuned": tuned,
        "tried": [{**s, "letter_errors": e} for s, e in zip(settings, tried, strict=True)],
        "text": [less_text(n) for n in (*(n for n in TEXT_SIZES if n < sizes[-1]), int(sizes[-1]))],
        "orders": [
            {"order": n, "bits": CharacterLM.train(sentences, alphabet, n).bits_per_letter(dev_text)}
            for n in ORDERS
        ],
        "sentences_in_encyclopedia": sum(text.comparable(t) in known for t in written["test"]),
        "seconds_per_second": took / lasted,
        "clips": {
            split: _transcripts(chosen[split], heard[split], alphabet, lm, tuned, jobs) for split in SPLITS
        },
    }


def _transcripts(
    items: list[data.Clip],
    heard: list[np.ndarray],
    alphabet: str,
    lm: CharacterLM,
    tuned: dict,
    jobs: int,
) -> list[dict]:
    (plain,) = decode(heard, alphabet, None, [{}], jobs)
    (with_lm,) = decode(heard, alphabet, lm, [{**tuned, "best": TRANSCRIPTS}], jobs)
    return [
        {
            **vars(clip),
            "greedy": greedy(emissions, alphabet),
            "search": a[0].text,
            "heard": [[h.text, round(h.score, 3)] for h in b],
        }
        for clip, emissions, a, b in zip(items, heard, plain, with_lm, strict=True)
    ]


def readable(written: Sequence[str], alphabet: str) -> list[str]:
    """Without the letters that the recogniser can't write."""
    return ["".join(c if c in alphabet else " " for c in text.comparable(line)) for line in written]
