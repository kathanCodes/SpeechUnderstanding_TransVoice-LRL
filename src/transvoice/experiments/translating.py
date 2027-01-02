"""Step 2: how much meaning do the recognition errors cost, and can a vote win some of it back?"""

from __future__ import annotations

from itertools import product

import numpy as np

from transvoice import text
from transvoice.experiments import SPLITS, similarity
from transvoice.languages import Language, get
from transvoice.metrics import chrf
from transvoice.pipeline import FOLDER, TRANSCRIPTS, TRANSLATIONS, Guess, vote
from transvoice.translator import Translator

GRID = {"transcripts": (0.5, 1.0, 2.0, 5.0, 10.0), "translations": (0.02, 0.05, 0.1, 0.2, 0.5)}


def run(source: Language, target: Language, listening: dict, references: dict[str, list[str]]) -> dict:
    """Translate what was heard. `references` are the translations made by people."""
    translator = Translator(FOLDER / "nllb-int8")
    clips = {
        split: [
            {**clip, "reference": reference}
            for clip, reference in zip(listening["clips"][split], references[split], strict=True)
        ]
        for split in SPLITS
    }
    for items in clips.values():
        _translate(items, translator, source, target)
    return {"source": source.code, "target": target.code, "clips": clips}


def _translate(items: list[dict], translator: Translator, source: Language, target: Language) -> None:
    def best_of(texts: list[str]) -> list[str]:
        return [versions[0][0] for versions in translator.translate(texts, source, target, TRANSLATIONS)]

    written = best_of([text.clean(item["written"]) for item in items])
    first = best_of([item["greedy"] for item in items])
    for item, a, b in zip(items, written, first, strict=True):
        item["translated"] = {"written": a, "greedy": b}
        # The same number of guesses: a few for each transcript, or all for the best transcript
        heard = [line for line, _ in item["heard"]]
        scores = [score for _, score in item["heard"]]
        many = translator.translate(heard, source, target, TRANSLATIONS, TRANSLATIONS)
        item["several"] = [
            [line, score, round(s, 4)] for score, each in zip(scores, many, strict=True) for line, s in each
        ]
        n = TRANSCRIPTS * TRANSLATIONS
        (one,) = translator.translate(heard[:1], source, target, n, n)
        item["single"] = [[line, scores[0], round(s, 4)] for line, s in one]


def elect(items: list[dict], kind: str, **temperatures: float) -> list[str]:
    return [vote([Guess(*guess) for guess in item[kind]], **temperatures) for item in items]


def tune(results: list[dict], kind: str) -> tuple[dict[str, float], list[dict]]:
    """The temperatures with the best average over all directions on the development recordings."""
    tried = []
    for values in product(*GRID.values()):
        options = dict(zip(GRID, values, strict=True))
        scores = []
        for result in results:
            items, target = result["clips"]["dev"], get(result["target"])
            found = elect(items, kind, **options)
            scores.append(chrf(similarity([item["reference"] for item in items], found, target)))
        tried.append({**options, "chrf": float(np.mean(scores))})
    best = max(tried, key=lambda row: row["chrf"])
    return {key: best[key] for key in GRID}, tried
