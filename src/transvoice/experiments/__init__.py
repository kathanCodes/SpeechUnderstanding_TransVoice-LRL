"""The measurements behind the report.

Each step reads the results of the steps before it from the folder `runs` and adds its own:
listening → translating → speaking, and comparing with a model that does the first two in one go.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from transvoice import data, metrics, text
from transvoice.languages import DIRECTIONS, Language, get

SPLITS = ("dev", "test")  # settings are chosen on "dev", results come from "test"


def evaluated() -> list[Language]:
    return [get(code) for code in dict.fromkeys(code for direction in DIRECTIONS for code in direction)]


def clips(language: Language, split: str, limit: int | None = None) -> list[data.Clip]:
    """One recording of each sentence that exists in all evaluated languages."""
    return data.parallel(evaluated(), split)[language.code][:limit]


def as_said(written: str, language: Language) -> str:
    """The form in which texts are compared. Numbers are words, because that is what was said."""
    return text.comparable(text.spoken(written, language))


def errors(
    references: Sequence[str], found: Sequence[str], language: Language, words: bool = False
) -> np.ndarray:
    return metrics.error_counts(
        [as_said(r, language) for r in references], [as_said(f, language) for f in found], words
    )


def similarity(references: Sequence[str], found: Sequence[str], language: Language) -> np.ndarray:
    return metrics.chrf_counts(
        [as_said(r, language) for r in references], [as_said(f, language) for f in found]
    )
