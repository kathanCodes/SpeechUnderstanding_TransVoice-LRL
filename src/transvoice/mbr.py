"""Choose the translation that agrees most with all others (minimum Bayes risk).

A cascade normally translates the best transcript and forgets how unsure the recogniser was. Here
several transcripts are translated. Each translation is a guess whose probability is that of its
transcript times that of the translation, and the winner is the one with the highest expected chrF++
against all guesses. A phrase that survives in most versions is kept; a recognition error that only
one of them contains is voted out.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from transvoice.metrics import pairwise_chrf


def posterior(scores: Sequence[float], temperature: float = 1.0) -> np.ndarray:
    """Probabilities from log-scores. A higher temperature makes them more equal."""
    scores = np.asarray(scores, float) / temperature
    p = np.exp(scores - scores.max())
    return p / p.sum()


def expected_utility(translations: Sequence[str], probabilities: Sequence[float]) -> np.ndarray:
    return pairwise_chrf(translations) @ np.asarray(probabilities, float)


def choose(translations: Sequence[str], probabilities: Sequence[float]) -> int:
    """The position of the winner."""
    return int(np.argmax(expected_utility(translations, probabilities)))
