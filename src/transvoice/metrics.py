"""How many letters are wrong, and how close is a translation to the reference?

Every measure first counts for each sentence and then combines the counts. So a bootstrap only has to
add up the counts of the redrawn sentences.
"""

from __future__ import annotations

import string
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np

CHAR_ORDER, WORD_ORDER, BETA = 6, 2, 2.0


def edit_distance(a: Sequence, b: Sequence) -> int:
    """The fewest insertions, deletions and substitutions that turn `a` into `b`."""
    if not a or not b:
        return max(len(a), len(b))
    _, codes = np.unique([*a, *b], return_inverse=True)
    a, b = codes[: len(a)], codes[len(a) :]
    steps = np.arange(len(b) + 1)
    row = steps
    for symbol in a:
        new = np.append(row[0] + 1, np.minimum(row[1:] + 1, row[:-1] + (b != symbol)))
        row = np.minimum.accumulate(new - steps) + steps  # insertions, from left to right
    return int(row[-1])


def error_counts(references: Sequence[str], hypotheses: Sequence[str], words: bool = False) -> np.ndarray:
    """One row per sentence: the number of errors and the length of the reference."""
    unit = str.split if words else list
    pairs = [(unit(r), unit(h)) for r, h in zip(references, hypotheses, strict=True)]
    return np.array([(edit_distance(h, r), len(r)) for r, h in pairs], float)


def error_rate(counts: np.ndarray) -> float:
    """Wrong letters (or words) per 100 in the reference."""
    return float(100 * counts[:, 0].sum() / counts[:, 1].sum())


def _words(text: str) -> list[str]:
    """Like the original chrF++: one punctuation mark at the end or the start is a word of its own."""
    words = []
    for word in text.split():
        if len(word) > 1 and word[-1] in string.punctuation:
            words += [word[:-1], word[-1]]
        elif len(word) > 1 and word[0] in string.punctuation:
            words += [word[0], word[1:]]
        else:
            words.append(word)
    return words


def _ngrams(text: str) -> list[Counter]:
    """How often every sequence of 1 to 6 letters and of 1 to 2 words occurs."""
    lengths = [("".join(text.split()), n) for n in range(1, CHAR_ORDER + 1)]
    lengths += [(tuple(_words(text)), n) for n in range(1, WORD_ORDER + 1)]
    return [Counter(units[i : i + n] for i in range(len(units) - n + 1)) for units, n in lengths]


def chrf_counts(references: Sequence[str], hypotheses: Sequence[str]) -> np.ndarray:
    """For each sentence and sequence length: how many are in the hypothesis, in the reference, in both."""
    rows = []
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        pairs = zip(_ngrams(hypothesis), _ngrams(reference), strict=True)
        # A reference that is too short for a length says nothing about it
        rows.append([(h.total() if r else 0, r.total(), (h & r).total()) for h, r in pairs])
    return np.array(rows, float)


def chrf(counts: np.ndarray) -> float:
    """chrF++ from 0 to 100 (Popović, 2017): the overlap of short letter and word sequences.

    Letters suit languages with many endings better than whole words, as BLEU uses them.
    """
    return float(_f_score(counts.sum(axis=0)))


def _f_score(counts: np.ndarray) -> np.ndarray:
    """From counts of shape (..., lengths, 3). Lengths that one of the texts doesn't reach are left out."""
    hypothesis, reference, both = np.moveaxis(counts, -1, 0)
    usable = (hypothesis > 0) & (reference > 0)
    lengths = np.maximum(usable.sum(axis=-1), 1)
    precision = np.sum(np.where(usable, both / np.maximum(hypothesis, 1), 0), axis=-1) / lengths
    recall = np.sum(np.where(usable, both / np.maximum(reference, 1), 0), axis=-1) / lengths
    weight = BETA**2
    return 100 * (1 + weight) * precision * recall / np.maximum(weight * precision + recall, 1e-300)


def pairwise_chrf(texts: Sequence[str]) -> np.ndarray:
    """chrF++ of every text (row) measured against every text (column)."""
    grams = [_ngrams(text) for text in texts]
    counts = np.zeros((len(texts), len(texts), CHAR_ORDER + WORD_ORDER, 3))
    for n in range(CHAR_ORDER + WORD_ORDER):
        number = {gram: i for i, gram in enumerate(set().union(*(g[n] for g in grams)))}
        table = np.zeros((len(texts), len(number)), np.int32)
        for row, text in zip(table, grams, strict=True):
            row[[number[gram] for gram in text[n]]] = list(text[n].values())
        totals = table.sum(axis=1)
        counts[:, :, n, 0], counts[:, :, n, 1] = totals[:, None] * (totals > 0), totals
        counts[:, :, n, 2] = np.minimum(table[:, None], table[None]).sum(axis=-1)
    return _f_score(counts)


def interval(values: Sequence[float]) -> tuple[float, float]:
    """The middle 95 % of bootstrap values."""
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def bootstrap(
    measure: Callable[[np.ndarray], float], counts: Sequence[np.ndarray], repeats: int = 1000, seed: int = 0
) -> np.ndarray:
    """Values of a measure for several systems on redrawn sentences: one row per repeat.

    All systems get the same sentences, so the difference of two columns shows what is due to the systems.
    """
    rng = np.random.default_rng(seed)
    n = len(counts[0])
    draws = (rng.integers(n, size=n) for _ in range(repeats))
    return np.array([[measure(system[draw]) for system in counts] for draw in draws])
