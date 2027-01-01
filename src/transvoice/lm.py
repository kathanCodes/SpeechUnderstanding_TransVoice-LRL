"""A character language model: interpolated n-grams with modified Kneser-Ney smoothing, in NumPy.

It tells the recogniser which letters usually follow each other. Low-resource languages have little
text, and new words are formed all the time by joining endings. A model of letters can judge words it
has never seen, which a model of words cannot.

An n-gram is stored as one integer (a few bits per letter), so counting means sorting, and all
continuations of a context lie next to each other.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

EDGE = 0  # the symbol before the first and after the last letter of a sentence


class CharacterLM:
    def __init__(self, alphabet: str, order: int, grams: list[np.ndarray], counts: list[np.ndarray]):
        """`grams[k]` holds the distinct (k+1)-grams as sorted integers, `counts[k]` their counts."""
        self.alphabet, self.order = alphabet, order
        self.grams, self.counts = grams, counts
        self.symbol = {letter: number for number, letter in enumerate(alphabet, start=1)}
        self.size = len(alphabet) + 1
        self.bits = _bits(self.size)
        self.discounts = [_discounts(count) for count in counts]
        self._cache: dict[int, np.ndarray] = {}

    @classmethod
    def train(cls, lines: Iterable[str], alphabet: str, order: int = 7) -> CharacterLM:
        """Learn from sentences. Letters outside the alphabet count as spaces."""
        bits = _bits(len(alphabet) + 1)
        if order * bits > 62:
            raise ValueError("The n-grams do not fit into 64-bit integers. Use a lower order.")
        text = _encode(lines, alphabet, order).astype(np.int64)
        # The positions to predict: every letter, and the one edge that follows a last letter
        letter = text != EDGE
        position = np.flatnonzero(letter | np.append(False, letter[:-1]))
        gram = np.zeros(len(position), np.int64)
        grams, counts = [], []
        for k in range(order):
            gram |= text[position - k] << (bits * k)  # the letter that is predicted has the lowest bits
            unique, count = np.unique(gram, return_counts=True)
            grams.append(unique)
            counts.append(count)
        # Kneser-Ney: below the highest order, count in how many contexts a gram occurs, not how often.
        # A gram that starts at the edge has no context to its left, so it keeps its own count.
        for k in range(order - 1):
            shorter, contexts = np.unique(grams[k + 1] & ((1 << (bits * (k + 1))) - 1), return_counts=True)
            at_edge = (grams[k] >> (bits * k)) == EDGE if k else np.zeros(len(grams[k]), bool)
            new = counts[k].copy()
            new[np.searchsorted(grams[k], shorter)] = contexts
            counts[k] = np.where(at_edge, counts[k], new)
        return cls(alphabet, order, grams, [count.astype(np.float32) for count in counts])

    def context(self, text: str = "") -> int:
        """The integer for the letters before the next one. An empty text is the start of a sentence."""
        context = EDGE
        for letter in text:
            context = self.extend(context, self.symbol[letter])
        return context

    def extend(self, context: int, symbol: int) -> int:
        return ((context << self.bits) | symbol) & ((1 << (self.bits * (self.order - 1))) - 1)

    def log_probabilities(self, context: int) -> np.ndarray:
        """Natural logarithms for every symbol after this context. Entry 0 is the end of the sentence."""
        found = self._cache.get(context)
        if found is None:
            if len(self._cache) > 200_000:
                self._cache.clear()
            found = self._cache[context] = np.log(self._probabilities(context)).astype(np.float32)
        return found

    def _probabilities(self, context: int) -> np.ndarray:
        p = np.full(self.size, 1 / self.size)
        for k in range(self.order):
            grams, counts = self.grams[k], self.counts[k]
            first = (context & ((1 << (self.bits * k)) - 1)) << self.bits
            start, stop = np.searchsorted(grams, (first, first + self.size))
            if start == stop:
                break  # an unseen context says nothing, and neither do longer ones
            seen = counts[start:stop]
            discount = self.discounts[k][np.minimum(seen, 3).astype(int)]
            total = seen.sum()
            p = p * (discount.sum() / total)
            p[grams[start:stop] - first] += (seen - discount) / total
        return p

    def bits_per_letter(self, lines: Iterable[str]) -> float:
        """How surprised the model is by new text. Fewer bits are better."""
        surprise, letters = 0.0, 0
        for line in lines:
            context = self.context()
            for symbol in [*(self.symbol[letter] for letter in line), EDGE]:
                surprise -= self.log_probabilities(context)[symbol]
                context = self.extend(context, symbol)
                letters += 1
        return float(surprise / np.log(2) / letters)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"grams{k}": grams for k, grams in enumerate(self.grams)}
        arrays |= {f"counts{k}": counts for k, counts in enumerate(self.counts)}
        np.savez(path, alphabet=np.array(self.alphabet), order=self.order, **arrays)

    @classmethod
    def load(cls, path: Path) -> CharacterLM:
        with np.load(path) as file:
            order = int(file["order"])
            grams, counts = ([file[f"{name}{k}"] for k in range(order)] for name in ("grams", "counts"))
            return cls(str(file["alphabet"]), order, grams, counts)


def _bits(size: int) -> int:
    return int(size - 1).bit_length()


def _encode(lines: Iterable[str], alphabet: str, order: int) -> np.ndarray:
    """All sentences in one array of symbols, with enough edges between them for the longest context."""
    table = np.full(0x110000, alphabet.index(" ") + 1, np.uint8)
    for number, letter in enumerate(alphabet, start=1):
        table[ord(letter)] = number
    table[ord("\n")] = EDGE
    text = "\n" * (order - 1) + ("\n" * (order - 1)).join(line + "\n" for line in lines)
    return table[np.frombuffer(text.encode("utf-32-le"), np.uint32)]


def _discounts(counts: np.ndarray) -> np.ndarray:
    """What is taken from a count of 0, 1, 2, and 3 or more (Chen and Goodman, 1999)."""
    n1, n2, n3, n4 = (np.count_nonzero(counts == value) for value in (1, 2, 3, 4))
    if min(n1, n2, n3, n4) == 0:  # too few n-grams to estimate them
        return np.array([0, 0.5, 1.0, 1.5])
    y = n1 / (n1 + 2 * n2)
    found = np.array([0, 1 - 2 * y * n2 / n1, 2 - 3 * y * n3 / n2, 3 - 4 * y * n4 / n3])
    return np.clip(found, [0, 0.1, 0.1, 0.1], [0, 1, 2, 3])
