"""From letter probabilities at every time step to texts.

The recogniser gives one row of log-probabilities for every 20 ms: column 0 is the blank ("no new
letter"), the others are the letters of the alphabet. Many paths through this table spell the same text.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf, log

import numpy as np

from transvoice.lm import EDGE, CharacterLM

BLANK = 0


@dataclass(frozen=True)
class Hypothesis:
    text: str
    acoustic: float  # log-probability given the recording, summed over all paths
    language: float  # log-probability in the language model
    score: float  # what the search maximises


def greedy(emissions: np.ndarray, alphabet: str) -> str:
    """The text of the single best path. Fast, but it can miss the most probable text."""
    path = emissions.argmax(axis=1)
    changes = np.append(True, path[1:] != path[:-1])
    return " ".join("".join(alphabet[i - 1] for i in path[changes & (path != BLANK)]).split())


class _Prefixes:
    """The beginnings of texts as a tree: every node adds one letter to its parent."""

    def __init__(self, lm: CharacterLM | None, lm_weight: float, bonus: float):
        self.lm, self.lm_weight, self.bonus = lm, lm_weight, bonus
        self.parent, self.letter, self.context = [-1], [BLANK], [EDGE]
        self.language, self.prior = [0.0], [0.0]
        self.children: list[dict[int, int]] = [{}]

    def child(self, node: int, letter: int) -> int:
        found = self.children[node].get(letter)
        if found is not None:
            return found
        language, context = self.language[node], EDGE
        if self.lm is not None:
            language += float(self.lm.log_probabilities(self.context[node])[letter])
            context = self.lm.extend(self.context[node], letter)
        new = self.children[node][letter] = len(self.parent)
        self.parent.append(node)
        self.letter.append(letter)
        self.context.append(context)
        self.prior.append(self.prior[node] + self.lm_weight * (language - self.language[node]) + self.bonus)
        self.language.append(language)
        self.children.append({})
        return new

    def text(self, node: int, alphabet: str) -> str:
        letters = []
        while node:
            letters.append(alphabet[self.letter[node] - 1])
            node = self.parent[node]
        return " ".join("".join(reversed(letters)).split())


def beam_search(
    emissions: np.ndarray,
    alphabet: str,
    lm: CharacterLM | None = None,
    lm_weight: float = 0.0,
    bonus: float = 0.0,
    beam: int = 64,
    best: int = 1,
    smallest: float = 1e-4,
) -> list[Hypothesis]:
    """The best texts under log P(text | audio) + lm_weight · log P(text) + bonus · number of letters.

    Keeps the `beam` most promising beginnings at every step, and adds up all paths that lead to the
    same one. The bonus makes up for the language model, which prefers short texts. Letters with a
    probability below `smallest` are not tried.
    """
    tree = _Prefixes(lm, lm_weight, bonus)
    last, prior = tree.letter, tree.prior
    # For every beginning: the probability of the paths that end in a blank, and of those that end in
    # its last letter. Both are scaled up at every step, or they would become too small for a float.
    beams = {0: (1.0, 0.0)}
    scale = 0.0
    for row in np.exp(emissions.astype(np.float64)):
        candidates = (np.flatnonzero(row[1:] >= smallest) + 1).tolist()
        row = row.tolist()
        reached: dict[int, tuple[float, float]] = {}
        for node, (with_blank, with_letter) in beams.items():
            total = with_blank + with_letter
            blank, letter = reached.get(node, (0.0, 0.0))
            reached[node] = (blank + total * row[BLANK], letter + with_letter * row[last[node]])
            for c in candidates:
                # The same letter twice needs a blank in between. Without one it is a single letter.
                p = (with_blank if c == last[node] else total) * row[c]
                if p > 0.0:
                    child = tree.child(node, c)
                    blank, letter = reached.get(child, (0.0, 0.0))
                    reached[child] = (blank, letter + p)
        if len(reached) > beam:
            ranked = sorted(reached, key=lambda n: log(sum(reached[n]) or 1e-300) + prior[n], reverse=True)
            reached = {node: reached[node] for node in ranked[:beam]}
        largest = max(map(max, reached.values()))
        scale += log(largest)
        beams = {node: (blank / largest, letter / largest) for node, (blank, letter) in reached.items()}

    found = []
    for node, paths in beams.items():
        acoustic = log(sum(paths)) + scale if sum(paths) else -inf
        end = float(lm.log_probabilities(tree.context[node])[EDGE]) if lm is not None else 0.0
        found.append((acoustic + prior[node] + lm_weight * end, acoustic, tree.language[node] + end, node))
    texts: dict[str, Hypothesis] = {}
    for score, acoustic, language, node in sorted(found, reverse=True):
        text = tree.text(node, alphabet)
        texts.setdefault(text, Hypothesis(text, acoustic, language, score))
        if len(texts) == best:
            break
    return list(texts.values())
