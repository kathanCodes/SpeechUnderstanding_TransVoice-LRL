from collections import defaultdict
from itertools import groupby, product

import numpy as np
import pytest

from transvoice.ctc import beam_search, greedy
from transvoice.lm import CharacterLM

ALPHABET = "ab "


def random_emissions(steps, seed):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.full(len(ALPHABET) + 1, 0.6), size=steps)
    return np.log(p)


def all_texts(emissions):
    """The probability of every possible text, by trying all paths."""
    totals = defaultdict(float)
    steps, letters = emissions.shape
    for path in product(range(letters), repeat=steps):
        text = "".join(ALPHABET[i - 1] for i, _ in groupby(path) if i)
        totals[text] += np.exp(sum(emissions[t, i] for t, i in enumerate(path)))
    return totals


@pytest.mark.parametrize("seed", range(6))
def test_a_wide_beam_finds_the_exact_probabilities(seed):
    emissions = random_emissions(6, seed)
    exact = defaultdict(float)
    for text, p in all_texts(emissions).items():
        if text == " ".join(text.split()):
            exact[text] = p
    found = beam_search(emissions, ALPHABET, beam=10_000, best=10_000, smallest=0)
    found = {h.text: np.exp(h.acoustic) for h in found}
    top = sorted(exact, key=exact.get, reverse=True)[:5]
    for text in top:
        # A text that also comes up with extra spaces is reported with the better of the two
        assert found[text] >= exact[text] * (1 - 1e-9)


@pytest.mark.parametrize("seed", range(6))
def test_the_language_model_and_the_bonus_are_part_of_the_score(seed):
    lm = CharacterLM.train(["ab", "abab a", "b ab"] * 3, ALPHABET, 3)
    emissions = random_emissions(6, seed)

    def score(text, p):
        language, context = 0.0, lm.context()
        for symbol in [*(lm.symbol[c] for c in text), 0]:
            language += lm.log_probabilities(context)[symbol]
            context = lm.extend(context, symbol)
        return np.log(p) + 0.7 * language + 0.4 * len(text)

    exact = {text: score(text, p) for text, p in all_texts(emissions).items()}
    winner = max(exact, key=exact.get)
    best = beam_search(emissions, ALPHABET, lm, 0.7, 0.4, beam=10_000, smallest=0)[0]
    assert best.score == pytest.approx(exact[winner], rel=1e-6)
    assert best.text == " ".join(winner.split())


def test_the_best_text_can_differ_from_the_best_path():
    # Both steps: blank 0.4, a 0.35, b 0.25. The best path is two blanks (0.16), but three paths spell "a".
    emissions = np.log(np.array([[0.4, 0.35, 0.25, 1e-12]] * 2))
    assert greedy(emissions, ALPHABET) == ""
    best = beam_search(emissions, ALPHABET)[0]
    assert best.text == "a"
    assert np.exp(best.acoustic) == pytest.approx(0.35**2 + 2 * 0.4 * 0.35)


def test_a_double_letter_needs_a_blank_in_between():
    a = [0.02, 0.96, 0.01, 0.01]
    blank = [0.97, 0.01, 0.01, 0.01]
    assert greedy(np.log([a, a]), ALPHABET) == "a"
    assert greedy(np.log([a, blank, a]), ALPHABET) == "aa"
    assert beam_search(np.log([a, blank, a]), ALPHABET)[0].text == "aa"


def test_long_recordings_do_not_underflow():
    emissions = random_emissions(3000, 0)
    best = beam_search(emissions, ALPHABET, beam=8)[0]
    assert np.isfinite(best.score)
    assert best.acoustic < -700  # smaller than the smallest float, if it were not a logarithm


def test_the_hypotheses_are_different_and_sorted():
    found = beam_search(random_emissions(20, 3), ALPHABET, best=8)
    assert len({h.text for h in found}) == 8
    assert [h.score for h in found] == sorted((h.score for h in found), reverse=True)
