from collections import Counter, defaultdict

import numpy as np
import pytest

from transvoice.lm import CharacterLM

ALPHABET = "abcd "
LINES = [
    "abba",
    "ab cab",
    "dab a cab",
    "bad cab",
    "a",
    "abbad",
    "cabba d",
    "dad",
    "abacab",
    "a bad dab",
] * 2 + ["ccc"]


def textbook(lines, order, discounts):
    """Modified Kneser-Ney with dictionaries, straight from the formulas. None is the edge."""
    grams = [Counter() for _ in range(order)]
    for line in lines:
        padded = [None] * (order - 1) + list(line) + [None]
        for i in range(order - 1, len(padded)):
            for k in range(order):
                grams[k][tuple(padded[i - k : i + 1])] += 1
    left = [defaultdict(set) for _ in range(order)]
    for k in range(1, order):
        for gram in grams[k]:
            left[k - 1][gram[1:]].add(gram[0])
    count = [
        {g: (c if k == order - 1 or (k and g[0] is None) else len(left[k][g])) for g, c in grams[k].items()}
        for k in range(order)
    ]
    symbols = [None, *ALPHABET]

    def probability(symbol, history):
        k = len(history)
        lower = probability(symbol, history[1:]) if k else 1 / len(symbols)
        after = {s: count[k][(*history, s)] for s in symbols if (*history, s) in count[k]}
        if not after:
            return lower
        total = sum(after.values())
        taken = sum(discounts[k][min(c, 3)] for c in after.values())
        own = after.get(symbol, 0)
        return (own - discounts[k][min(own, 3)]) / total + taken / total * lower

    return symbols, probability


@pytest.mark.parametrize("order", [1, 2, 3, 5])
def test_it_equals_the_textbook_formula(order):
    model = CharacterLM.train(LINES, ALPHABET, order)
    symbols, probability = textbook(LINES, order, model.discounts)
    for text in ["", "a", "ab", "cab", "dd", "bad ca", "ddddd"]:
        history = tuple(([None] * order + list(text))[-(order - 1) :]) if order > 1 else ()
        expected = [probability(symbol, history) for symbol in symbols]
        np.testing.assert_allclose(np.exp(model.log_probabilities(model.context(text))), expected, rtol=1e-5)


def test_the_probabilities_of_all_letters_add_up_to_one():
    model = CharacterLM.train(LINES, ALPHABET, 4)
    rng = np.random.default_rng(0)
    for _ in range(50):
        text = "".join(rng.choice(list(ALPHABET), rng.integers(0, 8)))
        assert np.exp(model.log_probabilities(model.context(text))).sum() == pytest.approx(1, abs=1e-5)


def test_longer_contexts_predict_text_of_the_same_kind_better():
    rng = np.random.default_rng(1)
    words = ["abba", "cab", "dad", "bad", "daccab"]
    lines = [" ".join(rng.choice(words, 6)) for _ in range(300)]
    bits = [CharacterLM.train(lines[:250], ALPHABET, n).bits_per_letter(lines[250:]) for n in (1, 2, 4)]
    assert bits[0] > bits[1] > bits[2]
    assert bits[0] < np.log2(6)


def test_letters_outside_the_alphabet_are_read_as_spaces():
    with_sign = CharacterLM.train(["ab!cd"], ALPHABET, 3)
    with_space = CharacterLM.train(["ab cd"], ALPHABET, 3)
    for a, b in zip(with_sign.grams, with_space.grams, strict=True):
        np.testing.assert_array_equal(a, b)


def test_a_saved_model_is_the_same(tmp_path):
    model = CharacterLM.train(LINES, ALPHABET, 4)
    model.save(tmp_path / "lm.npz")
    loaded = CharacterLM.load(tmp_path / "lm.npz")
    context = model.context("ca")
    np.testing.assert_array_equal(model.log_probabilities(context), loaded.log_probabilities(context))


def test_an_order_that_does_not_fit_into_an_integer_is_refused():
    with pytest.raises(ValueError, match="lower order"):
        CharacterLM.train(LINES, ALPHABET, 40)
