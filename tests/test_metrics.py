import jiwer
import numpy as np
import pytest
from sacrebleu.metrics import CHRF

from transvoice import mbr, metrics

REFERENCES = [
    "আমি ভাত খাওঁ।",
    "এই সময়ছোৱাৰ আটাইতকৈ পৰিচিত, হান আৰু জিন ৰাজবংশ।",
    "ଦକ୍ଷିଣ ଆଫ୍ରିକାର କିଛି ଜାତୀୟ ଉଦ୍ୟାନ।",
    "यह एक अच्छा दिन है।",
    "ok",
]
HYPOTHESES = [
    "আমি ভাত খাম।",
    "সেই সময়ৰ পৰিচিত হান আৰু জিন বংশ।",
    "ଦକ୍ଷିଣ ଆଫ୍ରିକାରେ କିଛି ଉଦ୍ୟାନ",
    "यह अच्छा दिन था।",
    "no way",
]


def test_error_rates_equal_jiwer():
    letters = metrics.error_rate(metrics.error_counts(REFERENCES, HYPOTHESES))
    words = metrics.error_rate(metrics.error_counts(REFERENCES, HYPOTHESES, words=True))
    assert letters == pytest.approx(100 * jiwer.cer(REFERENCES, HYPOTHESES))
    assert words == pytest.approx(100 * jiwer.wer(REFERENCES, HYPOTHESES))


def test_the_edit_distance_of_random_strings_equals_jiwer():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b = ("".join(rng.choice(list("abc"), rng.integers(1, 15))) for _ in range(2))
        assert metrics.edit_distance(a, b) == round(jiwer.cer(b, a) * len(b))
    assert metrics.edit_distance("", "abc") == metrics.edit_distance("abc", "") == 3


def test_chrf_equals_sacrebleu():
    official = CHRF(word_order=2)
    counts = metrics.chrf_counts(REFERENCES, HYPOTHESES)
    assert metrics.chrf(counts) == pytest.approx(official.corpus_score(HYPOTHESES, [REFERENCES]).score)
    for i, (hypothesis, reference) in enumerate(zip(HYPOTHESES, REFERENCES, strict=True)):
        expected = official.sentence_score(hypothesis, [reference]).score
        assert metrics.chrf(counts[i : i + 1]) == pytest.approx(expected)


def test_pairwise_chrf_equals_the_single_scores():
    table = metrics.pairwise_chrf(HYPOTHESES)
    for i, a in enumerate(HYPOTHESES):
        for j, b in enumerate(HYPOTHESES):
            assert table[i, j] == pytest.approx(metrics.chrf(metrics.chrf_counts([b], [a])))


def test_the_bootstrap_gives_all_systems_the_same_sentences():
    counts = metrics.error_counts(REFERENCES, HYPOTHESES)
    worse = counts + np.array([1, 0])
    values = metrics.bootstrap(metrics.error_rate, [counts, worse], repeats=200)
    assert np.all(values[:, 1] > values[:, 0])
    low, high = metrics.interval(values[:, 0])
    assert low < metrics.error_rate(counts) < high


def test_the_translation_that_agrees_with_the_others_wins():
    translations = [
        "the cat sat on the mat",
        "a cat sat on the mat",
        "the cat sat on a mat",
        "the hat is black",
    ]
    assert mbr.choose(translations, [0.2, 0.2, 0.2, 0.4]) == 0
    assert mbr.choose(translations, [0.01, 0.01, 0.01, 0.97]) == 3


def test_a_higher_temperature_makes_the_probabilities_more_equal():
    sharp, flat = mbr.posterior([0, -5]), mbr.posterior([0, -5], temperature=10)
    assert sharp[0] > flat[0] > 0.5
    assert sharp.sum() == pytest.approx(1)
