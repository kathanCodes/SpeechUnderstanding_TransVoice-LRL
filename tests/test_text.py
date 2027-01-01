import pytest

from transvoice import text
from transvoice.languages import LANGUAGES, get


def test_texts_that_differ_only_in_punctuation_and_digits_become_equal():
    assert text.comparable("আমি  ২০ টা, ভাত খালোঁ৷") == text.comparable("আমি 20 টা ভাত খালোঁ।") == "আমি 20 টা ভাত খালোঁ"


def test_the_apostrophe_inside_assamese_words_leaves_no_gap():
    assert text.comparable("হ'ল") == text.comparable("হ’ল") == "হল"


def test_both_spellings_of_a_letter_with_a_dot_are_the_same():
    assert text.clean("\u09df") == text.clean("\u09af\u09bc")  # one sign, or a letter and a dot


def test_numbers_are_written_as_words():
    assert text.spoken("1945 চনত", get("asm")) == "এক হাজাৰ নশ পঁঞ্চল্লিশ চনত"
    assert text.spoken("१५ दिन", get("hin")) == "पंद्रह दिन"
    assert text.spoken("2.5", get("hin")) == "दो दशमलव पाँच"
    assert text.spoken("1,00,000", get("hin")) == text.spoken("100000", get("hin"))


def test_numbers_that_nobody_reads_as_a_whole_are_read_digit_by_digit():
    assert text.spoken("007", get("hin")) == "शून्य शून्य सात"
    assert len(text.spoken("9876543210", get("hin")).split()) == 10


def test_signs_and_abbreviations_are_written_as_words():
    assert text.spoken("$100", get("hin")) == "एक सौ डॉलर"
    assert text.spoken("10%", get("ory")) == "ଦଶ ପ୍ରତିଶତ"
    assert text.spoken("GPS", get("hin")) == "जी पी एस"


@pytest.mark.parametrize("language", LANGUAGES.values(), ids=LANGUAGES)
def test_no_digit_is_left_in_any_language(language):
    for number in [*range(101), 1999, 2026, 123_456, 98_765_432]:
        words = text.spoken(f"{number}", language)
        assert words
        assert not any(c.isdigit() for c in words)


def test_sentences_end_at_a_danda_but_not_inside_a_number():
    assert text.sentences("পানী খাওঁ। ভাত খাওঁ৷ 2.5 লিটাৰ") == ["পানী খাওঁ।", "ভাত খাওঁ।", "2.5 লিটাৰ"]


def test_languages_are_found_by_name_and_code():
    assert get("Assamese") is get("asm")
    with pytest.raises(ValueError, match="Known are"):
        get("klingon")
