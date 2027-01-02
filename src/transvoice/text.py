"""Text in two forms: as it is compared, and as it is spoken."""

from __future__ import annotations

import re
import unicodedata

from indic_numtowords import num2words

from transvoice.languages import Language

# Signs that only look alike. Many Assamese writers end a sentence with a currency sign (U+09F7).
_LOOKALIKES = str.maketrans({"৷": "।", "॥": "।", "’": "'", "‘": "'", "ʼ": "'", "“": '"', "”": '"'})
_INVISIBLE = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad]")


def clean(text: str) -> str:
    """The same text with one spelling for everything that looks the same."""
    text = unicodedata.normalize("NFC", text).translate(_LOOKALIKES)
    return " ".join(_INVISIBLE.sub("", text).split())


def _plain_digits(text: str) -> str:
    return "".join(str(unicodedata.digit(c)) if c.isdigit() else c for c in text)


def comparable(text: str) -> str:
    """Only words: no punctuation, no capital letters, and the digits 0 to 9 for every script.

    The apostrophe is dropped without a gap, because it stands inside Assamese words (হ'ল).
    """
    text = _plain_digits(clean(text).lower().replace("'", ""))
    return " ".join("".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text).split())


def sentences(text: str) -> list[str]:
    """Split at the end of sentences, in any of the scripts. Dots inside numbers and abbreviations stay."""
    return [part for part in re.split(r"(?<=[।?!])\s+|(?<=\w{3}[.])\s+", clean(text)) if part]


# What stands for a sign when it is read aloud. Devanagari languages without an entry use the Hindi words.
_SIGNS = {
    "as": {".": "দশমিক", "%": "শতাংশ", "$": "ডলাৰ", "&": "আৰু"},
    "or": {".": "ଦଶମିକ", "%": "ପ୍ରତିଶତ", "$": "ଡଲାର", "&": "ଏବଂ"},
    "hi": {".": "दशमलव", "%": "प्रतिशत", "$": "डॉलर", "&": "और"},
}
# The names of the letters A to Z
_LETTERS = {
    "as": "এ বি চি ডি ই এফ জি এইচ আই জে কে এল এম এন অ' পি কিউ আৰ এছ টি ইউ ভি ডব্লিউ এক্স ৱাই জেড",
    "or": "ଏ ବି ସି ଡି ଇ ଏଫ୍ ଜି ଏଚ୍ ଆଇ ଜେ କେ ଏଲ୍ ଏମ୍ ଏନ୍ ଓ ପି କ୍ୟୁ ଆର୍ ଏସ୍ ଟି ୟୁ ଭି ଡବ୍ଲୁ ଏକ୍ସ ୱାଇ ଜେଡ୍",
    "hi": "ए बी सी डी ई एफ जी एच आई जे के एल एम एन ओ पी क्यू आर एस टी यू वी डब्ल्यू एक्स वाई ज़ेड",
}
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _say_number(number: str, language: str, signs: dict[str, str]) -> str:
    def digits(run: str) -> str:
        return " ".join(num2words(int(digit), lang=language) for digit in run)

    whole, _, decimals = number.partition(".")
    # Nobody reads a telephone number as one number, or the zeros in front of 007
    one_by_one = len(whole) > 9 or (len(whole) > 1 and whole[0] == "0")
    words = digits(whole) if one_by_one else num2words(int(whole), lang=language)
    return f"{words} {signs['.']} {digits(decimals)}" if decimals else words


def spoken(text: str, language: Language) -> str:
    """Write numbers, signs and abbreviations as words.

    The synthesisers know hardly any digits and no Latin letters. They skip them without a warning, so
    "in 1945" would be spoken as "in".
    """
    signs = _SIGNS.get(language.numbers, _SIGNS["hi"])
    letters = dict(
        zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", _LETTERS.get(language.numbers, _LETTERS["hi"]).split(), strict=True)
    )
    text = _plain_digits(clean(text))
    text = re.sub(r"(?<=\d),(?=\d)", "", text)  # 1,00,000
    text = re.sub(r"\$\s*(\d+(?:\.\d+)?)", r"\1 $", text)  # the currency is spoken after the number
    text = re.sub(r"\b[A-Z]{2,5}\b", lambda m: " ".join(letters[c] for c in m.group()), text)
    text = _NUMBER.sub(lambda m: f" {_say_number(m.group(), language.numbers, signs)} ", text)
    for sign in "%$&":
        text = text.replace(sign, f" {signs[sign]} ")
    return " ".join(text.split())
