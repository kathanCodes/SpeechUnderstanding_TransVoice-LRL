"""The languages, and the name that each model and dataset uses for them."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    code: str  # ISO 639-3: the name used in this project, by the recogniser and by the synthesiser
    name: str
    nllb: str  # the translation model's name for the language and its script
    numbers: str  # the language whose number words are used
    fleurs: str | None = None  # folder of the test recordings
    wikipedia: str | None = None  # edition that the language model learns from


LANGUAGES = {
    language.code: language
    for language in (
        Language("asm", "Assamese", "asm_Beng", "as", fleurs="as_in", wikipedia="as"),
        Language("ory", "Odia", "ory_Orya", "or", fleurs="or_in", wikipedia="or"),
        Language("hin", "Hindi", "hin_Deva", "hi", fleurs="hi_in", wikipedia="hi"),
        # These four work too, but there are no parallel recordings to measure how well.
        Language("mai", "Maithili", "mai_Deva", "mai", wikipedia="mai"),
        Language("awa", "Awadhi", "awa_Deva", "hi", wikipedia="awa"),
        Language("hne", "Chhattisgarhi", "hne_Deva", "hi"),
        Language("mag", "Magahi", "mag_Deva", "hi"),
    )
}

# The evaluated directions: from a low-resource language into Hindi, and back.
DIRECTIONS = (("asm", "hin"), ("ory", "hin"), ("hin", "asm"), ("hin", "ory"))


def get(code: str) -> Language:
    """Accepts the code or the English name."""
    for language in LANGUAGES.values():
        if code.lower() in (language.code, language.name.lower()):
            return language
    known = ", ".join(f"{language.code} ({language.name})" for language in LANGUAGES.values())
    raise ValueError(f"Unknown language {code!r}. Known are: {known}.")
