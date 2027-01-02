"""Writes the result tables into the documents, so that their numbers always are those of the experiments."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from pathlib import Path

from transvoice.experiments.speaking import TREATMENTS
from transvoice.languages import get


def _number(value: Sequence[float] | float, digits: int = 1, sign: bool = False) -> str:
    """A value, with its 95 % interval if there is one."""
    values = [value] if isinstance(value, (int, float)) else value
    middle, *ends = [f"{number:{'+' if sign else ''}.{digits}f}".replace("-", "−") for number in values]
    return f"{middle} ({(' to ' if sign else '–').join(ends)})" if ends else middle


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [header, ["---", *["---:"] * (len(header) - 1)], *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def _bold(row: list[str]) -> list[str]:
    return [f"**{cell}**" for cell in row]


def direction(name: str) -> str:
    """From "asm-hin" to "Assamese → Hindi"."""
    return " → ".join(get(code).name for code in name.split("-"))


def listening(metrics: dict) -> str:
    rows = []
    for name, label in {
        "greedy": "Recogniser alone",
        "search": "… with beam search",
        "language_model": "… and language model",
    }.items():
        found = metrics["listening"].values()
        row = [label, *(_number(language["word_errors"][name]) for language in found)]
        rows.append(_bold(row) if name == "language_model" else row)
    return _table(["Wrong words in %", *(get(code).name for code in metrics["listening"])], rows)


def letters(metrics: dict) -> str:
    rows = [
        [
            get(code).name,
            *(_number(found["letter_errors"][name]) for name in ("greedy", "search", "language_model")),
            _number(found["letter_errors_best_of_list"]),
        ]
        for code, found in metrics["listening"].items()
    ]
    header = ["Wrong letters in %", "Recogniser alone", "Beam search", "Language model", "Best of 8"]
    return _table(header, rows)


SYSTEMS = {
    "written": "The written sentence, without any recognition errors",
    "greedy": "Recogniser alone",
    "language_model": "… with language model",
    "vote_one_transcript": "… and a vote over 32 translations of one transcript",
    "vote": "… and a vote over 4 translations of 8 transcripts",
    "end_to_end": "SeamlessM4T medium, in one step",
}


def translating(metrics: dict) -> str:
    found = metrics["translating"]
    rows = []
    for name, label in SYSTEMS.items():
        row = [label, *(_number(d["chrf"][name]) if name in d["chrf"] else "–" for d in found.values())]
        rows.append(_bold(row) if name == "vote" else row)
    return _table(["chrF++", *map(direction, found)], rows)


def gains(metrics: dict) -> str:
    names = {
        "language_model - greedy": "Language model instead of the recogniser alone",
        "vote - language_model": "Vote instead of the best translation",
        "vote - vote_one_transcript": "Vote over 8 transcripts instead of one",
        "written - vote": "Still lost compared with the written sentence",
        "vote - end_to_end": "This cascade instead of SeamlessM4T medium",
    }
    found = metrics["translating"]
    rows = [
        [
            label,
            *(_number(d["gains"][name], sign=True) if name in d["gains"] else "–" for d in found.values()),
        ]
        for name, label in names.items()
    ]
    return _table(["Difference in chrF++", *map(direction, found)], rows)


def speaking(metrics: dict) -> str:
    found = metrics["speaking"].values()

    def row(label: str, value: Callable[[dict], str]) -> list[str]:
        return [label, *(value(direction) for direction in found)]

    rows = [
        row("Similarity to another person", lambda d: _number(d["similarity"]["other_speaker"], 2)),
        row("… of the standard voice", lambda d: _number(d["similarity"]["synthetic"], 2)),
        _bold(row("… of the speaker's voice", lambda d: _number(d["similarity"]["own"], 2))),
        row("… of two halves of the recording", lambda d: _number(d["similarity"]["same_speaker"], 2)),
        row("Right speaker found among all, in %", lambda d: _number(d["identified"]["own"], 0)),
        row("… with the standard voice", lambda d: _number(d["identified"]["synthetic"], 0)),
        row("Wrong letters in %, standard voice", lambda d: _number(d["letter_errors"]["synthetic"])),
        row("Wrong letters in %, speaker's voice", lambda d: _number(d["letter_errors"]["own"])),
        row("chrF++ of the speech, standard voice", lambda d: _number(d["chrf"]["synthetic"])),
        row("chrF++ of the speech, speaker's voice", lambda d: _number(d["chrf"]["own"])),
    ]
    return _table(["", *map(direction, metrics["speaking"])], rows)


def watermark(metrics: dict) -> str:
    names = {
        "none": "Nothing",
        "opus": "Opus, as in messengers",
        "mp3": "MP3",
        "telephone": "Telephone quality (8,000 samples per second)",
        "cut": "First 1.3 seconds cut off",
        "noise": "Noise, 20 dB below the speech",
        "faster": "Played 2 % faster",
    }
    found = list(metrics["speaking"].values())
    total = sum(d["sentences"] for d in found)
    rows = []
    for name in TREATMENTS:
        share = sum(d["mark_found"][name] * d["sentences"] for d in found) / total
        evidence = sum(d["mark_evidence"][name] for d in found) / len(found)
        rows.append([names[name], f"{share:.1f}", f"{evidence:.1f}"])
    return _table(["What happened to the file", "Mark found, in %", "Evidence (5.9 is enough)"], rows)


TABLES: dict[str, Callable[[dict], str]] = {
    "listening": listening,
    "letters": letters,
    "translating": translating,
    "gains": gains,
    "speaking": speaking,
    "watermark": watermark,
}


def fill(text: str, metrics: dict) -> str:
    """Replace everything between <!-- table:name --> and <!-- /table -->."""

    def replace(match: re.Match) -> str:
        return f"<!-- table:{match[1]} -->\n\n{TABLES[match[1]](metrics)}\n\n<!-- /table -->"

    return re.sub(r"<!-- table:([\w-]+) -->.*?<!-- /table -->", replace, text, flags=re.S)


def update(path: Path, metrics: dict, check: bool = False) -> bool:
    """Returns whether the tables were already up to date. With `check` nothing is changed."""
    text = path.read_text(encoding="utf-8")
    new = fill(text, metrics)
    if new != text and not check:
        path.write_text(new, encoding="utf-8")
    return new == text
