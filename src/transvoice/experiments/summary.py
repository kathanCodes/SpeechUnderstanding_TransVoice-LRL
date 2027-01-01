"""From the results of all steps to the numbers of the report."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from transvoice import metrics, watermark
from transvoice.experiments import errors, similarity
from transvoice.experiments.speaking import SAMPLES, STRENGTHS, TREATMENTS
from transvoice.experiments.translating import elect, tune
from transvoice.languages import DIRECTIONS, Language, get

Value = list[float]  # the value and its 95 % interval
ACCEPTED = 0.25  # the similarity at which SpeechBrain takes two voices for the same by default
SAME_PERSON = 0.5


def summarise(folder: Path) -> dict:
    def read(step: str, *codes: str) -> dict | None:
        path = folder / f"{'-'.join((step, *codes))}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    codes = list(dict.fromkeys(code for direction in DIRECTIONS for code in direction))
    listening = {code: read("listening", code) for code in codes}
    translating = [read("translating", *direction) for direction in DIRECTIONS]
    voting, tried = tune(translating, "several")
    voting_single, _ = tune(translating, "single")
    result = {
        "listening": {code: _listening(found) for code, found in listening.items()},
        "voting": {**voting, "tried": tried, "single": voting_single},
        "translating": {},
        "speaking": {},
    }
    for found in translating:
        name = f"{found['source']}-{found['target']}"
        other = read("comparing", found["source"], found["target"])
        result["translating"][name] = _translating(found, voting, voting_single, other)
        if spoken := read("speaking", found["source"], found["target"]):
            references = [item["reference"] for item in found["clips"]["test"]]
            result["speaking"][name] = _speaking(spoken, references)
    return result


def _values(measure: Callable[[np.ndarray], float], systems: dict[str, np.ndarray]) -> dict[str, Value]:
    """Each system with its interval."""
    draws = metrics.bootstrap(measure, list(systems.values()))
    return {
        name: [measure(counts), *metrics.interval(column)]
        for (name, counts), column in zip(systems.items(), draws.T, strict=True)
    }


def _difference(measure: Callable, better: np.ndarray, worse: np.ndarray, relative: bool = False) -> Value:
    """How much the first system is above the second. Both are judged on the same redrawn sentences."""

    def compare(a: float, b: float) -> float:
        return 100 * (a / b - 1) if relative else a - b

    draws = metrics.bootstrap(measure, [better, worse])
    low, high = metrics.interval([compare(a, b) for a, b in draws])
    return [compare(measure(better), measure(worse)), low, high]


def _average(values: Sequence[float]) -> Value:
    counts = np.asarray(values, float)[:, None]
    draws = metrics.bootstrap(np.mean, [counts])
    return [float(counts.mean()), *metrics.interval(draws[:, 0])]


def _listening(found: dict) -> dict:
    language, clips = get(found["language"]), found["clips"]["test"]
    written = [clip["written"] for clip in clips]
    texts = {
        "greedy": [clip["greedy"] for clip in clips],
        "search": [clip["search"] for clip in clips],
        "language_model": [clip["heard"][0][0] for clip in clips],
    }
    letters = {name: errors(written, lines, language) for name, lines in texts.items()}
    words = {name: errors(written, lines, language, words=True) for name, lines in texts.items()}
    best_of_list = [
        min((text for text, _ in clip["heard"]), key=lambda text, clip=clip: _wrong(clip, text, language))
        for clip in clips
    ]
    keep = ("tuned", "tried", "text", "orders", "sentences_in_encyclopedia", "seconds_per_second")
    return {
        "recordings": len(clips),
        "minutes": sum(clip["seconds"] for clip in clips) / 60,
        "letter_errors": _values(metrics.error_rate, letters),
        "word_errors": _values(metrics.error_rate, words),
        "fewer_word_errors": _difference(
            metrics.error_rate, words["language_model"], words["greedy"], relative=True
        ),
        "letter_errors_best_of_list": metrics.error_rate(errors(written, best_of_list, language)),
        **{key: found[key] for key in keep},
    }


def _wrong(clip: dict, text: str, language: Language) -> float:
    return errors([clip["written"]], [text], language)[0, 0]


def _translating(found: dict, voting: dict, voting_single: dict, other: dict | None) -> dict:
    target, clips = get(found["target"]), found["clips"]["test"]
    texts = {
        "written": [clip["translated"]["written"] for clip in clips],
        "greedy": [clip["translated"]["greedy"] for clip in clips],
        "language_model": [clip["several"][0][0] for clip in clips],
        "vote_one_transcript": elect(clips, "single", **voting_single),
        "vote": elect(clips, "several", **voting),
    }
    if other:
        texts["end_to_end"] = other["translated"]
    references = [clip["reference"] for clip in clips]
    counts = {name: similarity(references, lines, target) for name, lines in texts.items()}
    pairs = [
        ("language_model", "greedy"),
        ("vote", "language_model"),
        ("vote", "vote_one_transcript"),
        ("vote", "greedy"),
        ("written", "vote"),
    ]
    if other:
        pairs.append(("vote", "end_to_end"))
    return {
        "chrf": _values(metrics.chrf, counts),
        "gains": {f"{a} - {b}": _difference(metrics.chrf, counts[a], counts[b]) for a, b in pairs},
    }


def _speaking(found: dict, references: list[str]) -> dict:
    target, clips = get(found["target"]), found["clips"]["test"]
    references = references[: len(clips)]
    said = [clip["said"] for clip in clips]
    voices = ("synthetic", "own")
    marks = {name: [clip["mark"][name] for clip in clips] for name in TREATMENTS}
    letters = sum(len(line) for line in said)
    return {
        "sentences": len(clips),
        **_voices(clips),
        "letter_errors": _values(
            metrics.error_rate,
            {voice: errors(said, [clip[voice]["greedy"] for clip in clips], target) for voice in voices},
        ),
        "chrf": _values(
            metrics.chrf,
            {
                voice: similarity(references, [clip[voice]["heard"] for clip in clips], target)
                for voice in voices
            },
        ),
        "with_numbers": 100 * float(np.mean([bool(re.search(r"\d", line)) for line in said])),
        "unspeakable_letters": 100 * sum(len(clip["unspeakable"]) for clip in clips) / letters,
        "length": float(np.median([speech / original for original, speech in (c["seconds"] for c in clips)])),
        "mark_found": {name: 100 * float(np.mean([_marked(e) for e in marks[name]])) for name in marks},
        "mark_evidence": {name: float(np.median(marks[name])) for name in marks},
        "false_alarms": sum(_marked(clip["mark_in_recording"]) for clip in clips),
        "dev": _variants(found["clips"]["dev"], target),
    }


def _voices(clips: list[dict]) -> dict:
    """Does the translation sound like the speaker? Strangers and the speakers themselves are the scale.

    FLEURS doesn't say who is speaking, and the same person read several sentences. So two recordings
    count as one person if the judge finds them more similar than SAME_PERSON.
    """
    people = np.array([clip["recording"] for clip in clips])
    among = people @ people.T
    same = among > SAME_PERSON
    gender = np.array([clip["gender"] for clip in clips])
    strangers = ~same & (gender[:, None] == gender)
    halves = np.array([clip["halves"] for clip in clips])
    result = {
        "similarity": {
            "other_speaker": _average(
                [float(row[mask].mean()) for row, mask in zip(among, strangers, strict=True) if mask.any()]
                or [0.0]  # there may be no strangers in a quick try with a few sentences
            ),
            "same_speaker": _average(np.sum(halves[:, 0] * halves[:, 1], axis=1)),
        },
        "strangers_accepted": 100 * float(np.mean(among[strangers] > ACCEPTED)) if strangers.any() else 0.0,
        "accepted": {},
        "identified": {},
    }
    for voice in ("synthetic", "own"):
        table = np.array([clip[voice]["voice"] for clip in clips]) @ people.T
        own = np.diag(table)
        result["similarity"][voice] = _average(own)
        result["accepted"][voice] = _average(100.0 * (own > ACCEPTED))
        # Is the most similar of all recordings one of the same person?
        right = same[np.arange(len(clips)), table.argmax(axis=1)]
        result["identified"][voice] = _average(100.0 * right)
    return result


def _marked(evidence: float) -> bool:
    return watermark.Finding(evidence, watermark.chance(evidence)).marked


def _variants(clips: list[dict], target: Language) -> dict[str, dict[str, Value]]:
    """Voice similarity and wrong letters for every setting that was tried."""
    names = ["synthetic", "without the upper band"]
    names += [*(f"strength {s}" for s in STRENGTHS), *(f"sample {n}" for n in SAMPLES)]
    table = {}
    for name in names:
        have = [clip for clip in clips if name in clip]
        wrong = errors([clip["said"] for clip in have], [clip[name]["greedy"] for clip in have], target)
        table[name] = {
            "similarity": _average([np.dot(clip[name]["voice"], clip["recording"]) for clip in have]),
            "letter_errors": _values(metrics.error_rate, {name: wrong})[name],
            "sentences": len(have),
        }
    return table
