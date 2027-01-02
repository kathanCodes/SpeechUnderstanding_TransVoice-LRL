"""The figures of the README and the report, drawn from reports/metrics.json alone."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("svg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import NullLocator

from transvoice.experiments.speaking import STRENGTHS
from transvoice.languages import get
from transvoice.report import direction

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
LIGHT_BLUE = "#84b9f3"
COLORS = {"asm": BLUE, "ory": ORANGE, "hin": AQUA}  # a language keeps its colour in every figure

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": AXIS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 1,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 8,
    "ytick.major.pad": 6,
    "lines.linewidth": 2,
    "lines.solid_capstyle": "round",
    "legend.frameon": False,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.12,
    "figure.constrained_layout.w_pad": 0.12,
    "svg.hashsalt": "transvoice",  # the same numbers give the same file
}


def _title(axes: Axes, title: str, subtitle: str) -> None:
    lines = subtitle.count("\n") + 1
    axes.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=14 + 16 * lines)
    axes.annotate(
        subtitle, (0, 1), (0, 10), "axes fraction", "offset points", color=MUTED, va="bottom", linespacing=1.3
    )


def _dot(axes: Axes, x: float, y: float, color: str) -> None:
    axes.plot(x, y, "o", color=color, ms=9, mec="white", mew=2, zorder=3)


def _label(axes: Axes, text: str, point: tuple[float, float], offset: tuple[float, float], **kw) -> None:
    axes.annotate(text, point, offset, textcoords="offset points", **{"va": "center", **kw})


def listening(metrics: dict) -> plt.Figure:
    """Before and after the language model, for each language."""
    found = metrics["listening"]
    figure, axes = plt.subplots(figsize=(8, 2.9))
    for row, language in enumerate(found.values()):
        before, after = (language["word_errors"][name][0] for name in ("greedy", "language_model"))
        axes.plot([after, before], [row, row], color=LIGHT_BLUE, zorder=2)
        _dot(axes, before, row, LIGHT_BLUE)
        _dot(axes, after, row, BLUE)
        _label(axes, f"{before:.1f}", (before, row), (10, 0))
        _label(axes, f"{after:.1f}", (after, row), (-10, 0), ha="right", fontweight="bold")
    first = next(iter(found.values()))["word_errors"]
    _label(axes, "recogniser alone", (first["greedy"][0], 0), (0, 15), color=MUTED, ha="center")
    _label(axes, "with language model", (first["language_model"][0], 0), (0, 15), color=MUTED, ha="center")
    axes.set_yticks(range(len(found)), [get(code).name for code in found], color=INK)
    largest = max(language["word_errors"]["greedy"][0] for language in found.values())
    axes.set(ylim=(len(found) - 0.5, -0.75), xlim=(0, 1.15 * largest))
    axes.grid(axis="y", visible=False)
    _title(
        axes,
        "Seconds of training on Wikipedia remove a third of the errors",
        "Wrong words in %, 250 recordings per language",
    )
    return figure


def text_needed(metrics: dict) -> plt.Figure:
    """Wrong letters against the amount of text that the language model has read."""
    figure, axes = plt.subplots(figsize=(8, 4.2))
    for code, language in metrics["listening"].items():
        letters = [point["letters"] / 1e6 for point in language["text"]]
        errors = [point["letter_errors"] for point in language["text"]]
        axes.plot(letters, errors, "o-", color=COLORS[code], ms=8, mec="white", mew=2)
        nudge = {"asm": 5, "ory": -6}.get(code, 0)  # these two lines end close together
        _label(axes, get(code).name, (letters[-1], errors[-1]), (12, nudge))
    axes.set_xscale("log")
    axes.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
    axes.xaxis.set_minor_locator(NullLocator())
    axes.set(xlim=(0.08, 110), xlabel="Text for the language model (million letters)")
    axes.set_ylim(bottom=0)
    _title(
        axes,
        "A million letters are enough for most of the effect",
        "Wrong letters in %, 123 development recordings per language",
    )
    return figure


STAGES = {
    "written": "Written sentence, translated",
    "greedy": "Heard by the recogniser alone",
    "language_model": "… with language model",
    "vote": "… and vote over 32 versions",
    "synthetic": "Spoken and heard again",
    "own": "… in the speaker's voice",
}


def meaning(metrics: dict) -> plt.Figure:
    """How close the translation is to that of a person, after every step."""
    names = list(metrics["translating"])
    figure, grid = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
    for axes, name in zip(grid.flat, names, strict=True):
        values = metrics["translating"][name]["chrf"] | metrics["speaking"][name]["chrf"]
        for row, stage in enumerate(STAGES):
            value, low, high = values[stage]
            color = BLUE if stage == "vote" else GREY
            axes.plot([low, high], [row, row], color=color)
            _dot(axes, value, row, color)
            _label(axes, f"{value:.1f}", (high, row), (7, 0), fontweight="bold" if color == BLUE else None)
        axes.axhline(3.5, color=AXIS, lw=1)
        axes.set_title(direction(name), loc="left", fontsize=11, fontweight="bold")
        axes.set_yticks(range(len(STAGES)), STAGES.values(), color=INK)
        axes.set_ylim(len(STAGES) - 0.5, -0.6)
        axes.grid(axis="y", visible=False)
    low, high = grid[0, 0].get_xlim()
    grid[0, 0].set_xlim(low, high + 0.08 * (high - low))
    figure.suptitle("Where the meaning gets lost", x=0.012, ha="left", fontsize=13, fontweight="bold")
    figure.supxlabel(
        "Similarity to the translation made by a person (chrF++), with 95 % interval",
        color=MUTED,
        fontsize=11,
    )
    return figure


def voices(metrics: dict) -> plt.Figure:
    """How much the synthetic speech sounds like the person, between a stranger and the person."""
    found = metrics["speaking"]
    kinds = {
        "other_speaker": ("another person", GREY),
        "synthetic": ("standard voice", GREY),
        "own": ("speaker's voice", BLUE),
        "same_speaker": ("the person", GREY),
    }
    figure, axes = plt.subplots(figsize=(8, 3.6))
    for row, values in enumerate(found.values()):
        for kind, (label, color) in kinds.items():
            value, low, high = values["similarity"][kind]
            axes.plot([low, high], [row, row], color=color)
            marker = "o" if kind in ("own", "synthetic") else "D"
            axes.plot(
                value, row, marker, color=color, ms=9 if marker == "o" else 7, mec="white", mew=2, zorder=3
            )
            if row == 0:
                above = kind != "other_speaker"  # its label would touch that of the standard voice
                _label(axes, label, (value, row), (0, 16 if above else -15), color=MUTED, ha="center")
            if kind == "own":
                _label(axes, f"{value:.2f}", (value, row), (0, -15), ha="center", fontweight="bold")
    axes.set_yticks(range(len(found)), [direction(name) for name in found], color=INK)
    axes.set(ylim=(len(found) - 0.4, -0.8), xlabel="Similarity to the speaker (cosine of the voice vectors)")
    axes.grid(axis="y", visible=False)
    _title(
        axes,
        "The translation covers a third to half of the way to the speaker",
        "Similarity measured by a network that was not used for the conversion",
    )
    return figure


def trade_off(metrics: dict) -> plt.Figure:
    """More of the voice means less clear speech."""
    figure, axes = plt.subplots(figsize=(8, 4.6))
    by_target: dict[str, list[dict]] = {}
    for name, found in metrics["speaking"].items():
        by_target.setdefault(name.split("-")[1], []).append(found["dev"])
    for code, results in by_target.items():
        x, y = (
            [np.mean([result[f"strength {s}"][key][0] for result in results]) for s in STRENGTHS]
            for key in ("similarity", "letter_errors")
        )
        axes.plot(x, y, "o-", color=COLORS[code], ms=8, mec="white", mew=2)
        _label(axes, get(code).name, (x[0], y[0]), (-12, 0), ha="right")
        if code == next(iter(by_target)):
            for strength, point in zip(STRENGTHS, zip(x, y, strict=True), strict=True):
                _label(axes, f"{strength:g}", point, (0, -15), color=MUTED, ha="center")
    axes.set(xlabel="Similarity to the speaker")
    axes.set_ylim(bottom=0)
    low, high = axes.get_xlim()
    axes.set_xlim(low - 0.12 * (high - low), high)
    _title(
        axes,
        "The closer the voice, the less clear the speech",
        "Wrong letters in %, for a voice strength of 0, 0.5, 1 and 1.5",
    )
    return figure


FIGURES: dict[str, Callable[[dict], plt.Figure]] = {
    "listening": listening,
    "text_needed": text_needed,
    "meaning": meaning,
    "voices": voices,
    "trade_off": trade_off,
}


def draw(metrics: dict, folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context(STYLE):
        for name, make in FIGURES.items():
            figure = make(metrics)
            paths.append(folder / f"{name}.svg")
            figure.savefig(paths[-1], metadata={"Date": None})
            plt.close(figure)
    return paths
