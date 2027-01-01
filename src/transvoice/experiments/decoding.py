"""Beam search for many recordings and many settings, on several processor cores."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from transvoice.ctc import Hypothesis, beam_search
from transvoice.lm import CharacterLM

_shared: dict = {}  # what every worker process loads once


def _load(folder: str) -> None:
    with np.load(Path(folder) / "emissions.npz") as file:
        _shared["emissions"] = [file[f"arr_{i}"] for i in range(len(file.files))]
    lm = Path(folder) / "lm.npz"
    _shared["lm"] = CharacterLM.load(lm) if lm.exists() else None


def _decode_one(task: tuple[dict, int], alphabet: str) -> list[Hypothesis]:
    options, number = task
    return beam_search(_shared["emissions"][number], alphabet, _shared["lm"], **options)


def decode(
    emissions: Sequence[np.ndarray],
    alphabet: str,
    lm: CharacterLM | None,
    settings: Sequence[dict],
    jobs: int,
) -> list[list[list[Hypothesis]]]:
    """For every setting and every recording the best texts."""
    with TemporaryDirectory() as folder:
        np.savez(Path(folder) / "emissions.npz", *emissions)
        if lm is not None:
            lm.save(Path(folder) / "lm.npz")
        work = partial(_decode_one, alphabet=alphabet)
        tasks = list(product(settings, range(len(emissions))))
        with ProcessPoolExecutor(jobs, get_context("spawn"), _load, (folder,)) as pool:
            found = list(pool.map(work, tasks, chunksize=8))
    n = len(emissions)
    return [found[i * n : (i + 1) * n] for i in range(len(settings))]
