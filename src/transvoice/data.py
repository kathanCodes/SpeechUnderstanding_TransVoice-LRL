"""Test recordings from FLEURS (Conneau et al., 2023) and texts from Wikipedia.

In FLEURS, the same sentences were translated by people and read aloud in every language. So for each
recording there is a correct translation into all the others.
"""

from __future__ import annotations

import tarfile
from collections.abc import Iterable
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow.parquet
import soundfile
from huggingface_hub import HfApi, hf_hub_download

from transvoice import audio, models, text
from transvoice.languages import Language


@dataclass(frozen=True)
class Clip:
    sentence: int  # the same number is the same sentence in every language
    file: str
    written: str  # the sentence that was read aloud, with punctuation
    gender: str
    seconds: float


def _fleurs(path: str) -> Path:
    name, revision = models.RECORDINGS
    return Path(hf_hub_download(name, f"data/{path}", repo_type="dataset", revision=revision))


def _list(folder: str, split: str) -> list[Clip]:
    found = []
    for line in _fleurs(f"{folder}/{split}.tsv").read_text(encoding="utf-8").splitlines():
        sentence, file, written, _, _, samples, gender = line.split("\t")
        found.append(Clip(int(sentence), file, written, gender, int(samples) / audio.RATE))
    return sorted(found, key=lambda clip: (clip.sentence, clip.file))


def clips(language: Language, split: str) -> list[Clip]:
    """All recordings of the part "train", "dev" or "test"."""
    return _list(language.fleurs, split)


def english(split: str) -> dict[int, str]:
    """What the sentences mean. Only the demo shows this, nothing is translated into English."""
    return {clip.sentence: clip.written for clip in _list("en_us", split)}


def parallel(languages: Iterable[Language], split: str) -> dict[str, list[Clip]]:
    """One recording of every sentence that exists in all languages, in the same order for each."""
    first: dict[str, dict[int, Clip]] = {}
    for language in languages:
        first[language.code] = {}
        for clip in clips(language, split):
            first[language.code].setdefault(clip.sentence, clip)  # names are random numbers: a random choice
    common = sorted(set.intersection(*(set(table) for table in first.values())))
    return {code: [table[sentence] for sentence in common] for code, table in first.items()}


def other_reader(clip: Clip, candidates: Iterable[Clip]) -> Clip | None:
    """Another recording of the same sentence. FLEURS had each sentence read by different people."""
    for other in candidates:
        if (other.sentence, other.gender) == (clip.sentence, clip.gender) and other.file != clip.file:
            return other
    return None


def recordings(language: Language, split: str, files: Iterable[str]) -> dict[str, np.ndarray]:
    """The sound of some recordings, by file name."""
    wanted, found = set(files), {}
    with tarfile.open(_fleurs(f"{language.fleurs}/audio/{split}.tar.gz"), "r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if name in wanted:
                wave, rate = soundfile.read(BytesIO(archive.extractfile(member).read()), dtype="float32")
                found[name] = audio.resample(wave, rate)
                if len(found) == len(wanted):
                    break
    return found


def encyclopedia(language: Language, letters: int = 40_000_000) -> list[str]:
    """Sentences of Wikipedia as the recogniser would write them, up to a number of letters."""
    name, revision = models.ENCYCLOPEDIA
    folder = f"20231101.{language.wikipedia}/"
    files = HfApi().list_repo_files(name, repo_type="dataset", revision=revision)
    found, total = [], 0
    for file in sorted(file for file in files if file.startswith(folder)):
        path = hf_hub_download(name, file, repo_type="dataset", revision=revision)
        for batch in pyarrow.parquet.ParquetFile(path).iter_batches(columns=["text"]):
            for article in batch["text"].to_pylist():
                for paragraph in article.split("\n"):
                    for sentence in text.sentences(paragraph):
                        sentence = text.comparable(sentence)
                        if len(sentence) > 10:
                            found.append(sentence)
                            total += len(sentence)
                if total >= letters:
                    return found
    return found
