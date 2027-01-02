"""Sound and texts for the demo page, made by the same pipeline that users have."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from transvoice import audio, data, watermark
from transvoice.experiments.speaking import load_judge
from transvoice.languages import get
from transvoice.pipeline import TransVoice

BARS = 120  # of the drawn waveform


def make(chosen: dict[tuple[str, str], list[int]], folder: Path) -> None:
    """`chosen` has the numbers of the sentences for every direction."""
    sounds, judge, meaning = folder / "sounds", load_judge(), data.english("test")
    sounds.mkdir(parents=True, exist_ok=True)
    examples = []
    for (source_code, target_code), sentences in chosen.items():
        source, target = get(source_code), get(target_code)
        interpreter = TransVoice(source, target)
        both = data.parallel([get("asm"), get("ory"), get("hin")], "test")
        clips = {clip.sentence: clip for clip in both[source_code]}
        references = {clip.sentence: clip.written for clip in both[target_code]}
        waves = data.recordings(source, "test", [clips[sentence].file for sentence in sentences])
        for sentence in sentences:
            wave = audio.trim(waves[clips[sentence].file])
            result = interpreter(wave)
            speech = {"original": audio.normal_loudness(wave)}
            speech |= {"standard": result.speech(False), "own": result.speech()}
            name, speaker = f"{source_code}-{target_code}-{sentence}", judge.embed(wave)
            for kind, sound in speech.items():
                audio.save(sounds / f"{name}-{kind}.mp3", sound)
            examples.append(
                {
                    "name": name,
                    "from": source_code,
                    "to": target_code,
                    "english": meaning[sentence],
                    "said": clips[sentence].written,
                    "heard": result.transcript,
                    "translation": result.translation,
                    "reference": references[sentence],
                    "similarity": {k: round(float(judge.embed(speech[k]) @ speaker), 2) for k in speech},
                    "bars": {k: _bars(speech[k]) for k in speech},
                    "seconds": {k: round(len(speech[k]) / audio.RATE, 2) for k in speech},
                }
            )
            print(name, examples[-1]["similarity"], flush=True)
    text = json.dumps(examples, ensure_ascii=False, indent=1)
    (folder / "examples.json").write_text(text + "\n", encoding="utf-8")
    (folder / "pattern.js").write_text(pattern_module(), encoding="utf-8")
    references = {kind: reference(speech[kind]) for kind in ("original", "own")}
    (folder / "tests" / "reference.json").write_text(json.dumps(references, indent=1) + "\n")


def reference(wave: np.ndarray) -> dict:
    """Three seconds of sound and the evidence that Python finds in it. The page must find the same."""
    samples = np.round(wave[: 3 * audio.RATE] * 32_767).astype("<i2")
    found = watermark.find(samples.astype(np.float32) / 32_768)
    return {"samples": base64.b64encode(samples.tobytes()).decode(), "evidence": found.evidence}


def _bars(wave: np.ndarray) -> list[int]:
    """The height of the drawn waveform in percent."""
    loudness = [float(np.sqrt(np.mean(part**2))) for part in np.array_split(wave, BARS)]
    return [round(100 * value / max(loudness)) for value in loudness]


def pattern_module() -> str:
    """What the page needs to find the mark of the public key."""
    digits = np.packbits(watermark.pattern("transvoice") > 0).tobytes().hex()
    enough = -ndtri(watermark.CHANCE / (watermark.HOPS_PER_CELL * watermark.CELLS))
    return (
        "// Made by transvoice.experiments.examples. For every cell: louder or softer.\n"
        f'export const PATTERN =\n  "{digits}";\n'
        f"export const ENOUGH = {enough:.4f};\n"
    )
