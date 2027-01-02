"""From speech to letter probabilities, with the recogniser of Meta's MMS project (Pratap et al., 2023).

One network of a billion weights listens to all languages. A small adapter and a list of letters make
it write one of them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import Wav2Vec2ForCTC

from transvoice import models
from transvoice.languages import Language


def letters(vocabulary: dict[str, int]) -> tuple[str, list[int]]:
    """The alphabet of a language, and the output column of each letter. The blank comes first."""
    signs = {
        " " if token == "|" else token: number for token, number in vocabulary.items() if len(token) == 1
    }
    return "".join(signs), [vocabulary["<pad>"], *signs.values()]


class Recogniser:
    def __init__(self, language: Language, adapter: Path | None = None):
        """`adapter` is a file made by `transvoice train`. Without it the published adapter is used."""
        name, revision = models.RECOGNISER
        vocabulary = models.file(models.RECOGNISER, "vocab.json").read_text(encoding="utf-8")
        self.language = language
        self.alphabet, self.columns = letters(json.loads(vocabulary)[language.code])
        self.model = Wav2Vec2ForCTC.from_pretrained(
            name, revision=revision, target_lang=language.code, ignore_mismatched_sizes=True
        ).eval()
        if adapter is not None:
            unknown = self.model.load_state_dict(load_file(adapter), strict=False).unexpected_keys
            if unknown:
                raise ValueError(f"{adapter} is not an adapter for this recogniser.")

    @torch.inference_mode()
    def emissions(self, wave: np.ndarray) -> np.ndarray:
        """Log-probabilities of the blank and of every letter, for every 20 ms."""
        logits = self.model(torch.from_numpy(normalised(wave))[None].to(self.model.device)).logits[0]
        return torch.log_softmax(logits.float(), dim=-1)[:, self.columns].cpu().numpy()


def normalised(wave: np.ndarray) -> np.ndarray:
    """The network was trained on sound with an average of 0 and a variance of 1."""
    wave = np.asarray(wave, np.float32)
    return (wave - wave.mean()) / np.sqrt(wave.var() + 1e-7)
