"""From speech to letter probabilities, with the recogniser of Meta's MMS project (Pratap et al., 2023).

One network of a billion weights listens to all languages. A small adapter and a list of letters make
it write one of them.
"""

from __future__ import annotations

import json

import numpy as np
import torch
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
    def __init__(self, language: Language):
        name, revision = models.RECOGNISER
        vocabulary = models.file(models.RECOGNISER, "vocab.json").read_text(encoding="utf-8")
        self.alphabet, self._columns = letters(json.loads(vocabulary)[language.code])
        self.model = Wav2Vec2ForCTC.from_pretrained(
            name, revision=revision, target_lang=language.code, ignore_mismatched_sizes=True
        ).eval()

    @torch.inference_mode()
    def emissions(self, wave: np.ndarray) -> np.ndarray:
        """Log-probabilities of the blank and of every letter, for every 20 ms."""
        wave = torch.from_numpy(np.asarray(wave, np.float32))
        wave = (wave - wave.mean()) / torch.sqrt(wave.var(unbiased=False) + 1e-7)
        logits = self.model(wave[None]).logits[0]
        return torch.log_softmax(logits.float(), dim=-1)[:, self._columns].numpy()
