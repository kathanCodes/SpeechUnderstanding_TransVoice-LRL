"""From text to speech, with the voices of Meta's MMS project (Pratap et al., 2023).

There is one VITS network per language, trained on readings by a single person.
"""

from __future__ import annotations

import unicodedata
import zlib

import numpy as np
import torch
from transformers import VitsModel, VitsTokenizer

from transvoice import models, text
from transvoice.audio import RATE
from transvoice.languages import Language


class Synthesiser:
    def __init__(self, language: Language):
        name, revision = models.SYNTHESISERS[language.code]
        self.language = language
        self.tokenizer = VitsTokenizer.from_pretrained(name, revision=revision)
        self.model = VitsModel.from_pretrained(name, revision=revision).eval()

    def unspeakable(self, sentence: str) -> str:
        """The letters and digits that this voice doesn't know. It skips them without a warning."""
        known = self.tokenizer.get_vocab()
        words = text.spoken(sentence, self.language).lower()
        return "".join(c for c in words if c not in known and unicodedata.category(c)[0] in "LMN")

    @torch.inference_mode()
    def speak(self, sentence: str, speed: float = 1.0) -> np.ndarray:
        """The model draws random numbers. They depend only on the sentence, so the result is repeatable."""
        words = text.spoken(sentence, self.language)
        tokens = self.tokenizer(words, return_tensors="pt")
        if tokens["input_ids"].shape[1] < 2:
            return np.zeros(RATE // 4, np.float32)  # nothing in it can be spoken
        self.model.speaking_rate = speed
        with torch.random.fork_rng():
            torch.manual_seed(zlib.crc32(words.encode()))
            return self.model(**tokens).waveform[0].numpy()
