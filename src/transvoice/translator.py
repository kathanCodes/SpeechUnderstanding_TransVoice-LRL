"""From text to text, with Meta's NLLB-200 (NLLB Team, 2024).

The network runs in CTranslate2 with 8-bit numbers, which is several times faster on a normal computer
than PyTorch and needs a quarter of the memory.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import ctranslate2
from ctranslate2.converters import TransformersConverter
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from transvoice import models
from transvoice.languages import Language


def convert(folder: Path) -> Path:
    """Download the published network once and save it with 8-bit numbers."""
    if not (folder / "model.bin").exists():
        name, revision = models.TRANSLATOR
        source = snapshot_download(name, revision=revision, allow_patterns=["*.json", "*.bin", "*.model"])
        TransformersConverter(source, low_cpu_mem_usage=True).convert(
            str(folder), quantization="int8", force=True
        )
    return folder


class Translator:
    def __init__(self, folder: Path, threads: int = 0):
        name, revision = models.TRANSLATOR
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.network = ctranslate2.Translator(
            str(convert(folder)), compute_type="int8", intra_threads=threads
        )

    def translate(
        self, sentences: Sequence[str], source: Language, target: Language, beams: int = 4, best: int = 1
    ) -> list[list[tuple[str, float]]]:
        """For every sentence the `best` translations, each with its log-probability per token."""
        self.tokenizer.src_lang = source.nllb
        tokens = [self.tokenizer.convert_ids_to_tokens(self.tokenizer(s).input_ids) for s in sentences]
        results = self.network.translate_batch(
            tokens,
            target_prefix=[[target.nllb]] * len(tokens),
            beam_size=max(beams, best),
            num_hypotheses=best,
            return_scores=True,
            max_batch_size=1024,
            batch_type="tokens",
            max_decoding_length=300,
        )
        return [
            [(self._text(words), score) for words, score in zip(r.hypotheses, r.scores, strict=True)]
            for r in results
        ]

    def _text(self, tokens: list[str]) -> str:
        """Without the first token, which is the name of the language."""
        numbers = self.tokenizer.convert_tokens_to_ids(tokens[1:])
        return self.tokenizer.decode(numbers, skip_special_tokens=True).strip()
