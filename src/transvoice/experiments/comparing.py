"""For comparison: a network that goes from speech to a translated text in a single step.

SeamlessM4T (Seamless Communication, 2023) writes Assamese and Odia, but it can't speak them.
"""

from __future__ import annotations

import time

import torch
from transformers import AutoProcessor, SeamlessM4TForSpeechToText

from transvoice import data, models
from transvoice.audio import RATE
from transvoice.experiments import clips
from transvoice.languages import Language


@torch.inference_mode()
def run(source: Language, target: Language, limit: int | None = None) -> dict:
    name, revision = models.END_TO_END
    processor = AutoProcessor.from_pretrained(name, revision=revision)
    model = SeamlessM4TForSpeechToText.from_pretrained(name, revision=revision).eval()
    items = clips(source, "test", limit)
    waves = data.recordings(source, "test", [clip.file for clip in items])
    found, start = [], time.perf_counter()
    for clip in items:
        inputs = processor(audio=waves[clip.file], sampling_rate=RATE, return_tensors="pt")
        tokens = model.generate(**inputs, tgt_lang=target.code, num_beams=4)
        found.append(processor.batch_decode(tokens, skip_special_tokens=True)[0])
    return {
        "source": source.code,
        "target": target.code,
        "seconds_per_sentence": (time.perf_counter() - start) / len(items),
        "translated": found,
    }
