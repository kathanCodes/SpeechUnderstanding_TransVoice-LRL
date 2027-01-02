"""A page on your own computer: speak, and hear yourself in another language.

Nothing leaves the computer. The networks run on its processor, which takes about as long as you speak.
"""

from __future__ import annotations

from functools import lru_cache

import gradio
import numpy as np

from transvoice import audio
from transvoice.languages import LANGUAGES, get
from transvoice.pipeline import TransVoice

NOTE = """Use only your own voice, or that of someone who agreed. The translation sounds like the person in
the recording, so every result carries an inaudible mark. `transvoice check` finds it."""


@lru_cache(maxsize=1)  # the networks for one pair of languages need about 5 GB of memory
def interpreter(source: str, target: str) -> TransVoice:
    return TransVoice(get(source), get(target))


def _sound(wave: np.ndarray) -> tuple[int, np.ndarray]:
    return audio.RATE, (wave * 32_767).astype(np.int16)


def interpret(recording: str | None, source: str, target: str):
    if not recording:
        raise gradio.Error("Please record or upload something first.")
    if source == target:
        raise gradio.Error("Please choose two different languages.")
    result = interpreter(source, target)(audio.load(recording))
    if not result.parts:
        raise gradio.Error("No speech was found in this recording.")
    return result.transcript, result.translation, _sound(result.speech()), _sound(result.speech(False))


def build() -> gradio.Blocks:
    names = [(language.name, code) for code, language in LANGUAGES.items()]
    with gradio.Blocks(title="TransVoice", analytics_enabled=False) as page:
        gradio.Markdown("# TransVoice\nSpeak one language and hear yourself in another.")
        with gradio.Row():
            with gradio.Column():
                source = gradio.Dropdown(names, value="hin", label="I speak")
                target = gradio.Dropdown(names, value="asm", label="Translate into")
                recording = gradio.Audio(sources=["microphone", "upload"], type="filepath", label="Recording")
                start = gradio.Button("Translate", variant="primary")
                gradio.Markdown(NOTE)
            with gradio.Column():
                transcript = gradio.Textbox(label="What was understood", lines=3)
                translation = gradio.Textbox(label="Translation", lines=3)
                own = gradio.Audio(label="In your voice", interactive=False)
                standard = gradio.Audio(label="In the standard voice", interactive=False)
        start.click(
            interpret, inputs=[recording, source, target], outputs=[transcript, translation, own, standard]
        )
    return page
