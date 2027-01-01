"""Which published models and datasets are used. The long numbers fix the exact version."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download

RECOGNISER = ("facebook/mms-1b-all", "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd")
TRANSLATOR = ("facebook/nllb-200-distilled-600M", "f8d333a098d19b4fd9a8b18f94170487ad3f821d")
CONVERTER = ("myshell-ai/OpenVoiceV2", "f36e7edfe1684461a8343844af60babc2efbb727")
SPEAKER_JUDGE = ("speechbrain/spkrec-ecapa-voxceleb", "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286")
END_TO_END = ("facebook/hf-seamless-m4t-medium", "ecf60d4df63baaac3f82ae6a7ad7adcb19dcb26c")
SYNTHESISERS = {
    code: (f"facebook/mms-tts-{code}", revision)
    for code, revision in {
        "asm": "c9472cc5e1ea965e4b57c147426ed826197d3ae2",
        "ory": "581f221219b728fab4d53efb24e18134bd1a9e28",
        "hin": "1d83b223ec78e30b944f7d96bd117eb3d7023303",
        "mai": "8607c3059206ed4c1991521e80c2b1df07b7c80e",
        "awa": "24a704285298309022861b4a17a66901283aa877",
        "hne": "1f21e4796e49590130286bcc2058c5c413986665",
        "mag": "b4abc9a4e61e38070539dbe543fab06c9db5dad4",
    }.items()
}
RECORDINGS = ("google/fleurs", "70bb2e84b976b7e960aa89f1c648e09c59f894dd")
ENCYCLOPEDIA = ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa")


def file(repository: tuple[str, str | None], name: str) -> Path:
    """One file of a model. The model may also be a folder on this computer."""
    if Path(repository[0]).is_dir():
        return Path(repository[0]) / name
    return Path(hf_hub_download(repository[0], name, revision=repository[1]))
