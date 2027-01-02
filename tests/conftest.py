import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import VitsConfig, VitsModel, Wav2Vec2Config, Wav2Vec2ForCTC

from transvoice import models

LETTERS = "abcdefghij"


@pytest.fixture(scope="session")
def small_recogniser(tmp_path_factory):
    """A tiny recogniser with random weights, saved like the published one: shared network and adapters."""
    folder = tmp_path_factory.mktemp("recogniser")
    special = ["<pad>", "<s>", "</s>", "<unk>", "|"]
    vocabularies = {
        code: {token: i for i, token in enumerate([*special, *letters])}
        for code, letters in (("asm", "ab"), ("hin", LETTERS))
    }
    for code, vocabulary in vocabularies.items():
        torch.manual_seed(len(vocabulary))
        config = Wav2Vec2Config(
            vocab_size=len(vocabulary),
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            conv_dim=(16,) * 7,
            num_conv_pos_embeddings=16,
            num_conv_pos_embedding_groups=2,
            adapter_attn_dim=4,
            do_stable_layer_norm=True,
            feat_extract_norm="layer",
            pad_token_id=0,
        )
        network = Wav2Vec2ForCTC(config)
        if code == "asm":
            network.save_pretrained(folder)
        adapter = {name: tensor.detach().clone() for name, tensor in network._get_adapters().items()}
        save_file(adapter, folder / f"adapter.{code}.safetensors", {"format": "pt"})
    (folder / "vocab.json").write_text(json.dumps(vocabularies))
    return str(folder)


@pytest.fixture(scope="session")
def small_synthesiser(tmp_path_factory):
    """A tiny synthesiser with random weights that knows the letters of some Hindi words."""
    folder = tmp_path_factory.mktemp("synthesiser")
    letters = ["|", " ", *sorted(set("एकदोतीनपाँच सौ दशमलव नमस्ते"))]
    vocabulary = {letter: i for i, letter in enumerate(dict.fromkeys(letters))}
    (folder / "vocab.json").write_text(json.dumps(vocabulary))
    options = {"tokenizer_class": "VitsTokenizer", "add_blank": True, "normalize": True, "phonemize": False}
    options |= {"pad_token": "|", "unk_token": "<unk>", "language": "hin", "is_uroman": False}
    (folder / "tokenizer_config.json").write_text(json.dumps(options))
    torch.manual_seed(0)
    config = VitsConfig(
        vocab_size=len(vocabulary),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        ffn_dim=32,
        flow_size=32,
        spectrogram_bins=9,
        prior_encoder_num_flows=2,
        prior_encoder_num_wavenet_layers=1,
        posterior_encoder_num_wavenet_layers=1,
        duration_predictor_filter_channels=32,
        upsample_initial_channel=32,
        sampling_rate=16_000,
    )
    VitsModel(config).save_pretrained(folder)
    return str(folder)


@pytest.fixture
def small_models(monkeypatch, small_recogniser, small_synthesiser):
    monkeypatch.setattr(models, "RECOGNISER", (small_recogniser, None))
    monkeypatch.setitem(models.SYNTHESISERS, "hin", (small_synthesiser, None))
