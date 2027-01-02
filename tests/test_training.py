import json

import numpy as np
import pytest
import torch

from transvoice.audio import RATE
from transvoice.languages import get
from transvoice.recogniser import Recogniser
from transvoice.training import Plan, labels, train


def spoken(written, seed):
    """Every letter is a tone of its own, 0.2 seconds long."""
    rng = np.random.default_rng(seed)
    time = np.arange(RATE // 5) / RATE
    tones = [np.sin(2 * np.pi * (200 + 300 * "abcdefghij ".index(letter)) * time) for letter in written]
    return (np.concatenate(tones) + rng.normal(0, 0.01, len(tones) * len(time))).astype(np.float32)


EXAMPLES = [
    (spoken(w, i), w) for i, w in enumerate(["abc", "cab", "fade", "bad", "deed", "a cab", "egg", "hide"])
]


def test_letters_become_columns_and_unknown_ones_are_left_out():
    assert labels("A bé!", " abc") == [2, 1, 3]


def test_training_lowers_the_loss_and_changes_only_the_adapter(small_models, tmp_path):
    recogniser = Recogniser(get("hin"))
    before = {name: tensor.clone() for name, tensor in recogniser.model.state_dict().items()}
    plan = Plan(epochs=6, batch=4, accumulate=1, rate=0.02, warmup=2)
    path = train(recogniser, EXAMPLES, EXAMPLES, plan, tmp_path)

    log = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    losses = [entry["loss"] for entry in log[1:]]
    assert len(losses) == 6
    assert losses[-1] < 0.8 * losses[0]
    for name, tensor in recogniser.model.state_dict().items():
        trained = "adapter_layer" in name or "lm_head" in name
        assert trained or torch.equal(tensor, before[name]), name

    wave = EXAMPLES[0][0]
    loaded = Recogniser(get("hin"), path).emissions(wave)
    assert loaded.shape == recogniser.emissions(wave).shape


def test_an_adapter_of_another_network_is_refused(small_models, tmp_path):
    from safetensors.torch import save_file

    save_file({"something.else": torch.zeros(2)}, tmp_path / "other.safetensors")
    with pytest.raises(ValueError, match="not an adapter"):
        Recogniser(get("hin"), tmp_path / "other.safetensors")
