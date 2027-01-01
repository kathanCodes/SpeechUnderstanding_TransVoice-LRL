import numpy as np
import pytest
import torch

from transvoice.audio import RATE
from transvoice.languages import get
from transvoice.recogniser import Recogniser
from transvoice.speaker import SpeakerEncoder
from transvoice.synthesiser import Synthesiser
from transvoice.voice import VoiceConverter


@pytest.fixture(scope="module")
def converter():
    torch.manual_seed(0)
    return VoiceConverter(channels=8, voice=16, decoder=32, layers=2)


def noise(seconds, seed=0):
    return np.random.default_rng(seed).normal(0, 0.1, int(seconds * RATE)).astype(np.float32)


def test_the_flow_can_be_run_backwards(converter):
    x, voice = torch.randn(1, 8, 40), torch.randn(1, 16, 1)
    with torch.inference_mode():
        there = converter.flow(x, voice)
        back = converter.flow(there, voice, backwards=True)
    assert (there - x).abs().max() > 0.01
    torch.testing.assert_close(back, x, atol=1e-5, rtol=1e-5)


def test_the_result_has_the_same_length_and_a_normal_loudness(converter):
    speech = noise(1.7)
    result = converter.convert(speech, converter.describe(noise(2, 1)))
    assert len(result) == len(speech)
    assert np.sqrt(np.mean(result**2)) == pytest.approx(0.1, rel=0.3)


def test_quiet_speech_is_converted_as_well_as_loud_speech(converter):
    voice = converter.describe(noise(2, 1))
    a, b = (converter.convert(loudness * noise(1), voice) for loudness in (0.001, 1))
    np.testing.assert_allclose(a, b, atol=1e-3)


def test_without_strength_the_other_voice_has_no_influence(converter):
    speech = noise(1)
    a, b = (converter.convert(speech, converter.describe(noise(2, seed)), strength=0) for seed in (1, 2))
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_very_short_samples_do_not_fail(converter):
    assert converter.describe(noise(0.01)).shape == (1, 16, 1)


def test_weights_that_are_split_into_length_and_direction_are_joined(converter):
    published = {}
    for name, tensor in converter.state_dict().items():
        if name.endswith("weight") and "in_layers" in name:
            length = tensor.flatten(1).norm(dim=1).view(-1, *[1] * (tensor.dim() - 1))
            published[f"{name}_g"], published[f"{name}_v"] = length, 3 * tensor
        else:
            published[name] = tensor
    other = VoiceConverter(channels=8, voice=16, decoder=32, layers=2).load_published(published)
    for name, tensor in converter.state_dict().items():
        torch.testing.assert_close(other.state_dict()[name], tensor)


def test_the_speaker_vector_has_length_one_and_ignores_loudness():
    torch.manual_seed(0)
    judge = SpeakerEncoder(channels=32, bottleneck=8).eval()
    a, louder = judge.embed(noise(1)), judge.embed(2 * noise(1))
    assert np.linalg.norm(a) == pytest.approx(1, abs=1e-5)
    np.testing.assert_allclose(a, louder, atol=1e-4)


def test_the_recogniser_has_one_column_for_the_blank_and_each_letter(small_models):
    asm, hin = Recogniser(get("asm")), Recogniser(get("hin"))
    assert asm.alphabet == " ab"
    assert hin.alphabet == " abcdefghij"
    emissions = hin.emissions(noise(1))
    assert emissions.shape == (49, 12)  # one row for every 20 ms
    assert np.all(emissions <= 0)
    assert np.all(np.exp(emissions).sum(axis=1) <= 1 + 1e-5)


def test_the_recogniser_ignores_loudness(small_models):
    recogniser = Recogniser(get("hin"))
    np.testing.assert_allclose(recogniser.emissions(noise(1)), recogniser.emissions(5 * noise(1)), atol=1e-3)


def test_speech_is_repeatable_and_numbers_are_spoken(small_models):
    synthesiser = Synthesiser(get("hin"))
    speech = synthesiser.speak("2")
    np.testing.assert_array_equal(speech, synthesiser.speak("2"))
    np.testing.assert_array_equal(speech, synthesiser.speak("दो"))
    assert len(speech) > 0


def test_letters_that_the_voice_does_not_know_are_reported(small_models):
    synthesiser = Synthesiser(get("hin"))
    assert synthesiser.unspeakable("एक दो, नमस्ते!") == ""
    assert synthesiser.unspeakable("एक wifi") == "wifi"
    assert len(synthesiser.speak("wifi")) == RATE // 4  # silence instead of an error
