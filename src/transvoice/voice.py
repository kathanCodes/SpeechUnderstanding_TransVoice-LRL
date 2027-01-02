"""Give a recording another voice, from a few seconds of that voice.

This is the tone colour converter of OpenVoice (Qin et al., 2023), written anew in PyTorch. Its parts
come from the speech synthesiser VITS (Kim et al., 2021):

    sound → encoder → z → flow, told the old voice → z without a voice
                          flow backwards, told the new voice → z → decoder → sound

The flow is a network that can be run backwards without any loss. Forwards it takes the voice out,
backwards it puts a voice in. What is said passes through unchanged, in any language.

The layers have the same names as in the published weights.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.functional import leaky_relu, pad

from transvoice.audio import RATE, normal_loudness, resample, widen

OWN_RATE, WINDOW, HOP = 22_050, 1024, 256
NOISE = 0.3  # how much of the spread is used, as in the published converter
UPSAMPLING = ((8, 16), (8, 16), (2, 4), (2, 4))  # factor and kernel size: 8 · 8 · 2 · 2 = 256 samples
KERNELS, DILATIONS = (3, 7, 11), (1, 3, 5)


def spectrogram(waves: Tensor) -> Tensor:
    margin = (WINDOW - HOP) // 2
    waves = pad(waves[:, None], (margin, margin), mode="reflect")[:, 0]
    window = torch.hann_window(WINDOW)
    transformed = torch.stft(waves, WINDOW, HOP, window=window, center=False, return_complex=True)
    return (transformed.abs() ** 2 + 1e-6).sqrt()


class WaveNet(nn.Module):
    """A stack of gated convolutions. The voice shifts the input of every gate."""

    def __init__(self, channels: int, voice: int, layers: int):
        super().__init__()
        self.cond_layer = nn.Conv1d(voice, 2 * channels * layers, 1)
        self.in_layers = nn.ModuleList(nn.Conv1d(channels, 2 * channels, 5, padding=2) for _ in range(layers))
        # Each layer passes something on and adds something to the result. The last one only adds.
        self.res_skip_layers = nn.ModuleList(
            nn.Conv1d(channels, channels if i == layers - 1 else 2 * channels, 1) for i in range(layers)
        )

    def forward(self, x: Tensor, voice: Tensor) -> Tensor:
        result = 0
        shifts = self.cond_layer(voice).chunk(len(self.in_layers), dim=1)
        for convolution, mix, shift in zip(self.in_layers, self.res_skip_layers, shifts, strict=True):
            signal, gate = (convolution(x) + shift).chunk(2, dim=1)
            mixed = mix(torch.tanh(signal) * torch.sigmoid(gate))
            if mixed.shape[1] > x.shape[1]:
                onward, mixed = mixed.chunk(2, dim=1)
                x = x + onward
            result = result + mixed
        return result


class Encoder(nn.Module):
    """From a spectrogram to z: for every moment the mean and the spread of 192 numbers."""

    def __init__(self, bins: int, channels: int, voice: int, layers: int):
        super().__init__()
        self.pre = nn.Conv1d(bins, channels, 1)
        self.enc = WaveNet(channels, voice, layers)
        self.proj = nn.Conv1d(channels, 2 * channels, 1)

    def forward(self, x: Tensor, voice: Tensor) -> tuple[Tensor, Tensor]:
        mean, log_spread = self.proj(self.enc(self.pre(x), voice)).chunk(2, dim=1)
        return mean, log_spread.exp()


class Coupling(nn.Module):
    """Changes one half of the numbers by an amount that depends on the other half and on the voice.

    The other half stays as it is, so the amount can be calculated again and taken back.
    """

    def __init__(self, channels: int, voice: int, layers: int):
        super().__init__()
        self.pre = nn.Conv1d(channels // 2, channels, 1)
        self.enc = WaveNet(channels, voice, layers)
        self.post = nn.Conv1d(channels, channels // 2, 1)

    def forward(self, x: Tensor, voice: Tensor, backwards: bool) -> Tensor:
        fixed, changed = x.chunk(2, dim=1)
        amount = self.post(self.enc(self.pre(fixed), voice))
        return torch.cat([fixed, changed - amount if backwards else changed + amount], dim=1)


class Flow(nn.Module):
    """Four couplings. In between the numbers are turned around, so that each half gets its turn."""

    def __init__(self, channels: int, voice: int, layers: int = 4, couplings: int = 4):
        super().__init__()
        self.channels = channels
        # In the published weights the turns have numbers too, so the couplings are 0, 2, 4 and 6
        self.flows = nn.ModuleDict({str(2 * i): Coupling(channels, voice, layers) for i in range(couplings)})

    def forward(self, x: Tensor, voice: Tensor, backwards: bool = False) -> Tensor:
        couplings = list(self.flows.values())
        for coupling in reversed(couplings) if backwards else couplings:
            x = coupling(x.flip(1), voice, backwards) if backwards else coupling(x, voice, backwards).flip(1)
        return x


class ResidualBlock(nn.Module):
    """Convolutions that look further and further to the sides, each adding a detail to the signal."""

    def __init__(self, channels: int, kernel: int):
        super().__init__()

        def convolution(dilation: int) -> nn.Conv1d:
            return nn.Conv1d(channels, channels, kernel, dilation=dilation, padding=dilation * (kernel // 2))

        self.convs1 = nn.ModuleList(convolution(dilation) for dilation in DILATIONS)
        self.convs2 = nn.ModuleList(convolution(1) for _ in DILATIONS)

    def forward(self, x: Tensor) -> Tensor:
        for wide, narrow in zip(self.convs1, self.convs2, strict=True):
            x = x + narrow(leaky_relu(wide(leaky_relu(x, 0.1)), 0.1))
        return x


class Decoder(nn.Module):
    """HiFi-GAN (Kong et al., 2020): from z to sound, 256 samples for every column."""

    def __init__(self, inputs: int, voice: int, channels: int):
        super().__init__()
        self.conv_pre = nn.Conv1d(inputs, channels, 7, padding=3)
        self.cond = nn.Conv1d(voice, channels, 1)
        self.ups, self.resblocks = nn.ModuleList(), nn.ModuleList()
        for factor, kernel in UPSAMPLING:
            margin = (kernel - factor) // 2
            self.ups.append(nn.ConvTranspose1d(channels, channels // 2, kernel, factor, padding=margin))
            channels //= 2
            self.resblocks.extend(ResidualBlock(channels, kernel) for kernel in KERNELS)
        self.conv_post = nn.Conv1d(channels, 1, 7, padding=3, bias=False)

    def forward(self, x: Tensor, voice: Tensor) -> Tensor:
        x = self.conv_pre(x) + self.cond(voice)
        for i, upsample in enumerate(self.ups):
            x = upsample(leaky_relu(x, 0.1))
            blocks = self.resblocks[i * len(KERNELS) : (i + 1) * len(KERNELS)]
            x = sum(block(x) for block in blocks) / len(KERNELS)
        return torch.tanh(self.conv_post(leaky_relu(x)))[:, 0]


class VoiceEncoder(nn.Module):
    """From a spectrogram to 256 numbers that describe the voice."""

    def __init__(self, bins: int, voice: int, sizes: tuple[int, ...] = (32, 32, 64, 64, 128, 128)):
        super().__init__()
        self.layernorm = nn.LayerNorm(bins)
        self.convs = nn.ModuleList(
            nn.Conv2d(a, b, 3, stride=2, padding=1) for a, b in zip((1, *sizes), sizes, strict=False)
        )
        for _ in sizes:
            bins = (bins + 1) // 2
        self.gru = nn.GRU(bins * sizes[-1], sizes[-1], batch_first=True)
        self.proj = nn.Linear(sizes[-1], voice)

    def forward(self, x: Tensor) -> Tensor:
        x = self.layernorm(x.transpose(1, 2))[:, None]
        for convolution in self.convs:
            x = torch.relu(convolution(x))
        _, last = self.gru(x.transpose(1, 2).flatten(2))
        return self.proj(last[0])[:, :, None]


class VoiceConverter(nn.Module):
    def __init__(self, channels: int = 192, voice: int = 256, decoder: int = 512, layers: int = 16):
        super().__init__()
        bins = WINDOW // 2 + 1
        self.enc_q = Encoder(bins, channels, voice, layers)
        self.flow = Flow(channels, voice)
        self.dec = Decoder(channels, voice, decoder)
        self.ref_enc = VoiceEncoder(bins, voice)
        self.eval()

    def forward(self, spectrum: Tensor, old: Tensor, new: Tensor, noise: Tensor | float = 0.0) -> Tensor:
        none = torch.zeros_like(old)  # the encoder and the decoder are not told whose voice it is
        mean, spread = self.enc_q(spectrum, none)
        without_voice = self.flow(mean + noise * spread, old)
        return self.dec(self.flow(without_voice, new, backwards=True), none)

    @torch.inference_mode()
    def describe(self, wave: np.ndarray) -> Tensor:
        """The voice of a recording, as the converter needs it."""
        return self.ref_enc(self._spectrum(wave))

    @torch.inference_mode()
    def convert(
        self, speech: np.ndarray, voice: Tensor, strength: float = 1.0, full_band: bool = True
    ) -> np.ndarray:
        """Say the same with another voice, given by `describe`.

        With a strength of 0 the voice stays. Above 1 the difference between the voices is exaggerated.
        """
        spectrum = self._spectrum(speech, full_band)
        old = self.ref_enc(spectrum)
        size = (1, self.flow.channels, spectrum.shape[2])
        noise = NOISE * torch.randn(size, generator=torch.Generator().manual_seed(0))  # always the same
        converted = self(spectrum, old, old + strength * (voice - old), noise)[0].numpy()
        converted = resample(converted, OWN_RATE, RATE)[: len(speech)]
        return normal_loudness(np.pad(converted, (0, len(speech) - len(converted))))

    @staticmethod
    def _spectrum(wave: np.ndarray, full_band: bool = False) -> Tensor:
        # The networks know speech of normal loudness, and they need at least a tenth of a second
        wave = normal_loudness(np.pad(np.asarray(wave, np.float32), (0, max(RATE // 10 - len(wave), 0))))
        wave = widen(wave, OWN_RATE) if full_band else resample(wave, RATE, OWN_RATE)
        return spectrogram(torch.from_numpy(np.array(wave, np.float32))[None])

    def load_published(self, weights: dict[str, Tensor]) -> VoiceConverter:
        """The published weights are split into a length g and a direction v ("weight normalisation")."""
        merged = {name: tensor for name, tensor in weights.items() if not name.endswith(("_g", "_v"))}
        for name, length in weights.items():
            if name.endswith("_g"):
                direction = weights[f"{name[:-2]}_v"]
                merged[name[:-2]] = length * direction / direction.flatten(1).norm(dim=1).view_as(length)
        self.load_state_dict(merged)
        return self
