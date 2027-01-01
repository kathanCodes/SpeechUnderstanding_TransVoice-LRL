"""Who is speaking? A network turns a recording into 192 numbers that describe the voice.

ECAPA-TDNN (Desplanques et al., 2020). Voices are compared by the cosine of their vectors. The project
uses it only to measure results, never to convert a voice, so that it is an independent judge. The
layers have the same names as in the weights that SpeechBrain published.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from transvoice.audio import RATE

MELS, WINDOW, HOP = 80, 400, 160


def _mel_filters() -> Tensor:
    """Triangles that are wider for higher frequencies, as the ear resolves them."""
    top = 2595 * np.log10(1 + RATE / 2 / 700)
    hertz = 700 * (10 ** (np.linspace(0, top, MELS + 2) / 2595) - 1)
    widths = np.diff(hertz)[:-1]  # as in SpeechBrain, both sides of a triangle have the width of the left one
    distance = np.abs(np.linspace(0, RATE / 2, WINDOW // 2 + 1)[:, None] - hertz[1:-1]) / widths
    return torch.tensor(np.maximum(0, 1 - distance), dtype=torch.float32)


def spectrogram(waves: Tensor) -> Tensor:
    """Log-mel energies in decibels, without the average over time: (batch, mels, time)."""
    transformed = torch.stft(
        waves, WINDOW, HOP, window=torch.hamming_window(WINDOW), pad_mode="constant", return_complex=True
    )
    decibels = 10 * (_mel_filters().T @ transformed.abs() ** 2).clamp(min=1e-10).log10()
    decibels = torch.maximum(decibels, decibels.amax(dim=(1, 2), keepdim=True) - 80)
    return decibels - decibels.mean(dim=2, keepdim=True)


class Convolution(nn.Module):
    """A one-dimensional convolution that keeps the length. (The extra level only matches the names.)"""

    def __init__(self, inputs: int, outputs: int, kernel: int = 1, dilation: int = 1):
        super().__init__()
        padding = dilation * (kernel // 2)
        self.conv = nn.Conv1d(
            inputs, outputs, kernel, dilation=dilation, padding=padding, padding_mode="reflect"
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class Norm(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x)


class Layer(nn.Module):
    def __init__(self, inputs: int, outputs: int, kernel: int = 1, dilation: int = 1):
        super().__init__()
        self.conv = Convolution(inputs, outputs, kernel, dilation)
        self.norm = Norm(outputs)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(torch.relu(self.conv(x)))


class Staircase(nn.Module):
    """Res2Net: the channels are split into groups, and each group also sees the result of the one before."""

    def __init__(self, channels: int, dilation: int, groups: int = 8):
        super().__init__()
        self.blocks = nn.ModuleList(
            Layer(channels // groups, channels // groups, 3, dilation) for _ in range(groups - 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        first, *rest = x.chunk(len(self.blocks) + 1, dim=1)
        results, previous = [first], 0
        for block, group in zip(self.blocks, rest, strict=True):
            previous = block(group + previous)
            results.append(previous)
        return torch.cat(results, dim=1)


class Gate(nn.Module):
    """Squeeze and excitation: turn channels up or down, depending on the whole recording."""

    def __init__(self, channels: int, bottleneck: int):
        super().__init__()
        self.conv1, self.conv2 = Convolution(channels, bottleneck), Convolution(bottleneck, channels)

    def forward(self, x: Tensor) -> Tensor:
        average = x.mean(dim=2, keepdim=True)
        return x * torch.sigmoid(self.conv2(torch.relu(self.conv1(average))))


class Block(nn.Module):
    def __init__(self, channels: int, dilation: int, bottleneck: int):
        super().__init__()
        self.tdnn1, self.tdnn2 = Layer(channels, channels), Layer(channels, channels)
        self.res2net_block = Staircase(channels, dilation)
        self.se_block = Gate(channels, bottleneck)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.se_block(self.tdnn2(self.res2net_block(self.tdnn1(x))))


def _mean_and_spread(x: Tensor, weights: Tensor | float) -> tuple[Tensor, Tensor]:
    mean = (weights * x).sum(dim=2, keepdim=True)
    return mean, (weights * (x - mean) ** 2).sum(dim=2, keepdim=True).clamp(min=1e-12).sqrt()


class AttentivePooling(nn.Module):
    """Mean and spread over time, where the network decides which moments count."""

    def __init__(self, channels: int, bottleneck: int):
        super().__init__()
        self.tdnn = Layer(3 * channels, bottleneck)
        self.conv = Convolution(bottleneck, channels)

    def forward(self, x: Tensor) -> Tensor:
        context = [s.expand_as(x) for s in _mean_and_spread(x, 1 / x.shape[2])]
        attention = torch.softmax(self.conv(torch.tanh(self.tdnn(torch.cat([x, *context], dim=1)))), dim=2)
        return torch.cat(_mean_and_spread(x, attention), dim=1)


class SpeakerEncoder(nn.Module):
    def __init__(self, channels: int = 1024, bottleneck: int = 128, size: int = 192):
        super().__init__()
        self.blocks = nn.ModuleList(
            [Layer(MELS, channels, 5), *(Block(channels, dilation, bottleneck) for dilation in (2, 3, 4))]
        )
        self.mfa = Layer(3 * channels, 3 * channels)
        self.asp = AttentivePooling(3 * channels, bottleneck)
        self.asp_bn = Norm(6 * channels)
        self.fc = Convolution(6 * channels, size)

    def forward(self, waves: Tensor) -> Tensor:
        """From (batch, samples) to one vector of length 1 per recording."""
        x = self.blocks[0](spectrogram(waves))
        levels = []
        for block in self.blocks[1:]:
            x = block(x)
            levels.append(x)
        pooled = self.asp_bn(self.asp(self.mfa(torch.cat(levels, dim=1))))
        return nn.functional.normalize(self.fc(pooled).squeeze(2), dim=1)

    @torch.inference_mode()
    def embed(self, wave: np.ndarray) -> np.ndarray:
        return self(torch.from_numpy(np.asarray(wave, np.float32))[None])[0].numpy()
