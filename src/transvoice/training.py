"""Teach the recogniser more about one language.

The network has a billion weights, but each language has its own small adapter: two thin layers behind
every attention block, and the output layer. Only these are trained (about 2.5 million weights), so a
free graphics card and an hour are enough, and the other languages stay as they are.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn.functional import ctc_loss

from transvoice import audio, metrics, text
from transvoice.ctc import greedy
from transvoice.recogniser import Recogniser, normalised


@dataclass(frozen=True)
class Plan:
    epochs: int = 4
    batch: int = 4  # recordings at once
    accumulate: int = 4  # batches per step of the optimiser
    rate: float = 1e-3
    warmup: int = 50  # steps
    longest: float = 20.0  # seconds; longer recordings are left out to save memory
    seed: int = 0


Example = tuple[np.ndarray, str]  # a recording and what is said in it


def labels(written: str, alphabet: str) -> list[int]:
    """The columns of the letters in the output of the recogniser. 0 is the blank."""
    column = {letter: number for number, letter in enumerate(alphabet, start=1)}
    return [column[letter] for letter in text.comparable(written) if letter in column]


def _batches(examples: Sequence[Example], plan: Plan, rng: np.random.Generator) -> Iterator[list[Example]]:
    """Recordings of similar length together, in a new order every time."""
    order = np.argsort([len(wave) * rng.uniform(0.9, 1.1) for wave, _ in examples])
    groups = [order[i : i + plan.batch] for i in range(0, len(order), plan.batch)]
    for group in rng.permutation(len(groups)):
        yield [examples[i] for i in groups[group]]


def _vary_speed(wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """People speak at different speeds, so the recordings do too."""
    return audio.resample(wave, int(rng.choice([90, 100, 110])), 100)


def train(
    recogniser: Recogniser, examples: Sequence[Example], dev: Sequence[Example], plan: Plan, folder: Path
) -> Path:
    """Train the adapter and keep the version with the fewest wrong letters on the `dev` recordings."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(plan.seed)
    rng = np.random.default_rng(plan.seed)
    examples = [e for e in examples if 0.5 < len(e[0]) / audio.RATE < plan.longest]
    model = recogniser.model.to(device)
    adapter = model._get_adapters()
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in adapter.values():
        parameter.requires_grad = True
    optimiser = torch.optim.AdamW(adapter.values(), lr=plan.rate, weight_decay=0.01)
    steps = plan.epochs * max(1, len(examples) // (plan.batch * plan.accumulate))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda i: min((i + 1) / plan.warmup, max(0.02, 1 - i / steps))
    )
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    if device == "cuda":  # calculate some things twice instead of keeping them, to save memory
        model.gradient_checkpointing_enable({"use_reentrant": False})

    folder.mkdir(parents=True, exist_ok=True)
    path, log = folder / f"adapter.{recogniser.language.code}.safetensors", folder / "log.jsonl"
    best = letter_errors(recogniser, dev)
    entries = [{"plan": asdict(plan), "recordings": len(examples), "device": device, "letter_errors": best}]
    _save(adapter, path)
    for epoch in range(1, plan.epochs + 1):
        model.train()
        start, losses = time.perf_counter(), []
        for number, group in enumerate(_batches(examples, plan, rng), start=1):
            waves = [torch.from_numpy(normalised(_vary_speed(wave, rng))) for wave, _ in group]
            targets = [torch.tensor(labels(written, recogniser.alphabet)) for _, written in group]
            inputs = torch.nn.utils.rnn.pad_sequence(waves, batch_first=True).to(device)
            heard = torch.arange(inputs.shape[1], device=device) < torch.tensor(
                [[len(wave)] for wave in waves], device=device
            )
            with torch.autocast(device, enabled=device == "cuda"):
                logits = model(inputs, attention_mask=heard.long()).logits
            loss = ctc_loss(
                logits.float().log_softmax(dim=-1)[:, :, recogniser.columns].transpose(0, 1),
                torch.cat(targets).to(device),
                model._get_feat_extract_output_lengths(heard.sum(dim=1)),
                torch.tensor([len(target) for target in targets]),
                zero_infinity=True,
            )
            scaler.scale(loss / plan.accumulate).backward()
            losses.append(float(loss.detach()))
            if number % plan.accumulate == 0:
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(adapter.values(), 1.0)
                scaler.step(optimiser)
                scaler.update()
                optimiser.zero_grad(set_to_none=True)
                schedule.step()
        model.eval()
        wrong = letter_errors(recogniser, dev)
        entries.append(
            {
                "epoch": epoch,
                "loss": round(float(np.mean(losses)), 4),
                "letter_errors": round(wrong, 3),
                "minutes": round((time.perf_counter() - start) / 60, 1),
            }
        )
        print(entries[-1], flush=True)
        if wrong < best:
            best = wrong
            _save(adapter, path)
        log.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")
    return path


def _save(adapter: dict[str, torch.Tensor], path: Path) -> None:
    save_file(
        {name: tensor.detach().cpu().clone() for name, tensor in adapter.items()}, path, {"format": "pt"}
    )


def letter_errors(recogniser: Recogniser, dev: Sequence[Example]) -> float:
    found = [text.comparable(greedy(recogniser.emissions(wave), recogniser.alphabet)) for wave, _ in dev]
    return metrics.error_rate(metrics.error_counts([text.comparable(written) for _, written in dev], found))
