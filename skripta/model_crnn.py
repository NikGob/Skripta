"""Compact variable-width CRNN-CTC recognizer.

Used three ways: as the CTC line aligner that turns transcribed pages into
word crops, as the fast candidate reranker during generation, and as the
differentiable OCR loss during fine-tuning.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class PersonalCRNN(nn.Module):
    """CNN + 2-layer BiGRU + CTC head over 64 px tall, variable-width strips.

    ``vocab_size`` includes index 0 as the CTC blank.
    """

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 48, 3, padding=1), nn.BatchNorm2d(48), nn.SiLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(48, 96, 3, padding=1), nn.BatchNorm2d(96), nn.SiLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(96, 192, 3, padding=1), nn.BatchNorm2d(192), nn.SiLU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(192, 256, 3, padding=1), nn.BatchNorm2d(256), nn.SiLU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 256, (4, 1)), nn.BatchNorm2d(256), nn.SiLU(),
        )
        self.rnn = nn.GRU(256, 256, num_layers=2, bidirectional=True, batch_first=False, dropout=0.15)
        self.head = nn.Linear(512, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``[B, 1, 64, W]`` in ``[-1, 1]`` -> log-probs ``[T, B, vocab]`` with ``T = W / 4``."""
        feat = self.cnn(x).squeeze(2)
        seq = feat.permute(2, 0, 1)
        out, _ = self.rnn(seq)
        return F.log_softmax(self.head(out), dim=-1)


def save_crnn(path: Path, model: PersonalCRNN, vocab: list[str], native_64: bool = True, **extra) -> None:
    """Save a CRNN checkpoint in the format expected by :func:`load_crnn`.

    ``vocab[0]`` must be the blank placeholder (any string, conventionally ``""``).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocab": list(vocab), "native_64": bool(native_64), **extra}, path)


def load_crnn(path: Path, device: torch.device | str = "cpu") -> tuple[PersonalCRNN, dict[int, str], bool]:
    """Load a CRNN checkpoint -> ``(model, index_to_char, native_64)``."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    vocab = list(ckpt["vocab"])
    model = PersonalCRNN(vocab_size=len(vocab)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, {i: c for i, c in enumerate(vocab)}, bool(ckpt.get("native_64", False))


def greedy_ctc_decode(log_probs: torch.Tensor, i2c: dict[int, str]) -> list[str]:
    """Greedy CTC decode of ``[T, B, V]`` log-probs into ``B`` strings."""
    preds = log_probs.argmax(dim=-1).transpose(0, 1).cpu().tolist()
    out: list[str] = []
    for seq in preds:
        chars, prev = [], 0
        for idx in seq:
            if idx != 0 and idx != prev:
                chars.append(i2c.get(idx, ""))
            prev = idx
        out.append("".join(chars).strip())
    return out
