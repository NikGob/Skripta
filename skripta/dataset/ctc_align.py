"""CRNN-CTC line aligner: training, forced alignment and character snapping.

A small :class:`~skripta.model_crnn.PersonalCRNN` is trained on
segmented text lines and their transcripts; its CTC lattice then yields a
forced (Viterbi) alignment of every transcript character to a span of frames,
which maps back to pixel columns on the line strip. Character boundaries are
finally snapped to ink valleys so crops never slice through a stroke.

The tokenizer is data-driven: the alphabet is derived from the transcripts,
so the same code works for any language or symbol set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Iterable, Sequence, TypedDict

import numpy as np
import torch
from PIL import Image

from ..model_crnn import PersonalCRNN, greedy_ctc_decode, save_crnn
from ..text_utils import edit_distance

__all__ = [
    "LineRecord",
    "CTCTokenizer",
    "edit_distance",
    "normalize_height_64",
    "strip_to_crnn_tensor",
    "LineCTCDataset",
    "collate_var_width",
    "ctc_forced_align",
    "snap_to_valley",
    "align_text_on_strip",
    "train_aligner",
    "main",
]


class LineRecord(TypedDict, total=False):
    """One training/alignment line: an image (array or path) plus its transcript."""

    image: "np.ndarray | Path | str"
    text: str


class CTCTokenizer:
    """Character tokenizer for CTC: index 0 is the blank, the rest is data-derived."""

    BLANK = ""

    def __init__(self, chars: Iterable[str] = ()) -> None:
        seen = {c for c in chars if c and c != self.BLANK}
        self._vocab: list[str] = [self.BLANK] + sorted(seen)
        self._index = {c: i for i, c in enumerate(self._vocab)}

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> "CTCTokenizer":
        chars: set[str] = set()
        for text in texts:
            chars.update(text)
        return cls(chars)

    @property
    def vocab(self) -> list[str]:
        return list(self._vocab)

    def __len__(self) -> int:
        return len(self._vocab)

    def encode(self, text: str, strict: bool = False) -> list[int]:
        """Encode ``text`` to token ids; unknown characters raise (strict) or are skipped."""
        ids: list[int] = []
        for ch in text:
            idx = self._index.get(ch)
            if idx is None:
                if strict:
                    raise KeyError(f"Character not in tokenizer vocabulary: {ch!r}")
                continue
            ids.append(idx)
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self._vocab[i] for i in ids if 0 < i < len(self._vocab))

    def known_text(self, text: str) -> str:
        """Return ``text`` with unknown characters removed (what the aligner can model)."""
        return "".join(ch for ch in text if ch in self._index)


def normalize_height_64(arr: np.ndarray) -> np.ndarray:
    """Rescale a grayscale strip to exactly 64 px height, preserving aspect ratio.

    The result keeps the grayscale values untouched (no binarization), which
    makes the crops lossless with respect to the VAE input conventions.
    """
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError("normalize_height_64 expects a 2-D grayscale strip")
    h, w = arr.shape
    if h == 64:
        return arr
    nw = max(8, int(round(w * 64.0 / max(1, h))))
    pil = Image.fromarray(arr)
    return np.array(pil.resize((nw, 64), Image.Resampling.LANCZOS), dtype=np.uint8)


def strip_to_crnn_tensor(arr: np.ndarray) -> torch.Tensor:
    """uint8 strip -> float tensor ``[1, 64, W]`` in ``[-1, 1]`` (white = +1)."""
    norm = normalize_height_64(arr)
    return torch.from_numpy((norm.astype(np.float32) / 127.5) - 1.0).unsqueeze(0)


def load_line_image(image: "np.ndarray | Path | str") -> np.ndarray:
    """Load a line image from an array or a path (grayscale uint8)."""
    if isinstance(image, np.ndarray):
        arr = image
    else:
        with Image.open(image) as im:
            arr = np.array(im.convert("L"), dtype=np.uint8)
    if arr.ndim == 3:
        arr = np.array(Image.fromarray(arr).convert("L"), dtype=np.uint8)
    return np.ascontiguousarray(arr)


class LineCTCDataset:
    """Torch-style dataset over :class:`LineRecord` items (arrays or file paths)."""

    def __init__(self, records: Sequence[LineRecord], tokenizer: CTCTokenizer) -> None:
        self.records = list(records)
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.records)

    def target(self, index: int) -> list[int]:
        rec = self.records[index]
        text = self.tokenizer.known_text(str(rec.get("text", "")))
        return self.tokenizer.encode(text)

    def __getitem__(self, index: int):
        arr = load_line_image(self.records[index]["image"])
        norm = normalize_height_64(arr)
        arr_f = (norm.astype(np.float32) / 127.5) - 1.0
        return arr_f[np.newaxis, :, :], self.target(index)


def collate_var_width(batch: Sequence[tuple[np.ndarray, list[int]]]):
    """Right-pad a batch of ``[1, 64, W]`` strips to one ``[B, 1, 64, W]`` tensor.

    Widths are padded to a multiple of 4 (the CRNN pools width by 4x), and
    input lengths become ``W // 4`` CTC frames per strip.
    """
    max_w = max(b[0].shape[2] for b in batch)
    max_w = ((max_w + 3) // 4) * 4
    imgs = np.full((len(batch), 1, 64, max_w), 1.0, dtype=np.float32)
    input_lengths = np.zeros(len(batch), dtype=np.int64)
    targets: list[int] = []
    target_lengths = np.zeros(len(batch), dtype=np.int64)
    for i, (arr, ids) in enumerate(batch):
        w = arr.shape[2]
        imgs[i, :, :, :w] = arr
        input_lengths[i] = w // 4
        targets.extend(ids)
        target_lengths[i] = len(ids)
    return (
        torch.from_numpy(imgs),
        torch.tensor(targets, dtype=torch.long),
        torch.from_numpy(input_lengths),
        torch.from_numpy(target_lengths),
    )


def ctc_forced_align(log_probs: np.ndarray, target_ids: Sequence[int]) -> "list[tuple[int, int]] | None":
    """Viterbi forced alignment of ``target_ids`` against ``[T, V]`` log-probs.

    Returns one ``(start_frame, end_frame)`` span per target id (frames are
    CTC steps), or ``None`` when the sequence cannot fit the strip.
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    if lp.ndim != 2:
        raise ValueError("ctc_forced_align expects [T, V] log-probs of a single strip")
    t_len, _v = lp.shape
    u_len = len(target_ids)
    if u_len == 0 or t_len < u_len:
        return None

    s_len = 2 * u_len + 1
    ext = np.zeros(s_len, dtype=np.int64)
    for k, tid in enumerate(target_ids):
        ext[2 * k + 1] = int(tid)

    neg = -1e18
    alpha = np.full(s_len, neg)
    alpha[0] = lp[0, ext[0]]
    if s_len > 1:
        alpha[1] = lp[0, ext[1]]
    back = np.zeros((t_len, s_len), dtype=np.int32)

    for t in range(1, t_len):
        new = np.full(s_len, neg)
        for s in range(s_len):
            best_prev, best_state = alpha[s], s
            if s >= 1 and alpha[s - 1] > best_prev:
                best_prev, best_state = alpha[s - 1], s - 1
            if s >= 2 and ext[s] != ext[s - 2] and alpha[s - 2] > best_prev:
                best_prev, best_state = alpha[s - 2], s - 2
            new[s] = best_prev + lp[t, ext[s]]
            back[t, s] = best_state
        alpha = new

    end_state = s_len - 1 if alpha[s_len - 1] >= alpha[s_len - 2] else s_len - 2
    states = np.zeros(t_len, dtype=np.int64)
    s = int(end_state)
    for t in range(t_len - 1, -1, -1):
        states[t] = s
        if t > 0:
            s = int(back[t, s])

    spans: list[tuple[int, int]] = []
    prev_end = 0
    for k in range(u_len):
        frames = np.flatnonzero(states == 2 * k + 1)
        if frames.size == 0:
            # Defensive: interpolate a token the lattice path merged into a repeat.
            later = np.flatnonzero(states > 2 * k + 1)
            start = int(later[0]) if later.size else t_len - 1
            spans.append((max(0, start - 1), max(prev_end + 1, start)))
            prev_end = spans[-1][1]
        else:
            spans.append((int(frames[0]), int(frames[-1]) + 1))
            prev_end = int(frames[-1]) + 1
    return spans


def snap_to_valley(x: int, col_ink: np.ndarray, max_shift: int = 12) -> int:
    """Move a pixel boundary to the lowest-ink nearby column (an ink valley)."""
    w = len(col_ink)
    if w == 0:
        return x
    x = int(np.clip(x, 0, max(0, w - 1)))
    lo = max(0, x - max_shift)
    hi = min(w, x + max_shift + 1)
    if hi <= lo:
        return x
    off = int(np.argmin(col_ink[lo:hi]))
    return lo + off


def align_text_on_strip(
    crnn: "PersonalCRNN",
    tokenizer: CTCTokenizer,
    strip64: np.ndarray,
    text: str,
    device: "str | torch.device | None" = None,
) -> "list[tuple[str, int, int]] | None":
    """Align each character of ``text`` onto ``strip64`` (a 64 px tall grayscale strip).

    Returns a list of ``(char, x0, x1)`` spans in strip coordinates, or ``None``
    when the text cannot be aligned (empty/unknown text, too few frames).
    """
    known = tokenizer.known_text(text)
    if not known:
        return None
    ids = tokenizer.encode(known)
    tensor = strip_to_crnn_tensor(strip64).unsqueeze(0)
    if device is not None:
        tensor = tensor.to(device)
    with torch.no_grad():
        log_probs = crnn(tensor)  # [T, 1, V]
    spans = ctc_forced_align(log_probs[:, 0, :].detach().cpu().numpy(), ids)
    if spans is None:
        return None
    w = int(strip64.shape[1])
    t_len = int(log_probs.shape[0])
    px_per_frame = w / float(max(1, t_len))
    out: list[tuple[str, int, int]] = []
    for ch, (t0, t1) in zip(known, spans):
        x0 = int(np.clip(round(t0 * px_per_frame), 0, w - 1))
        x1 = int(np.clip(round(t1 * px_per_frame), x0 + 2, w))
        out.append((ch, x0, x1))
    return out


def _bucket_batches(widths: Sequence[int], batch_size: int) -> list[list[int]]:
    """Group sample indices into width-sorted batches to minimise padding."""
    order = sorted(range(len(widths)), key=lambda i: widths[i])
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]


def train_aligner(
    lines_records: Sequence[LineRecord],
    out_path: Path | str,
    epochs: int = 40,
    device: "str | None" = None,
    batch_size: int = 16,
    lr: float = 2e-3,
    log: Callable[[str], None] = print,
) -> Path:
    """Train a CRNN-CTC aligner on line records and save it to ``out_path``.

    The alphabet is derived from the records' transcripts. Returns the path of
    the saved checkpoint (``vocab[0]`` is the CTC blank).
    """
    if not lines_records:
        raise ValueError("train_aligner needs at least one line record")
    out_path = Path(out_path)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = CTCTokenizer.from_texts(str(r.get("text", "")) for r in lines_records)
    dataset = LineCTCDataset(lines_records, tokenizer)
    log(f"[aligner] {len(dataset)} lines, alphabet {len(tokenizer)} (device: {device})")

    widths = [normalize_height_64(load_line_image(r["image"])).shape[1] for r in lines_records]
    batches = _bucket_batches(widths, batch_size)
    model = PersonalCRNN(len(tokenizer)).to(device)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    for epoch in range(1, epochs + 1):
        model.train()
        rng = np.random.default_rng(1234 + epoch)
        order = rng.permutation(len(batches))
        total, seen = 0.0, 0
        for bi in order:
            idxs = batches[int(bi)]
            batch = collate_var_width([dataset[i] for i in idxs])
            imgs, targets, in_lens, tgt_lens = (t.to(device) for t in batch)
            log_probs = model(imgs)
            loss = ctc(log_probs, targets, in_lens, tgt_lens)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.item())
            seen += 1
        sched.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            cer = _quick_cer(model, dataset, tokenizer, device, limit=64)
            log(f"[aligner] epoch {epoch}/{epochs} loss {total / max(1, seen):.3f} CER {cer:.3f}")

    cer = _quick_cer(model, dataset, tokenizer, device, limit=256)
    save_crnn(out_path, model, tokenizer.vocab, native_64=True, cer=cer)
    log(f"[aligner] saved {out_path} (CER {cer:.3f})")
    return out_path


def _quick_cer(model: PersonalCRNN, dataset: LineCTCDataset, tokenizer: CTCTokenizer, device: str, limit: int) -> float:
    """Greedy-decode a sample of the training lines and return the character error rate."""
    model.eval()
    idxs = list(range(len(dataset)))[:limit]
    if not idxs:
        return 0.0
    err = 0
    ref = 0
    with torch.no_grad():
        for i in idxs:
            arr, _ids = dataset[i]
            tensor = torch.from_numpy(arr).unsqueeze(0).to(device)
            pred = greedy_ctc_decode(model(tensor), {j: c for j, c in enumerate(tokenizer.vocab)})[0]
            truth = tokenizer.decode(dataset.target(i))
            err += edit_distance(pred, truth)
            ref += len(truth)
    return err / max(1, ref)


def _records_from_dir(lines_dir: Path) -> list[LineRecord]:
    """Collect ``*.png`` + ``*.txt`` pairs from a directory into line records."""
    from ..config import IMAGE_EXTENSIONS

    records: list[LineRecord] = []
    for img in sorted(p for p in lines_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
        txt = img.with_suffix(".txt")
        if txt.exists():
            records.append({"image": img, "text": txt.read_text(encoding="utf-8-sig").strip()})
    return records


def main(argv: "list[str] | None" = None) -> int:
    """CLI: train a CRNN aligner from line images + transcripts.

    ``--lines`` accepts either a directory of ``*.png``/``*.txt`` pairs or a
    JSONL file with ``{"image": ..., "text": ...}`` records.
    """
    parser = argparse.ArgumentParser(
        prog="python -m skripta.dataset.ctc_align",
        description="Train a CRNN-CTC line aligner on line images with transcripts.",
    )
    parser.add_argument("--lines", required=True, help="Directory of *.png + *.txt pairs, or a JSONL file")
    parser.add_argument("--out", required=True, help="Output checkpoint path (*.pt)")
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs (default 40)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--device", default=None, help="cuda / cpu / mps (default: auto)")
    args = parser.parse_args(argv)

    lines = Path(args.lines)
    if lines.is_dir():
        records = _records_from_dir(lines)
    elif lines.suffix.lower() == ".jsonl":
        records = [
            {"image": Path(r["image"]), "text": str(r.get("text", ""))}
            for r in (json.loads(line) for line in lines.read_text(encoding="utf-8").splitlines() if line.strip())
        ]
    else:
        parser.error("--lines must be a directory or a .jsonl file")
    if not records:
        parser.error("no line records found")
    train_aligner(records, Path(args.out), epochs=args.epochs, device=args.device, batch_size=args.batch_size, lr=args.lr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
