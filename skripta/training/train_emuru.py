"""Multi-stage Emuru fine-tuning on a dataset built by ``skripta.dataset.build_dataset``.

Stages
------
1. **Full corpus.** Same-page strips (1-2 lines, 3-6 word chains with rare-character
   words injected after a clean first word, short 2-word continuations) are
   assembled on the fly so the style prefix and the target always come from the
   same page. Column-weighted latent MSE + L1, latent noise, contiguous span
   scheduled sampling against autoregressive drift and an optional differentiable
   CTC legibility loss through the frozen VAE decoder and the dataset's CRNN.
2. **Focus mix** (optional). Pages whose metadata tags intersect ``--focus-tags``
   are oversampled (``1 - anchor_frac`` of strips) while ``anchor_frac`` of strips
   keep coming from the whole corpus so rare letters are not forgotten.
3. **Anti-smudge VAE decoder polish.** Only the VAE decoder is trained (encoder
   frozen, EMA 0.995) on a mix of clean, noisy and real T5-predicted latents with
   ink / tight-junction-white / paper weighting, background-haze suppression and
   Sobel + Laplacian edge terms. This removes grey inter-letter blotting.

The best EMA checkpoint (by held-out latent MSE + autoregressive CER on diagnostic
prompts + blank count) is reloaded before Stage 2 and before Stage 3.

Memory profiles are picked from the GPU size: on cards below 20 GB the model runs
in BF16 with :class:`~skripta.training.optimizers.CPUOffloadAdamW`,
CPU EMA and gradient checkpointing (8 GB is enough); on 40-80 GB cards it trains
FP32-master AdamW on the GPU with a GPU EMA and large batches.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset, Sampler

from .. import config
from ..emuru_model import EmuruModel, collate_emuru, load_font, save_emuru_checkpoint, strip_to_tensor, trim_x_u8
from ..model_crnn import PersonalCRNN, greedy_ctc_decode, load_crnn
from ..text_utils import detect_language, edit_distance
from .losses import differentiable_ctc_loss, laplacian_edge_loss, measure_64px_crispness, sobel_edge_loss
from .optimizers import CPUOffloadAdamW, ModelEMA, build_optimizer

DIAG_PROMPTS = {
    "en": [
        "the quick brown fox",
        "handwritten notes",
        "Wednesday afternoon",
        "a well-known fact",
        "jumps over the lazy dog.",
        "Quarterly review",
        "Zebra crossing — maybe",
        "eighteenth century",
        "Physics and chemistry",
        "in other words,",
    ],
    "ru": [
        "восемнадцатого века",
        "объединений, которые",
        "безударных гласных в корне",
        "внутреннее напряжение",
        "включает в себя",
        "очарование — чары",
        "Фотосинтез представляет собой",
        "Гражданское общество",
        "Строительство флота",
        "Задача 4. Химия и физика",
    ],
    "stem": [
        "F = ma",
        "v = 12 м/с",
        "a = 3 m/s²",
        "x² + 2x - 3 = 0",
        "H₂SO₄",
        "△ABC",
        "∠A = 60°",
        "S = 52 см²",
        "m = 2 кг",
        "AB = 10√3",
    ],
}

STEM_KEY_CHARS = set("FHODSVmtaxMNR7√±×÷→∠Δ△°²³₀₁₂=()+-")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if raw:
            try:
                rows.append(json.loads(raw))
            except ValueError:
                continue
    return rows


def _val_pages(data_dir: Path) -> set[str]:
    info = data_dir / "dataset_info.json"
    if info.exists():
        try:
            return {str(p) for p in json.loads(info.read_text(encoding="utf-8")).get("val_pages", [])}
        except ValueError:
            pass
    return {str(r.get("page_id", r.get("page", ""))) for r in _read_jsonl(data_dir / "val.jsonl")}


def _record_split(r: dict, val_pages: set[str]) -> str:
    if r.get("split") in ("train", "val"):
        return r["split"]
    return "val" if str(r.get("page_id", r.get("page", ""))) in val_pages else "train"


def corpus_rare_chars(data_dir: Path, extra: Optional[set[str]] = None) -> set[str]:
    """Letters that are scarce in the training text (plus all capitals seen fewer than 40 times)."""
    counts: Counter[str] = Counter()
    for r in _read_jsonl(data_dir / "train.jsonl"):
        counts.update(c for c in str(r.get("text", "")) if c.isalpha())
    if not counts:
        return set(extra or ())
    med = float(np.median(list(counts.values())))
    rare = {c for c, n in counts.items() if n <= max(3.0, 0.25 * med) or (c.isupper() and n < 40)}
    return rare | set(extra or ())


class SamePageDataset(Dataset):
    """Same-page strip assembly with page-level splits, rare-word injection and width-planned epochs."""

    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        samples_per_epoch: int = 3600,
        max_w: int = 1440,
        pad_right: int = 96,
        augment: bool = True,
        focus_tags: Optional[set[str]] = None,
        focus_mix: bool = False,
        focus_only: bool = False,
        anchor_frac: float = 0.22,
        rare_chars: Optional[set[str]] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.samples_per_epoch = samples_per_epoch
        self.max_w = max_w
        self.pad_right = pad_right
        self.augment = augment
        self.focus_tags = set(focus_tags or ())
        self.focus_mix = focus_mix and bool(self.focus_tags)
        self.anchor_frac = anchor_frac
        self.rare_chars = rare_chars if rare_chars is not None else corpus_rare_chars(self.data_dir)

        val_pages = _val_pages(self.data_dir)
        self.page_lines: dict[str, list[tuple[np.ndarray, str]]] = defaultdict(list)
        self.page_words: dict[str, list[tuple[np.ndarray, str]]] = defaultdict(list)
        self.page_rare: dict[str, list[tuple[np.ndarray, str]]] = defaultdict(list)
        self.page_rare_w: dict[str, list[float]] = {}
        self.page_focus: dict[str, bool] = {}
        char_counts: Counter[str] = Counter()

        sources = [("lines.jsonl", True), ("train.jsonl", False), ("val.jsonl", False)]
        for fn, is_line in sources:
            for r in _read_jsonl(self.data_dir / fn):
                if _record_split(r, val_pages) != split:
                    continue
                pid = str(r.get("page_id", r.get("page", "")))
                if focus_only and not (set(r.get("tags") or []) & self.focus_tags):
                    continue
                p = self.data_dir / r["image"]
                if not p.exists():
                    continue
                with Image.open(p) as im:
                    arr = trim_x_u8(np.array(im.convert("L"), dtype=np.uint8))
                if arr.shape[0] != 64 or arr.shape[1] < (16 if is_line else 10) or arr.shape[1] > max_w - 24:
                    continue
                txt = str(r.get("text", "")).strip()
                if not txt:
                    continue
                (self.page_lines if is_line else self.page_words)[pid].append((arr, txt))
                if not is_line and any(c in self.rare_chars for c in txt):
                    self.page_rare[pid].append((arr, txt))
                char_counts.update(txt)
                if set(r.get("tags") or []) & self.focus_tags:
                    self.page_focus[pid] = True

        # Inverse-sqrt weights so the scarcest characters get balanced exposure
        for pid, rwords in self.page_rare.items():
            ws = []
            for _, t in rwords:
                best = 1.0
                for c in t:
                    if c in self.rare_chars:
                        best = max(best, 3.0 / math.sqrt(max(1, char_counts[c])))
                ws.append(best)
            self.page_rare_w[pid] = ws

        self.all_pids = sorted(pid for pid in set(self.page_lines) | set(self.page_words) if self.page_lines[pid] or len(self.page_words[pid]) >= 2)
        self.focus_pids = [pid for pid in self.all_pids if self.page_focus.get(pid)]
        self.weighted_pids: list[str] = []
        for pid in self.all_pids:
            self.weighted_pids.extend([pid] * (3 if self.page_focus.get(pid) else 1))

        self.val_items: list[tuple[np.ndarray, str]] = []
        if split == "val":
            for pid in self.all_pids:
                self.val_items.extend(self.page_lines[pid])
            if not self.val_items:
                for pid in self.all_pids:
                    self.val_items.extend(self.page_words[pid])

        self.epoch_plan: list[tuple[str, str, list[int], int]] = []
        if split == "train" and self.all_pids:
            self.build_epoch_plan()
        n_l = sum(len(v) for v in self.page_lines.values())
        n_w = sum(len(v) for v in self.page_words.values())
        print(f"SamePageDataset[{split}{'/focus' if self.focus_mix else ''}]: {len(self.all_pids)} pages | {n_l} lines | {n_w} words | {len(self)} items", flush=True)

    def _pick_pid(self) -> str:
        if self.focus_mix and self.focus_pids and random.random() >= self.anchor_frac:
            return random.choice(self.focus_pids)
        return random.choice(self.weighted_pids)

    def build_epoch_plan(self) -> None:
        plan: list[tuple[str, str, list[int], int]] = []
        for _ in range(self.samples_per_epoch):
            pid = self._pick_pid()
            lines = self.page_lines.get(pid, [])
            words = self.page_words.get(pid, [])
            rare = self.page_rare.get(pid, [])
            u = random.random()
            if lines and (u < 0.50 or len(words) < 2):
                idxs = random.sample(range(len(lines)), 2) if (len(lines) >= 2 and random.random() < 0.42) else [random.randrange(len(lines))]
                est_w = min(self.max_w, sum(lines[i][0].shape[1] for i in idxs) + 30 * (len(idxs) - 1) + 12)
                plan.append((pid, "lines", idxs, est_w))
            elif u < 0.85 and len(words) >= 2:
                k = min(len(words), random.randint(3, 6))
                idxs = random.sample(range(len(words)), k)
                est_w = min(self.max_w, sum(words[i][0].shape[1] for i in idxs) + 22 * (k - 1) + 12)
                plan.append((pid, "chain_rare" if (rare and random.random() < 0.68) else "chain", idxs, est_w))
            elif len(words) >= 2:
                idxs = random.sample(range(len(words)), 2)
                est_w = min(self.max_w, sum(words[i][0].shape[1] for i in idxs) + 34)
                plan.append((pid, "short_rare" if (rare and random.random() < 0.55) else "short", idxs, est_w))
            elif lines:
                idxs = [random.randrange(len(lines))]
                plan.append((pid, "lines", idxs, min(self.max_w, lines[idxs[0]][0].shape[1] + 12)))
            else:
                plan.append((pid, "short", [0], min(self.max_w, words[0][0].shape[1] + 12)))
        self.epoch_plan = plan

    def __len__(self) -> int:
        return len(self.val_items) if self.split == "val" else (self.samples_per_epoch if self.all_pids else 0)

    def _aug_strip(self, arr_u8: np.ndarray) -> np.ndarray:
        if not self.augment:
            return arr_u8
        im = Image.fromarray(arr_u8)
        w, h = im.size
        nw = max(16, min(self.max_w, int(round(w * random.uniform(0.95, 1.05)))))
        if nw != w:
            im = im.resize((nw, h), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = 1.0 - (np.clip(1.0 - arr, 0.0, 1.0) ** random.uniform(0.94, 1.07))
        return np.clip(arr * 255.0, 0, 255).astype(np.uint8)

    def _stitch(self, chunks: list[tuple[np.ndarray, str]], gap_lo: int, gap_hi: int) -> tuple[np.ndarray, str]:
        pieces, texts = [], []
        cur_w = 6
        for arr, txt in chunks:
            gap = random.randint(gap_lo, gap_hi) if pieces else 0
            if cur_w + gap + arr.shape[1] > self.max_w and pieces:
                break
            pieces.append((arr, gap))
            texts.append(txt)
            cur_w += gap + arr.shape[1]
        canvas = np.full((64, cur_w + 6), 255, dtype=np.uint8)
        x = 6
        for arr, gap in pieces:
            x += gap
            dy = random.randint(-1, 1) if self.augment else 0
            y0, y1 = max(0, dy), min(64, 64 + dy)
            sy0 = max(0, -dy)
            canvas[y0:y1, x : x + arr.shape[1]] = np.minimum(canvas[y0:y1, x : x + arr.shape[1]], arr[sy0 : sy0 + (y1 - y0), :])
            x += arr.shape[1]
        return canvas, " ".join(texts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str, int]:
        if self.split == "val":
            canvas, text = self.val_items[idx]
        else:
            pid, mode, idxs, _ = self.epoch_plan[idx]
            lines = self.page_lines.get(pid, [])
            words = self.page_words.get(pid, [])
            rare = self.page_rare.get(pid, [])
            r_ws = self.page_rare_w.get(pid, [])
            if mode == "lines":
                canvas, text = self._stitch([lines[i] for i in idxs], 24, 36)
            elif mode == "chain_rare" and rare and len(words) >= 2:
                pick = [words[i] for i in idxs]
                for j, item in enumerate(random.choices(rare, weights=r_ws, k=min(len(rare), min(2, len(pick) - 1))), 1):
                    pick[j] = item
                tail = pick[1:]
                random.shuffle(tail)
                canvas, text = self._stitch([pick[0]] + tail, 16, 28)  # word 0 stays a clean style prefix
            elif mode == "short_rare" and rare and len(words) >= 2:
                canvas, text = self._stitch([words[idxs[0]], random.choices(rare, weights=r_ws, k=1)[0]], 16, 26)
            else:
                canvas, text = self._stitch([words[i] for i in idxs], 16, 28)
            canvas = self._aug_strip(canvas)
        raw_w = canvas.shape[1]
        return strip_to_tensor(canvas, pad_extra=self.pad_right, round_up=True), text, raw_w


class BucketedBatchSampler(Sampler[list[int]]):
    """Mega-batch width sorting so batches hold similar-width strips (less padding)."""

    def __init__(self, ds: SamePageDataset, batch_size: int, drop_last: bool = True) -> None:
        self.ds = ds
        self.batch_size = batch_size
        self.drop_last = drop_last

    def __iter__(self):
        order = list(range(len(self.ds)))
        random.shuffle(order)
        mega = self.batch_size * 16
        batches: list[list[int]] = []
        for s in range(0, len(order), mega):
            chunk = sorted(order[s : s + mega], key=lambda i: self.ds.epoch_plan[i][3])
            for b0 in range(0, len(chunk), self.batch_size):
                b = chunk[b0 : b0 + self.batch_size]
                if len(b) == self.batch_size or not self.drop_last:
                    batches.append(b)
        random.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        n = len(self.ds)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _column_weights(raw_ws: list[int], T: int, device: torch.device) -> torch.Tensor:
    """Weight 1.65 on text columns, 1.0 on the 12 stop columns right after, 0 beyond (padding)."""
    col_w = torch.zeros((len(raw_ws), T, 1), device=device, dtype=torch.float32)
    for i, rw in enumerate(raw_ws):
        tc = min(T, (rw + 7) // 8)
        col_w[i, :tc, 0] = 1.65
        col_w[i, tc : min(T, tc + 12), 0] = 1.0
    return col_w


@torch.inference_mode()
def _crnn_read(crnn: PersonalCRNN, i2c: dict[int, str], arr_u8: np.ndarray, device: torch.device, native_64: bool) -> str:
    arr = arr_u8
    if not native_64:
        h0, w0 = arr.shape
        nw = max(8, int(round(w0 * (52.0 / float(max(1, h0))))))
        rs = np.array(Image.fromarray(arr).resize((nw, 52), Image.Resampling.BILINEAR), dtype=np.uint8)
        arr = np.full((64, nw), 255, dtype=np.uint8)
        arr[6:58, :] = rs
    h, w = arr.shape
    buf = np.full((64, max(8, ((w + 3) // 4) * 4)), 255, dtype=np.uint8)
    buf[: min(64, h), :w] = arr[: min(64, h), :]
    ten = torch.from_numpy((buf.astype(np.float32) / 127.5) - 1.0).unsqueeze(0).unsqueeze(0).to(device)
    return greedy_ctc_decode(crnn(ten), i2c)[0]


def pick_eval_style(data_dir: Path) -> Optional[tuple[Path, str]]:
    """A clean mid-length phrase crop to use as the style prefix during evaluation."""
    rows = _read_jsonl(data_dir / "train.jsonl")
    good = [r for r in rows if 8 <= len(str(r.get("text", ""))) <= 22 and int(r.get("ocr_ed", 0)) == 0 and (data_dir / r["image"]).exists()]
    good.sort(key=lambda r: (abs(len(str(r["text"])) - 15), str(r["image"])))
    if good:
        return data_dir / good[0]["image"], str(good[0]["text"]).strip()
    rows = [r for r in rows if (data_dir / r["image"]).exists()]
    return (data_dir / rows[0]["image"], str(rows[0]["text"]).strip()) if rows else None


@torch.inference_mode()
def evaluate(
    model: EmuruModel,
    val_ds: Optional[SamePageDataset],
    data_dir: Path,
    device: torch.device,
    crnn: Optional[PersonalCRNN],
    i2c: dict[int, str],
    native_64: bool,
    prompts: list[str],
    out_preview: Optional[Path] = None,
) -> dict[str, float]:
    """Held-out teacher-forced latent MSE + autoregressive CER/blank count/crispness on diagnostic prompts."""
    model.eval()
    use_bf16 = device.type == "cuda"
    val_mse = 0.0
    if val_ds is not None and len(val_ds) > 0:
        tot, nb = 0.0, 0
        for imgs, texts, raw_ws in DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate_emuru):
            imgs = imgs.to(device)
            toks = model.tokenizer(texts, return_tensors="pt", padding=True)
            z_seq = model.query_rearrange(model.vae.encode(imgs.float()).latent_dist.mean)
            B, T, D = z_seq.shape
            col_w = _column_weights(raw_ws, T, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                dec_emb = model.vae_to_t5(z_seq.to(model.sos.weight.dtype))
                sos = model.sos.weight.unsqueeze(0).expand(B, 1, -1)
                out = model.T5(input_ids=toks.input_ids.to(device), attention_mask=toks.attention_mask.to(device), decoder_inputs_embeds=torch.cat([sos, dec_emb], dim=1))
                pred = model.t5_to_vae(out.logits[:, :-1])
                loss = (((pred.float() - z_seq.float()) ** 2) * col_w).sum() / (col_w.sum() * D + 1e-6)
            tot += float(loss.item())
            nb += 1
        val_mse = tot / max(1, nb)

    ref = pick_eval_style(data_dir)
    ce_ci = ce_cs = ct = 0
    n_blanks = 0
    r75s, blots = [], []
    rows_out: list[tuple[str, Image.Image]] = []
    if ref is not None:
        spath, stxt = ref
        arr = trim_x_u8(np.array(Image.open(spath).convert("L"), dtype=np.uint8))
        st_ten = strip_to_tensor(arr, pad_extra=8, round_up=True).unsqueeze(0).to(device)
        rows_out.append((f"[style] {stxt}", Image.fromarray(arr).convert("RGB")))
        for pr in prompts:
            gen = model.generate(style_text=stxt, gen_text=pr, style_img=st_ten, max_new_tokens=150, stopping_after=8)
            g_u8 = np.array(gen.convert("L"), dtype=np.uint8)
            if int((g_u8 < 210).sum()) < 120 or g_u8.shape[1] < 48:
                n_blanks += 1
            r75, bl5 = measure_64px_crispness(g_u8)
            if r75 > 0:
                r75s.append(r75)
                blots.append(bl5)
            label = pr
            if crnn is not None:
                hyp = _crnn_read(crnn, i2c, g_u8, device, native_64)
                ce_ci += edit_distance(hyp.lower(), pr.lower())
                ce_cs += edit_distance(hyp, pr)
                ct += max(1, len(pr))
                label = f"{pr}   | ocr: {hyp}"
            rows_out.append((label, gen.convert("RGB")))
        if out_preview is not None:
            font = load_font(14)
            sheet_w = max(960, min(1480, max(im.width for _, im in rows_out) + 36))
            sheet = Image.new("RGB", (sheet_w, len(rows_out) * 90 + 24), (242, 245, 250))
            dr = ImageDraw.Draw(sheet)
            for i, (title, im) in enumerate(rows_out):
                y0 = 10 + i * 90
                dr.text((14, y0 + 2), title, fill=(140, 20, 20) if title.startswith("[style]") else (20, 40, 125), font=font)
                sheet.paste(im.crop((0, 0, min(sheet_w - 28, im.width), im.height)), (14, y0 + 22))
            out_preview.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(out_preview)
    return {
        "val_mse": val_mse,
        "gen_cer_ci": ce_ci / float(ct) if ct else 0.0,
        "gen_cer_cs": ce_cs / float(ct) if ct else 0.0,
        "blanks": float(n_blanks),
        "r75_64": float(np.mean(r75s)) if r75s else 0.0,
        "blot5_64": float(np.mean(blots)) if blots else 0.0,
    }


def composite_score(m: dict[str, float]) -> float:
    return m["gen_cer_ci"] + 0.5 * m["gen_cer_cs"] + 0.35 * m["val_mse"] + 0.06 * m["blanks"]


# ---------------------------------------------------------------------------
# Training stages
# ---------------------------------------------------------------------------


def run_stage(
    model: EmuruModel,
    ema: ModelEMA,
    ds: SamePageDataset,
    val_ds: Optional[SamePageDataset],
    device: torch.device,
    crnn: Optional[PersonalCRNN],
    c2i: dict[str, int],
    i2c: dict[int, str],
    native_64: bool,
    stage_name: str,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    latent_noise: float,
    ss_prob_start: float,
    ss_prob_end: float,
    ocr_weight: float,
    ocr_sub_k: int,
    workers: int,
    out_dir: Path,
    data_dir: Path,
    prompts: list[str],
    cpu_offload: bool = False,
    max_steps_test: int = 0,
    best_tracker: Optional[dict] = None,
) -> None:
    if epochs <= 0 or len(ds) == 0:
        return
    trainable = [p for p in model.parameters() if p.requires_grad]
    total_opt_steps = max(1, max(1, (len(ds) // batch_size) // grad_accum) * epochs)
    opt = build_optimizer(
        trainable,
        lr=lr,
        weight_decay=0.015,
        vram_gb=(0.0 if cpu_offload else 99.0),
        force_offload=cpu_offload,
    )
    sched_opt = opt.opt if isinstance(opt, CPUOffloadAdamW) else opt
    warmup = min(120, max(16, total_opt_steps // 12))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / float(max(1, total_opt_steps - warmup))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(sched_opt, lr_lambda)
    use_bf16 = device.type == "cuda"
    print(
        f"\n=== {stage_name} [{'cpu-offload AdamW' if cpu_offload else 'GPU AdamW + EMA'}]: lr={lr:.1e}, "
        f"batch={batch_size}x{grad_accum}, {epochs} ep ({total_opt_steps} steps), ocr_w={ocr_weight}, ss={ss_prob_start}->{ss_prob_end} ===",
        flush=True,
    )
    t0 = time.time()
    opt_step = 0
    for ep in range(1, epochs + 1):
        ds.build_epoch_plan()
        dl = DataLoader(ds, batch_sampler=BucketedBatchSampler(ds, batch_size=batch_size), num_workers=workers, pin_memory=use_bf16, collate_fn=collate_emuru)
        model.train()
        model.vae.eval()
        model.T5.config.use_cache = False
        tot_lat = tot_ocr = 0.0
        n_b = n_ocr = 0
        opt.zero_grad(set_to_none=True)
        ep_prog = float(ep - 1) / float(max(1, epochs - 1))
        ss_prob = ss_prob_start + (ss_prob_end - ss_prob_start) * ep_prog if (ep >= 3 or max_steps_test > 0) else 0.0
        ss_mix = 0.18 + 0.08 * ep_prog

        for bi, (imgs, texts, raw_ws) in enumerate(dl, 1):
            imgs = imgs.to(device, non_blocking=True)
            toks = model.tokenizer(texts, return_tensors="pt", padding=True)
            input_ids = toks.input_ids.to(device, non_blocking=True)
            attention_mask = toks.attention_mask.to(device, non_blocking=True)
            with torch.no_grad():
                z_seq = model.query_rearrange(model.vae.encode(imgs.float()).latent_dist.sample())
            B, T, D = z_seq.shape
            col_w = _column_weights(raw_ws, T, device)
            z_in = z_seq + torch.randn_like(z_seq) * latent_noise if latent_noise > 0 else z_seq

            # Contiguous-span scheduled sampling: the first 12 columns (style prefix) stay clean
            if ss_prob > 0 and T > 18 and random.random() < ss_prob:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    dec0 = model.vae_to_t5(z_in.to(model.sos.weight.dtype))
                    sos0 = model.sos.weight.unsqueeze(0).expand(B, 1, -1)
                    out0 = model.T5(input_ids=input_ids, attention_mask=attention_mask, decoder_inputs_embeds=torch.cat([sos0, dec0], dim=1))
                    pred0 = model.t5_to_vae(out0.logits[:, :-1]).float()
                t0_s = random.randint(12, max(12, T // 2))
                t1_s = min(T, t0_s + random.randint(12, max(16, T - t0_s)))
                mix = torch.zeros((B, T, 1), device=device, dtype=torch.float32)
                mix[:, t0_s:t1_s, :] = ss_mix
                z_in = z_in * (1.0 - mix) + pred0 * mix

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                dec_emb = model.vae_to_t5(z_in.to(model.sos.weight.dtype))
                sos = model.sos.weight.unsqueeze(0).expand(B, 1, -1)
                out = model.T5(input_ids=input_ids, attention_mask=attention_mask, decoder_inputs_embeds=torch.cat([sos, dec_emb], dim=1))
                pred_lat = model.t5_to_vae(out.logits[:, :-1])
                diff = pred_lat.float() - z_seq.float()
                denom = col_w.sum() * D + 1e-6
                lat_loss = 0.85 * ((diff ** 2) * col_w).sum() / denom + 0.15 * (diff.abs() * col_w).sum() / denom

            loss = lat_loss
            ocr_stride = 4 if cpu_offload else 2
            if crnn is not None and ocr_weight > 0 and (ep >= 2 or opt_step >= warmup or max_steps_test > 0) and bi % ocr_stride == 0:
                ocr_l = differentiable_ctc_loss(model, crnn, c2i, pred_lat, texts, raw_ws, sub_k=ocr_sub_k, native_64=native_64)
                if torch.isfinite(ocr_l) and float(ocr_l.item()) > 0.0:
                    loss = lat_loss + ocr_weight * min(1.0, float(ep) / 3.0) * ocr_l
                    tot_ocr += float(ocr_l.item())
                    n_ocr += 1
            (loss / grad_accum).backward()
            tot_lat += float(lat_loss.item())
            n_b += 1

            if bi % grad_accum == 0 or bi == len(dl):
                if isinstance(opt, CPUOffloadAdamW):
                    gnorm = opt.step(max_grad_norm=1.0)
                else:
                    gnorm = float(nn.utils.clip_grad_norm_(trainable, 1.0))
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                sched.step()
                ema.update(model)
                opt_step += 1
                if max_steps_test > 0:
                    peak = torch.cuda.max_memory_allocated() / 1e9 if use_bf16 else 0.0
                    print(f"  [smoke step {opt_step}/{max_steps_test}] lat={tot_lat / max(1, n_b):.5f} ctc={tot_ocr / max(1, n_ocr):.4f} gnorm={gnorm:.2f} peak_vram={peak:.2f} GB {time.time() - t0:.1f}s", flush=True)
                    if opt_step >= max_steps_test:
                        return

        peak = torch.cuda.max_memory_allocated() / 1e9 if use_bf16 else 0.0
        print(
            f"  [{stage_name} ep {ep:02d}/{epochs}] lat={tot_lat / max(1, n_b):.5f} | "
            f"{'ctc=%.4f' % (tot_ocr / n_ocr) if n_ocr else 'ctc=off'} | lr={sched.get_last_lr()[0]:.2e} | vram={peak:.2f} GB | {(time.time() - t0) / 60:.1f} min",
            flush=True,
        )
        if ep % (1 if epochs <= 12 else 2) == 0 or ep == 1 or ep == epochs:
            ema.apply_to(model)
            m = evaluate(model, val_ds, data_dir, device, crnn, i2c, native_64, prompts, out_preview=out_dir / f"preview_{stage_name}_ep{ep:02d}.png")
            print(
                f"    [EMA val ep {ep:02d}] val_mse={m['val_mse']:.5f} | cer_ci={100 * m['gen_cer_ci']:.2f}% cs={100 * m['gen_cer_cs']:.2f}% | "
                f"blanks={int(m['blanks'])} | r75={m['r75_64']:.2f} blot5={m['blot5_64']:.3f}",
                flush=True,
            )
            save_emuru_checkpoint(model, out_dir / f"{stage_name}_ema_latest.pt", stage_name, ep)
            score = composite_score(m)
            if best_tracker is not None and score < best_tracker.get("best_score", 1e9):
                best_tracker.update(best_score=score, best_ep=ep, best_stage=stage_name)
                save_emuru_checkpoint(model, out_dir / "best_ema_val.pt", f"{stage_name}_best", ep)
                print(f"    -> new best EMA checkpoint (score={score:.4f})", flush=True)
            ema.restore(model)


def polish_vae_decoder(
    model: EmuruModel,
    ds: SamePageDataset,
    device: torch.device,
    steps: int = 1400,
    batch_size: int = 16,
    out_dir: Optional[Path] = None,
    use_t5_latents: bool = True,
    lr: float = 4.0e-5,
) -> None:
    """Stage 3: noise-robust anti-smudge decoder polish (see the module docstring)."""
    print(f"\n=== Stage 3: anti-smudge VAE decoder polish ({steps} steps, batch={batch_size}, t5_mix={use_t5_latents}) ===", flush=True)
    for p in model.parameters():
        p.requires_grad = False
    dec_params = list(model.vae.decoder.parameters()) + list(model.vae.post_quant_conv.parameters())
    for p in dec_params:
        p.requires_grad = True
    model.T5.eval()
    model.vae.encoder.eval()
    model.vae.quant_conv.eval()

    items: list[tuple[np.ndarray, str]] = []
    for lst in ds.page_lines.values():
        items.extend(lst)
    for lst in ds.page_words.values():
        items.extend((a, t) for a, t in lst if a.shape[1] >= 48)
    if not items:
        print("  no strips available; skipping polish", flush=True)
        model.freeze_vae()
        return
    crop_w = 512
    short_items = [x for x in items if 48 <= x[0].shape[1] <= crop_w] or items

    sample_arr = next((a[:, :crop_w] for a, _ in items if a.shape[1] >= 540), items[0][0][:, :crop_w])
    if sample_arr.shape[1] < crop_w:
        pad = np.full((64, crop_w), 255, dtype=np.uint8)
        pad[:, : sample_arr.shape[1]] = sample_arr
        sample_arr = pad
    sample_ten = torch.from_numpy((sample_arr.astype(np.float32) / 127.5) - 1.0).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(device)
    model.vae.eval()
    with torch.no_grad():
        z_ref = model.vae.encode(sample_ten).latent_dist.mean
        z_ref_noisy = z_ref + torch.randn_like(z_ref) * 0.08

        def _dec(z: torch.Tensor) -> np.ndarray:
            return ((model.vae.decode(z).sample[0, 0].clamp(-1, 1).cpu().numpy() + 1.0) * 127.5).astype(np.uint8)

        before_clean, before_noisy = _dec(z_ref), _dec(z_ref_noisy)
    model.vae.decoder.train()
    model.vae.post_quant_conv.train()

    opt = torch.optim.AdamW(dec_params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    ema = ModelEMA(model.vae, decay=0.995, on_cpu=False)
    use_bf16 = device.type == "cuda"
    t0 = time.time()
    running = 0.0
    for step in range(1, steps + 1):
        u_mix = random.random()
        if use_t5_latents and u_mix < 0.30:
            strips, txts = [], []
            for _ in range(max(4, batch_size // 2)):
                arr, txt = random.choice(short_items)
                patch = np.full((64, crop_w), 255, dtype=np.uint8)
                patch[:, : min(crop_w, arr.shape[1])] = arr[:, :crop_w]
                strips.append((patch.astype(np.float32) / 127.5) - 1.0)
                txts.append(txt)
            x = torch.from_numpy(np.stack(strips)).unsqueeze(1).repeat(1, 3, 1, 1).to(device)
            with torch.no_grad():
                z_seq = model.query_rearrange(model.vae.encode(x.float()).latent_dist.mean)
                toks = model.tokenizer(txts, return_tensors="pt", padding=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    dec_emb = model.vae_to_t5(z_seq.to(model.sos.weight.dtype))
                    sos = model.sos.weight.unsqueeze(0).expand(z_seq.size(0), 1, -1)
                    out = model.T5(input_ids=toks.input_ids.to(device), attention_mask=toks.attention_mask.to(device), decoder_inputs_embeds=torch.cat([sos, dec_emb], dim=1))
                    pred_seq = model.t5_to_vae(out.logits[:, :-1]).float()
                # 75 % real T5 predictions + 25 % ground truth keeps targets spatially aligned
                z_in = model.z_rearrange(0.75 * pred_seq + 0.25 * z_seq.float())
        else:
            batch = []
            for _ in range(batch_size):
                arr, _ = random.choice(items)
                if arr.shape[1] >= crop_w:
                    x0 = random.randint(0, arr.shape[1] - crop_w)
                    patch = arr[:, x0 : x0 + crop_w]
                else:
                    patch = np.full((64, crop_w), 255, dtype=np.uint8)
                    x0 = random.randint(0, crop_w - arr.shape[1])
                    patch[:, x0 : x0 + arr.shape[1]] = arr
                batch.append((patch.astype(np.float32) / 127.5) - 1.0)
            x = torch.from_numpy(np.stack(batch)).unsqueeze(1).repeat(1, 3, 1, 1).to(device)
            with torch.no_grad():
                dist = model.vae.encode(x.float()).latent_dist
                z_in = dist.mean if u_mix < 0.55 else dist.sample() + torch.randn_like(dist.mean) * random.uniform(0.03, 0.14)

        rec = model.vae.decode(z_in.float()).sample.float()
        x1, rec1 = x[:, :1], rec[:, :1]
        ink = (x1 < 0.75).float()
        near_ink = F.max_pool2d(ink, kernel_size=5, stride=1, padding=2)
        white = (x1 >= 0.85).float()
        tight_white = white * near_ink
        far_white = white * (1.0 - near_ink)
        pix_w = 1.0 + 1.2 * ink + 1.8 * tight_white  # tight white 2.8 > ink 2.2 > paper 1.0
        loss = (
            (torch.abs(rec - x) * pix_w).mean()
            + 0.50 * (F.relu(0.96 - rec1) * (far_white + 0.5 * tight_white)).mean()
            + 0.35 * sobel_edge_loss(rec1, x1)
            + 0.25 * laplacian_edge_loss(rec1, x1)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(dec_params, 1.0)
        opt.step()
        sched.step()
        ema.update(model.vae)
        running += float(loss.item())
        if step % 200 == 0 or step == steps:
            print(f"  [polish {step:04d}/{steps}] loss={running / min(200, step):.5f} | lr={sched.get_last_lr()[0]:.2e} | {(time.time() - t0) / 60:.1f} min", flush=True)
            running = 0.0

    ema.apply_to(model.vae)
    model.freeze_vae()
    with torch.no_grad():
        after_clean, after_noisy = _dec(z_ref), _dec(z_ref_noisy)
    sep = np.full((4, sample_arr.shape[1]), 170, dtype=np.uint8)
    stack = np.vstack([sample_arr, sep, before_clean, sep, after_clean, sep, before_noisy, sep, after_noisy])
    out_img = (out_dir or Path(".")) / "vae_polish_before_after.png"
    out_img.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(stack).resize((stack.shape[1] * 2, stack.shape[0] * 2), Image.Resampling.NEAREST).save(out_img)
    print(f"  saved polish comparison (GT | clean before | clean after | noisy before | noisy after) -> {out_img}", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser(prog: str = "skripta-train", mode: str = "text") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description="Fine-tune Emuru on your own handwriting (3 stages: corpus, focus mix, decoder polish).")
    p.add_argument("--data-dir", type=Path, required=True, help="dataset directory from build_dataset (train.jsonl, lines.jsonl, aligner_crnn.pt)")
    p.add_argument("--mode", choices=["text", "stem"], default=mode, help="stem: formula prompts, STEM rare-character set, lighter OCR loss")
    p.add_argument("--out-dir", type=Path, default=None, help="working dir for previews and intermediate checkpoints (default: <DATA_DIR>/models/runs/<name>)")
    p.add_argument("--out-name", type=str, default=None, help="final checkpoint file name (written into <DATA_DIR>/models)")
    p.add_argument("--resume", type=Path, default=None, help="warm-start from a fine-tuned checkpoint instead of the public weights")
    p.add_argument("--keep-old-vae", action="store_true", help="keep the polished VAE decoder of --resume (default: reset to the stock decoder)")
    p.add_argument("--crnn", type=Path, default=None, help="CRNN checkpoint for the OCR loss (default: <data-dir>/aligner_crnn.pt)")
    p.add_argument("--stage1-epochs", type=int, default=16)
    p.add_argument("--stage2-epochs", type=int, default=10)
    p.add_argument("--stage1-samples", type=int, default=3600, help="strips per Stage 1 epoch")
    p.add_argument("--stage2-samples", type=int, default=2400, help="strips per Stage 2 epoch")
    p.add_argument("--polish-steps", type=int, default=1400, help="Stage 3 decoder polish steps (0 disables)")
    p.add_argument("--focus-tags", type=str, default="", help="comma-separated page tags for the Stage 2 focus mix")
    p.add_argument("--anchor-frac", type=float, default=0.22, help="share of whole-corpus strips during the focus mix")
    p.add_argument("--batch-size", type=int, default=0, help="0 = auto from VRAM")
    p.add_argument("--grad-accum", type=int, default=0, help="0 = auto from VRAM")
    p.add_argument("--max-w", type=int, default=0, help="max strip width in px (0 = auto)")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=4.5e-5)
    p.add_argument("--stage2-lr", type=float, default=0.0, help="0 = 0.35 x --lr")
    p.add_argument("--stage2-ss-start", type=float, default=0.14)
    p.add_argument("--stage2-ss-end", type=float, default=0.22)
    p.add_argument("--ocr-weight", type=float, default=None, help="CTC OCR loss weight (default 0.015 text / 0.008 stem; 0 disables)")
    p.add_argument("--ocr-sub-k", type=int, default=0, help="strips decoded per OCR loss call (0 = auto)")
    p.add_argument("--cpu-offload", action="store_true", help="force CPU-offload AdamW even on large GPUs")
    p.add_argument("--smoke-steps", type=int, default=0, help="run N optimizer steps of Stage 1 and exit (pipeline check)")
    p.add_argument("--diag-prompts", nargs="*", default=None, help="diagnostic prompts for evaluation sheets")
    p.add_argument("--seed", type=int, default=13)
    return p


def main(argv: Optional[list[str]] = None, default_mode: str = "text", prog: str = "skripta-train") -> int:
    args = build_arg_parser(prog=prog, mode=default_mode).parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data_dir: Path = args.data_dir
    if not (data_dir / "train.jsonl").exists():
        raise SystemExit(f"{data_dir} does not look like a dataset (missing train.jsonl); run build_dataset first")

    name = args.out_name or f"emuru_{'stem' if args.mode == 'stem' else 'text'}_{data_dir.name}.pt"
    out_dir: Path = args.out_dir or (config.models_dir() / "runs" / Path(name).stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = config.models_dir() / name
    final_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9 if device.type == "cuda" else 0.0
    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} ({vram:.1f} GB)", flush=True)

    cpu_offload = args.cpu_offload or (device.type == "cuda" and vram < 20.0)
    ema_on_cpu = cpu_offload or vram < 38.0
    bs = args.batch_size or (32 if vram >= 90 else 24 if vram >= 70 else 12 if vram >= 35 else 8 if vram >= 20 else 2)
    grad_accum = args.grad_accum or (1 if vram >= 90 else 2 if vram >= 70 else 3 if vram >= 35 else 4 if vram >= 20 else 8)
    max_w = args.max_w or (1440 if vram >= 20 else 960)
    ocr_sub_k = args.ocr_sub_k or (4 if vram >= 35 else 2)
    workers = args.workers if args.workers > 0 else (0 if cpu_offload else 4)
    ocr_weight = args.ocr_weight if args.ocr_weight is not None else (0.008 if args.mode == "stem" else 0.015)
    if cpu_offload:
        torch.set_num_threads(max(4, min(10, torch.get_num_threads() or 6)))

    train_text = " ".join(str(r.get("text", "")) for r in _read_jsonl(data_dir / "train.jsonl")[:400])
    prompts = args.diag_prompts or DIAG_PROMPTS["stem" if args.mode == "stem" else detect_language(train_text)]
    rare = corpus_rare_chars(data_dir, STEM_KEY_CHARS if args.mode == "stem" else None)
    focus_tags = {t.strip() for t in args.focus_tags.split(",") if t.strip()}

    model = EmuruModel(load_pretrained_t5=args.resume is None)
    if args.resume is not None:
        print(f"Warm-starting from {args.resume} (keep_old_vae={args.keep_old_vae})", flush=True)
        model.load_personal_weights(args.resume, map_location="cpu", load_vae_decoder=args.keep_old_vae)
    if cpu_offload and device.type == "cuda":
        for m in (model.T5, model.sos, model.vae_to_t5, model.t5_to_vae):
            m.to(torch.bfloat16)
    model.to(device)
    model.T5.config.use_cache = False
    if vram < 35.0:
        model.T5.gradient_checkpointing_enable()
    print(f"batch={bs}x{grad_accum} max_w={max_w} cpu_offload={cpu_offload} ema_on_cpu={ema_on_cpu} grad_ckpt={vram < 35.0}", flush=True)

    crnn, c2i, i2c, native_64 = None, {}, {}, True
    crnn_p = args.crnn or (data_dir / "aligner_crnn.pt")
    if crnn_p.exists():
        crnn, i2c, native_64 = load_crnn(crnn_p, device=device)
        for p in crnn.parameters():
            p.requires_grad = False
        c2i = {c: i for i, c in i2c.items() if i > 0}
        print(f"Loaded frozen CRNN {crnn_p.name} (vocab={len(i2c)}, native_64={native_64})", flush=True)

    val_ds = SamePageDataset(data_dir, split="val", max_w=max_w, augment=False, rare_chars=rare)
    val_focus = SamePageDataset(data_dir, split="val", max_w=max_w, augment=False, rare_chars=rare, focus_tags=focus_tags, focus_only=True) if focus_tags else val_ds
    if len(val_focus) == 0:
        val_focus = val_ds

    if args.smoke_steps == 0:
        m0 = evaluate(model, val_ds, data_dir, device, crnn, i2c, native_64, prompts, out_preview=out_dir / "preview_00_before.png")
        print(f"[before] val_mse={m0['val_mse']:.5f} cer_ci={100 * m0['gen_cer_ci']:.2f}% blanks={int(m0['blanks'])}", flush=True)

    best: dict = {"best_score": 1e9}
    ema = ModelEMA(model, decay=0.995, on_cpu=ema_on_cpu)
    if args.stage1_epochs > 0:
        ds1 = SamePageDataset(data_dir, split="train", samples_per_epoch=args.stage1_samples, max_w=max_w, augment=True, rare_chars=rare, focus_tags=focus_tags)
        run_stage(
            model, ema, ds1, val_ds, device, crnn, c2i, i2c, native_64, "stage1_corpus",
            epochs=args.stage1_epochs, batch_size=bs, grad_accum=grad_accum, lr=args.lr, latent_noise=0.045,
            ss_prob_start=0.14, ss_prob_end=0.22, ocr_weight=ocr_weight, ocr_sub_k=ocr_sub_k, workers=workers,
            out_dir=out_dir, data_dir=data_dir, prompts=prompts, cpu_offload=cpu_offload, max_steps_test=args.smoke_steps, best_tracker=best,
        )
        if args.smoke_steps > 0:
            print("Smoke test complete.", flush=True)
            return 0
        if (out_dir / "best_ema_val.pt").exists():
            print(f"Reloading Stage 1 best EMA ({best.get('best_stage')} ep {best.get('best_ep')}) before Stage 2", flush=True)
            model.load_personal_weights(out_dir / "best_ema_val.pt", map_location="cpu", load_vae_decoder=False)
        else:
            ema.apply_to(model)
    elif args.smoke_steps == 0:
        best.update(best_score=composite_score(m0), best_stage="start", best_ep=0)
        save_emuru_checkpoint(model, out_dir / "best_ema_val.pt", "start", 0)

    final_best_path = out_dir / "best_ema_val.pt"
    if args.stage2_epochs > 0 and focus_tags:
        # Track Stage 2 on its own focus validation split so Stage 1's full-corpus score
        # is never compared apples-to-oranges against val_focus.
        s2_dir = out_dir / "stage2"
        s2_dir.mkdir(parents=True, exist_ok=True)
        m2_start = evaluate(model, val_focus, data_dir, device, crnn, i2c, native_64, prompts)
        s2_best: dict = {
            "best_score": composite_score(m2_start),
            "best_stage": "stage2_start",
            "best_ep": 0,
        }
        save_emuru_checkpoint(model, s2_dir / "best_ema_val.pt", "stage2_start", 0)
        ema = ModelEMA(model, decay=0.992, on_cpu=ema_on_cpu)
        ds2 = SamePageDataset(
            data_dir, split="train", samples_per_epoch=args.stage2_samples, max_w=max_w, augment=True, rare_chars=rare,
            focus_tags=focus_tags, focus_mix=True, anchor_frac=args.anchor_frac,
        )
        run_stage(
            model, ema, ds2, val_focus, device, crnn, c2i, i2c, native_64, "stage2_focus",
            epochs=args.stage2_epochs, batch_size=bs, grad_accum=grad_accum, lr=args.stage2_lr or args.lr * 0.35,
            latent_noise=0.025, ss_prob_start=args.stage2_ss_start, ss_prob_end=args.stage2_ss_end,
            ocr_weight=ocr_weight * 1.25, ocr_sub_k=ocr_sub_k, workers=workers, out_dir=s2_dir, data_dir=data_dir,
            prompts=prompts, cpu_offload=cpu_offload, best_tracker=s2_best,
        )
        best = s2_best
        final_best_path = s2_dir / "best_ema_val.pt"
    elif args.stage2_epochs > 0:
        print("Stage 2 skipped: no --focus-tags given", flush=True)

    if final_best_path.exists():
        print(f"Reloading best EMA ({best.get('best_stage')} ep {best.get('best_ep')}, score={best.get('best_score', 0):.4f}) before Stage 3", flush=True)
        model.load_personal_weights(final_best_path, map_location="cpu", load_vae_decoder=False)

    if args.polish_steps > 0:
        ds_vae = SamePageDataset(data_dir, split="train", samples_per_epoch=512, max_w=max_w, augment=False, rare_chars=rare,
                                 focus_tags=focus_tags, focus_only=bool(focus_tags))
        if len(ds_vae.page_lines) + len(ds_vae.page_words) == 0:
            ds_vae = SamePageDataset(data_dir, split="train", samples_per_epoch=512, max_w=max_w, augment=False, rare_chars=rare)
        use_t5_mix = vram >= 16.0
        if not use_t5_mix and device.type == "cuda":
            model.T5.to("cpu")
            torch.cuda.empty_cache()
        polish_vae_decoder(model, ds_vae, device, steps=args.polish_steps, batch_size=16 if vram >= 20 else 8, out_dir=out_dir, use_t5_latents=use_t5_mix)
        if not use_t5_mix and device.type == "cuda":
            model.T5.to(device)
        mf = evaluate(model, val_focus, data_dir, device, crnn, i2c, native_64, prompts, out_preview=out_dir / "preview_final.png")
        print(f"[final] val_mse={mf['val_mse']:.5f} cer_ci={100 * mf['gen_cer_ci']:.2f}% cs={100 * mf['gen_cer_cs']:.2f}% r75={mf['r75_64']:.2f} blot5={mf['blot5_64']:.3f}", flush=True)

    include_vae_decoder = bool(args.polish_steps > 0 or (args.resume and args.keep_old_vae))
    save_emuru_checkpoint(model, final_path, "final_ema", args.stage1_epochs + args.stage2_epochs, include_vae_decoder=include_vae_decoder,
                          extra={"mode": args.mode, "dataset": data_dir.name})
    print(f"Saved {final_path} ({final_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    if crnn_p.exists():
        # The generation engine reranks candidates with the personal reader from models/.
        reader = final_path.parent / f"crnn_{args.mode}.pt"
        shutil.copy2(crnn_p, reader)
        print(f"Copied the CRNN reader to {reader}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
