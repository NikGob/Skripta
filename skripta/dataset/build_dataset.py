"""Unified lossless dataset builder for Skripta.

CLI::

    python -m skripta.dataset.build_dataset \\
        --pages <dir> --out <dir> --mode text|stem \\
        [--val-frac 0.08] [--epochs-aligner 40] [--trocr MODEL_ID|none] [--seed 13]

Input ``--pages`` directory::

    <page>.png|.jpg ...      scanned page images (one written line per text line)
    <page>.txt              transcript, one written line per non-empty text line
    metadata.json           optional: {"<page>": {"tags": [...]}, ...}
                            (or {"pages": {...}}); tags propagate to every crop
                            and are the ONLY way focus subsets are defined

Pipeline: ``clean_page`` -> ``segment_page`` -> match lines to the transcript
-> train a CRNN-CTC aligner on the matched lines -> CTC forced alignment ->
valley-snapped character spans -> lossless 64 px word/phrase crops -> optional
TrOCR/CRNN agreement filter -> page-level train/val split -> JSONL shards.

``text`` mode strips ruled lines and specks and cuts word crops at every
transcript space; ``stem`` mode additionally strips margin grid ticks and
collapses each line into phrase crops bounded only by wide ink gaps.

Output ``--out`` directory::

    words_64px/<page>_L<nn>_P<nn>.png   64 px word/phrase crops (lossless PNG)
    lines_64px/<page>_L<nn>.png         64 px line strips
    train.jsonl / val.jsonl             one record per crop:
        {"image": "words_64px/....png", "text": "...", "page_id": "<page>", "line": 3,
         "kind": "word"|"phrase", "w": 214, "tags": [...], "category": "text"|"stem",
         "ocr_ed": 0, "split": "train"|"val"}
    lines.jsonl                         the same schema for line strips (kind "line")
    aligner_crnn.pt                     the trained CRNN aligner (blank at index 0)
    dataset_info.json                   mode, page split, counts, vocab, audit
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..config import IMAGE_EXTENSIONS
from .ink_cleaner import binarize_ink, clean_page
from .segmenter import LineSegment, segment_page

__all__ = ["PageSource", "load_page_sources", "match_lines_to_transcript", "run", "main"]

# Agreement filter thresholds (normalized edit distance / max(len, 4)).
CRNN_AGREEMENT_MAX_CER = 0.34
TROCR_AGREEMENT_MAX_CER = 0.45
SUSPICIOUS_LINE_CER = 0.70
# Crop geometry (in 64 px strip coordinates).
MIN_CROP_W64 = 12
MAX_CROP_W64 = 900
CROP_MARGIN_PX = 4
# STEM mode: only gaps wider than this share of the line height split a phrase.
WIDE_GAP_HEIGHT_SHARE = 0.55
MIN_WIDE_GAP_PX = 20


@dataclass
class PageSource:
    """One input page with its transcript lines and metadata tags."""

    path: Path
    stem: str
    transcript_lines: list[str]
    tags: list[str] = field(default_factory=list)


@dataclass
class CropRecord:
    """One extracted crop before splitting/writing."""

    page: str
    line: int
    idx: int
    text: str
    strip64: np.ndarray
    tags: list[str]
    ocr_ed: int = 0


def _safe_stem(stem: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem)[:64] or "page"


def load_page_sources(pages_dir: Path, limit: int | None = None) -> list[PageSource]:
    """Collect page images with transcripts and (optional) metadata tags."""
    pages_dir = Path(pages_dir)
    if not pages_dir.is_dir():
        raise SystemExit(f"pages directory not found: {pages_dir}")
    meta: dict[str, dict] = {}
    meta_path = pages_dir / "metadata.json"
    if meta_path.exists():
        raw = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        raw = raw.get("pages", raw) if isinstance(raw, dict) else {}
        for key, value in raw.items():
            if isinstance(value, dict):
                meta[key] = value
            elif isinstance(value, list):
                meta[key] = {"tags": value}
    sources: list[PageSource] = []
    for img in sorted(p for p in pages_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
        stem = img.stem
        txt = img.with_suffix(".txt")
        if not txt.exists():
            continue
        lines = [ln.strip() for ln in txt.read_text(encoding="utf-8-sig").splitlines()]
        lines = [ln for ln in lines if ln]
        if not lines:
            continue
        raw_tags = meta.get(stem, {}).get("tags", [])
        if isinstance(raw_tags, str):
            raw_tags = [raw_tags]
        tags = [str(t) for t in raw_tags]
        sources.append(PageSource(path=img, stem=stem, transcript_lines=lines, tags=tags))
        if limit is not None and len(sources) >= limit:
            break
    return sources


def match_lines_to_transcript(segments: list[LineSegment], transcript_lines: list[str]) -> list[tuple[LineSegment, str]]:
    """Match segmented lines to transcript lines by cumulative share.

    When the counts differ (a missed detection, or two short written lines that
    merged into one band), transcript lines are distributed across segments in
    proportion to their ink width, so counts never have to agree exactly.
    """
    n_seg, n_txt = len(segments), len(transcript_lines)
    if n_seg == 0 or n_txt == 0:
        return []
    if n_seg == n_txt:
        return list(zip(segments, transcript_lines))

    widths = np.array([max(1, s.width) for s in segments], dtype=np.float64)
    chars = np.array([max(1, len(t)) for t in transcript_lines], dtype=np.float64)
    cum_w = np.cumsum(widths)
    total_w = float(cum_w[-1])
    total_c = float(chars.sum())
    groups: list[list[int]] = [[] for _ in range(n_seg)]
    j = 0
    acc = 0.0
    for si in range(n_seg):
        c_hi = cum_w[si] / total_w * total_c
        while j < n_txt:
            center = acc + chars[j] / 2.0
            if center < c_hi:
                groups[si].append(j)
                acc += chars[j]
                j += 1
                if acc >= c_hi - 1e-9:
                    break
            else:
                break
    while j < n_txt:  # leftover transcript lines join the last segment
        groups[-1].append(j)
        j += 1

    out: list[tuple[LineSegment, str]] = []
    for seg, group in zip(segments, groups):
        if not group:
            continue
        text = " ".join(transcript_lines[g] for g in group)
        out.append((seg, text))
    return out


def _col_profile(native_strip: np.ndarray) -> np.ndarray:
    """Smoothed per-column ink count of a native line strip."""
    ink = binarize_ink(native_strip)
    prof = (ink > 0).sum(axis=0).astype(np.float32)
    return cv2.GaussianBlur(prof.reshape(-1, 1), (5, 1), 1.5).reshape(-1)


def _ink_gap(a: int, b: int, col_ink: np.ndarray) -> int:
    """Count near-empty columns between two x positions (clamped, ordered)."""
    if b <= a:
        return 0
    lo, hi = max(0, a), min(len(col_ink), b)
    if hi <= lo:
        return 0
    return int((col_ink[lo:hi] < 0.5).sum())


def _space_groups(
    spans: list[tuple[str, int, int]],
    native_strip: np.ndarray,
    scale: float,
    col_ink: np.ndarray,
    mode: str,
) -> list[tuple[str, int, int]]:
    """Group aligned characters into crops.

    Returns ``(text, x0, x1)`` groups in native strip coordinates. In ``text``
    mode every aligned space splits; in ``stem`` mode only wide ink gaps split
    (wide-gap collapse), keeping expressions together as phrase crops. Groups
    wider than ``MAX_CROP_W64`` (in 64 px coordinates) are split at their
    widest internal space so text and pixels always stay in sync.
    """
    h = native_strip.shape[0]
    wide_gap = max(MIN_WIDE_GAP_PX, int(WIDE_GAP_HEIGHT_SHARE * h))
    max_w = int(MAX_CROP_W64 * max(1e-6, scale))

    # 1) Collect ink tokens (maximal non-space char runs) with the ink gap that
    #    precedes each of them.
    tokens: list[tuple[str, int, int]] = []
    gaps: list[int] = []
    cur_chars: list[str] = []
    cur_x0 = cur_x1 = 0
    prev_ink_end: int | None = None
    for ch, x0_64, x1_64 in spans:
        x0 = int(round(x0_64 * scale))
        x1 = int(round(x1_64 * scale))
        if ch.isspace():
            if cur_chars:
                tokens.append(("".join(cur_chars), cur_x0, cur_x1))
                gaps.append(_ink_gap(prev_ink_end, cur_x0, col_ink) if prev_ink_end is not None else 0)
                prev_ink_end = cur_x1
                cur_chars = []
            continue
        if not cur_chars:
            cur_x0 = x0
        cur_chars.append(ch)
        cur_x1 = x1
    if cur_chars:
        tokens.append(("".join(cur_chars), cur_x0, cur_x1))
        gaps.append(_ink_gap(prev_ink_end, cur_x0, col_ink) if prev_ink_end is not None else 0)

    # 2) Group tokens into crops at the chosen boundaries.
    groups: list[list[int]] = []
    for i in range(len(tokens)):
        splits = i > 0 and (mode == "text" or gaps[i] >= wide_gap)
        if not groups or splits:
            groups.append([i])
        else:
            groups[-1].append(i)

    # 3) Split oversized groups at their widest internal space.
    out: list[tuple[str, int, int]] = []
    for g in groups:
        while (tokens[g[-1]][2] - tokens[g[0]][1]) > max_w and len(g) > 1:
            inner = range(1, len(g))
            k = max(inner, key=lambda j: gaps[g[j]])
            if gaps[g[k]] <= 0:
                break
            left, g = g[:k], g[k:]
            out.append((" ".join(tokens[i][0] for i in left), tokens[left[0]][1], tokens[left[-1]][2]))
        out.append((" ".join(tokens[i][0] for i in g), tokens[g[0]][1], tokens[g[-1]][2]))
    return out


class _TrocrRecognizer:
    """Thin wrapper over a Hugging Face TrOCR model (loaded lazily)."""

    def __init__(self, model_id: str, device: str) -> None:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self._torch = torch
        self.processor = TrOCRProcessor.from_pretrained(model_id)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_id).to(device)
        self.model.eval()

    def predict(self, strip64: np.ndarray) -> str:
        torch = self._torch
        pil = Image.fromarray(strip64)
        pv = self.processor(images=pil, return_tensors="pt").pixel_values
        pv = pv.to(next(self.model.parameters()).device)
        with torch.no_grad():
            ids = self.model.generate(pv, max_length=48)
        return str(self.processor.batch_decode(ids, skip_special_tokens=True)[0]).strip()


def _resolve_trocr_id(spec: str, corpus_text: str) -> "str | None":
    """Resolve the ``--trocr`` argument to a model id (``none`` -> ``None``)."""
    from .. import config
    from ..text_utils import detect_language

    if not spec or spec.lower() == "none":
        return None
    if spec.lower() == "auto":
        return config.DEFAULT_TROCR_MODELS.get(detect_language(corpus_text))
    return spec


def run(args: argparse.Namespace) -> int:
    """Build the dataset end-to-end; returns a process exit code."""
    out_dir = Path(args.out)
    pages_dir = Path(args.pages)
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = load_page_sources(pages_dir, limit=args.limit_pages)
    if not sources:
        print("No pages with transcripts found.", file=sys.stderr)
        return 1
    print(f"[dataset] {len(sources)} pages in {pages_dir} (mode={args.mode})")

    # Lazy import: keeps `--help` instant and free of torch.
    from ..model_crnn import greedy_ctc_decode, load_crnn
    from ..text_utils import edit_distance
    from .ctc_align import CTCTokenizer, align_text_on_strip, normalize_height_64, train_aligner

    device = args.device or ("cuda" if _cuda_available() else "cpu")

    audit: dict[str, object] = {
        "pages": len(sources),
        "skipped_pages": 0,
        "mismatched_pages": 0,
        "dropped_lines": 0,
        "filtered_crops": 0,
    }
    needs_review: list[dict[str, object]] = []
    matched_pages: list[tuple[PageSource, list[tuple[LineSegment, str]]]] = []
    line_records: list[dict] = []
    allow_fuzzy = bool(getattr(args, "allow_fuzzy_match", False))
    for src in sources:
        clean = clean_page(src.path, strip_header=args.strip_header, mode=args.mode)
        segs = segment_page(clean.gray, mask_diagrams=(args.mode == "stem"))
        if len(segs) != len(src.transcript_lines) and not allow_fuzzy:
            audit["mismatched_pages"] = int(audit["mismatched_pages"]) + 1
            audit["skipped_pages"] = int(audit["skipped_pages"]) + 1
            needs_review.append({
                "page": src.stem,
                "path": str(src.path),
                "detected_lines": len(segs),
                "transcript_lines": len(src.transcript_lines),
                "reason": "line_count_mismatch",
            })
            print(
                f"[dataset] REVIEW {src.stem}: detected {len(segs)} line(s) vs {len(src.transcript_lines)} transcript line(s) "
                "(skipped to avoid mislabeled CRNN pairs; pass --allow-fuzzy-match to override)"
            )
            continue
        matched = match_lines_to_transcript(segs, src.transcript_lines)
        if not matched:
            audit["skipped_pages"] = int(audit["skipped_pages"]) + 1
            print(f"[dataset] WARNING no usable lines on page {src.stem}")
            continue
        matched_pages.append((src, matched))
        for li, (seg, text) in enumerate(matched):
            line_records.append({"image": seg.strip, "text": text, "page": _safe_stem(src.stem), "line": li})
    if needs_review:
        review_path = out_dir / "needs_review.jsonl"
        review_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in needs_review) + "\n",
            encoding="utf-8",
        )
        print(f"[dataset] wrote {len(needs_review)} mismatched page(s) to {review_path}")
    if not line_records:
        print("No matched lines; nothing to do.", file=sys.stderr)
        return 1

    # ---- Stage: CRNN aligner -------------------------------------------------
    aligner_path = out_dir / "aligner_crnn.pt"
    train_aligner(line_records, aligner_path, epochs=args.epochs_aligner, device=device, batch_size=args.aligner_batch_size)
    crnn, i2c, _native = load_crnn(aligner_path, device)
    tokenizer = CTCTokenizer([i2c[i] for i in sorted(i2c)])
    corpus_text = " ".join(str(r["text"]) for r in line_records)
    trocr_id = _resolve_trocr_id(args.trocr, corpus_text)
    trocr = _TrocrRecognizer(trocr_id, device) if trocr_id else None
    print(f"[dataset] agreement filter: CRNN (CER<={CRNN_AGREEMENT_MAX_CER})"
          + (f" + TrOCR {trocr_id} (CER<={TROCR_AGREEMENT_MAX_CER})" if trocr else ""))

    # ---- Stage: forced alignment -> crops ------------------------------------
    safe_stems: dict[str, str] = {}
    used_names: set[str] = set()
    for src, _m in matched_pages:
        base = _safe_stem(src.stem)
        name, k = base, 2
        while name in used_names:  # two stems can sanitize to the same name
            name = f"{base}_{k}"
            k += 1
        used_names.add(name)
        safe_stems[src.stem] = name
    crop_records: list[CropRecord] = []
    kept_lines: list[tuple[str, int, str, np.ndarray, list[str]]] = []
    for src, matched in matched_pages:
        page_crops = 0
        for li, (seg, text) in enumerate(matched):
            strip64 = normalize_height_64(seg.strip)
            spans = align_text_on_strip(crnn, tokenizer, strip64, text, device)
            if not spans:
                audit["dropped_lines"] = int(audit["dropped_lines"]) + 1
                continue
            # Drop lines whose own recognition disagrees with the transcript.
            pred = _predict_crnn(crnn, strip64, i2c, device)
            known = tokenizer.known_text(text)
            if known and edit_distance(pred, known) / max(1, len(known)) > SUSPICIOUS_LINE_CER:
                audit["dropped_lines"] = int(audit["dropped_lines"]) + 1
                continue
            kept_lines.append((safe_stems[src.stem], li, text, strip64, list(src.tags)))
            scale = seg.strip.shape[1] / max(1, strip64.shape[1])
            col_ink = _col_profile(seg.strip)
            groups = _space_groups(spans, seg.strip, scale, col_ink, mode=args.mode)
            if not groups:
                audit["dropped_lines"] = int(audit["dropped_lines"]) + 1
                continue
            for gtext, gx0, gx1 in groups:
                x0 = max(0, gx0 - CROP_MARGIN_PX)
                x1 = min(seg.strip.shape[1], gx1 + CROP_MARGIN_PX)
                crop64 = normalize_height_64(seg.strip[:, x0:x1])
                if crop64.shape[1] < MIN_CROP_W64 or crop64.shape[1] > MAX_CROP_W64 + 64:
                    audit["filtered_crops"] = int(audit["filtered_crops"]) + 1
                    continue
                pred = _predict_crnn(crnn, crop64, i2c, device)
                crop_ed = edit_distance(pred, gtext)
                cer = crop_ed / max(4.0, float(len(gtext)))
                if cer > CRNN_AGREEMENT_MAX_CER:
                    audit["filtered_crops"] = int(audit["filtered_crops"]) + 1
                    continue
                if trocr is not None:
                    tpred = trocr.predict(crop64)
                    tcer = edit_distance(tpred, gtext) / max(4.0, float(len(gtext)))
                    if tcer > TROCR_AGREEMENT_MAX_CER:
                        audit["filtered_crops"] = int(audit["filtered_crops"]) + 1
                        continue
                crop_records.append(
                    CropRecord(
                        page=safe_stems[src.stem],
                        line=li,
                        idx=page_crops,
                        text=" ".join(gtext.split()),
                        strip64=crop64,
                        tags=list(src.tags),
                        ocr_ed=int(crop_ed),
                    )
                )
                page_crops += 1
        print(f"[dataset] page {src.stem}: {page_crops} crops (tags: {src.tags or '-'})")

    if not crop_records:
        print("All crops were filtered out; nothing to write.", file=sys.stderr)
        return 1

    # ---- Stage: page-level split + output ------------------------------------
    rng = np.random.default_rng(args.seed)
    page_ids = sorted({rec.page for rec in crop_records})
    order = list(range(len(page_ids)))
    rng.shuffle(order)
    n_val = int(round(args.val_frac * len(page_ids))) if args.val_frac > 0 else 0
    if args.val_frac > 0 and len(page_ids) >= 2:
        n_val = max(1, n_val)
    n_val = min(n_val, max(0, len(page_ids) - 1))
    val_pages = {page_ids[i] for i in order[:n_val]}
    category = "stem" if args.mode == "stem" else "text"

    words_dir = out_dir / "words_64px"
    lines_dir = out_dir / "lines_64px"
    words_dir.mkdir(parents=True, exist_ok=True)
    lines_dir.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "val": 0, "lines": 0}
    handles = {
        "train": (out_dir / "train.jsonl").open("w", encoding="utf-8"),
        "val": (out_dir / "val.jsonl").open("w", encoding="utf-8"),
    }
    page_meta: dict[str, dict] = {}
    try:
        for rec in crop_records:
            split = "val" if rec.page in val_pages else "train"
            fname = f"{rec.page}_L{rec.line:02d}_P{rec.idx:02d}.png"
            Image.fromarray(rec.strip64).save(words_dir / fname)  # PNG: lossless
            row = {
                "image": f"words_64px/{fname}",
                "text": rec.text,
                "page_id": rec.page,
                "line": rec.line,
                "kind": "phrase" if " " in rec.text else "word",
                "w": int(rec.strip64.shape[1]),
                "tags": rec.tags,
                "category": category,
                "ocr_ed": int(rec.ocr_ed),
                "split": split,
            }
            handles[split].write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[split] += 1
            pm = page_meta.setdefault(rec.page, {"tags": rec.tags, "split": split, "crops": 0})
            pm["crops"] += 1
    finally:
        for h in handles.values():
            h.close()

    with (out_dir / "lines.jsonl").open("w", encoding="utf-8") as fh:
        for page, li, text, strip64, tags in kept_lines:
            fname = f"{page}_L{li:02d}.png"
            Image.fromarray(strip64).save(lines_dir / fname)
            fh.write(json.dumps({
                "image": f"lines_64px/{fname}",
                "text": " ".join(text.split()),
                "page_id": page,
                "line": li,
                "kind": "line",
                "w": int(strip64.shape[1]),
                "tags": tags,
                "category": category,
                "ocr_ed": 0,
                "split": "val" if page in val_pages else "train",
            }, ensure_ascii=False) + "\n")
            counts["lines"] += 1

    info = {
        "mode": args.mode,
        "pages": len(page_ids),
        "train_pages": sorted(p for p in page_ids if p not in val_pages),
        "val_pages": sorted(val_pages),
        "counts": counts,
        "seed": args.seed,
        "val_frac": args.val_frac,
        "trocr": trocr_id or "none",
        "vocab": tokenizer.vocab,
        "filter": {"crnn_max_cer": CRNN_AGREEMENT_MAX_CER, "trocr_max_cer": TROCR_AGREEMENT_MAX_CER},
        "page_meta": page_meta,
        "audit": audit,
    }
    (out_dir / "dataset_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[dataset] wrote {counts['train']} train / {counts['val']} val crops and {counts['lines']} lines to {out_dir}")
    return 0


def _predict_crnn(crnn, strip64: np.ndarray, i2c: dict[int, str], device: str) -> str:
    import torch

    from ..model_crnn import greedy_ctc_decode
    from .ctc_align import strip_to_crnn_tensor

    tensor = strip_to_crnn_tensor(strip64).unsqueeze(0).to(device)
    with torch.no_grad():
        log_probs = crnn(tensor)
    return greedy_ctc_decode(log_probs, i2c)[0]


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def main(argv: "list[str] | None" = None) -> int:
    """CLI entry point (see the module docstring for the full pipeline)."""
    parser = argparse.ArgumentParser(
        prog="python -m skripta.dataset.build_dataset",
        description="Build a lossless word/phrase-crop dataset from transcribed scanned pages.",
    )
    parser.add_argument("--pages", required=True, help="Directory of page images + <stem>.txt transcripts")
    parser.add_argument("--out", required=True, help="Output dataset directory")
    parser.add_argument("--mode", choices=("text", "stem"), default="text", help="Text (ruled lines) or STEM (grid paper) cleaning")
    parser.add_argument("--val-frac", type=float, default=0.08, help="Fraction of PAGES held out for validation (default 0.08)")
    parser.add_argument("--epochs-aligner", type=int, default=40, help="CRNN aligner training epochs (default 40)")
    parser.add_argument("--aligner-batch-size", type=int, default=16)
    parser.add_argument("--trocr", default="none", help="TrOCR model id for the agreement filter, 'auto', or 'none' (default none)")
    parser.add_argument("--seed", type=int, default=13, help="Split RNG seed (default 13)")
    parser.add_argument("--device", default=None, help="cuda / cpu / mps (default: auto)")
    parser.add_argument("--limit-pages", type=int, default=None, help="Debug: only use the first N pages")
    parser.add_argument("--strip-header", action="store_true", help="Strip a generic header band from each page")
    parser.add_argument(
        "--allow-fuzzy-match",
        action="store_true",
        help="Allow proportional matching when detected line count differs from transcript line count (off by default to prevent label shifts)",
    )
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
