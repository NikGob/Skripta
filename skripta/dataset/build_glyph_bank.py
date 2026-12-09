"""Config-driven spotless glyph bank extractor.

Builds a bank of clean, tightly cropped single-glyph images from existing
word-crop datasets or folders of word images + transcripts. Glyphs are located
either directly (records whose text is a single character) or via the CRNN
forced alignment of the dataset's own aligner, then cleaned so the background
is pure paper and the strokes keep their anti-aliased edges.

CLI::

    python -m skripta.dataset.build_glyph_bank \\
        --spec glyph_specs.json [--auto-from-dataset <dir> --symbols "ФХЦШЩЮЯ0123456789"] \\
        [--out <dir>] [--aligner <crnn.pt>] [--limit-per-symbol 24]

Spec file format (JSON; all fields optional except ``sources`` or
``--auto-from-dataset``)::

    {
      "symbols": "ФХЦШЩЮЯ0123456789",     // characters to extract
      "min_height_px": 12,               // drop smaller glyph instances
      "limit_per_symbol": 24,            // max instances kept per symbol
      "sources": [
        {"name": "main", "type": "dataset",
         "path": "data/datasets/text_pages",          // builder output dir
         "limit_per_symbol": 12},
        {"name": "sheets", "type": "dir",
         "path": "scans/word_crops",                   // *.png + *.txt pairs
         "limit_per_symbol": 4}
      ]
    }

Output directory (default ``config.glyph_bank_dir()``)::

    crops/<symbol>_<idx>.png   tight grayscale glyph crops (white background)
    manifest.json              {"glyphs": {sym: ["crops/....png", ...]}, "headers": {...},
                                "symbols": {sym: [{"path", "w", "h", "baseline_y", ...}]}}
    audit.png                  contact sheet, one row per symbol
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import config
from .ink_cleaner import binarize_ink

__all__ = ["GlyphSpec", "load_spec", "clean_single_glyph", "clean_word_glyph", "estimate_baseline", "run", "main"]

DEFAULT_LIMIT_PER_SYMBOL = 24
DEFAULT_MIN_HEIGHT_PX = 12
DEFAULT_MIN_INK_RATIO = 0.015
CONTACT_SHEET_CELL = 96
CONTACT_SHEET_PER_ROW = 12


@dataclass
class GlyphSpec:
    """Validated extraction request."""

    symbols: list[str]
    sources: list[dict]
    min_height_px: int = DEFAULT_MIN_HEIGHT_PX
    limit_per_symbol: int = DEFAULT_LIMIT_PER_SYMBOL


def _sanitize(sym: str) -> str:
    """Filename-safe form of a symbol (ASCII letters/digits pass through)."""
    if len(sym) == 1 and (sym.isalnum() or sym in "_-+=()[]"):
        return sym if sym.isascii() else f"u{ord(sym):04X}"
    return "_".join(f"u{ord(c):04X}" for c in sym) or "sym"


def load_spec(path: Path) -> GlyphSpec:
    """Read a glyph spec JSON file (see the module docstring for the format)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    symbols = [c for c in str(raw.get("symbols", "")) if not c.isspace()]
    if not symbols and "symbol_list" in raw:
        symbols = [c for c in raw["symbol_list"] if not c.isspace()]
    sources = [dict(s) for s in raw.get("sources", [])]
    return GlyphSpec(
        symbols=symbols,
        sources=sources,
        min_height_px=int(raw.get("min_height_px", DEFAULT_MIN_HEIGHT_PX)),
        limit_per_symbol=int(raw.get("limit_per_symbol", DEFAULT_LIMIT_PER_SYMBOL)),
    )


@dataclass
class GlyphCrop:
    """A cleaned, tightly cropped glyph image plus its origin in the source strip."""

    image: np.ndarray
    x0: int
    y0: int


def clean_single_glyph(arr: np.ndarray, min_height_px: int = DEFAULT_MIN_HEIGHT_PX) -> "GlyphCrop | None":
    """Clean one glyph crop: keep the main stroke group, flatten the background.

    Keeps small components that touch the glyph's bounding box (dots of
    ``ё``/``й``, serif flicks) and drops everything else; returns a tightly
    cropped grayscale image on pure white, or ``None`` when the glyph is too
    small or too faint to be useful.
    """
    arr = np.asarray(arr)
    if arr.ndim != 2 or arr.shape[0] < 4 or arr.shape[1] < 2:
        return None
    ink = binarize_ink(arr)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return None
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mx, my, mw, mh, _marea = (int(stats[main, i]) for i in range(5))
    keep = np.zeros(n, dtype=bool)
    keep[main] = True
    pad_x, pad_y = max(6, mw // 2), max(6, mh // 3)
    for i in range(1, n):
        if keep[i]:
            continue
        x, y, w, h, _ = (int(stats[i, j]) for j in range(5))
        if x - pad_x < mx + mw and mx - pad_x < x + w and y - pad_y < my + mh and my - pad_y < y + h:
            keep[i] = True
    mask = keep[labels].astype(np.uint8) * 255
    if cv2.countNonZero(mask) < 8:
        return None

    ys, xs = np.nonzero(mask)
    y0, y1 = max(0, int(ys.min()) - 2), min(arr.shape[0], int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(arr.shape[1], int(xs.max()) + 3)
    crop = arr[y0:y1, x0:x1]
    if crop.shape[0] < min_height_px or crop.shape[1] < 3:
        return None
    if cv2.countNonZero(mask[y0:y1, x0:x1]) < DEFAULT_MIN_INK_RATIO * crop.size:
        return None

    # Flatten the background: paper -> pure white, ink keeps its gray values.
    out = crop.copy()
    dil = cv2.dilate(mask[y0:y1, x0:x1], np.ones((3, 3), np.uint8))
    out[dil == 0] = 255
    out = cv2.medianBlur(out, 3)
    return GlyphCrop(image=out, x0=x0, y0=y0)


def clean_word_glyph(arr: np.ndarray) -> "np.ndarray | None":
    """Clean a whole word crop: flatten illumination and drop isolated specks.

    Unlike :func:`clean_single_glyph` this keeps every stroke component and
    preserves the crop geometry, so character alignment still matches.
    """
    arr = np.asarray(arr)
    if arr.ndim != 2 or arr.size < 16:
        return None
    flat = cv2.divide(arr.astype(np.float32), np.maximum(cv2.medianBlur(arr, 41).astype(np.float32), 30.0))
    out = np.clip(flat * 255.0, 0, 255).astype(np.uint8)
    ink = binarize_ink(out)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return None
    big_area = max(float(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n))
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < max(6.0, big_area / 400.0):
            out[labels == i] = 255
    return out


def estimate_baseline(strip: np.ndarray) -> int:
    """Estimate the baseline row of a glyph/word strip.

    Heuristic: the widest ink row in the lower part of the strip. Most glyph
    shapes (letters and digits) are widest at or just above the baseline, so
    this is a robust per-glyph estimate that avoids hard-coded offsets.
    """
    ink = binarize_ink(strip)
    prof = (ink > 0).sum(axis=1).astype(np.float32)
    if prof.size == 0 or prof.max() == 0:
        return max(0, strip.shape[0] - 1)
    prof = cv2.GaussianBlur(prof.reshape(-1, 1), (5, 1), 1.0).reshape(-1)
    lo = int(0.45 * len(prof))
    if lo >= len(prof):
        lo = 0
    return lo + int(np.argmax(prof[lo:]))


def _load_records_from_dataset(dataset_dir: Path) -> list[dict]:
    """Read train/val JSONL records of a builder output directory."""
    records: list[dict] = []
    for name in ("train.jsonl", "val.jsonl"):
        p = dataset_dir / name
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def _load_records_from_dir(words_dir: Path) -> list[dict]:
    """Read ``*.png`` + ``*.txt`` word pairs from a plain directory."""
    records: list[dict] = []
    for img in sorted(words_dir.iterdir()):
        if img.suffix.lower() not in config.IMAGE_EXTENSIONS:
            continue
        txt = img.with_suffix(".txt")
        if txt.exists():
            records.append({"image": str(img), "text": txt.read_text(encoding="utf-8-sig").strip()})
    return records


def _extract_symbol_instances(
    records: list[dict],
    base_dir: Path,
    symbols: set[str],
    aligner_path: "Path | None",
    per_symbol_left: dict[str, int],
    source_name: str,
    min_height_px: int,
) -> list[dict]:
    """Yield clean glyph instances from word-crop records.

    Single-character records are used directly; multi-character records are
    split with the CRNN forced aligner when one is available. Baselines come
    from the word strip (many glyphs share one baseline), shifted into each
    glyph's own coordinate frame.
    """
    crnn = None
    i2c: dict[int, str] = {}
    tokenizer = None
    device = "cpu"
    if aligner_path is not None and Path(aligner_path).exists():
        import torch

        from ..model_crnn import load_crnn
        from .ctc_align import CTCTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        crnn, i2c, _native = load_crnn(Path(aligner_path), device)
        tokenizer = CTCTokenizer([i2c[i] for i in sorted(i2c)])

    instances: list[dict] = []
    for rec in records:
        text = str(rec.get("text", "")).strip()
        if not text or not any(per_symbol_left.get(s, 0) > 0 for s in symbols):
            continue
        img_path = rec.get("image")
        path = Path(img_path) if img_path else None
        if path is not None and not path.is_absolute():
            path = base_dir / path
        if path is None or not path.exists():
            continue
        with Image.open(path) as im:
            arr = np.array(im.convert("L"), dtype=np.uint8)
        word = clean_word_glyph(arr)
        if word is None:
            continue
        base = estimate_baseline(word)

        if len(text) == 1:
            if text in symbols and per_symbol_left.get(text, 0) > 0:
                glyph = clean_single_glyph(word, min_height_px)
                if glyph is not None:
                    instances.append(_instance(text, glyph, base, source_name, rec))
                    per_symbol_left[text] -= 1
            continue

        if crnn is None or tokenizer is None:
            continue  # multi-char records need an aligner to be split safely
        from .ctc_align import align_text_on_strip, normalize_height_64

        strip64 = normalize_height_64(word)
        spans = align_text_on_strip(crnn, tokenizer, strip64, text, device)
        if not spans:
            continue
        scale = word.shape[1] / max(1, strip64.shape[1])
        for ch, x0_64, x1_64 in spans:
            if ch not in symbols or per_symbol_left.get(ch, 0) <= 0:
                continue
            x0 = max(0, int(round(x0_64 * scale)) - 1)
            x1 = min(word.shape[1], int(round(x1_64 * scale)) + 2)
            if x1 - x0 < 3:
                continue
            glyph = clean_single_glyph(word[:, x0:x1], min_height_px)
            if glyph is None:
                continue
            instances.append(_instance(ch, glyph, base, source_name, rec))
            per_symbol_left[ch] -= 1
    return instances


def _instance(sym: str, glyph: GlyphCrop, word_baseline: int, source_name: str, rec: dict) -> dict:
    """Package one cleaned glyph with its baseline offset from the crop top."""
    h = int(glyph.image.shape[0])
    baseline = int(np.clip(word_baseline - glyph.y0, 1, max(1, h - 1)))
    return {
        "symbol": sym,
        "image": glyph.image,
        "baseline_y": baseline,
        "source": source_name,
        "origin": str(rec.get("page", rec.get("image", ""))),
    }


def _write_bank(out_dir: Path, instances: list[dict], symbols: list[str], sources: list[str]) -> dict:
    """Write crops + manifest.json; returns the manifest structure."""
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    per_symbol: dict[str, list[dict]] = {s: [] for s in symbols}
    counters: dict[str, int] = {}
    for inst in sorted(instances, key=lambda i: (i["symbol"], i["source"])):
        sym = inst["symbol"]
        idx = counters.get(sym, 0)
        counters[sym] = idx + 1
        fname = f"{_sanitize(sym)}_{idx:04d}.png"
        Image.fromarray(inst["image"]).save(crops_dir / fname)
        per_symbol.setdefault(sym, []).append(
            {
                "path": f"crops/{fname}",
                "text": sym,
                "w": int(inst["image"].shape[1]),
                "h": int(inst["image"].shape[0]),
                "baseline_y": int(inst["baseline_y"]),
                "source": inst["source"],
                "origin": inst["origin"],
            }
        )
    # Hand-curated header crops from an existing manifest are preserved.
    headers: dict[str, list[str]] = {}
    old = out_dir / "manifest.json"
    if old.exists():
        try:
            headers = dict(json.loads(old.read_text(encoding="utf-8")).get("headers") or {})
        except (OSError, ValueError):
            headers = {}
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": sources,
        "counts": {s: len(v) for s, v in per_symbol.items()},
        # What the generation engine reads: symbol -> crop paths relative to the bank dir.
        "glyphs": {s: [item["path"] for item in v] for s, v in per_symbol.items() if v},
        "headers": headers,
        # Detailed per-instance metadata (size, baseline, provenance).
        "symbols": per_symbol,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _write_audit_sheet(out_dir: Path, manifest: dict) -> None:
    """Write a contact sheet: one labeled row per symbol with its instances."""
    from ..emuru_model import load_font

    rows = [(s, items) for s, items in manifest["symbols"].items() if items]
    if not rows:
        return
    rows.sort(key=lambda r: r[0])
    label_w = 64
    cell = CONTACT_SHEET_CELL
    height = 8 + len(rows) * (cell + 8)
    width = label_w + CONTACT_SHEET_PER_ROW * (cell + 8)
    sheet = np.full((height, width), 255, dtype=np.uint8)
    font = load_font(22)
    from PIL import ImageDraw

    pil = Image.fromarray(sheet)
    draw = ImageDraw.Draw(pil)
    for r, (sym, items) in enumerate(rows):
        y = 8 + r * (cell + 8)
        draw.text((8, y + cell // 2 - 12), sym, fill=0, font=font)
        for c, item in enumerate(items[:CONTACT_SHEET_PER_ROW]):
            with Image.open(out_dir / item["path"]) as im:
                arr = np.array(im.convert("L"), dtype=np.uint8)
            ch, cw = arr.shape
            scale = min((cell - 8) / max(1, ch), (cell - 8) / max(1, cw), 1.0)
            nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
            small = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
            x = label_w + 8 + c * (cell + 8)
            pil.paste(Image.fromarray(small), (x + (cell - nw) // 2, y + (cell - nh) // 2))
    pil.save(out_dir / "audit.png")


def run(args: argparse.Namespace) -> int:
    """Extract the glyph bank; returns a process exit code."""
    spec: GlyphSpec | None = load_spec(Path(args.spec)) if args.spec else None
    sources: list[dict] = list(spec.sources) if spec else []
    symbols: list[str] = list(spec.symbols) if spec else []
    if args.symbols:
        symbols = [c for c in args.symbols if not c.isspace()]
    if args.auto_from_dataset:
        sources.append({"name": "dataset", "type": "dataset", "path": args.auto_from_dataset, "limit_per_symbol": args.limit_per_symbol})
    if not symbols:
        print("No symbols requested: pass --symbols or a spec with 'symbols'.", file=sys.stderr)
        return 1
    if not sources:
        print("No sources: pass --spec and/or --auto-from-dataset.", file=sys.stderr)
        return 1

    out_dir = Path(args.out) if args.out else config.glyph_bank_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    limit = args.limit_per_symbol or (spec.limit_per_symbol if spec else DEFAULT_LIMIT_PER_SYMBOL)
    min_h = args.min_height_px or (spec.min_height_px if spec else DEFAULT_MIN_HEIGHT_PX)

    all_instances: list[dict] = []
    used_sources: list[str] = []
    for src in sources:
        src_path = Path(src["path"])
        if not src_path.exists():
            print(f"[glyph-bank] WARNING missing source path: {src_path}", file=sys.stderr)
            continue
        src_limit_raw = src.get("limit_per_symbol")
        src_limit = int(src_limit_raw) if src_limit_raw is not None else limit
        per_left = {s: min(limit, src_limit) for s in symbols}
        stype = str(src.get("type", "dir"))
        if stype == "dataset":
            records = _load_records_from_dataset(src_path)
            base_dir = src_path
            aligner = Path(args.aligner) if args.aligner else src_path / "aligner_crnn.pt"
        else:
            records = _load_records_from_dir(src_path)
            base_dir = src_path
            aligner = Path(args.aligner) if args.aligner else None
        name = str(src.get("name", src_path.name))
        print(f"[glyph-bank] source '{name}': {len(records)} records ({stype})")
        instances = _extract_symbol_instances(records, base_dir, set(symbols), aligner, per_left, name, min_h)
        print(f"[glyph-bank] source '{name}': {len(instances)} glyph instances")
        all_instances.extend(instances)
        used_sources.append(name)

    if not all_instances:
        print("No glyph instances extracted.", file=sys.stderr)
        return 1
    manifest = _write_bank(out_dir, all_instances, symbols, used_sources)
    _write_audit_sheet(out_dir, manifest)
    counts = manifest["counts"]
    print(f"[glyph-bank] wrote {sum(counts.values())} glyphs for {len([s for s, c in counts.items() if c])} symbols to {out_dir}")
    missing = [s for s in symbols if counts.get(s, 0) == 0]
    if missing:
        print(f"[glyph-bank] no instances found for: {' '.join(missing)}")
    return 0


def main(argv: "list[str] | None" = None) -> int:
    """CLI entry point (see the module docstring for the spec format)."""
    parser = argparse.ArgumentParser(
        prog="python -m skripta.dataset.build_glyph_bank",
        description="Extract a spotless glyph bank from word crops (spec-driven).",
    )
    parser.add_argument("--spec", default=None, help="Glyph spec JSON file (sources + symbols)")
    parser.add_argument("--auto-from-dataset", default=None, help="Dataset builder output dir to scan for word crops")
    parser.add_argument("--symbols", default=None, help="Characters to extract, e.g. \"ФХЦШЩЮЯ0123456789\"")
    parser.add_argument("--out", default=None, help="Output directory (default: the data dir glyph_bank/)")
    parser.add_argument("--aligner", default=None, help="Explicit CRNN aligner checkpoint (*.pt)")
    parser.add_argument("--limit-per-symbol", type=int, default=None, help="Max instances per symbol (default 24)")
    parser.add_argument("--min-height-px", type=int, default=None, help="Min glyph height in px (default 12)")
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
