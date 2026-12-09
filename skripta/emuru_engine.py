"""Emuru-based handwriting engine: candidate generation, OCR reranking and glyph cleanup.

For every word or short phrase the engine decodes a batch of jittered candidates
in parallel (BF16 on CUDA), then scores them with a fast personal CRNN reader and,
optionally, an independent TrOCR verifier. On top of spelling, candidates are
checked for anatomy problems (accidental capitals, missing diacritics, phantom
descenders, ink blots, clipped strokes, x-height outliers), and repeated words are
kept visually distinct with style rotation, latent step noise, an aligned-IoU
clone detector and a smooth "living hand" warp.

Optional assets (all config-driven, none required):

* a style pool (``style_refs.json`` or a folder of PNG + TXT pairs),
* a spotless glyph bank (``<DATA_DIR>/glyph_bank/manifest.json``) used as a safety
  net for rare capitals, digits and units,
* a dataset directory whose ``train.jsonl`` provides real short-token crops,
* a CRNN aligner checkpoint for reranking.
"""

from __future__ import annotations

import gc
import json
import math
import random
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import config
from .emuru_model import EmuruModel, enhance_ink_64, strip_to_tensor
from .glyph_renderer import RenderedGlyph, hand_drawn_polyline as _hand_drawn_polyline, paste_alpha, render_hand_symbol
from .model_crnn import PersonalCRNN, greedy_ctc_decode, load_crnn
from .text_utils import edit_distance as _edit_distance, has_cyrillic


@dataclass(frozen=True)
class StyleRef:
    """A style reference strip and its exact transcription."""

    image: Path
    text: str
    prepared: bool = False
    """``True`` for tight 64 px strips produced by the dataset builder (skip ink enhancement)."""


StyleSource = Union[None, str, Path, StyleRef, Sequence[StyleRef], tuple]


def _style_refs_from_json(path: Path) -> list[StyleRef]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("styles", data) if isinstance(data, dict) else data
    refs: list[StyleRef] = []
    for it in items or []:
        if not isinstance(it, dict) or not it.get("image") or not str(it.get("text", "")).strip():
            continue
        img = Path(it["image"])
        if not img.is_absolute():
            img = path.parent / img
        if img.exists():
            refs.append(StyleRef(img, str(it["text"]).strip(), bool(it.get("prepared", False))))
    return refs


def _style_refs_from_folder(folder: Path) -> list[StyleRef]:
    refs: list[StyleRef] = []
    for img in sorted(folder.iterdir()):
        if img.suffix.lower() not in config.IMAGE_EXTENSIONS:
            continue
        txt = img.with_suffix(".txt")
        if txt.exists():
            text = txt.read_text(encoding="utf-8").strip()
            if text:
                refs.append(StyleRef(img, text, prepared=False))
    return refs


def _style_refs_from_dataset(data_dir: Path, limit: int = 10, seed: int = 7) -> list[StyleRef]:
    """Pick clean, mid-width phrase strips from a dataset built by ``build_dataset``."""
    rows: list[dict] = []
    for name in ("train.jsonl", "lines.jsonl"):
        f = data_dir / name
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    good = [
        r for r in rows
        if int(r.get("ocr_ed", 0)) == 0
        and 9 <= len(str(r.get("text", ""))) <= 24
        and 150 <= int(r.get("w", 0)) <= 460
        and not any(c in str(r.get("text", "")) for c in ".,;:!?()[]«»\"")
        and (data_dir / r["image"]).exists()
    ]
    rng = random.Random(seed)
    rng.shuffle(good)
    seen: set[str] = set()
    refs: list[StyleRef] = []
    for r in good:
        t = str(r["text"]).strip()
        if t in seen:
            continue
        seen.add(t)
        refs.append(StyleRef(data_dir / r["image"], t, prepared=True))
        if len(refs) >= limit:
            break
    return refs


def load_style_pool(source: StyleSource = None) -> list[StyleRef]:
    """Resolve a style pool.

    ``source`` may be a ``style_refs.json`` file, a folder of ``*.png`` + ``*.txt`` pairs,
    a dataset directory (with ``train.jsonl``), a single :class:`StyleRef`, an
    ``(image, text)`` tuple, or a list of :class:`StyleRef`. ``None`` falls back to
    ``<DATA_DIR>/styles`` and then to the newest dataset under ``<DATA_DIR>/datasets``.
    """
    if source is None:
        sp = config.style_refs_path()
        if sp.exists():
            return _style_refs_from_json(sp)
        sd = config.styles_dir()
        refs = _style_refs_from_folder(sd) if sd.exists() else []
        if refs:
            return refs
        # Last resort: crops of the most recently built dataset under <DATA_DIR>/datasets.
        dd = config.datasets_dir()
        sets = [d for d in dd.iterdir() if (d / "train.jsonl").exists()] if dd.exists() else []
        if sets:
            return _style_refs_from_dataset(max(sets, key=lambda d: (d / "train.jsonl").stat().st_mtime))
        return []
    if isinstance(source, StyleRef):
        return [source]
    if isinstance(source, tuple) and len(source) == 2 and not isinstance(source[0], StyleRef):
        return [StyleRef(Path(source[0]), str(source[1]).strip())]
    if isinstance(source, (list, tuple)):
        return [s for s in source if isinstance(s, StyleRef)]
    p = Path(source)
    if p.is_file() and p.suffix.lower() == ".json":
        return _style_refs_from_json(p)
    if p.is_dir():
        if (p / "style_refs.json").exists():
            return _style_refs_from_json(p / "style_refs.json")
        if (p / "train.jsonl").exists() or (p / "lines.jsonl").exists():
            return _style_refs_from_dataset(p)
        return _style_refs_from_folder(p)
    if p.is_file() and p.suffix.lower() in config.IMAGE_EXTENSIONS:
        txt = p.with_suffix(".txt")
        if txt.exists():
            return [StyleRef(p, txt.read_text(encoding="utf-8").strip())]
    return []


def resolve_trocr_model(trocr_model_id: Optional[str], language: str, is_stem: bool) -> Optional[str]:
    """``None`` -> language default (disabled for STEM); ``""`` / ``"none"`` -> disabled."""
    if trocr_model_id is not None:
        mid = trocr_model_id.strip()
        return None if mid.lower() in ("", "none", "off", "false") else mid
    if is_stem:
        return None
    return config.DEFAULT_TROCR_MODELS.get(language)


class EmuruHandwritingEngine:
    """Personal handwriting engine backed by a fine-tuned Emuru checkpoint.

    Generates whole words, short phrases, numbers and math atoms in the style of
    a pool of reference strips taken from the writer's own pages.
    """

    def __init__(
        self,
        checkpoint: Path,
        style_pool: StyleSource = None,
        device: Optional[str] = None,
        trocr_model_id: Optional[str] = None,
        language: str = "ru",
        glyph_bank_dir: Optional[Path] = None,
        aligner_ckpt: Optional[Path] = None,
        fallback_data_dir: Optional[Path] = None,
        is_stem: Optional[bool] = None,
    ) -> None:
        checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.is_stem = ("stem" in checkpoint.name.lower()) if is_stem is None else bool(is_stem)
        self.language = language if language in ("ru", "en") else "ru"
        self.model = EmuruModel(load_pretrained_t5=False)
        self.tight_crops = self.model.load_personal_weights(checkpoint, map_location="cpu")
        if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            self.model.T5.to(torch.bfloat16)
            self.model.sos.to(torch.bfloat16)
            self.model.vae_to_t5.to(torch.bfloat16)
            self.model.t5_to_vae.to(torch.bfloat16)
        self.model.to(self.device)
        self.model.eval()

        refs = load_style_pool(style_pool)
        if not refs:
            raise ValueError(
                "No style references found. Provide --style-ref/--style-text, a style_refs.json, "
                "a folder of PNG+TXT pairs, or a dataset directory (see docs/DATASET_AND_TRAINING.md)."
            )
        self.style_refs: list[StyleRef] = refs
        self._alt_styles: list[tuple[str, torch.Tensor, int]] = []
        self.set_style(refs[0])
        for ref in refs[1:]:
            self.add_alt_style(ref)

        self._real_glyph_bank: dict[str, list[Path]] = {}
        self._real_bank_prepared = True
        if fallback_data_dir is not None and (Path(fallback_data_dir) / "train.jsonl").exists():
            self._build_real_glyph_bank(Path(fallback_data_dir))

        self._spotless_glyphs: dict[str, list[Path]] = {}
        self._spotless_headers: dict[str, list[Path]] = {}
        self._seen_counts: dict[str, int] = {}
        self._used_styles: dict[str, set[int]] = {}
        self._prev_thumbs: dict[str, list[np.ndarray]] = {}
        self._spotless_decks: dict[str, list[Path]] = {}
        self._load_spotless_bank(Path(glyph_bank_dir) if glyph_bank_dir is not None else config.glyph_bank_dir())

        self.ocr_crnn: Optional[PersonalCRNN] = None
        self.ocr_i2c: dict[int, str] = {}
        self.ocr_native_64: bool = False
        crnn_path = Path(aligner_ckpt) if aligner_ckpt is not None else config.default_aligner("stem" if self.is_stem else "text")
        if crnn_path is not None and crnn_path.exists():
            self.ocr_crnn, self.ocr_i2c, self.ocr_native_64 = load_crnn(crnn_path, device=self.device)

        self.trocr_model_id = resolve_trocr_model(trocr_model_id, self.language, self.is_stem)
        self.trocr_proc = None
        self.trocr_model = None
        if self.trocr_model_id:
            self._init_trocr(self.trocr_model_id)

    # ------------------------------------------------------------------------------------------
    # Optional TrOCR verifier
    # ------------------------------------------------------------------------------------------

    def _init_trocr(self, model_id: str) -> None:
        """Load an independent handwritten TrOCR verifier (works offline from the HF cache)."""
        try:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            try:
                self.trocr_proc = TrOCRProcessor.from_pretrained(model_id, local_files_only=True)
                self.trocr_model = VisionEncoderDecoderModel.from_pretrained(model_id, torch_dtype=dtype, local_files_only=True).to(self.device).eval()
            except Exception:
                self.trocr_proc = TrOCRProcessor.from_pretrained(model_id)
                self.trocr_model = VisionEncoderDecoderModel.from_pretrained(model_id, torch_dtype=dtype).to(self.device).eval()
            if self.trocr_model is not None and getattr(self.trocr_model, "generation_config", None) is not None:
                self.trocr_model.generation_config.max_length = None
        except Exception:
            self.trocr_proc = None
            self.trocr_model = None

    def _trocr_applies(self, text: str) -> bool:
        """The verifier only checks words written in the script it was trained on."""
        if self.trocr_model is None or self.is_stem:
            return False
        cyr = has_cyrillic(text)
        is_ru_model = self.language == "ru" or "-ru" in (self.trocr_model_id or "").lower()
        return cyr if is_ru_model else (not cyr and any(c.isalpha() for c in text))

    def to_device(self, device: str | torch.device) -> None:
        """Move the model, verifiers and cached style tensors to ``device``."""
        target = torch.device(device)
        if self.device == target:
            return
        self.model.to(target)
        if self.ocr_crnn is not None:
            self.ocr_crnn.to(target)
        if self.trocr_model is not None:
            self.trocr_model.to(target)
        self.style_z_seq = self.style_z_seq.to(target)
        self._alt_styles = [(t, z.to(target), ln) for t, z, ln in self._alt_styles]
        self.device = target

    def unload(self) -> None:
        """Move all networks to CPU and drop references (frees VRAM)."""
        self.to_device("cpu")
        self.trocr_model = None
        self.ocr_crnn = None

    # ------------------------------------------------------------------------------------------
    # Recognition, cleanup and candidate selection
    # ------------------------------------------------------------------------------------------

    @torch.inference_mode()
    def _trocr_read_batch(self, grays_u8: list[np.ndarray], max_chars: int = 28) -> list[str]:
        if self.trocr_model is None or self.trocr_proc is None or not grays_u8:
            return [""] * len(grays_u8)
        ims = []
        for g in grays_u8:
            # Pad cleanly on snow-white canvas so TrOCR sees full ascenders/descenders with breathing room
            h, w = g.shape
            pad = np.full((h + 16, w + 24), 255, dtype=np.uint8)
            pad[8 : 8 + h, 12 : 12 + w] = g
            ims.append(Image.fromarray(pad).convert("RGB"))
        pv = self.trocr_proc(images=ims, return_tensors="pt").pixel_values.to(self.device)
        if self.device.type == "cuda":
            pv = pv.half()
        ids = self.trocr_model.generate(pv, max_new_tokens=max(12, min(40, max_chars + 8)))
        return [s.strip() for s in self.trocr_proc.batch_decode(ids, skip_special_tokens=True)]

    def _encode_style_image(self, style_ref_img: Path, prepared: bool = False, pad_extra: int = 16) -> tuple[torch.Tensor, int]:
        with Image.open(style_ref_img) as im:
            raw_u8 = np.array(im.convert("L"), dtype=np.uint8)
        if raw_u8.shape[0] != 64:
            nw = max(8, int(round(raw_u8.shape[1] * 64.0 / max(1, raw_u8.shape[0]))))
            raw_u8 = np.array(Image.fromarray(raw_u8).resize((nw, 64), Image.Resampling.LANCZOS), dtype=np.uint8)
        if prepared:
            ink = 255 - raw_u8
            xs = np.where(ink.max(axis=0) > 24)[0]
            arr = raw_u8[:, max(0, int(xs[0]) - 3) : min(raw_u8.shape[1], int(xs[-1]) + 4)] if xs.size >= 2 else raw_u8
        else:
            arr = enhance_ink_64(raw_u8, scale_boost=1.22, trim_x=True)
        st_ten = strip_to_tensor(arr, pad_extra=pad_extra).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            z = self.model.vae.encode(st_ten.float()).latent_dist.mean
            z_seq = self.model.query_rearrange(z).float()  # [1, L_s, 8]
        return z_seq, int(z_seq.size(1))

    def set_alt_style(self, ref: StyleRef) -> None:
        self._alt_styles.clear()
        self.add_alt_style(ref)

    def add_alt_style(self, ref: StyleRef) -> None:
        """Add a style to the rotation pool (duplicates by transcription are ignored)."""
        if Path(ref.image).exists():
            txt = ref.text.strip()
            if txt == self.style_text or any(t == txt for t, _, _ in self._alt_styles):
                return
            z_seq, s_len = self._encode_style_image(Path(ref.image), prepared=ref.prepared)
            self._alt_styles.append((txt, z_seq, s_len))

    @torch.inference_mode()
    def _ocr_read(self, gray_u8: np.ndarray) -> str:
        if self.ocr_crnn is None:
            return ""
        arr = gray_u8
        # Tight strips fill ~58/64 px vertically; a legacy (non-native-64) reader was trained on
        # smaller ink, so gently rescale to ~50/64 px for peak accuracy.
        if self.tight_crops and not self.ocr_native_64:
            h0, w0 = arr.shape
            nh = 52
            nw = max(8, int(round(w0 * (nh / float(max(1, h0))))))
            rs = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
            buf0 = np.full((64, nw), 255, dtype=np.uint8)
            buf0[6 : 6 + nh, :] = rs
            arr = buf0
        h, w = arr.shape
        pad_w = max(8, ((w + 3) // 4) * 4)
        buf = np.full((64, pad_w), 255, dtype=np.uint8)
        buf[: min(64, h), :w] = arr[: min(64, h), :]
        ten = torch.from_numpy((buf.astype(np.float32) / 127.5) - 1.0).unsqueeze(0).unsqueeze(0).to(self.device)
        lp = self.ocr_crnn(ten)
        return greedy_ctc_decode(lp, self.ocr_i2c)[0]

    def _load_spotless_bank(self, bank_dir: Path) -> None:
        """Load the optional spotless glyph bank (rare capitals, digits, units, STEM letters, header words).

        The bank is described by ``<bank_dir>/manifest.json``; paths are relative to ``bank_dir``.
        Without a manifest the engine simply relies on generation and reranking.
        """
        mf = bank_dir / "manifest.json"
        if not mf.exists():
            return
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for sym, names in (data.get("glyphs") or {}).items():
            paths = [bank_dir / fn for fn in names if (bank_dir / fn).exists()]
            if paths:
                self._spotless_glyphs[sym] = paths
        for hdr, rels in (data.get("headers") or {}).items():
            paths = [bank_dir / rel for rel in rels if (bank_dir / rel).exists()]
            if paths:
                self._spotless_headers[hdr] = paths

    @staticmethod
    def _normalize_glyph_ink(
        g: RenderedGlyph,
        target_p95: float = 0.94,
        per_component: bool = False,
        preserve_edges: bool = False,
    ) -> RenderedGlyph:
        """
        Equalize gel-pen darkness (and optionally 64px stroke weight for STEM/spotless crops).
        When `preserve_edges=True` (Russian prose routed into the 250 DPI outside-in equalizer),
        skips 64px midtone gamma & morphological dilation so anti-aliased stroke edges stay razor-clean.
        """
        alpha = g.alpha.copy()
        if per_component:
            mask = (alpha > 0.12).astype(np.uint8)
            n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for c in range(1, n_cc):
                if int(stats[c, cv2.CC_STAT_AREA]) < 12:
                    continue
                comp_m = (labels == c)
                vals = alpha[comp_m]
                p95 = float(np.percentile(vals, 95))
                if 0.22 < p95 < target_p95 - 0.04:
                    gain = min(2.10, target_p95 / p95)
                    comp_d = cv2.dilate(comp_m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
                    alpha[comp_d] = np.clip(alpha[comp_d] * gain, 0.0, 1.0)
        nz = alpha[alpha > 0.14]
        if nz.size >= 14:
            # 1) Peak darkness normalization (brings pale words up cleanly without bloating halos)
            p95 = float(np.percentile(nz, 95))
            if 0.25 < p95 < target_p95 - 0.03:
                gain = min(1.85 if preserve_edges else 1.90, target_p95 / p95)
                alpha = np.clip(alpha * gain, 0.0, 1.0)
            if not preserve_edges:
                nz2 = alpha[alpha > 0.14]
                p60 = float(np.percentile(nz2, 60)) if nz2.size >= 14 else 0.80
                if 0.25 < p60 < 0.72:
                    # Smooth midtone lift without blowing out anti-aliased edges
                    gamma = max(0.68, math.log(0.76) / math.log(max(0.25, p60)))
                    alpha = np.clip(alpha ** gamma, 0.0, 1.0)
                # 2) Core-preserving ballpoint stroke-width equalization for STEM / spotless crops
                bin_s = (alpha > 0.30).astype(np.uint8)
                if int(bin_s.sum()) >= 24:
                    dt = cv2.distanceTransform(bin_s, cv2.DIST_L2, 3)
                    dt_nz = dt[dt > 0.0]
                    if dt_nz.size >= 16:
                        sw = float(np.percentile(dt_nz, 75))
                        target_sw = 1.35
                        if sw < target_sw - 0.12:
                            dil = cv2.dilate(alpha, np.ones((2, 2), np.uint8), iterations=1)
                            blend = min(0.42, (target_sw - sw) * 0.85)
                            alpha = np.clip((1.0 - blend) * alpha + blend * dil, 0.0, 1.0)
                        elif sw > target_sw + 0.16:
                            fat_m = np.clip((dt - 1.48) / 0.70, 0.0, 1.0)
                            k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                            er = cv2.erode(alpha, k_er, iterations=1)
                            t_er = min(0.55, (sw - target_sw) * 0.75)
                            alpha = np.clip(alpha * (1.0 - t_er * fat_m) + er * (t_er * fat_m), 0.0, 1.0)
            alpha = np.where(alpha < 0.04, 0.0, alpha)
            # Post-gain micro-speck cleanup: remove tiny isolated edge dots amplified by darkness gain
            bm_p = (alpha > 0.12).astype(np.uint8)
            nc_p, lb_p, st_p, _ = cv2.connectedComponentsWithStats(bm_p, connectivity=8)
            if nc_p > 2:
                big_p = np.zeros_like(bm_p)
                for c in range(1, nc_p):
                    if int(st_p[c, cv2.CC_STAT_AREA]) >= 22:
                        big_p[lb_p == c] = 1
                if int(big_p.sum()) >= 30:
                    near_p = cv2.dilate(big_p, np.ones((9, 9), np.uint8), iterations=1)
                    min_bx = int(np.where(big_p.any(axis=0))[0][0])
                    for c in range(1, nc_p):
                        ca = int(st_p[c, cv2.CC_STAT_AREA])
                        cx0 = int(st_p[c, cv2.CC_STAT_LEFT])
                        cw = int(st_p[c, cv2.CC_STAT_WIDTH])
                        ch = int(st_p[c, cv2.CC_STAT_HEIGHT])
                        cy0 = int(st_p[c, cv2.CC_STAT_TOP])
                        if ca <= 28 and cw <= 9 and ch <= 16 and (cx0 + cw <= min_bx - 2) and (near_p[lb_p == c] == 0).all():
                            alpha[lb_p == c] = 0.0
                        elif ca <= 22 and cw <= 8 and ch <= 14 and cy0 >= 30 and (cx0 + cw <= min_bx + 4) and (near_p[lb_p == c] == 0).all():
                            alpha[lb_p == c] = 0.0
            return RenderedGlyph(alpha, g.baseline_y, is_2d_math=g.is_2d_math)
        return g

    def reset_page_memory(self) -> None:
        """Reset per-document word repetition tracker so repeated headings/words vary naturally and NEVER clone."""
        self._seen_counts.clear()
        self._used_styles.clear()
        self._prev_thumbs.clear()
        self._spotless_decks.clear()

    @staticmethod
    def _measure_core_h(alpha: np.ndarray) -> tuple[float, int, int]:
        """Robust x-height core measurement using 85th-percentile row density (immune to single-row horizontal spikes!)."""
        row_den = (alpha > 0.18).sum(axis=1)
        nz = row_den[row_den > 0]
        if nz.size < 3:
            return 0.0, 0, 0
        p85 = float(np.percentile(nz, 85))
        core_ys = np.where(row_den >= max(2.0, p85 * 0.50))[0]
        if core_ys.size < 2:
            core_ys = np.where(row_den >= max(1.0, p85 * 0.35))[0]
        if core_ys.size < 2:
            return 0.0, 0, 0
        y0, y1 = int(core_ys[0]), int(core_ys[-1])
        return float(y1 - y0 + 1), y0, y1

    @staticmethod
    def _glyph_thumb(g: RenderedGlyph) -> np.ndarray:
        """Compact binary ink mask (24x72) for best-aligned IoU clone detection across repeated words."""
        a = g.alpha
        xs = np.where(a.max(axis=0) > 0.16)[0]
        ys = np.where(a.max(axis=1) > 0.16)[0]
        if xs.size >= 2 and ys.size >= 2:
            a = a[int(ys[0]) : int(ys[-1]) + 1, int(xs[0]) : int(xs[-1]) + 1]
        th = cv2.resize(a.astype(np.float32), (72, 24), interpolation=cv2.INTER_AREA)
        return (th > 0.24).astype(np.uint8)

    def _max_clone_sim(self, key: str, g: RenderedGlyph) -> float:
        """Return max best-aligned pixel IoU against all previous realizations of `key` on the document."""
        prevs = self._prev_thumbs.get(key)
        if not prevs:
            return 0.0
        cur = self._glyph_thumb(g)
        c_sum = int(cur.sum())
        if c_sum < 8:
            return 0.0
        best = 0.0
        h, w = cur.shape
        for p in prevs:
            p_sum = int(p.sum())
            if p_sum < 8:
                continue
            for dy in (-2, -1, 0, 1, 2):
                y0_c, y1_c = max(0, dy), min(h, h + dy)
                y0_p, y1_p = max(0, -dy), min(h, h - dy)
                for dx in (-3, -2, -1, 0, 1, 2, 3):
                    x0_c, x1_c = max(0, dx), min(w, w + dx)
                    x0_p, x1_p = max(0, -dx), min(w, w - dx)
                    inter = int((cur[y0_c:y1_c, x0_c:x1_c] & p[y0_p:y1_p, x0_p:x1_p]).sum())
                    if inter > 0:
                        iou = inter / float(c_sum + p_sum - inter)
                        if iou > best:
                            best = iou
        return best

    @staticmethod
    def _apply_living_hand_variation(g: RenderedGlyph, rng: random.Random, strong: bool = False) -> RenderedGlyph:
        """
        Subtle C2-smooth living-hand variation (writing-speed acceleration/deceleration + smooth slant drift +
        micro aspect & baseline breathe) so repeated words look genuinely distinct while staying 100% authentic.
        """
        a = g.alpha
        h, w = a.shape
        if w < 16 or h < 16 or g.is_2d_math:
            return g
        sx = rng.uniform(0.93, 1.08) if strong else rng.uniform(0.96, 1.04)
        sy = rng.uniform(0.95, 1.05) if strong else rng.uniform(0.97, 1.03)
        amp_x = rng.uniform(-0.055, 0.055) if strong else rng.uniform(-0.025, 0.025)
        sh0 = rng.uniform(-0.065, 0.065) if strong else rng.uniform(-0.030, 0.030)
        sh1 = rng.uniform(-0.065, 0.065) if strong else rng.uniform(-0.030, 0.030)
        amp_y = rng.uniform(-1.25, 1.25) if strong else rng.uniform(-0.60, 0.60)

        nw = max(12, int(round(w * sx)))
        nh = max(16, int(round(h * sy)))
        pad_x, pad_y = 10, 6
        out_w, out_h = nw + 2 * pad_x, nh + 2 * pad_y
        yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)

        u_raw = (xx - pad_x) / float(max(1, nw - 1))
        u_c = np.clip(u_raw, 0.0, 1.0)
        # Keep u_raw UNCLAMPED outside [0,1] so padding samples out-of-bounds (=0.0) instead of smearing edge pixels
        u_src = u_raw + amp_x * np.sin(math.pi * u_c)
        shear = sh0 + (sh1 - sh0) * u_c
        y_center = pad_y + g.baseline_y * sy * 0.72
        map_x = u_src * float(w - 1) + shear * (yy - y_center)
        map_y = (yy - pad_y) / float(sy) + amp_y * np.sin(math.pi * u_c)

        warped = cv2.remap(
            a.astype(np.float32),
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        warped = np.clip(warped, 0.0, 1.0)
        warped = np.where(warped < 0.04, 0.0, warped)
        out_g = RenderedGlyph(warped, g.baseline_y * sy + pad_y, is_2d_math=g.is_2d_math)
        return EmuruHandwritingEngine._trim_glyph_x(out_g, pad_l=1, pad_r=1)

    def _sample_spotless_glyph(self, sym: str, rng: random.Random, word_ctx: str = "") -> Optional[RenderedGlyph]:
        paths = self._spotless_glyphs.get(sym)
        if not paths:
            return None
        # Shuffled no-repeat deck per document; the word context rotates the deck so different words
        # starting with the same capital never pick the identical crop on same-seed sheets.
        deck = self._spotless_decks.get(sym)
        if not deck:
            deck = list(paths)
            if word_ctx and len(deck) >= 2:
                # Deterministic rotation by word content
                rot = sum(ord(ch) * (i + 1) for i, ch in enumerate(word_ctx)) % len(deck)
                deck = deck[rot:] + deck[:rot]
            else:
                rng.shuffle(deck)
            self._spotless_decks[sym] = deck
        p = deck.pop()
        with Image.open(p) as im:
            raw_u8 = np.array(im.convert("L"), dtype=np.uint8)
        g = self._to_glyph(raw_u8, sym, rng=rng, strip_left_ghost=False)
        g = self._normalize_glyph_ink(g)
        # Organic hand variation (C2 warp + slant + aspect); stronger for wide capitals like 'Ф'
        var_rng = random.Random(rng.randint(1, 2**31 - 1) ^ (zlib.crc32(word_ctx.encode("utf-8")) if word_ctx else 0))
        is_word = len(sym) >= 4
        if sym == "Ф":
            g = self._apply_living_hand_variation(g, var_rng, strong=True)
            sx = var_rng.uniform(0.87, 1.14)
            sy = var_rng.uniform(0.93, 1.07)
            angle = var_rng.uniform(-3.8, 3.8)
            shear = var_rng.uniform(-0.10, 0.10)
        else:
            sx = var_rng.uniform(0.95, 1.05) if is_word else var_rng.uniform(0.93, 1.07)
            sy = var_rng.uniform(0.96, 1.04) if is_word else var_rng.uniform(0.95, 1.05)
            angle = var_rng.uniform(-1.6, 1.6) if is_word else var_rng.uniform(-2.6, 2.6)
            shear = var_rng.uniform(-0.05, 0.05) if is_word else var_rng.uniform(-0.08, 0.08)
        nw = max(4, int(round(g.w * sx)))
        nh = max(8, int(round(g.h * sy)))
        arr = np.clip(cv2.resize(g.alpha, (nw, nh), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
        base_y = g.baseline_y * sy
        pad = 8
        padded = np.pad(arr, ((pad, pad), (pad, pad)), mode="constant", constant_values=0.0)
        ph, pw = padded.shape
        M_rot = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle, 1.0)
        M_rot[0, 1] += shear
        M_rot[0, 2] -= shear * (ph / 2.0)
        warped = cv2.warpAffine(padded, M_rot, (pw, ph), flags=cv2.INTER_CUBIC, borderValue=0.0)
        # Immediately trim horizontal warp padding so stitched digits/letters sit tightly (kills '3 7 , 5' spacing)
        return self._trim_glyph_x(RenderedGlyph(np.clip(warped, 0.0, 1.0), base_y + pad), pad_l=1, pad_r=1)

    def _sample_spotless_header(self, text: str, rng: random.Random) -> Optional[RenderedGlyph]:
        paths = self._spotless_headers.get(text.strip())
        if not paths:
            return None
        p = rng.choice(paths)
        with Image.open(p) as im:
            raw_u8 = np.array(im.convert("L"), dtype=np.uint8)
        g = self._to_glyph(raw_u8, text, rng=rng, strip_left_ghost=False)
        sc = rng.uniform(0.97, 1.03)
        return g.scaled(sc) if abs(sc - 1.0) > 1e-2 else g

    def _build_real_glyph_bank(self, data_dir: Path) -> None:
        """Index border-clean isolated short tokens (<= 5 chars, CRNN-verified) from a dataset's train.jsonl."""
        bank_hi: dict[str, list[Path]] = {}
        bank_lo: dict[str, list[Path]] = {}
        for line in (data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            txt = r.get("text", "").strip()
            if not txt or len(txt) > 5 or int(r.get("ocr_ed", 1)) > 0:
                continue
            w = int(r.get("w", 0))
            if len(txt) == 1 and not (12 <= w <= 42):
                continue
            if len(txt) >= 2 and w < len(txt) * 10:
                continue
            p = data_dir / r["image"]
            if not p.exists():
                continue
            is_hi = r.get("tier", "A") == "A" and "noisy" not in (r.get("tags") or [])
            target = bank_hi if is_hi else bank_lo
            target.setdefault(txt, []).append(p)
        for k, v in bank_lo.items():
            bank_hi.setdefault(k, []).extend(v)
        self._real_glyph_bank = bank_hi

    def _is_border_clean(self, raw_u8: np.ndarray, text: str) -> bool:
        """Reject any crop with clipped neighbor ink, vertical/horizontal grid lines, or foreign blobs."""
        h, w = raw_u8.shape
        if w < 8 or h < 16:
            return False
        if (raw_u8[:, :2] < 210).any() or (raw_u8[:, -2:] < 210).any():
            return False
        # Reject any faint vertical or horizontal grid line running through the crop
        if (raw_u8 < 235).sum(axis=0).max() > 42:
            return False
        if (raw_u8 < 235).sum(axis=1).max() > w * 0.85:
            return False
        if (raw_u8[:2, :] < 185).sum() > w * 0.35 or (raw_u8[-2:, :] < 185).sum() > w * 0.35:
            return False
        ys = np.where((raw_u8 < 185).any(axis=1))[0]
        if ys.size < 2:
            return False
        span_y = int(ys[-1] - ys[0] + 1)
        if len(text) == 1 and text.isalnum():
            if span_y < 18 or w > 42:
                return False
        # Reject multi-char short units with detached lower-line bleed (e.g. a fraction '2/' under 'кг')
        if len(text) >= 2 and span_y > 46:
            return False
        return True

    @staticmethod
    def _keep_main_glyph_component(raw_u8: np.ndarray, text: str) -> np.ndarray:
        """For isolated single digits/letters, keep only the main stroke (plus touching/close crossbar) and drop stray dots."""
        if len(text) != 1 or not text.isalnum():
            return raw_u8
        mask = (raw_u8 < 205).astype(np.uint8)
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n_cc <= 2:
            return raw_u8
        areas = [(int(stats[cid, cv2.CC_STAT_AREA]), cid) for cid in range(1, n_cc)]
        areas.sort(reverse=True)
        main_cid = areas[0][1]
        main_mask = (labels == main_cid).astype(np.uint8)
        near_main = cv2.dilate(main_mask, np.ones((7, 7), np.uint8), iterations=1)
        cleaned = raw_u8.copy()
        for area, cid in areas[1:]:
            if area < 10 or (near_main[labels == cid] == 0).all():
                cleaned[labels == cid] = 255
        return cleaned

    def _sample_real_glyph(self, text: str, rng: random.Random) -> Optional[RenderedGlyph]:
        if text in (",", ".", "/", ":"):
            return self.render_symbol_fallback(text, height=64, rng=rng)
        # The audited spotless bank always wins when it has the symbol
        if text in self._spotless_glyphs:
            sg = self._sample_spotless_glyph(text, rng)
            if sg is not None:
                return sg
        cands = list(self._real_glyph_bank.get(text) or self._real_glyph_bank.get(text.lower()) or [])
        if not cands:
            return None
        top_n = min(len(cands), 10)
        head = cands[:top_n]
        tail = cands[top_n:]
        rng.shuffle(head)
        rng.shuffle(tail)
        for p in (head + tail)[:28]:
            with Image.open(p) as im:
                raw_u8 = np.array(im.convert("L"), dtype=np.uint8)
            if not self._is_border_clean(raw_u8, text):
                continue
            raw_u8 = self._keep_main_glyph_component(raw_u8, text)
            arr = raw_u8 if self._real_bank_prepared else enhance_ink_64(raw_u8, scale_boost=1.18, trim_x=True)
            g = self._to_glyph(arr, text, rng=rng, strip_left_ghost=False)
            g = self._normalize_glyph_ink(g)
            if (g.alpha > 0.2).sum() >= 18:
                return g
        return None

    @staticmethod
    def _trim_glyph_x(g: RenderedGlyph, pad_l: int = 1, pad_r: int = 1) -> RenderedGlyph:
        xs = np.where(g.alpha.max(axis=0) > 0.14)[0]
        if xs.size < 2:
            return g
        x0 = max(0, int(xs[0]) - pad_l)
        x1 = min(g.w, int(xs[-1]) + 1 + pad_r)
        return RenderedGlyph(g.alpha[:, x0:x1].copy(), g.baseline_y, is_2d_math=g.is_2d_math)

    @staticmethod
    def _stitch_glyphs(glyphs: list[RenderedGlyph], gap_lo: int, gap_hi: int, rng: random.Random) -> RenderedGlyph:
        if not glyphs:
            return RenderedGlyph(np.zeros((64, 10), dtype=np.float32), 45.0)
        gaps = [rng.randint(gap_lo, gap_hi) for _ in range(max(0, len(glyphs) - 1))]
        tot_w = max(8, sum(g.w for g in glyphs) + sum(gaps))
        # Dynamic baseline-aware vertical canvas so NO ascender (Р, С, П, Ф) or descender (р, у, д, ф) is EVER flat-clipped
        max_above = max(g.baseline_y for g in glyphs)
        max_below = max(g.h - g.baseline_y for g in glyphs)
        tot_h = max(64, int(math.ceil(max_above + max_below)) + 8)
        base_y = max_above + 4.0
        buf = np.zeros((tot_h, tot_w), dtype=np.float32)
        cx = 0
        for idx, g in enumerate(glyphs):
            dy = int(round(base_y - g.baseline_y + rng.uniform(-0.8, 0.8)))
            paste_alpha(buf, g.alpha, cx, dy)
            cx = max(0, cx + g.w + (gaps[idx] if idx < len(gaps) else 0))
        return RenderedGlyph(buf, base_y)

    @staticmethod
    def _xheight_x_bounds(g: RenderedGlyph) -> tuple[int, int]:
        """Return (left_x, right_x) of ink strictly inside the lowercase x-height band, ignoring overhanging roofs and descenders."""
        by = int(round(g.baseline_y))
        y0 = max(0, by - 20)
        y1 = min(g.h, max(y0 + 6, by + 1))
        band = g.alpha[y0:y1, :]
        xs = np.where(band.max(axis=0) > 0.22)[0]
        if xs.size >= 2:
            return int(xs[0]), int(xs[-1])
        xs_all = np.where(g.alpha.max(axis=0) > 0.20)[0]
        if xs_all.size >= 2:
            return int(xs_all[0]), int(xs_all[-1])
        return 0, max(0, g.w - 1)

    @staticmethod
    def _stitch_and_bridge_cap(
        cap_t: RenderedGlyph,
        tail_t: RenderedGlyph,
        gap: int,
        rng: random.Random,
        bridge: bool = False,
    ) -> RenderedGlyph:
        """Stitch a capital glyph + lowercase tail with exact placement, and optionally draw a seamless cursive join from cap's outgoing tail directly into tail's entry stroke."""
        cx_tail = max(8, cap_t.w + gap)
        tot_w = max(8, cx_tail + tail_t.w)
        max_above = max(cap_t.baseline_y, tail_t.baseline_y)
        max_below = max(cap_t.h - cap_t.baseline_y, tail_t.h - tail_t.baseline_y)
        tot_h = max(64, int(math.ceil(max_above + max_below)) + 8)
        base_y = max_above + 4.0
        buf = np.zeros((tot_h, tot_w), dtype=np.float32)

        dy_cap = int(round(base_y - cap_t.baseline_y + rng.uniform(-0.5, 0.5)))
        dy_tail = int(round(base_y - tail_t.baseline_y + rng.uniform(-0.5, 0.5)))

        for g, cx, dy in ((cap_t, 0, dy_cap), (tail_t, cx_tail, dy_tail)):
            paste_alpha(buf, g.alpha, cx, dy)

        if bridge:
            # Find rightmost ink strictly on cap_t's lower outgoing stroke (NEVER confused with tail_t)
            by_c = int(round(cap_t.baseline_y))
            cy0 = max(2, by_c - 20)
            cy1 = min(cap_t.h, by_c + 2)
            c_pts = np.argwhere(cap_t.alpha[cy0:cy1, :] > 0.24)
            if c_pts.size > 0:
                best_c = c_pts[int(np.argmax(c_pts[:, 1]))]
                x0 = int(best_c[1])
                y0 = dy_cap + cy0 + int(best_c[0])
                # Find nearest ink strictly on tail_t's entry side (leftmost 18px of tail_t near y0)
                ty0 = max(0, (y0 - dy_tail) - 9)
                ty1 = min(tail_t.h, (y0 - dy_tail) + 10)
                tx1 = min(tail_t.w, 18)
                t_pts = np.argwhere(tail_t.alpha[ty0:ty1, :tx1] > 0.24)
                if t_pts.size > 0:
                    txs = cx_tail + t_pts[:, 1]
                    tys = dy_tail + ty0 + t_pts[:, 0]
                    # Prefer points at or to the right of x0 - 1, minimizing horizontal + vertical distance
                    valid = txs >= (x0 - 1)
                    if valid.any():
                        txs_v, tys_v = txs[valid], tys[valid]
                        dists = (txs_v - x0) * 1.8 + np.abs(tys_v - y0)
                        bi = int(np.argmin(dists))
                        x1, y1 = int(txs_v[bi]), int(tys_v[bi])
                        if 1 <= (x1 - x0) <= 16:
                            xm = 0.5 * (x0 + x1)
                            ym = 0.5 * (y0 + y1) + rng.uniform(-0.5, 0.8)
                            _hand_drawn_polyline(
                                buf,
                                [(float(x0 - 0.6), float(y0)), (float(xm), float(ym)), (float(x1 + 0.6), float(y1))],
                                1.30,
                                rng,
                                0.30,
                            )
        return RenderedGlyph(np.clip(buf, 0.0, 1.0), base_y)

    def set_style(self, ref: StyleRef) -> None:
        """Set the primary style reference."""
        self.style_text = ref.text.strip()
        self.style_z_seq, self.style_len = self._encode_style_image(Path(ref.image), prepared=ref.prepared)

    @staticmethod
    def _max_internal_gap(gray_u8: np.ndarray) -> int:
        col_has_ink = gray_u8.min(axis=0) < 215
        xs = np.where(col_has_ink)[0]
        if xs.size < 2:
            return 0
        sub = col_has_ink[xs[0] : xs[-1] + 1]
        max_g, cur = 0, 0
        for v in sub:
            if not v:
                cur += 1
                if cur > max_g:
                    max_g = cur
            else:
                cur = 0
        return max_g

    @torch.inference_mode()
    def _generate_batch(
        self,
        txt: str,
        jitters: list[float],
        max_new_tokens: int,
        rng: random.Random,
        style_idx: int = -1,
        step_noises: Optional[list[float]] = None,
    ) -> list[tuple[float, float, RenderedGlyph, str]]:
        """Run B jittered candidates in a single parallel BF16 batch on GPU and score each with strict CRNN."""
        B = len(jitters)
        if 0 <= style_idx < len(self._alt_styles):
            s_text, s_z, s_len = self._alt_styles[style_idx]
        else:
            s_text, s_z, s_len = self.style_text, self.style_z_seq, self.style_len

        full_text = f"{s_text} {txt}"
        torch.manual_seed(rng.randint(1, 2**31 - 1))
        jit_t = torch.tensor(jitters, device=self.device, dtype=torch.float32).view(B, 1, 1)
        sn_t = (
            torch.tensor(step_noises, device=self.device, dtype=torch.float32).view(B, 1, 1)
            if step_noises is not None
            else None
        )
        canvas = s_z.expand(B, -1, -1).clone()
        noise = torch.randn_like(canvas) * jit_t
        # Keep the last 2 style columns noise-free so the latent splice never leaks stray dots/bars
        if noise.size(1) > 2:
            noise[:, -2:, :] = 0.0
        canvas = canvas + noise

        is_short = len(txt.strip()) <= 5
        decoded_strips = self.model.generate_batch_strips(
            [full_text] * B,
            canvas,
            max_new_tokens=max_new_tokens,
            stopping_after=5 if is_short else 8,
            ink_thresh=0.895 if is_short else 0.855,
            stop_thresh=0.915 if is_short else 0.895,
            blank_abort_step=34,
            blank_abort_min_sim=0.945,
            step_noises=sn_t,
            step_noise_until=26,
        )
        results: list[tuple[float, float, RenderedGlyph, str]] = []
        txt_clean = txt.strip()
        txt_norm = txt_clean.lower()
        n_nonspace = max(1, len(txt_norm.replace(" ", "")))
        exp_digits = "".join(c for c in txt_clean if c.isdigit())
        first_alnum = next((c for c in txt_clean if c.isalnum()), "")

        for i in range(B):
            gen_u8 = decoded_strips[i]
            if gen_u8.shape[1] > 10:
                gen_u8[:, :5] = 255
            raw_max_gap = self._max_internal_gap(gen_u8)
            g = self._to_glyph(gen_u8, txt_clean, rng=rng)
            if self.is_stem:
                # Per-component darkness equalization guarantees thin 'A' in AB / ∠A matches dark 'B' and '∠'
                g = self._normalize_glyph_ink(g, target_p95=0.93, per_component=True, preserve_edges=False)
            else:
                # Keep 64px stroke edges clean & unbloated; exact 250 DPI pen weight is shaped downstream
                g = self._normalize_glyph_ink(g, target_p95=rng.uniform(0.91, 0.96), per_component=False, preserve_edges=True)
            ink_mass = float((g.alpha > 0.18).sum())

            if self.ocr_crnn is not None and ink_mass >= 16.0:
                # Score CRNN on the cleaned glyph (after left-speck stripping) so removed edge dots never cause false rejects
                clean_u8 = np.clip((1.0 - g.alpha) * 255.0, 0, 255).astype(np.uint8)
                hyp = self._ocr_read(clean_u8)
                cer_ci = _edit_distance(hyp.lower(), txt_norm) / float(max(1, len(txt_norm)))
                cer_cs = _edit_distance(hyp, txt_clean) / float(max(1, len(txt_clean)))
                score = 0.65 * cer_ci + 0.35 * cer_cs

                # Strict first-letter check so mangled capitals (Ф->Н, Ч->С, У->Я) or dropped 'э' ('к эпизоду'->'пизоду') never slip
                hyp_first = next((c for c in hyp if c.isalnum()), "")
                if first_alnum and (not hyp_first or hyp_first.lower() != first_alnum.lower()):
                    score += 0.42 if first_alnum in ("э", "Э", "Ч", "У") else 0.24
                elif first_alnum and first_alnum.isupper() and hyp_first and hyp_first.islower():
                    score += 0.14 if first_alnum in ("У", "Ч") else 0.10
                elif first_alnum and first_alnum.islower() and hyp_first and hyp_first.isupper():
                    score += 0.30

                # Penalize collapsed double consonants (e.g. 'Аббревиатура'->'Абревиатура', 'рассказ'->'расказ', 'восстановит'->'востановит')
                if not self.is_stem:
                    tl_low = txt_norm
                    hl_low = hyp.lower()
                    for dbl in ("бб", "сс", "лл", "пп", "мм", "нн", "тт", "кк", "рр"):
                        if dbl in tl_low and dbl not in hl_low:
                            score += 0.36
                            break

                # Strict digit preservation
                if exp_digits:
                    hyp_digits = "".join(c for c in hyp if c.isdigit())
                    if hyp_digits != exp_digits:
                        score += 0.45

                # Penalize dropped words in multi-word phrases
                exp_words = len(txt_clean.split())
                hyp_words = len(hyp.split()) if hyp else 0
                if exp_words >= 3 and hyp_words < exp_words - 1:
                    score += 0.22
            else:
                hyp = ""
                score = 9.9 if ink_mass < 16.0 else 0.35

            # 1) Relative accidental-capital guard: catch tall 'N'/'П'/'Т'/'Э' on non-ascender lowercase starts at ANY scale
            # Skip when 2nd letter is tall ascender 'б'/'в' (e.g. 'своей', 'автора', 'общество') so its loop never false-triggers
            alnum_letters = [c for c in txt_clean if c.isalnum()]
            second_alnum = alnum_letters[1].lower() if len(alnum_letters) >= 2 else ""
            if first_alnum and first_alnum in "агежзиклмнопрстухцчшщъыьэюя" and second_alnum not in ("б", "в") and g.w >= 30:
                xs_ink = np.where(g.alpha.max(axis=0) > 0.18)[0]
                if xs_ink.size >= 24:
                    lx0 = int(xs_ink[0])
                    left_w = 30 if first_alnum == "э" else (22 if first_alnum in ("ш", "щ", "ж", "м", "ю") else 18)
                    left_band = g.alpha[:, lx0 : min(g.w, lx0 + left_w)]
                    body_band = g.alpha[:, min(g.w - 1, lx0 + left_w) :]
                    ys_left = np.where((left_band > 0.20).any(axis=1))[0]
                    body_row_den = (body_band > 0.18).sum(axis=1)
                    ys_body_core = np.where(body_row_den > max(2, body_row_den.max() * 0.48))[0]
                    if ys_left.size >= 4 and ys_body_core.size >= 3:
                        y_left_top = int(ys_left[0])
                        y_body_top = int(ys_body_core[0])
                        core_h_b = float(ys_body_core[-1] - ys_body_core[0] + 1)
                        if first_alnum == "э":
                            cap_thr = max(1.8, 0.12 * core_h_b)
                        else:
                            cap_thr = max(2.2, 0.16 * core_h_b)
                        if y_left_top <= y_body_top - cap_thr:
                            score += 1.20 if first_alnum == "э" else 0.85

            # 1b) Strict detached breve/diaeresis guard: verify a genuine detached upper mark exists strictly ABOVE x-height
            if not self.is_stem and any(c in "йёЙЁ" for c in txt_clean) and g.w >= 18:
                ch_j, y_top_j, _y_bot_j = self._measure_core_h(g.alpha)
                if ch_j >= 5.0 and y_top_j >= 5:
                    bin_j = (g.alpha > 0.18).astype(np.uint8)
                    n_cj, _lj, st_j, _ = cv2.connectedComponentsWithStats(bin_j, connectivity=8)
                    letters_only = [c for c in txt_clean.lower() if c.isalpha()]
                    j_positions = [idx for idx, c in enumerate(letters_only) if c in ("й", "ё")]
                    need_right = bool(j_positions) and (max(j_positions) / float(max(1, len(letters_only))) >= 0.45)
                    has_yo = any(c in "ёЁ" for c in txt_clean)
                    marks_found = []
                    for cid in range(1, n_cj):
                        ca = int(st_j[cid, cv2.CC_STAT_AREA])
                        cw_c = int(st_j[cid, cv2.CC_STAT_WIDTH])
                        ch_c = int(st_j[cid, cv2.CC_STAT_HEIGHT])
                        cy_c = int(st_j[cid, cv2.CC_STAT_TOP]) + 0.5 * ch_c
                        cx_c = int(st_j[cid, cv2.CC_STAT_LEFT]) + 0.5 * cw_c
                        if 3 <= ca <= 130 and ch_c <= 14 and cy_c <= y_top_j - 0.5:
                            if (not need_right) or (cx_c >= g.w * 0.42):
                                marks_found.append((ca, cw_c, ch_c, cx_c))
                    if not marks_found:
                        score += 0.85
                    elif has_yo and len(marks_found) < 2:
                        # Strongly prefer two crisp separated dots on 'ё' ('подчёркивают', 'зелёные', 'Фёдора') over a merged bar
                        score += 1.20

            # 1b2) Unpinched capital 'З' guard: reject 'З...' words where 'З' shrinks, breaks at top, or disappears into 'а'
            if not self.is_stem and first_alnum == "З" and g.w >= 26:
                xs_z = np.where(g.alpha.max(axis=0) > 0.18)[0]
                if xs_z.size >= 14:
                    lz0 = int(xs_z[0])
                    z_band = g.alpha[:, lz0 : min(g.w, lz0 + 26)]
                    ys_z = np.where((z_band > 0.20).any(axis=1))[0]
                    top_ink_z = float((z_band[:28, :] > 0.20).sum())
                    if ys_z.size < 10 or (int(ys_z[-1]) - int(ys_z[0]) + 1) < 28 or top_ink_z < 24.0:
                        score += 0.85

            # 1c) Raw x-height outlier guard: reject shrunken ('каморки' 60%) or giant ('слова' 165%) candidates BEFORE picking
            if not self.is_stem and len(txt_clean) >= 4 and any("\u0400" <= c <= "\u04ff" for c in txt_clean):
                raw_ink = np.clip((255.0 - gen_u8.astype(np.float32)) / 255.0, 0.0, 1.0)
                raw_core_h, _, _ = self._measure_core_h(raw_ink)
                if raw_core_h > 0.0:
                    if raw_core_h < 10.5 or raw_core_h > 27.5:
                        score += 0.85
                    elif raw_core_h < 12.5 or raw_core_h > 23.0:
                        score += 0.32

            # 1d) Arched Latin 'n' guard in STEM mode: ensure 'n' has a closed top arch (NOT open-top 'u')
            if self.is_stem and txt_clean == "n":
                ys_n = np.where((g.alpha > 0.20).any(axis=1))[0]
                xs_n = np.where((g.alpha > 0.20).any(axis=0))[0]
                if ys_n.size >= 8 and xs_n.size >= 8:
                    sub_n = g.alpha[ys_n[0] : ys_n[-1] + 1, xs_n[0] : xs_n[-1] + 1]
                    hn, wn = sub_n.shape
                    top_mid = float((sub_n[: max(2, hn // 3), wn // 4 : (3 * wn) // 4] > 0.20).mean())
                    bot_mid = float((sub_n[(2 * hn) // 3 :, wn // 4 : (3 * wn) // 4] > 0.20).mean())
                    if bot_mid > top_mid + 0.10:
                        score += 0.85

            # 2) Phantom-descender guard: catch mutated descending 'р'-tails on non-descender Russian words (e.g. 'века')
            if (
                not self.is_stem
                and len(txt_clean) >= 3
                and any("\u0400" <= c <= "\u04ff" for c in txt_clean)
                and not any(c in "дзруфцщДЗРУФЦЩ,;()?!" for c in txt_clean)
            ):
                row_den_d = (g.alpha > 0.18).sum(axis=1)
                ys_core_d = np.where(row_den_d > max(2, row_den_d.max() * 0.45))[0]
                ys_all_d = np.where(row_den_d > 0)[0]
                if ys_core_d.size >= 3 and ys_all_d.size >= 4:
                    y_c_bot = int(ys_core_d[-1])
                    core_h_d = float(ys_core_d[-1] - ys_core_d[0] + 1)
                    thresh_bot = int(round(y_c_bot + max(6.5, 0.44 * core_h_d)))
                    if thresh_bot < g.h and int((g.alpha[thresh_bot:, :] > 0.22).sum()) >= 5:
                        score += 0.85

            # Penalize squished/mushed text or runaway hallucinated stretches
            px_per_ch = float(g.w) / float(n_nonspace)
            if n_nonspace >= 5 and px_per_ch < 13.0:
                score += 0.35
            elif n_nonspace >= 5 and px_per_ch > 33.0:
                score += 0.25

            # Penalize big abnormal internal hesitation gaps (> 40px) before collapsing
            if raw_max_gap > 40:
                score += min(0.25, (raw_max_gap - 40) * 0.008)

            # Penalize flat-clipped ascenders/descenders touching y=0 or y=63 ceiling
            if g.h >= 16:
                if int((g.alpha[:2, :] > 0.28).sum()) >= 3:
                    score += 0.14
                if int((g.alpha[-2:, :] > 0.28).sum()) >= 3:
                    score += 0.14

            # Penalize genuine heavy dark ink blobs / flooded closed loops (e.g. bleeding 'тельство', 'культурой', 'ф', 'в')
            if g.h >= 12 and g.w >= 12:
                box_avg = cv2.blur(g.alpha, (9, 9))
                peak_blot = float(box_avg.max())
                if peak_blot > 0.68:
                    score += (peak_blot - 0.68) * 1.8
                puddle = float(cv2.blur((g.alpha > 0.48).astype(np.float32), (7, 7)).max())
                if puddle > 0.70:
                    score += (puddle - 0.70) * 2.0

            results.append((score, ink_mass, g, hyp))

        # Dual-OCR consensus: verify top CRNN-passing candidates with the independent TrOCR reader
        if len(txt_clean) >= 3 and self._trocr_applies(txt_clean):
            tgt_letters = "".join(c for c in txt_norm.replace("ё", "е") if c.isalpha() or c == " ").strip()
            if len(tgt_letters) >= 3:
                chk_idxs = [
                    idx
                    for idx, (sc_i, ink_i, _g_i, hyp_i) in enumerate(results)
                    if ink_i >= 24.0 and _edit_distance(hyp_i.lower().strip(), txt_norm) <= 1 and sc_i < 0.45
                ]
                if chk_idxs:
                    grays = [np.clip((1.0 - results[idx][2].alpha) * 255.0, 0, 255).astype(np.uint8) for idx in chk_idxs]
                    tr_hyps = self._trocr_read_batch(grays, max_chars=len(txt_clean))
                    for idx, tr_h in zip(chk_idxs, tr_hyps):
                        tr_letters = "".join(c for c in tr_h.lower().replace("ё", "е") if c.isalpha() or c == " ").strip()
                        tr_ed = _edit_distance(tr_letters, tgt_letters)
                        if tr_ed >= 1:
                            tr_cer = tr_ed / float(max(1, len(tgt_letters)))
                            sc_i, ink_i, g_i, hyp_i = results[idx]
                            if tr_ed >= 2 or (" " not in txt_clean and len(tgt_letters) <= 7):
                                # Hard reject malformed words & short-word spelling errors ('себа', 'шлова', 'жергию')
                                sc_i += 0.85
                            elif " " in txt_clean:
                                # Force multi-word chunk bisection (> 0.32) on ANY 1-letter TrOCR disagreement ('включает в себа', 'в корне шлова')
                                sc_i += max(0.36, 0.28 + 0.55 * tr_cer)
                            elif len(tgt_letters) <= 12:
                                sc_i += 0.48 + 0.30 * tr_cer
                            else:
                                sc_i += min(0.48, 0.24 + 0.55 * tr_cer)
                            results[idx] = (sc_i, ink_i, g_i, hyp_i)

        return results

    @torch.inference_mode()
    def _render_via_prefix(self, word: str, prefix: str, rng: random.Random) -> Optional[RenderedGlyph]:
        """Generate '<prefix> <word>' directly and crop off the 1-letter prefix at the word space.
        Prevents style-splice clipping on word-initial lowercase 'э' and single thin letters like 'б'."""
        phrase = f"{prefix} {word}"
        w_low = word.lower()
        max_toks = max(40, len(phrase) * 5 + 22)
        base_styles = [-1] + list(range(len(self._alt_styles)))
        jitters = [rng.uniform(0.012, 0.022), rng.uniform(0.022, 0.034), rng.uniform(0.034, 0.048), rng.uniform(0.005, 0.012), 0.0]
        best_g: Optional[RenderedGlyph] = None
        best_rank = (99, 99.0)
        for s_idx in base_styles[:5]:
            cands = self._generate_batch(phrase, jitters, max_toks, rng, style_idx=s_idx)
            for sc, ink, g, hyp in cands:
                if ink < 24.0:
                    continue
                parts = hyp.strip().split()
                if len(parts) < 2:
                    continue
                tail_h = parts[-1].lower()
                if not tail_h or tail_h[0] != w_low[0]:
                    continue
                ed = _edit_distance(tail_h, w_low)
                max_ed = 0 if len(w_low) <= 3 else 1
                if ed <= max_ed:
                    rank = (ed, sc)
                    if rank < best_rank:
                        best_rank = rank
                        best_g = g
            if best_rank[0] == 0:
                break
        if best_g is None:
            return None
        col_ink = (best_g.alpha > 0.14).any(axis=0)
        xs = np.where(col_ink)[0]
        if xs.size < 4:
            return None
        x0, x1 = int(xs[0]), int(xs[-1])
        best_gap = (0, 0, 0)
        cur_s = -1
        lim = min(x1 - 4, x0 + max(28, int((x1 - x0) * 0.55)))
        for x in range(x0 + 4, lim + 1):
            if not col_ink[x]:
                if cur_s == -1:
                    cur_s = x
            else:
                if cur_s != -1:
                    gl = x - cur_s
                    if gl > best_gap[0]:
                        best_gap = (gl, cur_s, x)
                    cur_s = -1
        if best_gap[0] < 3:
            return None
        cut = best_gap[2]
        sub_a = best_g.alpha[:, max(0, cut - 1) :].copy()
        if float((sub_a > 0.18).sum()) < 14.0:
            return None
        res = self._trim_glyph_x(RenderedGlyph(sub_a, best_g.baseline_y), pad_l=1, pad_r=1)
        if self.ocr_crnn is not None:
            u8 = np.clip((1.0 - res.alpha) * 255.0, 0, 255).astype(np.uint8)
            chk = self._ocr_read(u8).strip().lower()
            if not chk or chk[0] != w_low[0]:
                return None
        return res

    @staticmethod
    def _cand_rank_key(cand: tuple[float, float, RenderedGlyph, str], target_txt: str, min_expected_ink: float) -> tuple[int, int, int, int, float, float]:
        score, ink, _g, hyp = cand
        # A blank / near-blank image MUST NEVER outrank a genuinely inked glyph (e.g. single-letter 'm' vs Cyrillic 'м')
        is_blank = 1 if ink < 18.0 else 0
        # An accidental capital start (+0.85) or phantom descender (+0.85) MUST NEVER beat an anatomically clean candidate
        has_anatomy_err = 1 if score >= 0.80 else 0
        t_clean = target_txt.strip()
        h_clean = hyp.strip()
        ed_ci = _edit_distance(h_clean.lower(), t_clean.lower())
        ed_cs = _edit_distance(h_clean, t_clean)
        return (is_blank, has_anatomy_err, ed_ci, ed_cs, round(score, 4), -min(ink, min_expected_ink * 2.0))

    @torch.inference_mode()
    def render_text_strip(
        self,
        text: str,
        max_new_tokens: Optional[int] = None,
        seed: Optional[int] = None,
        is_header: bool = False,
    ) -> RenderedGlyph:
        """
        Synthesize a word or phrase using parallel batched Emuru decoding +
        spelling gate (ed == 0) + blotting penalty + multi-style fallback +
        optional spotless capital/digit/variable safety net.
        """
        txt = text.strip()
        if not txt:
            return RenderedGlyph(np.zeros((64, 12), dtype=np.float32), 45.0)
        if txt in ("—", "–", "-", "−", "=", ",", ".", ";", ":", "!", "?", "[", "]", "|"):
            sym = "—" if txt == "—" else ("-" if txt in ("–", "-", "−") else txt)
            return self.render_symbol_fallback(sym, height=64, rng=random.Random(seed))

        rng = random.Random(seed)

        # 1. Real handwritten header phrase from the glyph bank (header block only)
        if is_header and txt in self._spotless_headers:
            hdr_g = self._sample_spotless_header(txt, rng)
            if hdr_g is not None:
                return hdr_g
        if is_header and " " in txt:
            parts = [self.render_text_strip(w, seed=rng.randint(1, 2**31 - 1), is_header=False) for w in txt.split()]
            return self._stitch_glyphs(parts, gap_lo=16, gap_hi=24, rng=rng)

        # 2. Any token present verbatim in the spotless bank (letters, digits, units such as 'см', short words)
        if txt in self._spotless_glyphs:
            sg = self._sample_spotless_glyph(txt, rng)
            if sg is not None:
                return sg
        if len(txt) == 2 and txt[1] in ".,:;!?":
            if txt[0] in self._spotless_glyphs:
                sg0 = self._sample_spotless_glyph(txt[0], rng)
                if sg0 is not None:
                    p_g = self.render_symbol_fallback(txt[1], height=64, rng=rng)
                    return self._stitch_glyphs([sg0, p_g], gap_lo=0, gap_hi=2, rng=rng)
            elif txt[0].isalpha() and txt[0].isupper():
                # Clean initials such as 'A.' (never emits stray ticks after the period)
                ch_g = self.render_text_strip(txt[0], seed=rng.randint(1, 2**31 - 1), is_header=is_header)
                p_g = self.render_symbol_fallback(txt[1], height=64, rng=rng)
                return self._stitch_glyphs([self._trim_glyph_x(ch_g, pad_l=1, pad_r=1), p_g], gap_lo=0, gap_hi=2, rng=rng)

        # 3. Cleanly handle outer or embedded wrapper punctuation («...», (...)), scarce capitals, lowercase 'э', double consonants, and 'й'/'ё' words
        #    (so each 'й'/'ё' word gets its own verified detached breve/dots without neighbor strokes fooling the check)
        if " " in txt and (
            any(ch in txt for ch in "«»()[]|=")
            or any(w.lstrip("«([|")[:1] in ("Ф", "Х", "Ц", "Ш", "Ю", "Я", "Р", "П", "А", "З", "Ч", "У", "э") for w in txt.split())
            or any(any(dc in w.lower() for dc in ("й", "ё", "бб", "сс", "лл", "пп")) for w in txt.split())
        ):
            parts_g = [self._trim_glyph_x(self.render_text_strip(w, seed=rng.randint(1, 2**31 - 1), is_header=is_header), pad_l=1, pad_r=1) for w in txt.split()]
            return self._stitch_glyphs(parts_g, gap_lo=8, gap_hi=11, rng=rng)
        if any(ch in txt for ch in "«»()[]|"):
            lead, core, trail = "", txt, ""
            while core and core[0] in "«([|":
                lead += core[0]
                core = core[1:]
            while core and (
                core[-1] in "»)]|"
                or (core[-1] in ".,;:!?" and any(c in core[:-1] for c in "»)]|"))
            ):
                trail = core[-1] + trail
                core = core[:-1]
            if (lead or trail) and core:
                seq: list[RenderedGlyph] = []
                for ch in lead:
                    seq.append(self.render_symbol_fallback(ch, height=64, rng=rng))
                seq.append(self.render_text_strip(core, seed=rng.randint(1, 2**31 - 1), is_header=False))
                for ch in trail:
                    seq.append(self.render_symbol_fallback(ch, height=64, rng=rng))
                return self._stitch_glyphs(seq, gap_lo=1, gap_hi=3, rng=rng)

        # Cleanly handle hyphenated end-of-line Russian syllable fragments (e.g. "самостоя-")
        if " " not in txt and len(txt) >= 3 and txt.endswith("-") and txt[:-1].replace("«", "").replace("(", "").isalpha():
            body_g = self.render_text_strip(txt[:-1], seed=rng.randint(1, 2**31 - 1), is_header=False)
            hy_g = self.render_symbol_fallback("-hy", height=64, rng=rng)
            return self._stitch_glyphs([body_g, hy_g], gap_lo=0, gap_hi=2, rng=rng)

        # Lowercase word-initial 'э' ('эти', 'эпизоду', 'эпоха'): Emuru often clips 'э' at the style splice boundary;
        # rendering with a 1-letter dummy prefix ('с <word>') and cropping after the word space yields crisp unclipped 'э'
        if not self.is_stem and " " not in txt and txt.startswith("э") and len(txt) >= 2:
            g_e = self._render_via_prefix(txt, prefix="с", rng=rng)
            if g_e is not None:
                return g_e

        # Rare Russian 'бб' double consonant ('Аббревиатура', 'аббревиатуры', 'суббота', 'хобби'):
        # Emuru's corpus has near-zero 'бб' and collapses 'бб' -> 'б'; split between the two 'б's and stitch at x-height
        if not self.is_stem and " " not in txt and "бб" in txt.lower():
            bb_idx = txt.lower().find("бб")
            left_bb = txt[: bb_idx + 1]
            right_bb = txt[bb_idx + 1 :]
            if left_bb and right_bb:
                g_r = self._trim_glyph_x(self.render_text_strip(right_bb, seed=rng.randint(1, 2**31 - 1), is_header=False), pad_l=0, pad_r=2)
                br_l, _ = self._xheight_x_bounds(g_r)
                if len(left_bb) == 2 and left_bb[0] in self._spotless_glyphs:
                    cap_g = self._sample_spotless_glyph(left_bb[0], rng, word_ctx=txt)
                    g_b = self._render_via_prefix(left_bb[1], prefix="в", rng=rng)
                    if g_b is None:
                        g_b = self._trim_glyph_x(self.render_text_strip(left_bb[1], seed=rng.randint(1, 2**31 - 1), is_header=False), pad_l=0, pad_r=0)
                    if cap_g is not None:
                        cap_t = self._trim_glyph_x(cap_g, pad_l=2, pad_r=1)
                        _, b_r = self._xheight_x_bounds(g_b)
                        gap_bb = max(-10, 1 - ((g_b.w - 1) - b_r) - br_l)
                        g_bb = self._stitch_glyphs([g_b, g_r], gap_lo=gap_bb, gap_hi=gap_bb, rng=rng)
                        g_lo, g_hi = (-3, -1) if left_bb[0] == "А" else (-1, 1)
                        return self._stitch_glyphs([cap_t, g_bb], gap_lo=g_lo, gap_hi=g_hi, rng=rng)
                g_l = self._trim_glyph_x(self.render_text_strip(left_bb, seed=rng.randint(1, 2**31 - 1), is_header=False), pad_l=1, pad_r=0)
                _, ab_r = self._xheight_x_bounds(g_l)
                gap_ab = max(-10, 2 - ((g_l.w - 1) - ab_r) - br_l)
                return self._stitch_glyphs([g_l, g_r], gap_lo=gap_ab, gap_hi=gap_ab, rng=rng)

        # Spotless lowercase Cyrillic mass unit 'кг' (NEVER 'K2')
        if txt in ("кг", "кг.", "кг,") and "к" in self._spotless_glyphs and "г" in self._spotless_glyphs:
            k_g = self._sample_spotless_glyph("к", rng, word_ctx=txt)
            g_g = self._sample_spotless_glyph("г", rng, word_ctx=txt)
            if k_g is not None and g_g is not None:
                seq_kg = [self._trim_glyph_x(k_g, pad_l=1, pad_r=1), self._trim_glyph_x(g_g, pad_l=1, pad_r=1)]
                if len(txt) == 3:
                    seq_kg.append(self.render_symbol_fallback(txt[2], height=64, rng=rng))
                return self._stitch_glyphs(seq_kg, gap_lo=-1, gap_hi=1, rng=rng)

        # Pure numbers & dates (ALL pure numbers routed uniformly through the normalized 0..9 spotless bank with tight kerning):
        is_num_or_date = all(ch in "0123456789.,/:" for ch in txt) and any(ch.isdigit() for ch in txt)
        if is_num_or_date:
            parts = [self._sample_real_glyph(ch, rng) for ch in txt]
            if all(p is not None for p in parts):
                # Tight real handwritten digit kerning (-2..0px after zero-pad trim) so 15 / 37,5 / 60 / 64 / 06/12/26 NEVER gap
                trimmed_p = [self._trim_glyph_x(p, pad_l=0, pad_r=0) for p in parts if p is not None]
                return self._stitch_glyphs(trimmed_p, gap_lo=-1, gap_hi=1, rng=rng)

        # Clean 2-3 letter uppercase STEM tokens whose letters are ALL in spotless bank (AB, ABC, SO, HO, CO, MO, AD, etc.)
        if self.is_stem and 2 <= len(txt) <= 3 and txt.isalpha() and txt.isupper() and all(ch in self._spotless_glyphs for ch in txt):
            sp_parts = [self._sample_spotless_glyph(ch, rng, word_ctx=txt) for ch in txt]
            if all(p is not None for p in sp_parts):
                trimmed_s = [self._trim_glyph_x(p, pad_l=1, pad_r=1) for p in sp_parts if p is not None]
                return self._stitch_glyphs(trimmed_s, gap_lo=0, gap_hi=2, rng=rng)
        # Clean mixed-case chemistry tokens whose letters are all in spotless bank (e.g. 'HCl', 'Cl', 'Al')
        if self.is_stem and txt in ("HCl", "Cl", "Al") and all(ch in self._spotless_glyphs for ch in txt):
            sp_ch = [self._sample_spotless_glyph(ch, rng, word_ctx=txt) for ch in txt]
            if all(p is not None for p in sp_ch):
                trimmed_ch = [self._trim_glyph_x(p, pad_l=1, pad_r=1) for p in sp_ch if p is not None]
                return self._stitch_glyphs(trimmed_ch, gap_lo=0, gap_hi=2, rng=rng)
        # Clean zinc chemistry tokens ('Zn', 'ZnCl'): stitch organic crisp 'Z' + arched 'n' (+ spotless 'C','l') so Zn NEVER breaks or reads 'Zu'
        if self.is_stem and txt in ("Zn", "ZnCl"):
            z_g = self.render_symbol_fallback("Z", height=64, rng=rng)
            n_g = self.render_text_strip("n", seed=rng.randint(1, 2**31 - 1), is_header=False)
            seq_zn = [self._trim_glyph_x(z_g, pad_l=1, pad_r=1), self._trim_glyph_x(n_g, pad_l=1, pad_r=1)]
            if txt == "ZnCl" and "C" in self._spotless_glyphs and "l" in self._spotless_glyphs:
                c_g = self._sample_spotless_glyph("C", rng, word_ctx=txt)
                l_g = self._sample_spotless_glyph("l", rng, word_ctx=txt)
                if c_g is not None and l_g is not None:
                    seq_zn.extend([self._trim_glyph_x(c_g, pad_l=1, pad_r=1), self._trim_glyph_x(l_g, pad_l=1, pad_r=1)])
            return self._stitch_glyphs(seq_zn, gap_lo=0, gap_hi=2, rng=rng)

        # Fast path for blot-prone Cyrillic capitals (Ф, Х, Р, Г, П, З) when the bank has them: spotless capital + generated tail
        if (
            " " not in txt
            and (len(txt) >= 3 or (txt[0] == "П" and len(txt) == 2))
            and txt[0] in ("Ф", "Х", "Р", "Г", "П", "З")
            and txt[0] in self._spotless_glyphs
        ):
            cap_g = self._sample_spotless_glyph(txt[0], rng, word_ctx=txt)
            if cap_g is not None:
                raw_tail = txt[1:]
                # If tail starts with rare word-initial 'ё' (e.g. 'Фёдора' -> 'ёдора'), generate open cursive 'е'
                # ('едора') so Emuru never turns 'ё' into 'о' with a merged bar, then add two crisp organic 'ё' dots
                add_leading_yo_dots = raw_tail.startswith("ё")
                gen_tail_txt = ("е" + raw_tail[1:]) if add_leading_yo_dots else raw_tail
                tail_g = self.render_text_strip(gen_tail_txt, seed=rng.randint(1, 2**31 - 1), is_header=False)
                cap_t = self._trim_glyph_x(cap_g, pad_l=2, pad_r=1)
                tail_t = self._trim_glyph_x(tail_g, pad_l=1, pad_r=2)
                if add_leading_yo_dots:
                    a_yo = tail_t.alpha.copy()
                    ch_y, y_top_y, _ = self._measure_core_h(a_yo)
                    xs_y = np.where(a_yo.max(axis=0) > 0.20)[0]
                    if ch_y >= 5.0 and xs_y.size >= 8:
                        # Center two crisp organic ballpoint dots above the first cursive 'е'
                        x_e = int(xs_y[0]) + min(11, max(6, int(round(ch_y * 0.48))))
                        y_d = max(4, int(round(y_top_y - max(4.5, ch_y * 0.30))))
                        dot_sp = rng.uniform(3.2, 4.2)
                        for dx_d in (-dot_sp * 0.5, dot_sp * 0.5):
                            cx_d = int(round(x_e + dx_d + rng.uniform(-0.4, 0.4)))
                            cy_d = int(round(y_d + rng.uniform(-0.6, 0.6)))
                            if 2 <= cx_d < a_yo.shape[1] - 2 and 2 <= cy_d < a_yo.shape[0] - 2:
                                cv2.circle(a_yo, (cx_d, cy_d), 1, float(rng.uniform(0.88, 0.96)), -1, lineType=cv2.LINE_AA)
                                a_yo[cy_d, cx_d] = max(float(a_yo[cy_d, cx_d]), 0.94)
                        tail_t = RenderedGlyph(np.clip(a_yo, 0.0, 1.0), tail_t.baseline_y, is_2d_math=tail_t.is_2d_math)
                if txt[0] in ("Г", "П", "Р"):
                    # Exact x-height body-to-body spacing: ignores overhanging top roofs (Г/П/Р) AND left-slanting descenders (р/у/д)
                    _, cap_leg_r = self._xheight_x_bounds(cap_t)
                    tail_body_l, _ = self._xheight_x_bounds(tail_t)
                    cap_overhang = (cap_t.w - 1) - cap_leg_r
                    if txt[0] == "Г":
                        desired_gap = rng.randint(1, 3)
                    elif txt[0] == "П":
                        desired_gap = rng.randint(0, 2) if txt[1:2].lower() in "реоауия" else rng.randint(1, 3)
                    else:  # 'Р'
                        desired_gap = rng.randint(-1, 1) if txt[1:2].lower() in "реоауия" else rng.randint(0, 2)
                    gap_px = desired_gap - cap_overhang - tail_body_l
                    # Safety clamp so tail body never collides across cap's stem
                    min_gap = max(8, cap_leg_r - tail_body_l - 2) - cap_t.w
                    gap_px = max(min_gap, gap_px)
                    return self._stitch_and_bridge_cap(cap_t, tail_t, gap=gap_px, rng=rng, bridge=(txt[0] == "Р"))
                elif txt[0] == "Ф":
                    # Clean snug cursive join right next to 'Ф's right oval (now with zero edge-smear ghost)
                    g_lo, g_hi = (-3, -1)
                elif txt[0] == "З":
                    g_lo, g_hi = (-2, 0)
                else:
                    g_lo, g_hi = (-1, 1)
                return self._stitch_glyphs([cap_t, tail_t], gap_lo=g_lo, gap_hi=g_hi, rng=rng)

        if max_new_tokens is None:
            if len(txt) <= 2:
                max_new_tokens = 22
            elif len(txt) <= 5:
                max_new_tokens = 36
            else:
                max_new_tokens = max(40, min(200, int(len(txt) * 4.5 + 26)))

        min_expected_ink = max(24.0, len(txt.replace(" ", "")) * 14.0)
        # Track repeated words/headings and actively prevent cloning via unused style rotation + step noise + visual similarity gate
        first_w_key = txt.split()[0].lower().rstrip(".,:;!?")
        occ = self._seen_counts.get(first_w_key, 0)
        self._seen_counts[first_w_key] = occ + 1

        if occ == 0 or len(txt) <= 2 or self.is_stem:
            jitters = [
                rng.uniform(0.014, 0.024),
                rng.uniform(0.024, 0.036),
                rng.uniform(0.036, 0.050),
                rng.uniform(0.007, 0.014),
                0.0,
            ]
            step_noises = [0.0, 0.0, 0.0, 0.0, 0.0]
        else:
            jitters = [
                rng.uniform(0.028, 0.046),
                rng.uniform(0.046, 0.072),
                rng.uniform(0.072, 0.105),
                rng.uniform(0.018, 0.030),
                0.0,
            ]
            step_noises = [0.026, 0.044, 0.062, 0.016, 0.0]

        base_styles = [-1] + list(range(len(self._alt_styles)))
        used_s = self._used_styles.get(first_w_key, set())
        unused_s = [s for s in base_styles if s not in used_s]
        already_s = [s for s in base_styles if s in used_s]
        # The first five pool entries form the "primary" group (closest to the writer's everyday hand).
        primary = (-1, 0, 1, 2, 3)
        if occ == 0 and len(unused_s) > 4:
            # Vary the opening style across the primary group so prose breathes naturally
            primary_pool = [s for s in primary if s in unused_s]
            if primary_pool:
                pick0 = rng.choice(primary_pool)
                unused_s = [pick0] + [s for s in unused_s if s != pick0]
        elif occ > 0 and len(unused_s) > 1:
            # Repeated words: shuffle the unused styles for a distinct natural entry stroke
            rng.shuffle(unused_s)
        style_order = unused_s + already_s
        # Lowercase 'э' words: unused primary styles first and gentle step noise so repeats never clone
        if txt.lstrip()[:1] == "э":
            prim_all = [s for s in primary if s in style_order]
            prim_unused = [s for s in prim_all if s not in used_s]
            prim_used = [s for s in prim_all if s in used_s]
            rng.shuffle(prim_unused)
            rng.shuffle(prim_used)
            others = [s for s in style_order if s not in prim_all]
            style_order = prim_unused + prim_used + others
            if occ > 0:
                step_noises = [0.0, 0.0, 0.008, 0.014, 0.0]

        t0_lo = txt.lstrip()[:1].lower()
        if t0_lo and self._alt_styles:
            if self.style_text.lower().endswith("го") and t0_lo == "г":
                # Never splice a word starting with 'г' right after a style ending in 'го' (the splice swallows the 'г')
                style_order = [s for s in style_order if s != -1] + [-1]

        best_cand: Optional[tuple[float, float, RenderedGlyph, str]] = None
        best_s_idx = style_order[0]
        best_ed_ci, best_ed_cs = 99, 99
        max_styles = 5 if occ > 0 else 4
        for s_idx in style_order[:max_styles]:
            raw_cands = self._generate_batch(txt, jitters, max_new_tokens, rng, style_idx=s_idx, step_noises=step_noises)
            cands = []
            sims = []
            for sc_c, ink_c, g_c, hyp_c in raw_cands:
                sim_prev = self._max_clone_sim(first_w_key, g_c) if (occ > 0 and len(first_w_key) >= 4) else 0.0
                if sim_prev > 0.44:
                    # Strong IoU anti-cloning penalty (keeps repeated words genuinely distinct, still below +0.85 anatomy guard)
                    sc_c += min(0.50, (sim_prev - 0.44) * 3.2)
                cands.append((sc_c, ink_c, g_c, hyp_c))
                sims.append(sim_prev)
            # Among all spotless ed==0 non-clone candidates (score <= 0.09 & IoU <= 0.46), pick a NON-ZERO jitter variant
            # (preferring the most visually distinct realizations whenever the word repeats)
            clean_idxs = [
                i
                for i in range(len(cands))
                if jitters[i] > 0.0
                and _edit_distance(cands[i][3].lower().strip(), txt.lower().strip()) == 0
                and _edit_distance(cands[i][3].strip(), txt.strip()) == 0
                and cands[i][0] <= 0.09
                and sims[i] <= 0.46
            ]
            if clean_idxs:
                if occ > 0 and len(clean_idxs) > 1:
                    clean_idxs.sort(key=lambda idx: sims[idx])
                    top = cands[rng.choice(clean_idxs[:2])]
                else:
                    top = cands[rng.choice(clean_idxs)]
            else:
                cands.sort(key=lambda r: self._cand_rank_key(r, txt, min_expected_ink))
                top = cands[0]
            if best_cand is None or self._cand_rank_key(top, txt, min_expected_ink) < self._cand_rank_key(best_cand, txt, min_expected_ink):
                best_cand = top
                best_s_idx = s_idx
                best_ed_ci = _edit_distance(best_cand[3].lower().strip(), txt.lower().strip())
                best_ed_cs = _edit_distance(best_cand[3].strip(), txt.strip())
            if best_ed_ci == 0 and best_ed_cs == 0 and best_cand[0] <= 0.09:
                break

        assert best_cand is not None
        self._used_styles.setdefault(first_w_key, set()).add(best_s_idx)
        best_cer, best_ink, best_glyph, best_hyp = best_cand

        # If a multi-word chunk STILL has ANY letter/case error (ed >= 1) or severe artifact (> 0.32), bisect cleanly
        # Never discard a 100% ed==0 continuous phrase (e.g. 'включает в себя') over mild blot/edge scores
        words = txt.split()
        if (best_ed_ci >= 1 or best_ed_cs >= 1 or best_cer > 0.32) and len(words) >= 2:
            mid = len(words) // 2
            left_s = " ".join(words[:mid])
            right_s = " ".join(words[mid:])
            g_l = self.render_text_strip(left_s, seed=rng.randint(1, 2**31 - 1), is_header=is_header)
            g_r = self.render_text_strip(right_s, seed=rng.randint(1, 2**31 - 1), is_header=is_header)
            return self._stitch_glyphs([g_l, g_r], gap_lo=13, gap_hi=19, rng=rng)

        # For a single word that STILL has ed >= 1 or artifact, try one fresh diverse batch on the fallback style
        if (best_ed_ci >= 1 or best_ed_cs >= 1 or best_cer > 0.14) and len(txt) >= 3 and not is_num_or_date:
            retry_style = style_order[-1] if len(style_order) > 1 else style_order[0]
            extra = self._generate_batch(txt, [0.004, 0.011, 0.019, 0.029, 0.042], max_new_tokens, rng, style_idx=retry_style)
            extra.sort(key=lambda r: self._cand_rank_key(r, txt, min_expected_ink))
            if self._cand_rank_key(extra[0], txt, min_expected_ink) < self._cand_rank_key((best_cer, best_ink, best_glyph, best_hyp), txt, min_expected_ink):
                best_cer, best_ink, best_glyph, best_hyp = extra[0]
                best_ed_ci = _edit_distance(best_hyp.lower().strip(), txt.lower().strip())
                best_ed_cs = _edit_distance(best_hyp.strip(), txt.strip())

        # Safety net for collapsed Russian double consonants (e.g. 'восстановит' -> 'востановит'):
        # If native rendering still dropped one of the doubled letters, split cleanly between them and stitch
        if not self.is_stem and " " not in txt and len(txt) >= 5:
            tl_chk = txt.lower()
            hl_chk = best_hyp.lower()
            for dbl in ("сс", "лл", "пп", "мм", "нн", "тт", "кк", "рр"):
                if dbl in tl_chk and dbl not in hl_chk:
                    d_idx = tl_chk.find(dbl)
                    left_d = txt[: d_idx + 1]
                    right_d = txt[d_idx + 1 :]
                    if len(left_d) >= 2 and len(right_d) >= 2:
                        g_dl = self._trim_glyph_x(self.render_text_strip(left_d, seed=rng.randint(1, 2**31 - 1), is_header=False), pad_l=1, pad_r=0)
                        g_dr = self._trim_glyph_x(self.render_text_strip(right_d, seed=rng.randint(1, 2**31 - 1), is_header=False), pad_l=0, pad_r=1)
                        return self._stitch_glyphs([g_dl, g_dr], gap_lo=-2, gap_hi=0, rng=rng)
                    break

        # Standalone 1-letter capital 'У' (e.g. 'У Пушкина') -> use spotless real handwritten 'У' directly
        if txt == "У" and "У" in self._spotless_glyphs:
            ug = self._sample_spotless_glyph("У", rng, word_ctx=txt)
            if ug is not None:
                return self._trim_glyph_x(ug, pad_l=2, pad_r=2)

        # Spotless capital safety net for letters that skip the unconditional fast path above:
        if " " not in txt and (len(txt) >= 3 or (txt[0] == "У" and len(txt) == 2)) and txt[0] in self._spotless_glyphs:
            hyp_first = next((c for c in best_hyp if c.isalnum()), "")
            first_bad = (not hyp_first) or (hyp_first.lower() != txt[0].lower())
            # For capital 'Ч' and 'У', also verify with independent TrOCR so a droopy/mangled capital gets rescued
            if txt[0] in ("Ч", "У") and not first_bad and self._trocr_applies(txt):
                u8_chk = np.clip((1.0 - best_glyph.alpha) * 255.0, 0, 255).astype(np.uint8)
                tr_p = self._trocr_read_batch([u8_chk], max_chars=len(txt))[0]
                tr_first = next((c for c in tr_p if c.isalnum()), "")
                if not tr_first or tr_first.lower() != txt[0].lower() or (txt[0] == "У" and tr_first.islower()):
                    first_bad = True
            left_blot = False
            if txt[0] in ("А", "Д") and best_glyph.w >= 18 and best_glyph.h >= 12:
                left_blot = float(cv2.blur(best_glyph.alpha[:, : min(34, best_glyph.w)], (9, 9)).max()) > 0.74
            should_fix = (
                (txt[0] in ("Ц", "Ш", "Ю", "Я", "Ч", "У") and (first_bad or best_ed_ci >= 1 or best_ed_cs >= 1 or best_cer >= 0.80))
                or (txt[0] in ("А", "Д") and (first_bad or left_blot or best_ed_ci >= 1))
            )
            if should_fix:
                cap_g = self._sample_spotless_glyph(txt[0], rng, word_ctx=txt)
                if cap_g is not None:
                    tail_g = self.render_text_strip(txt[1:], seed=rng.randint(1, 2**31 - 1), is_header=False)
                    cap_t = self._trim_glyph_x(cap_g, pad_l=2, pad_r=1)
                    tail_t = self._trim_glyph_x(tail_g, pad_l=1, pad_r=2)
                    g_lo, g_hi = (-3, -1) if txt[0] == "А" else (-1, 1)
                    return self._stitch_glyphs([cap_t, tail_t], gap_lo=g_lo, gap_hi=g_hi, rng=rng)

        # Two-letter uppercase chemical/math pair (e.g. "SO", "CO", "NO", "FO") fallback if Emuru dropped a letter
        if len(txt) == 2 and txt.isalpha() and txt.isupper() and best_cer > 0.18:
            p0 = self.render_text_strip(txt[0], seed=rng.randint(1, 2**31 - 1))
            p1 = self.render_text_strip(txt[1], seed=rng.randint(1, 2**31 - 1))
            return self._stitch_glyphs([p0, p1], gap_lo=1, gap_hi=3, rng=rng)

        # Spotless border-clean safety net for pure numbers/dates (especially '7' with crisp crossbar) and short atoms
        digits_exact = ("".join(c for c in best_hyp if c.isdigit()) == "".join(c for c in txt if c.isdigit()))
        norm_exact = best_hyp.replace(" ", "") == txt.replace(" ", "")
        has_seven = "7" in txt
        is_short_atom = len(txt) <= 4 and (best_ink < max(30.0, min_expected_ink * 0.55) or best_cer > 0.28)
        if is_num_or_date and (not digits_exact or not norm_exact or best_cer > 0.14 or has_seven):
            if len(txt) == 1:
                fb = self._sample_real_glyph(txt, rng)
                if fb is not None:
                    return fb
            parts = [self._sample_real_glyph(ch, rng) for ch in txt]
            if all(p is not None for p in parts):
                return self._stitch_glyphs([p for p in parts if p is not None], gap_lo=2, gap_hi=4, rng=rng)
        elif is_short_atom:
            fb = self._sample_real_glyph(txt, rng)
            if fb is not None:
                return fb

        if not self.is_stem and not is_num_or_date and len(txt) >= 3 and any("\u0400" <= c <= "\u04ff" for c in txt):
            best_glyph = self._apply_living_hand_variation(best_glyph, rng, strong=(occ > 0))
        if len(first_w_key) >= 4:
            self._prev_thumbs.setdefault(first_w_key, []).append(self._glyph_thumb(best_glyph))
        return best_glyph

    def _collapse_wide_gaps(self, crop: np.ndarray, max_gap: int = 24, rng: Optional[random.Random] = None) -> np.ndarray:
        """Eliminate unnatural hesitation gaps (> max_gap empty columns) inside generated multi-word strips."""
        r = rng or random.Random()
        col_has_ink = crop.max(axis=0) > 0.14
        w = crop.shape[1]
        if w < max_gap + 10:
            return crop
        parts: list[np.ndarray] = []
        i = 0
        while i < w:
            if col_has_ink[i]:
                j = i
                while j < w and col_has_ink[j]:
                    j += 1
                parts.append(crop[:, i:j])
                i = j
            else:
                j = i
                while j < w and not col_has_ink[j]:
                    j += 1
                gap_len = j - i
                if gap_len > max_gap and parts and j < w:
                    keep = r.randint(9, 12)
                    parts.append(np.zeros((crop.shape[0], keep), dtype=np.float32))
                else:
                    parts.append(crop[:, i:j])
                i = j
        return np.concatenate(parts, axis=1) if parts else crop

    def _to_glyph(
        self,
        gray_u8: np.ndarray,
        text: str,
        rng: Optional[random.Random] = None,
        strip_left_ghost: bool = True,
    ) -> RenderedGlyph:
        ink = np.clip((255.0 - gray_u8.astype(np.float32)) / 255.0, 0.0, 1.0)
        if strip_left_ghost and not self.is_stem:
            # Crisp thin gel-pen extraction for Russian VAE outputs: opens tight cursive loops (ф, в, а, е, о, р)
            blur = cv2.GaussianBlur(ink, (0, 0), sigmaX=1.25)
            sharp = np.clip(ink + 0.78 * (ink - blur), 0.0, 1.0)
            ink = np.clip((sharp - 0.23) / 0.69, 0.0, 1.0)
            ink = np.clip(ink ** 1.10, 0.0, 1.0)
            ink = np.where(ink < 0.04, 0.0, ink)
        elif strip_left_ghost:
            # Gentle crisp curve + strong midtone lift for thin STEM math VAE outputs (makes faint 'A' in AB / ∠A dark black)
            blur = cv2.GaussianBlur(ink, (0, 0), sigmaX=1.05)
            sharp = np.clip(ink + 0.35 * (ink - blur), 0.0, 1.0)
            ink = np.clip((sharp - 0.10) / 0.70, 0.0, 1.0)
            ink = np.clip(ink ** 0.72, 0.0, 1.0)
            ink = np.where(ink < 0.04, 0.0, ink)
        else:
            # Clean real/spotless scan crops: gentle unsharp keeps matching gel-pen thickness without breaking hairlines
            blur = cv2.GaussianBlur(ink, (0, 0), sigmaX=1.10)
            sharp = np.clip(ink + 0.35 * (ink - blur), 0.0, 1.0)
            ink = np.clip((sharp - 0.16) / 0.74, 0.0, 1.0)
            ink = np.clip(ink ** 1.02, 0.0, 1.0)
            ink = np.where(ink < 0.04, 0.0, ink)

        # Connected-component cleanup:
        # 1) Remove tiny isolated decoder specks far from letters
        # 2) Remove stray floating upper-zone dots (y < 24) when text has no ё/й/i/j/°/?/!/quotes
        # 3) Optionally strip thin isolated left-edge splice ghost bars (e.g. '(туман', '|тяжесть')
        has_upper_marks = any(ch in text for ch in "ёЁйЙij°?!:;\"'«»")
        bin_m = (ink > 0.16).astype(np.uint8)
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
        if n_cc > 1:
            big_mask = np.zeros_like(bin_m)
            for cid in range(1, n_cc):
                if stats[cid, cv2.CC_STAT_AREA] >= 8:
                    big_mask[labels == cid] = 1
            near_letter = cv2.dilate(big_mask, np.ones((17, 17), np.uint8), iterations=1)
            for cid in range(1, n_cc):
                area = int(stats[cid, cv2.CC_STAT_AREA])
                cw = int(stats[cid, cv2.CC_STAT_WIDTH])
                ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
                cy = int(stats[cid, cv2.CC_STAT_TOP])
                if area <= 6 and max(cw, ch) <= 4:
                    if (near_letter[labels == cid] == 0).all():
                        ink[labels == cid] = 0.0
                    elif not has_upper_marks and (cy + ch) <= 24:
                        ink[labels == cid] = 0.0
                elif not has_upper_marks and area <= 36 and max(cw, ch) <= 12 and (cy + ch) <= 23:
                    # Erase stray floating dots/ticks above letters & capital 'З' when text has no ё/й/i/j/quotes
                    ink[labels == cid] = 0.0

            # Erase hallucinated trailing dot/period at the right end ONLY on the baseline (ry0 >= 30) and NEVER on 'й'/'ё' breves
            t_rtrim = text.rstrip()
            if strip_left_ghost and t_rtrim and t_rtrim[-1] not in ".,:;!?\"'»)]йЙёЁ" and not any(c in t_rtrim for c in "ij"):
                bin_r = (ink > 0.10).astype(np.uint8)
                n_cr, lbl_r, st_r, _ = cv2.connectedComponentsWithStats(bin_r, connectivity=8)
                if n_cr > 2:
                    max_xr = max(int(st_r[c, cv2.CC_STAT_LEFT] + st_r[c, cv2.CC_STAT_WIDTH]) for c in range(1, n_cr))
                    for c in range(1, n_cr):
                        rx0 = int(st_r[c, cv2.CC_STAT_LEFT])
                        ry0 = int(st_r[c, cv2.CC_STAT_TOP])
                        rw = int(st_r[c, cv2.CC_STAT_WIDTH])
                        rh = int(st_r[c, cv2.CC_STAT_HEIGHT])
                        r_area = int(st_r[c, cv2.CC_STAT_AREA])
                        if rx0 + rw >= max_xr - 3 and ry0 >= 30 and max(rw, rh) <= 13 and r_area <= 55 and rx0 >= 12:
                            m_r = cv2.dilate((lbl_r == c).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
                            ink[m_r > 0] = 0.0

            # Strip disconnected stray left-edge ticks/dots (stray dots and hooks before the first letter)
            first_ch = text.lstrip()[:1]
            if strip_left_ghost and len(text.strip()) >= 1 and first_ch not in ("1", "I", "l", "(", "[", "|", "!", "«", "„", ",", ".", ":", ";", "э", "Э"):
                bin_l = (ink > 0.08).astype(np.uint8)
                n_c2, lbl2, st2, _ = cv2.connectedComponentsWithStats(bin_l, connectivity=8)
                if n_c2 > 2:
                    min_x_all = min(int(st2[c, cv2.CC_STAT_LEFT]) for c in range(1, n_c2))
                    max_x_all = max(int(st2[c, cv2.CC_STAT_LEFT] + st2[c, cv2.CC_STAT_WIDTH]) for c in range(1, n_c2))
                    for c in range(1, n_c2):
                        cx0 = int(st2[c, cv2.CC_STAT_LEFT])
                        cw = int(st2[c, cv2.CC_STAT_WIDTH])
                        ch = int(st2[c, cv2.CC_STAT_HEIGHT])
                        c_area = int(st2[c, cv2.CC_STAT_AREA])
                        is_left_tick = (cx0 <= min_x_all + 8 and cw <= 12 and ch <= 36 and c_area <= 85 and (max_x_all - (cx0 + cw)) >= 12)
                        is_left_speck = (cx0 <= min_x_all + 18 and max(cw, ch) <= 14 and c_area <= 55 and (max_x_all - (cx0 + cw)) >= 14)
                        if is_left_tick or is_left_speck:
                            m_c = cv2.dilate((lbl2 == c).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
                            ink[m_c > 0] = 0.0

                col_any = (ink > 0.16).any(axis=0)
                xs_all = np.where(col_any)[0]
                if xs_all.size >= 8:
                    lx0 = int(xs_all[0])
                    lx1 = lx0
                    while lx1 < ink.shape[1] and col_any[lx1] and (lx1 - lx0) <= 8:
                        lx1 += 1
                    if lx1 - lx0 <= 7 and lx1 + 2 < ink.shape[1]:
                        gap_ok = not col_any[lx1 : min(ink.shape[1], lx1 + 2)].any()
                        area_l = int((ink[:, lx0:lx1] > 0.16).sum())
                        if gap_ok and area_l <= 80 and (xs_all[-1] - lx1) >= 10:
                            ink[:, lx0:lx1] = 0.0

        # Strip hallucinated thin horizontal baseline rule lines & isolated left-edge horizontal dashes (never for actual dashes/equals)
        t_clean_h = text.strip()
        if strip_left_ghost and t_clean_h and not any(c in "—–-−=_" for c in t_clean_h):
            bin_h = (ink > 0.08).astype(np.uint8)
            n_ch, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(bin_h, connectivity=8)
            if n_ch > 2:
                min_xh = min(int(st_h[c, cv2.CC_STAT_LEFT]) for c in range(1, n_ch))
                max_xh = max(int(st_h[c, cv2.CC_STAT_LEFT] + st_h[c, cv2.CC_STAT_WIDTH]) for c in range(1, n_ch))
                first_h = t_clean_h[:1]
                for c in range(1, n_ch):
                    cx0 = int(st_h[c, cv2.CC_STAT_LEFT])
                    cy0 = int(st_h[c, cv2.CC_STAT_TOP])
                    cw = int(st_h[c, cv2.CC_STAT_WIDTH])
                    ch = int(st_h[c, cv2.CC_STAT_HEIGHT])
                    is_long_hline = (cy0 >= 22 and ch <= 5 and cw >= 13 and (cw / float(max(1, ch))) >= 3.0)
                    is_left_dash = (
                        first_h not in (",", ".", ":", ";", "«", "„", "(", "[")
                        and cx0 <= min_xh + 6
                        and cy0 >= 20
                        and ch <= 5
                        and cw >= 7
                        and (cw / float(max(1, ch))) >= 2.0
                        and (max_xh - (cx0 + cw)) >= 14
                    )
                    if is_long_hline or is_left_dash:
                        m_h = cv2.dilate((lbl_h == c).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
                        ink[m_h > 0] = 0.0

            # Even if a thin horizontal rule line touches a letter, erase any contiguous >=12px run of flat baseline-band columns
            h_i, w_i = ink.shape
            run_s = -1
            run_y0, run_y1 = h_i, 0
            for x in range(w_i + 1):
                is_thin = False
                if x < w_i:
                    ys_x = np.where(ink[:, x] > 0.10)[0]
                    if ys_x.size > 0 and (int(ys_x[-1]) - int(ys_x[0])) <= 4 and int(ys_x[0]) >= 26:
                        is_thin = True
                if is_thin:
                    if run_s == -1:
                        run_s = x
                        run_y0, run_y1 = int(ys_x[0]), int(ys_x[-1])
                    else:
                        run_y0 = min(run_y0, int(ys_x[0]))
                        run_y1 = max(run_y1, int(ys_x[-1]))
                else:
                    if run_s != -1 and (x - run_s) >= 12 and (run_y1 - run_y0) <= 6:
                        ink[max(0, run_y0 - 1) : min(h_i, run_y1 + 2), run_s:x] = 0.0
                    run_s = -1

        col_max = ink.max(axis=0)
        xs = np.where(col_max > 0.14)[0]
        if xs.size < 2:
            return RenderedGlyph(np.zeros((64, max(12, len(text) * 16)), dtype=np.float32), 45.0)

        x0 = max(0, int(xs[0]) - 1)
        x1 = min(ink.shape[1], int(xs[-1]) + 2)
        crop = ink[:, x0:x1]
        crop = self._collapse_wide_gaps(crop, max_gap=11, rng=rng)

        # Robust full-range x-height normalization for Russian prose AND uniform height for STEM tokens
        has_cyr = any("\u0400" <= c <= "\u04ff" for c in text)
        t_strip_n = text.strip()
        if has_cyr and strip_left_ghost and not self.is_stem:
            ys_c = np.where((crop > 0.18).any(axis=1))[0]
            core_h, _, _ = self._measure_core_h(crop)
            if ys_c.size >= 4 and core_h >= 4.0:
                sc_norm = 1.0
                if len(t_strip_n) >= 4:
                    target_core = 17.4
                    if 5.0 <= core_h <= 42.0 and abs(core_h - target_core) > 0.6:
                        sc_norm = float(np.clip(target_core / core_h, 0.55, 1.50))
                elif 1 <= len(t_strip_n) <= 3 and t_strip_n.isalpha() and t_strip_n.islower():
                    target_short = 15.0 if len(t_strip_n) == 1 else 16.4
                    if 5.0 <= core_h <= 38.0 and abs(core_h - target_short) > 1.0:
                        sc_norm = float(np.clip(target_short / core_h, 0.60, 1.35))
                if abs(sc_norm - 1.0) > 1e-2:
                    sub = crop[max(0, int(ys_c[0]) - 2) : min(crop.shape[0], int(ys_c[-1]) + 3), :]
                    nh = max(14, int(round(sub.shape[0] * sc_norm)))
                    nw = max(8, int(round(sub.shape[1] * sc_norm)))
                    interp = cv2.INTER_AREA if sc_norm < 1.0 else cv2.INTER_CUBIC
                    rs = np.clip(cv2.resize(sub, (nw, nh), interpolation=interp), 0.0, 1.0)
                    out_h = max(64, nh + 10)
                    top = (out_h - nh) // 2
                    out_c = np.zeros((out_h, nw), dtype=np.float32)
                    out_c[top : top + nh, :] = rs
                    crop = out_c
        elif strip_left_ghost and self.is_stem and 2 <= len(t_strip_n) <= 5 and any(c.isupper() for c in t_strip_n) and t_strip_n.isalpha():
            # Uniform capital height for chemistry/geometry tokens (Zn vs ZnCl, HCl, AB) so no formula is 1.5x bigger
            ys_s = np.where((crop > 0.18).any(axis=1))[0]
            if ys_s.size >= 4:
                span_s = float(ys_s[-1] - ys_s[0] + 1)
                target_stem_h = 33.5
                if 16.0 <= span_s <= 54.0 and abs(span_s - target_stem_h) > 3.5:
                    sc_s = float(np.clip(target_stem_h / span_s, 0.74, 1.24))
                    sub = crop[max(0, int(ys_s[0]) - 2) : min(crop.shape[0], int(ys_s[-1]) + 3), :]
                    nh = max(16, int(round(sub.shape[0] * sc_s)))
                    nw = max(10, int(round(sub.shape[1] * sc_s)))
                    interp = cv2.INTER_AREA if sc_s < 1.0 else cv2.INTER_CUBIC
                    rs = np.clip(cv2.resize(sub, (nw, nh), interpolation=interp), 0.0, 1.0)
                    out_h = max(64, nh + 10)
                    top = (out_h - nh) // 2
                    out_c = np.zeros((out_h, nw), dtype=np.float32)
                    out_c[top : top + nh, :] = rs
                    crop = out_c

        # Rock-steady baseline computation:
        # 1) Digits, non-descender units, and single capitals -> exact bottom ink foot (stops Ф/Г/Р/F dropping below the line)
        # 2) Russian cursive prose -> lower edge of the dense lowercase x-height core (stops words jumping up/down)
        t_strip = text.strip()
        ys_foot = np.where((crop > 0.20).any(axis=1))[0]
        if ys_foot.size >= 2 and (
            (len(t_strip) == 1 and (t_strip.isdigit() or t_strip in ("м", "с", "г", "а", "a", "и", "в", "к", "о", "н", "е", "n")))
            or t_strip in ("см", "кг")
        ):
            base_y = float(ys_foot[-1]) - 1.0
        elif ys_foot.size >= 2 and len(t_strip) == 1 and t_strip in ("Х", "Ш", "Ю", "Я", "Р", "Г", "П", "А", "И", "Н", "Ч", "У", "З", "К", "С", "A", "B", "C", "F", "D", "H", "M", "O", "S", "Z", "l"):
            base_y = float(ys_foot[-1]) - 1.5
        elif ys_foot.size >= 2 and t_strip == "Ф":
            base_y = float(ys_foot[-1]) - 6.0
        elif ys_foot.size >= 2 and t_strip in ("Ц", "Д"):
            base_y = float(ys_foot[-1]) - 7.5
        else:
            row_den2 = (crop > 0.18).sum(axis=1)
            core_ys2 = np.where(row_den2 > max(2, row_den2.max() * 0.36))[0]
            if has_cyr and len(t_strip) >= 3 and core_ys2.size >= 3:
                base_y = float(core_ys2[-1]) + 1.6
                base_y = max(crop.shape[0] * 0.45, min(crop.shape[0] * 0.88, base_y))
            else:
                row_mass = crop.sum(axis=1)
                tot = float(row_mass.sum())
                if tot > 1e-3:
                    cdf = np.cumsum(row_mass) / tot
                    base_y = float(np.searchsorted(cdf, 0.76))
                    base_y = max(crop.shape[0] * 0.45, min(crop.shape[0] * 0.88, base_y))
                else:
                    base_y = crop.shape[0] * 0.70
        return RenderedGlyph(crop, base_y)

    def render_words_batch(
        self,
        words: list[str],
        seed: Optional[int] = None,
        is_header: bool = False,
    ) -> list[RenderedGlyph]:
        rng = random.Random(seed)
        return [self.render_text_strip(w, seed=rng.randint(1, 2**31 - 1), is_header=is_header) for w in words]

    def render_symbol_fallback(self, sym: str, height: int = 64, rng: Optional[random.Random] = None) -> RenderedGlyph:
        """Hand-drawn punctuation and math symbols (shared with the draft engine)."""
        return render_hand_symbol(sym, height=height, rng=rng)


SMALL_GPU_GB = 14.0


def is_small_cuda_gpu() -> bool:
    """Return True on CUDA GPUs with less than ``SMALL_GPU_GB`` VRAM."""
    try:
        if not torch.cuda.is_available():
            return False
        return (torch.cuda.get_device_properties(0).total_memory / 1e9) < SMALL_GPU_GB
    except Exception:
        return False


class SmallGpuEngineProxy:
    """Keeps at most one Emuru engine resident in CUDA VRAM across a pair of engines."""

    def __init__(self, engine: EmuruHandwritingEngine, peers: list[EmuruHandwritingEngine], resident: list[Any], device: str) -> None:
        self._engine = engine
        self._peers = peers
        self._resident = resident
        self._device = device

    @property
    def is_stem(self) -> bool:
        return bool(self._engine.is_stem)

    def _activate(self) -> None:
        if self._resident[0] is self._engine:
            return
        for peer in self._peers:
            if peer is not self._engine:
                peer.to_device("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._engine.to_device(self._device)
        self._resident[0] = self._engine

    def reset_page_memory(self) -> None:
        self._engine.reset_page_memory()

    def render_symbol_fallback(self, *args: Any, **kwargs: Any) -> Any:
        return self._engine.render_symbol_fallback(*args, **kwargs)

    def render_text_strip(self, *args: Any, **kwargs: Any) -> Any:
        self._activate()
        return self._engine.render_text_strip(*args, **kwargs)

    def render_words_batch(self, *args: Any, **kwargs: Any) -> Any:
        self._activate()
        return self._engine.render_words_batch(*args, **kwargs)


def wrap_small_gpu_pair(
    prose: EmuruHandwritingEngine,
    math_eng: EmuruHandwritingEngine,
    *,
    resident: Optional[EmuruHandwritingEngine] = None,
    device: str = "cuda",
) -> tuple[SmallGpuEngineProxy, SmallGpuEngineProxy]:
    """Wrap prose and STEM engines so only one occupies CUDA VRAM at a time."""
    peers = [prose, math_eng]
    state: list[Any] = [resident]
    return (
        SmallGpuEngineProxy(prose, peers, state, device),
        SmallGpuEngineProxy(math_eng, peers, state, device),
    )
