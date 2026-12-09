"""Page layout and document generation (CLI entry point ``skripta-generate``).

Turns a UTF-8 text with light markup into multi-page 250 DPI handwritten sheets:

* paragraphs with automatic wrapping, near-edge hyphenation and edge squeezing
* ``# Heading`` lines centred on the page, 4-space / tab paragraph indents
* inline math ``$...$`` laid out in 2D (fractions, roots, scripts, chemistry)
* two-column ``::given / ::find / ::solution / ::end`` blocks
  (aliases ``::dano / ::naiti / ::reshenie``)
* annotation markup (``[u1:...]``, ``[circle:...]``, ``[top:word|label]`` ...)
* an optional handwritten header block (topic, author, date, subtitle, tag)

Ink is equalized to a 0.45 mm ballpoint at 250 DPI, multiply-composited onto
procedural, custom or real scanned paper, passed through a flatbed scanner
simulation and saved as a PDF (plus optional page PNGs).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from PIL import Image

from . import config
from .glyph_renderer import RenderedGlyph, hand_drawn_polyline, paste_alpha, rotate_glyph
from .markup import AnnotatedToken, draw_hand_markup, has_markup, parse_markup
from .math_layout import Node, collect_text_tokens, parse_inline_math, render_math_node, split_math_ast_for_wrapping
from .paper_templates import PageBackground, PaperBook, PaperSpec, get_paper_spec, normalize_paper_kind
from .scanner_compositor import PEN_COLORS_BGR, composite_ink_on_blank, pen_color_bgr, save_pages_as_pdf, simulate_scanner
from .text_utils import detect_language, hyphenate_splits, is_cyrillic_token

ProgressFn = Callable[[dict], None]

BLOCK_START = {"::given", "::dano"}
BLOCK_FIND = {"::find", "::naiti"}
BLOCK_SOLUTION = {"::solution", "::reshenie"}
BLOCK_END = {"::end"}

BLOCK_LABELS = {
    "en": {"given": "Given:", "solution": "Solution:"},
    "ru": {"given": "Дано:", "solution": "Решение:"},
}

MODE_ALIASES = {"rus": "text", "ru": "text", "text": "text", "prose": "text", "stem": "stem", "math": "stem"}


class GenerationCancelled(RuntimeError):
    """Raised when ``cancel_check`` asks to stop."""


@dataclass
class DocumentHeader:
    """Optional handwritten header block shown at the top of the first page."""

    author: str = ""
    topic: str = ""
    subtitle: str = ""
    tag: str = ""
    date: str = ""

    def is_empty(self) -> bool:
        return not any(v.strip() for v in (self.author, self.topic, self.subtitle, self.tag, self.date))

    def rows(self) -> list[tuple[str, str, str]]:
        """Header rows as ``(kind, left, right)``; ``kind`` is ``center`` or ``split``."""
        out: list[tuple[str, str, str]] = []
        if self.topic.strip():
            out.append(("center", self.topic.strip(), ""))
        if self.author.strip() or self.date.strip():
            out.append(("split", self.author.strip(), self.date.strip()))
        if self.subtitle.strip() or self.tag.strip():
            out.append(("split", self.subtitle.strip(), self.tag.strip()))
        return out


@dataclass
class DocumentResult:
    pdf_path: Path
    page_pngs: list[Path] = field(default_factory=list)
    page_count: int = 0


def normalize_mode(mode: str) -> str:
    m = MODE_ALIASES.get((mode or "text").strip().lower())
    if m is None:
        raise ValueError(f"Unknown mode {mode!r}; expected 'text' or 'stem'")
    return m


# ---------------------------------------------------------------------------
# Text splitting
# ---------------------------------------------------------------------------


def split_line_items(line: str, phrase_mode: bool = True) -> list[str]:
    """Split a line into renderable units.

    ``$...$`` stays one math unit. Plain text is grouped into 1-3 word phrases
    (<= 21 characters) when ``phrase_mode`` is on, which keeps natural cursive joins
    while still letting lines pack edge to edge; otherwise words are split singly.
    """

    def chunk_words(text_seg: str) -> list[str]:
        words = text_seg.split()
        if not phrase_mode or len(words) <= 1:
            return words
        chunks: list[str] = []
        cur: list[str] = []
        cur_len = 0
        for w in words:
            if w in ("—", "–", "-", "−"):
                if cur:
                    chunks.append(" ".join(cur))
                    cur, cur_len = [], 0
                chunks.append(w)
                continue
            if cur and (cur_len + 1 + len(w) > 21 or len(cur) >= 3):
                chunks.append(" ".join(cur))
                cur, cur_len = [w], len(w)
            else:
                cur.append(w)
                cur_len += (1 if cur_len else 0) + len(w)
            # End a chunk after a colon so a clean word space follows it
            if w.endswith(":"):
                chunks.append(" ".join(cur))
                cur, cur_len = [], 0
        if cur:
            chunks.append(" ".join(cur))
        return chunks

    units: list[str] = []
    pos = 0
    for m in re.finditer(r"\$(.+?)\$", line):
        raw_before = line[pos : m.start()]
        before = raw_before.strip()
        if units and units[-1].startswith("$") and units[-1].endswith("$") and raw_before.startswith((",", ";", ".")) and before in (",", ";", "."):
            units[-1] = units[-1][:-1] + before + "$"
            before = ""
        if before:
            units.extend(chunk_words(before))
        units.append("$" + m.group(1).strip() + "$")
        pos = m.end()
    tail = line[pos:].strip()
    if tail:
        units.extend(chunk_words(tail))
    return units


def _merge_math_tokens(tokens: list[AnnotatedToken]) -> list[AnnotatedToken]:
    """Re-join plain tokens that belong to one ``$...$`` formula on a markup line."""
    out: list[AnnotatedToken] = []
    buf: list[str] = []
    for t in tokens:
        if buf:
            buf.append(t.text)
            if t.text.endswith("$") or t.text.rstrip(".,;:!?").endswith("$"):
                joined = " ".join(buf)
                trail = joined[len(joined.rstrip(".,;:!?")):]
                out.append(AnnotatedToken(text=joined.rstrip(".,;:!?")))
                if trail:
                    out[-1] = AnnotatedToken(text=out[-1].text[:-1] + trail + "$")
                buf = []
            continue
        txt = t.text
        if t.kind is None and txt.startswith("$") and (txt.count("$") % 2 == 1):
            buf = [txt]
            continue
        out.append(t)
    if buf:
        out.extend(AnnotatedToken(text=b) for b in buf)
    return out


def parse_heading(line: str) -> Optional[str]:
    """Return heading text for ``# Heading`` lines, else ``None``."""
    m = re.match(r"^\s*#{1,3}\s+(.+?)\s*$", line)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# Page builder
# ---------------------------------------------------------------------------


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def equalize_ballpoint_250dpi(
    alpha: np.ndarray,
    target_r: float = 1.92,
    r_protect: float = 1.70,
    max_slim_px: float = 1.40,
    valley_carve: float = 0.40,
    edge_mid: float = 0.38,
    edge_steep: float = 6.4,
) -> np.ndarray:
    """Hairline-safe outside-in ballpoint equalizer for upscaled glyph ink.

    * slims bloated strokes from the outside in toward a real 0.45 mm line (~4.2 px)
    * shields thin joins and crossbars using a local max distance transform
    * carves soft grey decoder smudge out of tight junctions
    * finishes with a hairline-aware logistic S-curve and light optical anti-aliasing
    """
    a = alpha.astype(np.float32, copy=True)
    nz = a[a > 0.14]
    if nz.size < 36:
        return a

    p95 = float(np.percentile(nz, 95))
    if 0.25 < p95 < 0.97:
        a = np.clip(a * min(1.85, 0.97 / p95), 0.0, 1.0)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    a_sm = cv2.GaussianBlur(a, (3, 3), sigmaX=0.45)
    bin_m = (a_sm > 0.28).astype(np.uint8)
    if int(bin_m.sum()) < 40:
        return np.where(a < 0.04, 0.0, a).astype(np.float32)
    bin_closed = cv2.morphologyEx(bin_m, cv2.MORPH_CLOSE, k3)
    dt = cv2.distanceTransform(bin_closed, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dt_nz = dt[bin_m > 0]
    if dt_nz.size < 24:
        return np.where(a < 0.04, 0.0, a).astype(np.float32)
    r75 = float(np.percentile(dt_nz, 75))

    fat_core = _smoothstep(r_protect - 0.15, r_protect + 0.35, dt)
    fat_zone = cv2.dilate(fat_core, k7, iterations=1)
    dt_max5 = cv2.dilate(dt, k5, iterations=1)
    thin_shield = 1.0 - _smoothstep(r_protect - 0.15, r_protect + 0.25, dt_max5)
    fat_zone = cv2.GaussianBlur(fat_zone * (1.0 - thin_shield), (5, 5), sigmaX=0.85)
    fat_zone = np.clip(fat_zone, 0.0, 1.0).astype(np.float32)

    a_work = a.copy()
    if r75 > target_r + 0.05:
        slim_px = float(np.clip((r75 - target_r) * 0.92, 0.0, max_slim_px))
        rem = slim_px
        cur = a_sm.copy()
        while rem > 1e-3:
            step = min(1.0, rem)
            bm_c = cv2.morphologyEx((cur > 0.30).astype(np.uint8), cv2.MORPH_CLOSE, k3)
            dt_c = cv2.distanceTransform(bm_c, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            still_fat = cv2.dilate(_smoothstep(r_protect - 0.20, r_protect + 0.25, dt_c), k5, iterations=1)
            eff_mask = np.clip(fat_zone * still_fat * step, 0.0, 1.0)
            er = cv2.erode(cur, k3, iterations=1)
            cur = cv2.GaussianBlur((cur * (1.0 - eff_mask) + er * eff_mask).astype(np.float32), (3, 3), sigmaX=0.45)
            rem -= step
        a_work = (a * (1.0 - fat_zone) + cur * fat_zone).astype(np.float32)
    elif r75 < 1.48:
        dil = cv2.dilate(a_sm, k3, iterations=1)
        t_d = min(0.32, (1.48 - r75) * 0.80)
        a_work = np.clip((1.0 - t_d) * a + t_d * dil, 0.0, 1.0).astype(np.float32)

    blur_wide = cv2.GaussianBlur(a_work, (0, 0), sigmaX=2.2)
    valley = np.maximum(0.0, blur_wide - a_work)
    not_core = 1.0 - _smoothstep(0.56, 0.76, a_work)
    a_work = np.clip(a_work - valley_carve * valley * not_core, 0.0, 1.0).astype(np.float32)

    mid = (edge_mid - 0.14 * thin_shield).astype(np.float32)

    def _sig(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    s_val = _sig(edge_steep * (a_work - mid))
    s0 = _sig(edge_steep * (0.0 - mid))
    s1 = _sig(edge_steep * (1.0 - mid))
    out = np.clip((s_val - s0) / np.maximum(1e-5, s1 - s0), 0.0, 1.0).astype(np.float32)
    out = cv2.GaussianBlur(out, (3, 3), sigmaX=0.38)
    return np.where(out < 0.03, 0.0, out).astype(np.float32)


class PageBuilder:
    """Holds per-page ink canvases and the writing cursor."""

    def __init__(self, spec: PaperSpec, rng: random.Random, y_start_first: Optional[float] = None) -> None:
        self.spec = spec
        self.rng = rng
        self.page_w, self.page_h = config.A4_WIDTH_PX, config.A4_HEIGHT_PX
        self.pages_ink: list[np.ndarray] = []
        self.cur_y = 0.0
        self._y_first = float(y_start_first if y_start_first is not None else spec.y_start)
        self._pen_pressure = rng.uniform(0.88, 0.98)
        self._new_page()

    @property
    def page_y0(self) -> float:
        return self._y_first if len(self.pages_ink) == 1 else float(self.spec.y_start_next)

    def _new_page(self) -> None:
        self.pages_ink.append(np.zeros((self.page_h, self.page_w), dtype=np.float32))
        self.cur_y = self.page_y0

    @property
    def cur_canvas(self) -> np.ndarray:
        return self.pages_ink[-1]

    def ensure_space(self, needed_h: float) -> None:
        if self.cur_y + needed_h > self.spec.y_bottom:
            self._new_page()

    def advance_line(self, lines: float = 1.0) -> None:
        self.cur_y += self.spec.line_pitch * lines
        self.snap_to_grid()

    def snap_to_grid(self) -> None:
        """Keep baselines on printed rules / grid lines (never floating mid-cell)."""
        step = self.spec.grid_step
        if step:
            y0 = self.page_y0
            self.cur_y = y0 + round((self.cur_y - y0) / float(step)) * float(step)

    def draw_glyph_at(self, glyph: RenderedGlyph, x: float, baseline_y: float, max_tilt: float = 1.2, page_idx: Optional[int] = None) -> float:
        g = rotate_glyph(glyph, self.rng.uniform(-max_tilt, max_tilt))
        if self.spec.kind in ("grid", "dotgrid") or g.is_2d_math:
            alpha = equalize_ballpoint_250dpi(
                g.alpha,
                target_r=1.74 + self.rng.uniform(-0.03, 0.03),
                r_protect=1.56,
                max_slim_px=1.20,
                valley_carve=0.32,
                edge_mid=0.36,
                edge_steep=6.2,
            )
        else:
            alpha = equalize_ballpoint_250dpi(g.alpha, target_r=1.92 + self.rng.uniform(-0.03, 0.03))
        self._pen_pressure = float(np.clip(self._pen_pressure + self.rng.gauss(0.0, 0.015), 0.94, 1.00))
        p = self._pen_pressure
        w_g = alpha.shape[1]
        if w_g >= 16:
            ramp = np.linspace(self.rng.uniform(0.97, 1.00), self.rng.uniform(0.94, 0.99), w_g, dtype=np.float32)[None, :]
            alpha = np.clip(alpha * p * ramp, 0.0, 1.0)
        else:
            alpha = np.clip(alpha * p, 0.0, 1.0)
        canvas = self.pages_ink[page_idx] if page_idx is not None else self.cur_canvas
        paste_alpha(canvas, alpha, int(round(x)), int(round(baseline_y - g.baseline_y + self.rng.uniform(-2.0, 2.0))))
        return float(g.w)


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def _ast_has_tall_2d(node: Node) -> bool:
    if node.kind in ("frac", "sqrt", "vec"):
        return True
    return any(_ast_has_tall_2d(c) for c in node.children)


def _render_units(
    units: list[str],
    engine: Any,
    rng: random.Random,
    word_scale: float,
    math_engine: Optional[Any] = None,
) -> tuple[list[RenderedGlyph], list[str], list[int]]:
    """Render prose with ``engine`` and ``$...$`` formulas through the 2D math compositor.

    In hybrid mode, Cyrillic tokens inside formulas (units such as ``кг``) go to the
    prose engine while digits, Latin symbols and operators use ``math_engine``. Long
    equation chains are split so they can wrap across lines.
    """
    m_eng = math_engine or engine
    parsed: list[tuple[bool, bool, Any, int]] = []
    text_tokens: list[str] = []
    math_tokens: list[tuple[bool, str]] = []

    for src_i, u in enumerate(units):
        if u.startswith("$") and u.endswith("$") and len(u) >= 2:
            ast = parse_inline_math(u[1:-1].strip())
            for seg in split_math_ast_for_wrapping(ast):
                parsed.append((True, _ast_has_tall_2d(seg), seg, src_i))
                seg_toks: list[str] = []
                collect_text_tokens(seg, seg_toks)
                for tk in seg_toks:
                    math_tokens.append(((math_engine is not None) and is_cyrillic_token(tk), tk))
        else:
            parsed.append((False, False, u, src_i))
            text_tokens.append(u)

    raw_text = engine.render_words_batch(text_tokens, seed=rng.randint(1, 2**31 - 1)) if text_tokens else []
    raw_math: list[RenderedGlyph] = []
    for use_prose, tk in math_tokens:
        eng_pick = engine if use_prose else m_eng
        raw_math.append(eng_pick.render_words_batch([tk], seed=rng.randint(1, 2**31 - 1))[0])

    out: list[RenderedGlyph] = []
    out_units: list[str] = []
    out_src: list[int] = []
    for is_math_ast, is_tall_2d, item, src_i in parsed:
        if is_math_ast:
            g = render_math_node(item, raw_math, m_eng, rng, base_gap=8)
            g.is_2d_math = is_tall_2d
            out_units.append("$math$")
        else:
            g = raw_text.pop(0)
            out_units.append(str(item))
        out.append(g.scaled(word_scale * rng.uniform(0.97, 1.03)))
        out_src.append(src_i)
    return out, out_units, out_src


def _render_text_run(
    pb: PageBuilder,
    page_idx: int,
    text: str,
    x: float,
    y: float,
    max_w: float,
    engine: Any,
    rng: random.Random,
    scale: float,
    align: str = "left",
    is_header: bool = False,
) -> float:
    """Render a short single-line run (header fields, page numbers). Returns the drawn width."""
    text = text.strip()
    if not text:
        return 0.0
    chunks = [text] if is_header else text.split()
    raw = engine.render_words_batch(chunks, seed=rng.randint(1, 2**31 - 1), is_header=is_header)
    glyphs = [g.scaled(scale) for g in raw]
    gaps = [rng.randint(18, 28) for _ in glyphs]
    total = sum(g.w for g in glyphs) + sum(gaps[:-1])
    if total > max_w and total > 0:
        fit = max(0.55, max_w / float(total))
        glyphs = [g.scaled(fit) for g in glyphs]
        total = sum(g.w for g in glyphs) + sum(gaps[:-1])
    if align == "right":
        cur_x = x + max_w - total
    elif align == "center":
        cur_x = x + 0.5 * (max_w - total) + rng.uniform(-20, 20)
    else:
        cur_x = x
    canvas = pb.pages_ink[page_idx]
    for g, gap in zip(glyphs, gaps):
        g2 = rotate_glyph(g, rng.uniform(-0.7, 0.7))
        hdr_a = equalize_ballpoint_250dpi(g2.alpha, target_r=1.80)
        paste_alpha(canvas, hdr_a, int(round(cur_x)), int(round(y - g2.baseline_y)))
        cur_x += g.w + gap
    return float(total)


# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------


_MATH_BODY_RE = re.compile(r"(\$[^$]+\$|::\s*(?:given|dano|find|naiti|solution|reshenie)\b|[=√∑∫±×÷≈≠≤≥])", re.IGNORECASE)


def has_math_content(text: str) -> bool:
    """Return True when ``text`` contains inline math, a two-column block, or math operators."""
    return bool(_MATH_BODY_RE.search(text or ""))


def _stem_style_source(style_source: Any) -> Any:
    stem_dir = config.styles_dir() / "stem"
    if stem_dir.exists():
        return stem_dir
    return style_source


def build_engines(
    *,
    engine: str,
    mode: str,
    language: str,
    text_ckpt: Optional[Path],
    stem_ckpt: Optional[Path],
    style_source: Any,
    trocr_model: Optional[str],
    text_body: str = "",
) -> tuple[Any, Optional[Any], dict]:
    """Create the prose engine and, when STEM math is present, the formula engine.

    On small CUDA GPUs (<14 GB VRAM), prose is offloaded to CPU before loading the
    STEM model and both engines are wrapped in single-resident VRAM swap proxies.
    Returns ``(engine, math_engine, info)``.
    """
    info: dict = {"engine": engine, "model_text": "", "model_stem": ""}
    if engine == "draft":
        from .draft_engine import DraftEngine

        return DraftEngine(language=language), None, info

    from .emuru_engine import EmuruHandwritingEngine, is_small_cuda_gpu, wrap_small_gpu_pair

    text_ckpt = Path(text_ckpt) if text_ckpt else config.default_checkpoint("text")
    stem_ckpt = Path(stem_ckpt) if stem_ckpt else (config.default_checkpoint("stem") if mode == "stem" else None)
    if mode == "stem" and (text_ckpt is None or not text_ckpt.exists()) and stem_ckpt is not None and stem_ckpt.exists():
        text_ckpt, stem_ckpt = stem_ckpt, None
    if text_ckpt is None or not text_ckpt.exists():
        raise FileNotFoundError(
            f"No Emuru checkpoint found. Put a fine-tuned *.pt into {config.models_dir()} or pass --ckpt "
            "(use --engine draft for a font-based layout preview)."
        )
    lang = language if language in ("ru", "en") else "ru"
    prose: Any = EmuruHandwritingEngine(
        text_ckpt,
        style_source,
        trocr_model_id=trocr_model,
        language=lang,
        is_stem=(config.classify_checkpoint_kind(text_ckpt) == "stem"),
    )
    info["model_text"] = str(text_ckpt)
    math_engine: Any = None
    needs_math = bool(mode == "stem" and (not text_body or has_math_content(text_body)))
    if needs_math and stem_ckpt is not None and stem_ckpt.exists() and stem_ckpt != text_ckpt:
        info["model_stem"] = str(stem_ckpt)
        small_gpu = is_small_cuda_gpu()
        if small_gpu:
            import gc
            import torch

            prose.to_device("cpu")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        math_engine = EmuruHandwritingEngine(stem_ckpt, _stem_style_source(style_source), trocr_model_id="", language=lang, is_stem=True)
        if small_gpu:
            prose, math_engine = wrap_small_gpu_pair(prose, math_engine, resident=math_engine, device="cuda")
    return prose, math_engine, info


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------


def generate_document(
    text_body: str,
    out_pdf: Path,
    *,
    mode: str = "text",
    paper: str = "lined",
    pen: str = "black",
    header: Optional[DocumentHeader] = None,
    show_header: bool = False,
    use_scanned_paper: bool = False,
    language: str = "auto",
    seed: int = 42,
    scan_sim: bool = True,
    grayscale: bool = False,
    save_page_pngs: Optional[Path] = None,
    engine: str = "emuru",
    text_ckpt: Optional[Path] = None,
    stem_ckpt: Optional[Path] = None,
    style_source: Any = None,
    style_ref_image: Optional[Path] = None,
    style_ref_text: Optional[str] = None,
    trocr_model: Optional[str] = None,
    preloaded_engine: Optional[Any] = None,
    preloaded_math_engine: Optional[Any] = None,
    on_progress: Optional[ProgressFn] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> DocumentResult:
    """Render ``text_body`` into a handwritten PDF. See the module docstring for the input syntax."""
    mode = normalize_mode(mode)
    paper = normalize_paper_kind(paper)
    header = header or DocumentHeader()
    header_rows = header.rows() if show_header else []
    lang = detect_language(text_body + " " + header.topic) if language in ("", "auto", None) else language
    if lang not in ("ru", "en"):
        lang = "en"
    out_pdf = Path(out_pdf)

    # Mix the opening text into the seed so different documents never share identical
    # renderings of the same words even with the same --seed.
    doc_digest = hashlib.md5(f"{header.topic}|{text_body[:160]}".encode("utf-8")).digest()
    rng = random.Random(int(seed) ^ int.from_bytes(doc_digest[:4], "little"))
    t_start = time.time()

    def emit(payload: dict) -> None:
        if on_progress is not None:
            payload.setdefault("elapsed_sec", round(time.time() - t_start, 1))
            on_progress(payload)

    def check_cancel() -> None:
        if cancel_check is not None and cancel_check():
            raise GenerationCancelled("cancelled")

    emit({"stage": "loading_model", "pct": 4.0, "current_text": ""})

    if style_ref_image is not None and style_ref_text:
        style_source = (Path(style_ref_image), style_ref_text)

    if preloaded_engine is not None:
        prose_engine = preloaded_engine
        math_engine = preloaded_math_engine
    else:
        prose_engine, math_engine, _info = build_engines(
            engine=engine,
            mode=mode,
            language=lang,
            text_ckpt=text_ckpt,
            stem_ckpt=stem_ckpt,
            style_source=style_source,
            trocr_model=trocr_model,
            text_body=text_body,
        )
    prose_engine.reset_page_memory()
    if math_engine is not None:
        math_engine.reset_page_memory()
    is_draft = prose_engine.__class__.__name__ == "DraftEngine"
    phrase_mode = not is_draft

    spec = get_paper_spec(paper, show_header=False)
    y_first = spec.y_start
    if header_rows:
        y_first = spec.header_y + spec.line_pitch * (len(header_rows) + 1)
        if spec.grid_step:
            y_first = spec.y_start + math.ceil((y_first - spec.y_start) / spec.grid_step) * spec.grid_step
    pb = PageBuilder(spec, rng, y_start_first=y_first)
    word_scale = float(spec.word_scale)
    gap_lo, gap_hi = spec.word_gap
    hyphenate = paper not in ("grid",)
    book = PaperBook(paper, use_scanned=use_scanned_paper, seed=seed)
    pen_bgr = pen_color_bgr(pen)

    # -- live preview --------------------------------------------------------------------------
    preview_cache: dict[int, tuple[np.ndarray, PageBackground]] = {}

    def live_preview(stage: str, pct: float, cur_line: str) -> None:
        if on_progress is None:
            return
        pi = max(0, len(pb.pages_ink) - 1)
        if pi not in preview_cache:
            bg = book.page(pi)
            h_b, w_b = bg.rgb.shape[:2]
            pw = 720
            ph = int(round(h_b * (pw / float(w_b))))
            small = cv2.resize(cv2.cvtColor(bg.rgb, cv2.COLOR_RGB2BGR), (pw, ph), interpolation=cv2.INTER_AREA)
            preview_cache[pi] = (small, bg)
        small, bg = preview_cache[pi]
        ink = book.map_ink(pb.pages_ink[pi], bg)
        ink_sm = cv2.resize(ink, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
        a3 = np.clip(ink_sm, 0.0, 1.0)[:, :, None] * 0.94
        pcol = np.array(pen_bgr, dtype=np.float32)[None, None, :]
        comp = np.clip(small.astype(np.float32) * (1.0 - a3) + pcol * a3, 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", comp, [cv2.IMWRITE_JPEG_QUALITY, 78])
        elapsed = time.time() - t_start
        eta = (elapsed / max(0.05, pct / 100.0)) - elapsed if pct > 6 else None
        emit({
            "stage": stage,
            "pct": round(float(pct), 1),
            "page_num": pi + 1,
            "total_pages_so_far": len(pb.pages_ink),
            "current_text": cur_line[:90],
            "elapsed_sec": round(elapsed, 1),
            "eta_sec": round(eta, 1) if eta is not None else None,
            "preview_jpg_b64": base64.b64encode(enc.tobytes()).decode("ascii") if ok else "",
        })

    # -- body ----------------------------------------------------------------------------------
    raw_lines = text_body.splitlines()
    total_raw_lines = max(1, len(raw_lines))
    labels = BLOCK_LABELS["ru" if lang == "ru" else "en"]
    idx = 0
    while idx < len(raw_lines):
        check_cancel()
        line = raw_lines[idx].rstrip()

        if not line.strip():
            pb.advance_line(1.0)
            idx += 1
            continue

        # Two-column block: given/find on the left, solution on the right
        if line.strip().lower() in BLOCK_START:
            given_lines: list[str] = []
            find_lines: list[str] = []
            sol_lines: list[str] = []
            section = "given"
            idx += 1
            while idx < len(raw_lines):
                cur = raw_lines[idx].strip()
                idx += 1
                low = cur.lower()
                if low in BLOCK_END:
                    break
                if low in BLOCK_FIND:
                    section = "find"
                elif low in BLOCK_SOLUTION:
                    section = "solution"
                elif cur:
                    {"given": given_lines, "find": find_lines, "solution": sol_lines}[section].append(cur)

            pitch = spec.line_pitch
            left_x0 = spec.x_left + 10
            div_x = spec.x_left + min(540.0, 0.30 * (spec.x_right - spec.x_left))
            right_x0 = div_x + 36
            pb.ensure_space(pitch * 2.2)

            # Pre-layout both columns into wrapped physical rows so long lines never cross the divider and long blocks paginate cleanly.
            left_max_x = div_x - 16.0
            left_max_w = max(80.0, left_max_x - left_x0)
            left_rows: list[tuple[str, list[tuple[float, RenderedGlyph]]]] = []

            def _append_left_line(ln_text: str) -> None:
                units = split_line_items(ln_text, phrase_mode=phrase_mode)
                gs = _render_units(units, prose_engine, rng, word_scale * 0.92, math_engine=math_engine)[0] if units else []
                if not gs:
                    left_rows.append(("row", []))
                    return
                cur_row: list[tuple[float, RenderedGlyph]] = []
                cx = left_x0 + rng.uniform(-4, 6)
                for g in gs:
                    if g.w > left_max_w and g.w > 0:
                        g = g.scaled(max(0.45, left_max_w / float(g.w)))
                    if cur_row and cx + g.w > left_max_x and cx > left_x0 + 24:
                        left_rows.append(("row", cur_row))
                        cur_row = []
                        cx = left_x0 + rng.uniform(-4, 6)
                    cur_row.append((cx, g))
                    cx += g.w + rng.uniform(12, 18)
                if cur_row:
                    left_rows.append(("row", cur_row))

            for ln in [labels["given"]] + given_lines:
                _append_left_line(ln)
            if find_lines:
                left_rows.append(("sep", []))
                for ln in find_lines:
                    _append_left_line(ln)

            right_rows: list[tuple[list[tuple[float, RenderedGlyph]], float, float]] = []
            for ln in [labels["solution"]] + sol_lines:
                units = split_line_items(ln, phrase_mode=phrase_mode)
                if not units:
                    right_rows.append(([], 0.0, pitch * 0.7))
                    continue
                gs = _render_units(units, prose_engine, rng, word_scale, math_engine=math_engine)[0]
                cur_row: list[tuple[float, RenderedGlyph]] = []
                cx = right_x0 + rng.uniform(-4, 8)
                row_above = 0.0
                row_extra = 0.0
                for g in gs:
                    if cur_row and cx + g.w > spec.x_right and cx > right_x0 + 40:
                        right_rows.append((cur_row, row_above, pitch + row_extra))
                        cur_row = []
                        cx = right_x0 + rng.uniform(-4, 8)
                        row_above = 0.0
                        row_extra = 0.0
                    if g.is_2d_math and g.h > pitch * 1.15:
                        ea = max(0.0, g.baseline_y - pitch * 0.85)
                        if ea > 8:
                            row_above = max(row_above, ea)
                        row_extra = max(row_extra, max(0.0, (g.h - g.baseline_y) - pitch * 0.35))
                    cur_row.append((cx, g))
                    cx += g.w + rng.uniform(14, 22)
                if cur_row:
                    right_rows.append((cur_row, row_above, pitch + row_extra))

            start_page = len(pb.pages_ink) - 1
            start_y = pb.cur_y
            page_bounds: dict[int, list[float]] = {}

            def _ensure_page(pi: int) -> None:
                while pi >= len(pb.pages_ink):
                    pb._new_page()

            def _page_y0(pi: int) -> float:
                return float(y_first if pi == 0 else spec.y_start_next)

            def _record_span(pi: int, y_top: float, y_bot: float) -> None:
                b = page_bounds.get(pi)
                if b is None:
                    page_bounds[pi] = [y_top, y_bot]
                else:
                    b[0] = min(b[0], y_top)
                    b[1] = max(b[1], y_bot)

            # Render left column across pages
            l_page = start_page
            ly = start_y
            for kind_l, row_items_l in left_rows:
                if kind_l == "sep":
                    _ensure_page(l_page)
                    sep_y = ly - pitch * 0.65
                    hand_drawn_polyline(pb.pages_ink[l_page], [(left_x0 - 8, sep_y), (div_x - 4, sep_y + rng.uniform(-2.5, 2.5))], 2.0, rng, 0.55)
                    continue
                max_desc_l = max([64.0] + [float(g.h - g.baseline_y) for _, g in row_items_l])
                if ly + max_desc_l > spec.y_bottom:
                    l_page += 1
                    _ensure_page(l_page)
                    ly = _page_y0(l_page)
                _ensure_page(l_page)
                row_top = ly - pitch * 0.65
                for cx_item, g in row_items_l:
                    pb.draw_glyph_at(g, cx_item, ly, page_idx=l_page)
                ly += pitch
                _record_span(l_page, row_top, ly)

            # Render right column across pages
            r_page = start_page
            ry = start_y
            for row_items, row_above, row_step in right_rows:
                max_desc_r = max([64.0] + [float(g.h - g.baseline_y) for _, g in row_items])
                if ry + row_above + max_desc_r > spec.y_bottom:
                    r_page += 1
                    _ensure_page(r_page)
                    ry = _page_y0(r_page)
                _ensure_page(r_page)
                row_top = ry - pitch * 0.65
                ry += row_above
                for cx_item, g in row_items:
                    pb.draw_glyph_at(g, cx_item, ry, page_idx=r_page)
                ry += row_step
                _record_span(r_page, row_top, ry)

            # Draw vertical column divider on every page spanned by this block
            for pi, (seg_top, seg_bot) in sorted(page_bounds.items()):
                _ensure_page(pi)
                hand_drawn_polyline(
                    pb.pages_ink[pi],
                    [(div_x, seg_top), (div_x + rng.uniform(-12, 10), max(seg_top + 24.0, seg_bot - pitch * 0.4))],
                    2.0,
                    rng,
                    0.85,
                )

            end_page = max(l_page, r_page)
            end_y = max(ly if l_page == end_page else 0.0, ry if r_page == end_page else 0.0)
            pb.cur_y = end_y + pitch * 0.25
            pb.snap_to_grid()
            live_preview("rendering", 8.0 + 76.0 * (idx / float(total_raw_lines)), labels["solution"])
            continue

        heading = parse_heading(line)
        stripped_ln = heading if heading is not None else line.strip()
        is_heading = heading is not None
        indent = 115.0 if (line.startswith("    ") or line.startswith("\t")) else 0.0
        use_markup = has_markup(stripped_ln)
        ann_tokens: list[Optional[AnnotatedToken]] = []
        if use_markup:
            parsed_ann = _merge_math_tokens(parse_markup(stripped_ln))
            units = [t.text for t in parsed_ann]
            ann_tokens = list(parsed_ann)
        else:
            units = split_line_items(stripped_ln, phrase_mode=phrase_mode)
        if not units:
            idx += 1
            continue

        glyphs, unit_tags, src_idxs = _render_units(units, prose_engine, rng, word_scale, math_engine=math_engine)
        if use_markup:
            mapped_ann: list[Optional[AnnotatedToken]] = []
            seen_src: set[int] = set()
            for si in src_idxs:
                tok = ann_tokens[si] if si < len(ann_tokens) else None
                if tok is not None and si in seen_src:
                    tok = AnnotatedToken(text=tok.text, kind=tok.kind, sup=None, span_id=tok.span_id)
                seen_src.add(si)
                mapped_ann.append(tok)
            ann_tokens = mapped_ann
        else:
            ann_tokens = [None] * len(glyphs)
        has_any_sup = any(a is not None and a.sup for a in ann_tokens)

        # Reserve headroom for tall 2D formulas before drawing so the line never jumps mid-way
        line_extra_above = 0.0
        for g0 in glyphs:
            if g0.is_2d_math and g0.h > spec.line_pitch * 1.15:
                ea = max(0.0, g0.baseline_y - spec.line_pitch * 0.85)
                if ea > 8:
                    line_extra_above = max(line_extra_above, ea)
        if has_any_sup:
            prev_blank = idx > 0 and not raw_lines[idx - 1].strip()
            if not prev_blank and pb.cur_y > pb.page_y0 + 1.0:
                line_extra_above = max(line_extra_above, spec.line_pitch)
        if line_extra_above > 0:
            pb.cur_y += line_extra_above
            pb.snap_to_grid()
        max_line_below = max((g.h - g.baseline_y for g in glyphs), default=20.0)
        need_below = max(64.0, max_line_below + 24.0)
        if is_heading:
            # Never leave a heading orphaned at the bottom of a page
            need_below = max(need_below, spec.line_pitch * 2.4)
        pb.ensure_space(need_below)
        if is_heading:
            tot_w = sum(g.w for g in glyphs) + max(0, len(glyphs) - 1) * int(0.5 * (gap_lo + gap_hi))
            cx = max(spec.x_left + 40.0, 0.5 * (spec.x_left + spec.x_right - tot_w) + rng.uniform(-35, 35))
        else:
            cx = spec.x_left + indent + rng.uniform(-6, 10)
        line_drift = rng.uniform(-0.0018, 0.0018)
        max_tall_extra = 0.0
        pending = list(zip(glyphs, unit_tags, ann_tokens))
        p_idx = 0

        active_spans: list[dict] = []
        span_chain_open = [False]

        def record_span(ann_cur: Optional[AnnotatedToken], x0_w: float, x1_w: float, by: float, g_cur: RenderedGlyph) -> None:
            if ann_cur is None or not ann_cur.kind or ann_cur.kind == "sup_only":
                span_chain_open[0] = False
            if ann_cur is None:
                return
            if ann_cur.kind and ann_cur.kind != "sup_only":
                top_ink = by - min(g_cur.baseline_y, 38.0)
                page_now = len(pb.pages_ink) - 1
                can_merge_same_id = (
                    active_spans
                    and ann_cur.span_id is not None
                    and active_spans[-1]["span_id"] == ann_cur.span_id
                    and active_spans[-1]["kind"] == ann_cur.kind
                    and active_spans[-1]["page_idx"] == page_now
                )
                can_merge_adjacent = (
                    span_chain_open[0]
                    and active_spans
                    and ann_cur.kind != "oval"
                    and active_spans[-1]["kind"] == ann_cur.kind
                    and active_spans[-1]["page_idx"] == page_now
                    and not active_spans[-1].get("ends_punct", False)
                    and (x0_w - active_spans[-1]["x1"]) <= 95.0
                )
                ends_punct = bool(ann_cur.text and ann_cur.text[-1] in ".,;:!?")
                eff_x1 = (x1_w - min(16.0, max(0.0, (x1_w - x0_w) - 24.0))) if (ends_punct and ann_cur.kind != "oval") else x1_w
                if can_merge_same_id or can_merge_adjacent:
                    active_spans[-1]["x1"] = max(active_spans[-1]["x1"], eff_x1)
                    active_spans[-1]["top_y"] = min(active_spans[-1]["top_y"], top_ink)
                    active_spans[-1]["ends_punct"] = ends_punct
                else:
                    active_spans.append({
                        "span_id": ann_cur.span_id,
                        "kind": ann_cur.kind,
                        "x0": x0_w,
                        "x1": eff_x1,
                        "by": by,
                        "top_y": top_ink,
                        "page_idx": page_now,
                        "ends_punct": ends_punct,
                    })
                span_chain_open[0] = not ends_punct
            if ann_cur.sup:
                try:
                    sup_gs, _, _ = _render_units([ann_cur.sup], prose_engine, rng, word_scale * 0.52, math_engine=math_engine)
                    if sup_gs:
                        sg = sup_gs[0]
                        sx = 0.5 * (x0_w + x1_w) - 0.5 * sg.w + rng.uniform(-3.0, 3.0)
                        sy = by - min(g_cur.baseline_y, 44.0) - rng.uniform(10.0, 14.0)
                        pb.draw_glyph_at(sg, max(spec.x_left, sx), sy)
                except Exception:
                    pass

        def flush_spans() -> None:
            ordered = sorted(active_spans, key=lambda s: s["x0"])
            for si, sp in enumerate(ordered):
                sx0, sx1 = sp["x0"], sp["x1"]
                if si > 0 and ordered[si - 1]["page_idx"] == sp["page_idx"]:
                    prev_sp = ordered[si - 1]
                    pad_l = 12.0 if (prev_sp["kind"] == "oval" or sp["kind"] == "oval") else 7.0
                    min_x0 = prev_sp["x1"] + pad_l
                    if sx0 < min_x0 and sx1 - min_x0 >= 14.0:
                        sx0 = min_x0
                if si + 1 < len(ordered) and ordered[si + 1]["page_idx"] == sp["page_idx"]:
                    next_sp = ordered[si + 1]
                    pad_r = 12.0 if (next_sp["kind"] == "oval" or sp["kind"] == "oval") else 7.0
                    max_x1 = next_sp["x0"] - pad_r
                    if sx1 > max_x1 and max_x1 - sx0 >= 14.0:
                        sx1 = max_x1
                draw_hand_markup(pb.pages_ink[sp["page_idx"]], sx0, sx1, sp["by"], sp["kind"], rng, top_y=sp["top_y"])
            active_spans.clear()
            span_chain_open[0] = False

        def new_line() -> None:
            nonlocal cx, line_drift, max_tall_extra
            pb.advance_line(2.0 if has_any_sup else (1.0 + max_tall_extra / spec.line_pitch))
            cx = spec.x_left + rng.uniform(-6, 12)
            line_drift = rng.uniform(-0.0018, 0.0018)
            max_tall_extra = 0.0

        while p_idx < len(pending):
            g, u_tag, ann = pending[p_idx]
            p_idx += 1
            rem_w = spec.x_right - cx
            # 1) Overflowing multi-word phrase near the edge: re-render word by word to pack the line
            if cx + g.w > spec.x_right + 16 and cx > spec.x_left + 40 and rem_w >= 170 and u_tag != "$math$" and " " in u_tag:
                sub_gs, sub_tags, _ = _render_units(u_tag.split(), prose_engine, rng, word_scale, math_engine=math_engine)
                pending[p_idx:p_idx] = [(sg, st, ann) for sg, st in zip(sub_gs, sub_tags)]
                continue
            # 2) Syllable hyphenation strictly near the right edge (never mid-line)
            if (
                hyphenate
                and cx + g.w > spec.x_right + 4
                and cx > spec.x_left + 40
                and 145 <= rem_w <= 680
                and u_tag != "$math$"
                and " " not in u_tag
                and "-" not in u_tag
                and len(u_tag) >= 6
            ):
                hy_splits = hyphenate_splits(u_tag)
                placed_hy = False
                if hy_splits:
                    px_per_ch = float(g.w) / float(max(1, len(u_tag)))
                    tried_hy = 0
                    for left_h, right_h in hy_splits:
                        est_w = len(left_h) * px_per_ch
                        if est_w > rem_w + 55 or est_w < rem_w - 185:
                            continue
                        tried_hy += 1
                        h_gs, h_tags, _ = _render_units([left_h, right_h], prose_engine, rng, word_scale, math_engine=math_engine)
                        # Accept only if the first half fits inside the margin and reaches close to it
                        if h_gs[0].w <= rem_w + 8 and (rem_w - h_gs[0].w) <= 125:
                            local_y = pb.cur_y + (cx - spec.x_left) * line_drift
                            x_start = cx
                            dw = pb.draw_glyph_at(h_gs[0], cx, local_y)
                            record_span(ann, x_start, x_start + dw, local_y, h_gs[0])
                            flush_spans()
                            new_line()
                            next_ann = AnnotatedToken(text=h_tags[1], kind=ann.kind, sup=None, span_id=ann.span_id) if ann is not None else None
                            pending.insert(p_idx, (h_gs[1], h_tags[1], next_ann))
                            placed_hy = True
                            break
                        if tried_hy >= 2:
                            break
                if placed_hy:
                    continue
            # 3) Slight edge squeeze (0.90-0.97x) when a word overflows by <= 44 px, else wrap
            if cx + g.w > spec.x_right - 4 and cx + g.w <= spec.x_right + 44 and cx > spec.x_left + 40 and not g.is_2d_math:
                g = g.scaled(max(0.90, (spec.x_right - 2 - cx) / max(1.0, float(g.w))))
            elif cx + g.w > spec.x_right + 4 and cx > spec.x_left + 40:
                flush_spans()
                new_line()
            if g.is_2d_math and g.h > spec.line_pitch * 1.15:
                max_tall_extra = max(max_tall_extra, max(0.0, (g.h - g.baseline_y) - spec.line_pitch * 0.35))
            pb.ensure_space(max(64.0, g.h - g.baseline_y + 20.0))
            local_y = pb.cur_y + (cx - spec.x_left) * line_drift
            x_start = cx
            dw = pb.draw_glyph_at(g, cx, local_y)
            record_span(ann, x_start, x_start + dw, local_y, g)
            cx += dw + rng.uniform(gap_lo, gap_hi)
        flush_spans()
        pb.advance_line(1.0 + max_tall_extra / spec.line_pitch)
        live_preview("rendering", 8.0 + 76.0 * ((idx + 1) / float(total_raw_lines)), stripped_ln)
        idx += 1

    check_cancel()

    # -- header block & page numbers -----------------------------------------------------------
    if header_rows:
        live_preview("header", 86.0, header.topic or header.author)
        h_scale = max(1.74, word_scale * 0.94)
        x0, x1 = spec.x_left, spec.x_right
        width = x1 - x0
        y = spec.header_y
        for kind, left, right in header_rows:
            if kind == "center":
                _render_text_run(pb, 0, left, x0, y, width, prose_engine, rng, scale=h_scale * 1.08, align="center", is_header=True)
            else:
                if left:
                    _render_text_run(pb, 0, left, x0 + rng.uniform(-4, 8), y, width * 0.58, prose_engine, rng, scale=h_scale)
                if right:
                    _render_text_run(pb, 0, right, x0 + width * 0.60, y, width * 0.40, prose_engine, rng, scale=h_scale, align="right")
            y += spec.line_pitch

    if header_rows and len(pb.pages_ink) > 1:
        num_eng = math_engine or prose_engine
        h_scale = max(1.74, word_scale * 0.94)
        y_num = max(130.0, spec.y_start_next - spec.line_pitch)
        for pi in range(1, len(pb.pages_ink)):
            _render_text_run(pb, pi, str(pi + 1), spec.x_right - 220, y_num, 220, num_eng, rng, scale=h_scale, align="right")

    # -- compositing ---------------------------------------------------------------------------
    live_preview("compositing", 93.0, "")
    final_pages: list[np.ndarray] = []
    saved_pngs: list[Path] = []
    if save_page_pngs is not None:
        Path(save_page_pngs).mkdir(parents=True, exist_ok=True)
    for pi, ink in enumerate(pb.pages_ink):
        check_cancel()
        bg = book.page(pi)
        page_ink = book.map_ink(ink, bg)
        if bg.is_scan:
            # Match the scanner's optical softness on the synthetic ink only; the paper scan stays untouched
            page_ink = cv2.GaussianBlur(page_ink.astype(np.float32), (3, 3), sigmaX=0.40)
            page_ink = np.where(page_ink < 0.015, 0.0, page_ink)
        comp = composite_ink_on_blank(bg.rgb, page_ink, pen_color_bgr=pen_bgr, ink_opacity=rng.uniform(0.975, 0.992), seed=seed + pi * 53 + 7)
        if scan_sim:
            comp = simulate_scanner(comp, seed=seed + pi * 97 + 13, grayscale_scan=grayscale, real_scanned_blank=bg.is_scan)
        elif grayscale:
            comp = cv2.cvtColor(cv2.cvtColor(comp, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        final_pages.append(comp)
        if save_page_pngs is not None:
            p_out = Path(save_page_pngs) / f"page_{pi + 1:02d}.png"
            Image.fromarray(comp).save(p_out)
            saved_pngs.append(p_out)

    save_pages_as_pdf(final_pages, out_pdf, dpi=config.PAGE_DPI)
    emit({"stage": "done", "pct": 100.0, "page_num": len(final_pages), "total_pages_so_far": len(final_pages), "current_text": ""})
    return DocumentResult(pdf_path=out_pdf, page_pngs=saved_pngs, page_count=len(final_pages))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="skripta-generate",
        description="Render a UTF-8 text file into a realistic handwritten PDF (250 DPI A4).",
    )
    p.add_argument("--input", type=Path, required=True, help="UTF-8 text file with the document body")
    p.add_argument("--out", type=Path, required=True, help="output PDF path")
    p.add_argument("--mode", default="text", help="text (prose) or stem (prose + formula specialist model)")
    p.add_argument("--paper", default="lined", help="lined | grid | dotgrid | blank | oblique | custom:<file> (aliases: liniya, kletka, pustoe, kosaya)")
    p.add_argument("--pen", choices=sorted(PEN_COLORS_BGR), default="black")
    p.add_argument("--engine", choices=["emuru", "draft"], default="emuru", help="draft = font-based layout preview without a model")
    p.add_argument("--ckpt", type=Path, default=None, help="text checkpoint (default: newest *.pt in <DATA_DIR>/models)")
    p.add_argument("--stem-ckpt", type=Path, default=None, help="STEM checkpoint for formulas in --mode stem")
    p.add_argument("--style-refs", type=Path, default=None, help="style_refs.json, a folder of PNG+TXT pairs, or a dataset directory")
    p.add_argument("--style-ref", type=Path, default=None, help="single style reference image (64 px strip)")
    p.add_argument("--style-text", type=str, default=None, help="exact transcription of --style-ref")
    p.add_argument("--show-header", action="store_true", help="render the handwritten header block")
    p.add_argument("--author", default="")
    p.add_argument("--topic", default="")
    p.add_argument("--subtitle", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--date", default="")
    p.add_argument("--scanned-paper", action="store_true", help="composite onto real scanned paper from <DATA_DIR>/scanned_paper")
    p.add_argument("--language", choices=["auto", "en", "ru"], default="auto")
    p.add_argument("--trocr", default=None, help="TrOCR verifier model id, or 'none' to disable (default: by language)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-scan", action="store_true", help="skip scanner simulation")
    p.add_argument("--grayscale", action="store_true", help="monochrome scan output")
    p.add_argument("--save-pngs", type=Path, default=None, help="also save page PNGs into this folder")
    return p


def main(argv: Optional[list[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    body = args.input.read_text(encoding="utf-8")
    header = DocumentHeader(author=args.author, topic=args.topic, subtitle=args.subtitle, tag=args.tag, date=args.date)
    show_header = bool(args.show_header and not header.is_empty())

    def _print_progress(ev: dict) -> None:
        stage = ev.get("stage", "")
        if stage in ("loading_model", "header", "compositing", "done") or int(ev.get("pct", 0)) % 10 == 0:
            print(f"[{ev.get('pct', 0):5.1f}%] {stage} {ev.get('current_text', '')}", flush=True)

    res = generate_document(
        body,
        args.out,
        mode=args.mode,
        paper=args.paper,
        pen=args.pen,
        header=header,
        show_header=show_header,
        use_scanned_paper=args.scanned_paper,
        language=args.language,
        seed=args.seed,
        scan_sim=not args.no_scan,
        grayscale=args.grayscale,
        save_page_pngs=args.save_pngs,
        engine=args.engine,
        text_ckpt=args.ckpt,
        stem_ckpt=args.stem_ckpt,
        style_source=args.style_refs,
        style_ref_image=args.style_ref,
        style_ref_text=args.style_text,
        trocr_model=args.trocr,
        on_progress=_print_progress,
    )
    print(f"Generated {res.page_count} page(s) -> {res.pdf_path}")


if __name__ == "__main__":
    main()
