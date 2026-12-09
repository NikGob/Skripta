"""Torch-free draft engine for fast layout previews.

Renders words with a system font (preferring handwriting-like faces) onto the
same 64 px strip format as the Emuru engine, with a little slant, size and
baseline jitter so pages read naturally. It exposes the same interface as
:class:`skripta.emuru_engine.EmuruHandwritingEngine`, which lets the
document generator, the desktop studio and the test-suite run end to end
without model weights or a GPU.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .glyph_renderer import RenderedGlyph, render_hand_symbol

STRIP_H = 64
BASELINE_Y = 45.0

_FONT_CANDIDATES = (
    # Handwriting-like faces first
    r"C:\Windows\Fonts\segoepr.ttf",
    r"C:\Windows\Fonts\segoesc.ttf",
    r"C:\Windows\Fonts\comic.ttf",
    "/usr/share/fonts/truetype/comic-neue/ComicNeue-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Comic Sans MS.ttf",
    # Neutral Unicode fallbacks
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    r"C:\Windows\Fonts\arial.ttf",
)

_SYMBOLS = {"—", "–", "-", "−", "=", ",", ".", ";", ":", "!", "?", "[", "]", "|", "+", "×", "·", "→", "∠", "△", "⊥", "∥", "°", "/", "(", ")", "«", "»"}


def find_draft_font(font_path: Optional[str] = None) -> Optional[str]:
    """Return the first usable font path (explicit argument, ``SKRIPTA_DRAFT_FONT`` env var, then system fonts)."""
    for cand in (font_path, os.environ.get("SKRIPTA_DRAFT_FONT")) + _FONT_CANDIDATES:
        if cand and Path(cand).exists():
            return str(cand)
    return None


class DraftEngine:
    """Font-based stand-in for the Emuru engine (no torch, no weights)."""

    is_stem = False

    def __init__(self, font_path: Optional[str] = None, font_size: int = 36, language: str = "auto") -> None:
        self.font_path = find_draft_font(font_path)
        self.font_size = int(font_size)
        self.language = language
        self._fonts: dict[int, ImageFont.ImageFont] = {}

    # -- interface shared with EmuruHandwritingEngine -------------------------------------------

    def reset_page_memory(self) -> None:
        return None

    def render_symbol_fallback(self, sym: str, height: int = STRIP_H, rng: Optional[random.Random] = None) -> RenderedGlyph:
        return render_hand_symbol(sym, height=height, rng=rng)

    def render_words_batch(self, words: list[str], seed: Optional[int] = None, is_header: bool = False) -> list[RenderedGlyph]:
        rng = random.Random(seed)
        return [self.render_text_strip(w, seed=rng.randint(1, 2**31 - 1), is_header=is_header) for w in words]

    def render_text_strip(self, text: str, seed: Optional[int] = None, is_header: bool = False) -> RenderedGlyph:
        txt = text.strip()
        rng = random.Random(seed)
        if not txt:
            return RenderedGlyph(np.zeros((STRIP_H, 12), dtype=np.float32), BASELINE_Y)
        if txt in _SYMBOLS:
            sym = "—" if txt == "—" else ("-" if txt in ("–", "-", "−") else txt)
            return render_hand_symbol(sym, height=STRIP_H, rng=rng)
        return self._render_font(txt, rng)

    # -- internals ------------------------------------------------------------------------------

    def _font(self, size: int) -> ImageFont.ImageFont:
        if size not in self._fonts:
            if self.font_path:
                try:
                    self._fonts[size] = ImageFont.truetype(self.font_path, size)
                except OSError:
                    self._fonts[size] = ImageFont.load_default()
            else:
                self._fonts[size] = ImageFont.load_default()
        return self._fonts[size]

    def _render_font(self, txt: str, rng: random.Random) -> RenderedGlyph:
        size = max(12, int(round(self.font_size * rng.uniform(0.96, 1.04))))
        font = self._font(size)
        probe = ImageDraw.Draw(Image.new("L", (8, 8), 0))
        try:
            x0, y0, x1, y1 = probe.textbbox((0, 0), txt, font=font, anchor="ls")
        except (TypeError, ValueError):
            x0, y0, x1, y1 = probe.textbbox((0, 0), txt, font=font)
            y0, y1 = y0 - size, y1 - size
        pad = 10
        w = int(x1 - x0) + 2 * pad
        h = max(STRIP_H + 24, int(y1 - y0) + 2 * pad)
        base = float(max(pad - y0, BASELINE_Y + 8))
        img = Image.new("L", (max(16, w), h), 0)
        draw = ImageDraw.Draw(img)
        try:
            draw.text((pad - x0, base), txt, fill=255, font=font, anchor="ls")
        except (TypeError, ValueError):
            draw.text((pad - x0, base - size), txt, fill=255, font=font)
        alpha = np.asarray(img, dtype=np.float32) / 255.0

        # Natural slant, tiny rotation and baseline wobble.
        shear = rng.uniform(0.10, 0.22)
        hh, ww = alpha.shape
        M = np.float32([[1.0, -shear, shear * base], [0.0, 1.0, 0.0]])
        alpha = cv2.warpAffine(alpha, M, (ww + int(shear * hh) + 4, hh), flags=cv2.INTER_LINEAR, borderValue=0.0)
        ang = rng.uniform(-1.2, 1.2)
        R = cv2.getRotationMatrix2D((alpha.shape[1] / 2.0, base), ang, 1.0)
        alpha = cv2.warpAffine(alpha, R, (alpha.shape[1], alpha.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0.0)
        alpha = np.clip(alpha * rng.uniform(0.90, 0.98), 0.0, 1.0)

        cols = np.where(alpha.max(axis=0) > 0.12)[0]
        rows = np.where(alpha.max(axis=1) > 0.12)[0]
        if cols.size < 2 or rows.size < 2:
            return RenderedGlyph(np.zeros((STRIP_H, max(12, 14 * len(txt))), dtype=np.float32), BASELINE_Y)
        alpha = alpha[:, max(0, int(cols[0]) - 1) : int(cols[-1]) + 2]
        top = max(0, int(rows[0]) - 2)
        bottom = min(alpha.shape[0], int(rows[-1]) + 3)
        alpha = alpha[top:bottom]
        baseline = base - top
        # Re-centre on a 64 px strip with the baseline near BASELINE_Y (taller ink grows the strip).
        above = max(BASELINE_Y, baseline + 2)
        below = max(STRIP_H - BASELINE_Y, alpha.shape[0] - baseline + 2)
        out_h = int(np.ceil(above + below))
        out = np.zeros((out_h, alpha.shape[1]), dtype=np.float32)
        y_off = int(round(above - baseline))
        out[y_off : y_off + alpha.shape[0], :] = alpha[: out_h - y_off]
        return RenderedGlyph(out, above + rng.uniform(-0.8, 0.8))
