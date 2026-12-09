"""Inline annotation markup: hand-drawn underlines, ovals and superscript labels.

Syntax (one token per bracket, may span several words)::

    [u1:word]            single underline
    [u2:two words]       double underline
    [dash:phrase]        dashed underline
    [wave:word]          wavy underline
    [dot:phrase]         dash-dot underline
    [circle:and]         hand-drawn oval around the word
    [top:word|label]     small superscript label only
    [u1:they|pron.]      any span may carry a ``|label`` superscript
    ==text==             shorthand for a single underline
    ~~text~~             shorthand for a wavy underline

Russian sentence-analysis aliases map onto the same kinds: ``[подл:]`` single,
``[сказ:]`` double, ``[доп:]`` dashed, ``[опр:]`` wavy, ``[обст:]`` dash-dot,
``[круг:]`` oval, ``[над:]`` superscript only.

Multi-word spans are split into per-word :class:`AnnotatedToken` objects that
share a ``span_id`` so the layout can wrap lines freely while still drawing one
continuous stroke per physical line.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

MARKUP_KINDS = ("single", "double", "dashed", "wavy", "dashdot", "oval", "sup_only")

MARKUP_TAGS: dict[str, str] = {
    "u1": "single",
    "u2": "double",
    "dash": "dashed",
    "wave": "wavy",
    "dot": "dashdot",
    "circle": "oval",
    "top": "sup_only",
    "подл": "single",
    "сказ": "double",
    "доп": "dashed",
    "опр": "wavy",
    "обст": "dashdot",
    "круг": "oval",
    "над": "sup_only",
}

_TAG_ALT = "|".join(sorted((re.escape(t) for t in MARKUP_TAGS), key=len, reverse=True))
_MARKUP_RE = re.compile(
    rf"\[({_TAG_ALT}):([^\]]+)\]|==([^=\n]+)==|~~([^~\n]+)~~",
    re.IGNORECASE,
)


@dataclass
class AnnotatedToken:
    text: str
    kind: Optional[str] = None
    """One of :data:`MARKUP_KINDS` or ``None`` for plain words."""
    sup: Optional[str] = None
    """Optional superscript label drawn above the word."""
    span_id: Optional[int] = None
    """Shared id across words of the same multi-word span."""


def has_markup(line: str) -> bool:
    return bool(_MARKUP_RE.search(line))


def parse_markup(line: str) -> list[AnnotatedToken]:
    """Split a line into per-word tokens carrying their annotation kind and label."""
    tokens: list[AnnotatedToken] = []
    pos = 0
    span_seq = 0

    def _emit_plain(chunk: str) -> None:
        for w in chunk.split():
            if w:
                tokens.append(AnnotatedToken(text=w))

    for m in _MARKUP_RE.finditer(line):
        if m.start() > pos:
            _emit_plain(line[pos : m.start()])
        pos = m.end()

        sup: Optional[str] = None
        if m.group(1) is not None:
            kind = MARKUP_TAGS.get(m.group(1).lower(), "single")
            inner = m.group(2).strip()
            if "|" in inner:
                body, sup_raw = inner.rsplit("|", 1)
                inner = body.strip()
                sup = sup_raw.strip() or None
        elif m.group(3) is not None:
            kind = "single"
            inner = m.group(3).strip()
        else:
            kind = "wavy"
            inner = (m.group(4) or "").strip()

        words = [w for w in inner.split() if w]
        if not words:
            continue
        # Glue punctuation that directly follows the bracket onto the last word.
        trail_punct = ""
        while pos < len(line) and line[pos] in ".,:;!?»)":
            trail_punct += line[pos]
            pos += 1
        if trail_punct:
            words[-1] = words[-1] + trail_punct

        span_seq += 1
        mid_idx = len(words) // 2
        for wi, w in enumerate(words):
            tokens.append(AnnotatedToken(text=w, kind=kind, sup=(sup if wi == mid_idx else None), span_id=span_seq))

    if pos < len(line):
        _emit_plain(line[pos:])
    return tokens


def strip_markup(line: str) -> str:
    """Return the plain text of a line with all markup removed."""
    return " ".join(t.text for t in parse_markup(line))


# Backward-compatible names.
has_school_markup = has_markup
parse_school_markup = parse_markup

# ---------------------------------------------------------------------------
# Organic freehand ballpoint stroke primitives (250 DPI, ~10 px = 1 mm)
# ---------------------------------------------------------------------------


def _catmull_rom_sample(
    pts: list[tuple[float, float]],
    step_px: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Smoothly resample control points via centripetal-like Catmull-Rom spline."""
    if len(pts) < 2:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

    p = [pts[0]]
    for pt in pts[1:]:
        if math.hypot(pt[0] - p[-1][0], pt[1] - p[-1][1]) >= 0.25:
            p.append(pt)
    if len(p) < 2:
        p = [pts[0], pts[-1]]

    if len(p) == 2:
        dist = max(1.0, math.hypot(p[1][0] - p[0][0], p[1][1] - p[0][1]))
        n = max(2, int(math.ceil(dist / step_px)))
        ts = np.linspace(0.0, 1.0, n + 1, dtype=np.float32)
        xs = p[0][0] + (p[1][0] - p[0][0]) * ts
        ys = p[0][1] + (p[1][1] - p[0][1]) * ts
        return xs, ys

    # Extrapolate virtual endpoints for natural C1 tangents
    p_ext = [
        (2.0 * p[0][0] - p[1][0], 2.0 * p[0][1] - p[1][1]),
        *p,
        (2.0 * p[-1][0] - p[-2][0], 2.0 * p[-1][1] - p[-2][1]),
    ]

    xs_out: list[np.ndarray] = []
    ys_out: list[np.ndarray] = []
    for i in range(1, len(p_ext) - 2):
        p0, p1, p2, p3 = p_ext[i - 1], p_ext[i], p_ext[i + 1], p_ext[i + 2]
        seg_len = max(1.0, math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        n = max(2, int(math.ceil(seg_len / step_px)))
        t = np.linspace(0.0, 1.0, n, endpoint=(i == len(p_ext) - 3), dtype=np.float32)
        t2 = t * t
        t3 = t2 * t
        x = 0.5 * (
            (2.0 * p1[0])
            + (-p0[0] + p2[0]) * t
            + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
            + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
        )
        y = 0.5 * (
            (2.0 * p1[1])
            + (-p0[1] + p2[1]) * t
            + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
            + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
        )
        xs_out.append(x)
        ys_out.append(y)

    return np.concatenate(xs_out), np.concatenate(ys_out)


def _draw_ballpoint_stroke(
    canvas: np.ndarray,
    pts: list[tuple[float, float]],
    base_radius: float,
    rng: random.Random,
    base_alpha: float = 0.94,
    taper_start: float = 0.10,
    taper_end: float = 0.14,
    pressure_mod: Optional[np.ndarray] = None,
) -> None:
    """
    Render a continuous variable-width, variable-pressure 0.45mm ballpoint pen stroke
    into a tight local bounding box using exact subpixel capsule distance fields.
    """
    xs, ys = _catmull_rom_sample(pts, step_px=2.2)
    n = xs.size
    if n < 2:
        return

    h, w = canvas.shape[:2]
    # Normalized arc-length parameter u in [0, 1]
    seg_ds = np.hypot(np.diff(xs), np.diff(ys))
    cum = np.concatenate(([0.0], np.cumsum(seg_ds)))
    total_len = float(cum[-1])
    if total_len < 0.2:
        return
    u = (cum / total_len).astype(np.float32)

    # Low-frequency natural hand-pressure waves (2 slow harmonics)
    ph1 = rng.uniform(0.0, 2.0 * math.pi)
    ph2 = rng.uniform(0.0, 2.0 * math.pi)
    f1 = rng.uniform(1.0, max(1.6, min(4.5, total_len / 110.0)))
    f2 = f1 * rng.uniform(1.8, 2.6)
    p_wave = (
        1.0
        + rng.uniform(0.05, 0.11) * np.sin(2.0 * math.pi * f1 * u + ph1)
        + rng.uniform(0.02, 0.06) * np.sin(2.0 * math.pi * f2 * u + ph2)
    ).astype(np.float32)

    if pressure_mod is not None and pressure_mod.size == n:
        p_wave = p_wave * pressure_mod.astype(np.float32)

    # Landing and lift-off dynamics: subtle press-in (or slight ball-touch ink dot) and natural flick taper
    r_env = np.ones(n, dtype=np.float32)
    a_env = np.ones(n, dtype=np.float32)
    if taper_start > 1e-3:
        m = u < taper_start
        if np.any(m):
            t_s = u[m] / taper_start
            if rng.random() < 0.45:
                # Confident pen touch-down: tiny fuller start blob settling into stroke
                r_env[m] = 1.0 + 0.12 * (1.0 - t_s) ** 2
                a_env[m] = 0.96 + 0.04 * (1.0 - t_s)
            else:
                # Sweeping entry taper
                r_env[m] = 0.74 + 0.26 * (t_s ** 0.7)
                a_env[m] = 0.78 + 0.22 * (t_s ** 0.7)
    if taper_end > 1e-3:
        m = u > (1.0 - taper_end)
        if np.any(m):
            t_e = (1.0 - u[m]) / taper_end
            end_r_min = rng.uniform(0.46, 0.76)
            end_a_min = rng.uniform(0.50, 0.82)
            r_env[m] = end_r_min + (1.0 - end_r_min) * (t_e ** 0.75)
            a_env[m] = end_a_min + (1.0 - end_a_min) * (t_e ** 0.8)

    radii = np.clip(base_radius * p_wave * r_env, 0.55, base_radius * 1.35).astype(np.float32)
    alphas = np.clip(base_alpha * (0.94 + 0.06 * p_wave) * a_env, 0.25, 0.995).astype(np.float32)

    # Tight local bounding box on canvas
    pad = int(math.ceil(float(radii.max()))) + 4
    bx0 = max(0, int(math.floor(float(xs.min()))) - pad)
    by0 = max(0, int(math.floor(float(ys.min()))) - pad)
    bx1 = min(w, int(math.ceil(float(xs.max()))) + pad + 1)
    by1 = min(h, int(math.ceil(float(ys.max()))) + pad + 1)
    bw = bx1 - bx0
    bh = by1 - by0
    if bw <= 1 or bh <= 1:
        return

    patch = np.zeros((bh, bw), dtype=np.float32)
    edge_soft = 0.58  # Crisp 250 DPI ballpoint edge softness

    # Rasterize analytical subpixel capsules into local bbox
    for i in range(n - 1):
        x0 = float(xs[i]) - bx0
        y0 = float(ys[i]) - by0
        x1 = float(xs[i + 1]) - bx0
        y1 = float(ys[i + 1]) - by0
        r0 = float(radii[i])
        r1 = float(radii[i + 1])
        a0 = float(alphas[i])
        a1 = float(alphas[i + 1])
        rmax = max(r0, r1) + edge_soft + 1.2

        ix0 = max(0, int(math.floor(min(x0, x1) - rmax)))
        ix1 = min(bw, int(math.ceil(max(x0, x1) + rmax)) + 1)
        iy0 = max(0, int(math.floor(min(y0, y1) - rmax)))
        iy1 = min(bh, int(math.ceil(max(y0, y1) + rmax)) + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue

        gx = np.arange(ix0, ix1, dtype=np.float32)[None, :]
        gy = np.arange(iy0, iy1, dtype=np.float32)[:, None]
        dx = x1 - x0
        dy = y1 - y0
        len2 = dx * dx + dy * dy
        if len2 > 1e-6:
            t = np.clip(((gx - x0) * dx + (gy - y0) * dy) / len2, 0.0, 1.0)
        else:
            t = np.zeros_like(gx + gy)
        cx = x0 + dx * t
        cy = y0 + dy * t
        dist = np.hypot(gx - cx, gy - cy)
        r_loc = r0 + (r1 - r0) * t
        a_loc = a0 + (a1 - a0) * t
        cov = np.clip((r_loc + edge_soft - dist) / (2.0 * edge_soft), 0.0, 1.0)
        # Smoothstep for silky anti-aliased edges matching real scanned ink
        cov = cov * cov * (3.0 - 2.0 * cov)
        ink = cov * a_loc
        sub = patch[iy0:iy1, ix0:ix1]
        np.maximum(sub, ink, out=sub)

    # Subtle optical softness matching the page ballpoint equalizer (sigma=0.38)
    patch = cv2.GaussianBlur(patch, (3, 3), sigmaX=0.38)
    patch = np.where(patch < 0.03, 0.0, patch)
    np.maximum(canvas[by0:by1, bx0:bx1], patch, out=canvas[by0:by1, bx0:bx1])


def _draw_pen_dab(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    rng: random.Random,
    base_radius: float = 1.65,
    base_alpha: float = 0.93,
) -> None:
    """
    Draw an authentic ballpoint pen dot for dash-dot underlines — never a geometric circle!
    Real pen dots are tiny 1.0-3.8 px micro-dabs or slightly slanted oval pokes.
    """
    dab_len = rng.uniform(0.9, 3.8)
    ang = rng.gauss(-0.35, 0.55)  # Subtle right-handed poke angle
    hx = 0.5 * dab_len * math.cos(ang)
    hy = 0.5 * dab_len * math.sin(ang)
    r = base_radius * rng.uniform(0.86, 1.14)
    a = min(0.99, base_alpha * rng.uniform(0.92, 1.05))
    _draw_ballpoint_stroke(
        canvas,
        [(cx - hx, cy - hy), (cx + hx, cy + hy)],
        base_radius=r,
        rng=rng,
        base_alpha=a,
        taper_start=0.0,
        taper_end=0.20,
    )


def _measure_descender_nudge(
    canvas: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
) -> np.ndarray:
    """
    Subtly yield downward by 0..2.6 px (heavily smoothed) where dense letter descenders
    (р/у/д/з/щ) protrude right across the underline path — mimics a human eye lightly
    steering around low tails without creating jagged detours.
    """
    h, w = canvas.shape[:2]
    n = xs.size
    if n < 3:
        return np.zeros(n, dtype=np.float32)

    raw = np.zeros(n, dtype=np.float32)
    for i in range(n):
        ix = int(round(float(xs[i])))
        iy = int(round(float(ys[i])))
        x0 = max(0, ix - 8)
        x1 = min(w, ix + 9)
        y0 = max(0, iy - 5)
        y1 = min(h, iy + 6)
        if x1 > x0 and y1 > y0:
            # Measure fraction of dark ink pixels in the immediate band
            dens = float((canvas[y0:y1, x0:x1] > 0.35).mean())
            if dens > 0.04:
                raw[i] = min(2.8, (dens - 0.04) * 14.0)

    if float(raw.max()) < 0.05:
        return raw

    # Heavy low-pass smoothing so the nudge feels like a broad wrist drift, never a sharp bump
    k = max(3, min(n | 1, 9))
    kernel = np.hanning(k + 2)[1:-1].astype(np.float32)
    kernel /= max(1e-6, float(kernel.sum()))
    pad_r = k // 2
    padded = np.pad(raw, (pad_r, pad_r), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[:n]


def _build_freehand_path(
    xa: float,
    xb: float,
    y_base: float,
    rng: random.Random,
    canvas: Optional[np.ndarray] = None,
    slope: Optional[float] = None,
    bow_scale: float = 1.0,
    allow_flick: bool = True,
    y_ceiling: Optional[float] = None,
    y_floor: Optional[float] = None,
) -> list[tuple[float, float]]:
    """
    Generate realistic freehand control points for an underline from xa to xb:
    - Natural non-zero slope (larger on short words, damped gracefully on full-line spans)
    - Smooth wrist pivot arc (single gentle bow on short/medium spans, multi-pivot
      forearm repositioning drift every ~240-360 px on long phrases)
    - Natural subtle entry drift and lift-off end flick
    """
    span = max(8.0, xb - xa)
    # Natural freehand slope: noticeable on words (~1-2 deg), restrained on long spans so it stays cleanly under the line
    max_slope = min(0.028, max(0.0045, 3.6 / max(120.0, span)))
    if slope is None:
        # Bias away from exact 0.000 so strokes don't look laser-horizontal
        sign = rng.choice([-1.0, 1.0])
        slope = sign * rng.uniform(0.32 * max_slope, max_slope)

    # Number of macro wrist/forearm control nodes (~1 interior node for short, more for >280px)
    n_seg = max(3, int(round(span / rng.uniform(145.0, 205.0))))
    n_seg = min(n_seg, 10)

    # Smooth macro wrist bow (global arc) + forearm-shift meander
    # Guarantee noticeable freehand wrist curvature without bouncing into the letters above
    bow_hi = min(5.4, 2.2 + span * 0.009)
    bow_lo = min(bow_hi * 0.85, max(1.9, span * 0.0045))
    global_bow = rng.choice([-1.0, 1.0]) * rng.uniform(bow_lo, bow_hi) * bow_scale
    s_curve = rng.choice([-1.0, 1.0]) * rng.uniform(0.45, min(2.2, 0.7 + span * 0.003)) * bow_scale

    # Correlated random walk for forearm shifts on medium/long spans
    walk = [0.0]
    for _ in range(n_seg):
        step_amp = min(2.4, 0.7 + span * 0.0022) * bow_scale
        nxt = walk[-1] * 0.55 + rng.gauss(0.0, step_amp)
        walk.append(max(-4.2 * bow_scale, min(4.2 * bow_scale, nxt)))
    # Re-center walk so endpoints stay anchored near intended y_base + slope
    walk_arr = np.array(walk, dtype=np.float32)
    walk_arr = walk_arr - np.linspace(walk_arr[0], walk_arr[-1], n_seg + 1, dtype=np.float32)

    xs_list: list[float] = []
    ys_list: list[float] = []
    for i in range(n_seg + 1):
        t = i / float(n_seg)
        # Slightly irregular spacing between interior control nodes
        if 0 < i < n_seg:
            t_j = max(0.04, min(0.96, t + rng.uniform(-0.04, 0.04)))
        else:
            t_j = t
        px = xa + span * t_j
        arc = global_bow * math.sin(math.pi * t_j) + s_curve * math.sin(2.0 * math.pi * t_j)
        py = y_base + (px - 0.5 * (xa + xb)) * slope + arc + float(walk_arr[i])
        xs_list.append(px)
        ys_list.append(py)

    # Subtle start-landing drift and end wrist-flick
    if allow_flick and span >= 45.0:
        ys_list[0] += rng.uniform(-1.2, 1.8) * bow_scale
        flick_dir = -1.0 if rng.random() < 0.58 else 1.0
        ys_list[-1] += flick_dir * rng.uniform(1.0, 2.8) * bow_scale

    xs_arr = np.array(xs_list, dtype=np.float32)
    ys_arr = np.array(ys_list, dtype=np.float32)
    if canvas is not None:
        ys_arr = ys_arr + _measure_descender_nudge(canvas, xs_arr, ys_arr)
    if y_ceiling is not None:
        ys_arr = np.maximum(ys_arr, float(y_ceiling))
    if y_floor is not None:
        ys_arr = np.minimum(ys_arr, float(y_floor))

    return [(float(x), float(y)) for x, y in zip(xs_arr, ys_arr)]


def _eval_path_y(pts: list[tuple[float, float]], x: float) -> tuple[float, float]:
    """Evaluate smoothed y(x) and local dy/dx along a monotonically increasing x polyline."""
    if x <= pts[0][0]:
        dx = max(1e-3, pts[1][0] - pts[0][0])
        return pts[0][1], (pts[1][1] - pts[0][1]) / dx
    if x >= pts[-1][0]:
        dx = max(1e-3, pts[-1][0] - pts[-2][0])
        return pts[-1][1], (pts[-1][1] - pts[-2][1]) / dx
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= x <= x1:
            dx = max(1e-3, x1 - x0)
            t = (x - x0) / dx
            return y0 + (y1 - y0) * t, (y1 - y0) / dx
    return pts[-1][1], 0.0


def draw_hand_markup(
    canvas: np.ndarray,
    x0: float,
    x1: float,
    baseline_y: float,
    kind: str,
    rng: random.Random,
    top_y: Optional[float] = None,
) -> None:
    """Draw authentic freehand 0.45mm ballpoint underlines/ovals directly onto the 250 DPI ink canvas."""
    if kind == "sup_only" or x1 <= x0 + 6.0:
        return

    h, w = canvas.shape[:2]
    # Keep underline ends slightly inset inside word boundaries so adjacent spans NEVER collide
    if kind == "oval":
        xa = max(4.0, float(x0) + rng.uniform(-2.0, 2.0))
        xb = min(float(w - 5), float(x1) + rng.uniform(-2.0, 2.0))
    else:
        xa = max(4.0, float(x0) + rng.uniform(0.0, 4.5))
        xb = min(float(w - 5), float(x1) + rng.uniform(-4.5, 0.5))
    if xb <= xa + 6.0:
        return

    # Match real 0.45mm ballpoint stroke weight (DT radius p50~1.41, p75~2.00 px at 250 DPI)
    base_r = rng.uniform(1.75, 2.05)
    base_alpha = rng.uniform(0.92, 0.98)
    # Place underlines cleanly in the open white corridor below letter bottoms (+16..19 px below baseline;
    # next ruled line's ascenders sit down around +42 px, leaving a generous clean band)
    y_base = baseline_y + rng.uniform(16.0, 19.0)
    y_ceil = baseline_y + 13.0
    y_flr = baseline_y + 27.5

    if kind == "single":
        pts = _build_freehand_path(
            xa, xb, y_base, rng, canvas=canvas, bow_scale=1.05, allow_flick=True,
            y_ceiling=y_ceil, y_floor=y_flr,
        )
        _draw_ballpoint_stroke(
            canvas,
            pts,
            base_radius=base_r,
            rng=rng,
            base_alpha=base_alpha,
            taper_start=0.07,
            taper_end=0.14,
        )

    elif kind == "double":
        # Two genuinely independent rapid pen strokes — NEVER mathematically parallel clones
        span = xb - xa
        y1 = baseline_y + rng.uniform(13.5, 16.0)
        gap_center = rng.uniform(9.2, 11.4)
        y2 = y1 + gap_center

        max_s = min(0.030, max(0.006, 4.2 / max(120.0, span)))
        slope1 = rng.choice([-1.0, 1.0]) * rng.uniform(0.32 * max_s, max_s)
        # Independent delta-slope for second pass so spacing visibly breathes without colliding
        max_dslope = min(0.020, 3.2 / max(100.0, span))
        slope2 = slope1 + rng.choice([-1.0, 1.0]) * rng.uniform(0.45 * max_dslope, max_dslope)

        pts1 = _build_freehand_path(
            xa, xb, y1, rng, canvas=canvas, slope=slope1, bow_scale=0.95, allow_flick=True,
            y_ceiling=baseline_y + 11.8, y_floor=baseline_y + 21.0,
        )

        # Second stroke slightly shifted/staggered while staying neatly under the span
        xa2 = max(4.0, xa + rng.uniform(-3.0, 8.5))
        xb2 = min(float(w - 5), xb + rng.uniform(-9.5, 4.5))
        if xb2 <= xa2 + 8.0:
            xa2, xb2 = xa, xb

        pts2_raw = _build_freehand_path(
            xa2, xb2, y2, rng, canvas=None, slope=slope2, bow_scale=1.0, allow_flick=True,
            y_ceiling=baseline_y + 19.5, y_floor=baseline_y + 33.0,
        )
        # Sample both splines densely so the rendered gap breathes naturally while NEVER pinching/merging
        d1x, d1y = _catmull_rom_sample(pts1, step_px=8.0)
        d1_pts = [(float(x), float(y)) for x, y in zip(d1x, d1y)] if d1x.size >= 2 else pts1
        d2x, d2y = _catmull_rom_sample(pts2_raw, step_px=10.0)
        pts2: list[tuple[float, float]] = []
        if d2x.size >= 2:
            for px, py in zip(d2x, d2y):
                ref_y1, _ = _eval_path_y(d1_pts, float(px))
                clamped_y = max(ref_y1 + 7.4, min(ref_y1 + 14.5, float(py)))
                pts2.append((float(px), clamped_y))
        else:
            for px, py in pts2_raw:
                ref_y1, _ = _eval_path_y(d1_pts, px)
                clamped_y = max(ref_y1 + 7.4, min(ref_y1 + 14.5, py))
                pts2.append((px, clamped_y))

        _draw_ballpoint_stroke(
            canvas,
            pts1,
            base_radius=base_r * rng.uniform(0.95, 1.02),
            rng=rng,
            base_alpha=base_alpha,
            taper_start=0.07,
            taper_end=0.13,
        )
        _draw_ballpoint_stroke(
            canvas,
            pts2,
            base_radius=base_r * rng.uniform(0.88, 0.96),
            rng=rng,
            base_alpha=base_alpha * rng.uniform(0.94, 1.00),
            taper_start=0.09,
            taper_end=0.17,
        )

    elif kind == "dashed":
        # Smooth neat wandering macro baseline + organic irregular dashes well below letter bottoms
        guide = _build_freehand_path(
            xa, xb, y_base + 1.0, rng, canvas=canvas, bow_scale=0.85, allow_flick=False,
            y_ceiling=baseline_y + 14.5, y_floor=baseline_y + 27.0,
        )
        dense_x, dense_y = _catmull_rom_sample(guide, step_px=6.0)
        dense_pts = [(float(x), float(y)) for x, y in zip(dense_x, dense_y)] if dense_x.size >= 2 else guide

        cur = xa
        rhythm_scale = rng.uniform(0.88, 1.14)
        y_err = rng.gauss(0.0, 0.6)
        while cur < xb - 4.0:
            # Slowly drifting hand rhythm so consecutive dashes aren't robotic clones
            rhythm_scale = float(np.clip(rhythm_scale + rng.gauss(0.0, 0.08), 0.78, 1.24))
            d_len = rng.uniform(14.5, 25.0) * rhythm_scale
            end = min(xb, cur + d_len)
            if end - cur >= 6.0:
                mid_x = 0.5 * (cur + end)
                gy, g_slope = _eval_path_y(dense_pts, mid_x)
                y_err = float(np.clip(y_err * 0.45 + rng.gauss(0.0, 1.05), -1.8, 2.4))
                # Right-handed dashes naturally carry subtle individual slant variation
                dash_slope = g_slope + rng.gauss(-0.028, 0.042)
                half_dx = 0.5 * (end - cur)
                y_start = max(baseline_y + 13.8, gy + y_err - half_dx * dash_slope)
                y_end = max(baseline_y + 13.8, gy + y_err + half_dx * dash_slope)
                y_mid = max(baseline_y + 13.8, 0.5 * (y_start + y_end) + rng.gauss(0.0, 0.65))
                _draw_ballpoint_stroke(
                    canvas,
                    [(cur, y_start), (mid_x, y_mid), (end, y_end)],
                    base_radius=base_r * rng.uniform(0.90, 1.03),
                    rng=rng,
                    base_alpha=base_alpha * rng.uniform(0.93, 1.01),
                    taper_start=0.12,
                    taper_end=0.20,
                )
            cur = end + rng.uniform(8.5, 14.5) * rng.uniform(0.88, 1.15)

    elif kind == "dashdot":
        # Smooth neat wandering macro baseline + organic dashes + real pen micro-dabs well clear of letters
        guide = _build_freehand_path(
            xa, xb, y_base + 1.0, rng, canvas=canvas, bow_scale=0.88, allow_flick=False,
            y_ceiling=baseline_y + 14.5, y_floor=baseline_y + 27.5,
        )
        dense_x, dense_y = _catmull_rom_sample(guide, step_px=6.0)
        dense_pts = [(float(x), float(y)) for x, y in zip(dense_x, dense_y)] if dense_x.size >= 2 else guide

        cur = xa
        rhythm_scale = rng.uniform(0.88, 1.14)
        y_err = rng.gauss(0.0, 0.6)
        while cur < xb - 4.0:
            rhythm_scale = float(np.clip(rhythm_scale + rng.gauss(0.0, 0.08), 0.78, 1.24))
            d_len = rng.uniform(16.5, 28.0) * rhythm_scale
            end = min(xb, cur + d_len)
            if end - cur >= 6.0:
                mid_x = 0.5 * (cur + end)
                gy, g_slope = _eval_path_y(dense_pts, mid_x)
                y_err = float(np.clip(y_err * 0.45 + rng.gauss(0.0, 1.05), -1.8, 2.5))
                dash_slope = g_slope + rng.gauss(-0.028, 0.042)
                half_dx = 0.5 * (end - cur)
                y_start = max(baseline_y + 13.8, gy + y_err - half_dx * dash_slope)
                y_end = max(baseline_y + 13.8, gy + y_err + half_dx * dash_slope)
                y_mid = max(baseline_y + 13.8, 0.5 * (y_start + y_end) + rng.gauss(0.0, 0.65))
                _draw_ballpoint_stroke(
                    canvas,
                    [(cur, y_start), (mid_x, y_mid), (end, y_end)],
                    base_radius=base_r * rng.uniform(0.90, 1.03),
                    rng=rng,
                    base_alpha=base_alpha * rng.uniform(0.93, 1.01),
                    taper_start=0.12,
                    taper_end=0.20,
                )

            gap_before_dot = rng.uniform(6.2, 11.0)
            dot_x = end + gap_before_dot
            if dot_x < xb - 2.0:
                gy_d, _ = _eval_path_y(dense_pts, dot_x)
                dot_y = max(baseline_y + 14.0, gy_d + y_err * 0.5 + rng.gauss(0.0, 1.15))
                _draw_pen_dab(
                    canvas,
                    dot_x,
                    dot_y,
                    rng=rng,
                    base_radius=base_r * rng.uniform(0.90, 1.12),
                    base_alpha=base_alpha,
                )
            cur = dot_x + rng.uniform(6.8, 12.2)

    elif kind == "wavy":
        # Organic crest-by-crest freehand wave well clear of letter bottoms
        guide = _build_freehand_path(
            xa, xb, y_base + 2.2, rng, canvas=canvas, bow_scale=0.80, allow_flick=False,
            y_ceiling=baseline_y + 17.5, y_floor=baseline_y + 27.0,
        )
        dense_x, dense_y = _catmull_rom_sample(guide, step_px=6.0)
        dense_pts = [(float(x), float(y)) for x, y in zip(dense_x, dense_y)] if dense_x.size >= 2 else guide

        span_w = xb - xa
        hw_cap = min(14.5, max(8.2, span_w / 4.2))
        half_w = rng.uniform(min(9.5, hw_cap * 0.85), hw_cap)
        amp = rng.uniform(3.4, 5.2)
        lean = rng.uniform(1.0, 2.5)  # Slight right-handed forward skew on wave crests
        sign = rng.choice([-1.0, 1.0])

        pts_w: list[tuple[float, float]] = []
        gy0, _ = _eval_path_y(dense_pts, xa)
        pts_w.append((xa, gy0 + rng.uniform(-1.8, 1.8)))

        cur_x = xa + half_w * rng.uniform(0.45, 0.85)
        while cur_x < xb - 3.0:
            half_w = float(np.clip(half_w + rng.gauss(0.0, 1.65), 8.0, min(17.2, max(10.5, span_w / 3.8))))
            amp = float(np.clip(amp + rng.gauss(0.0, 0.55), 2.8, 6.0))
            gy, _ = _eval_path_y(dense_pts, cur_x)
            # Peaks lean slightly forward, troughs lag slightly back
            px = min(xb - 1.0, max(xa + 1.0, cur_x + (-lean if sign > 0 else lean) * 0.45))
            py = gy + sign * amp + rng.gauss(0.0, 0.55)
            pts_w.append((px, py))
            sign = -sign
            cur_x += half_w

        gy_end, _ = _eval_path_y(dense_pts, xb)
        pts_w.append((xb, gy_end + rng.uniform(-2.2, 2.2)))

        _draw_ballpoint_stroke(
            canvas,
            pts_w,
            base_radius=base_r * rng.uniform(0.90, 0.99),
            rng=rng,
            base_alpha=base_alpha * rng.uniform(0.94, 1.0),
            taper_start=0.06,
            taper_end=0.12,
        )

    elif kind == "oval":
        # Hand-drawn cursive-slanted loop with natural asymmetry and slightly overlapped closing tail
        cx = 0.5 * (xa + xb) + rng.uniform(-1.5, 1.5)
        rx = max(15.0, 0.5 * (xb - xa) + rng.uniform(5.5, 9.0))
        ty = top_y if (top_y is not None and top_y < baseline_y - 12.0) else (baseline_y - 34.0)
        cy = 0.5 * (ty + baseline_y + 4.0) + rng.uniform(-1.5, 1.5)
        ry = max(16.5, 0.5 * (baseline_y + 9.5 - ty) + rng.uniform(-1.0, 2.5))

        # Slight right slant matching cursive handwriting (~8-16 deg)
        slant_rad = math.radians(rng.uniform(-16.0, -8.0))
        cs, sn = math.cos(slant_rad), math.sin(slant_rad)
        start_ang = rng.uniform(-0.65 * math.pi, -0.15 * math.pi)
        overlap_rad = rng.uniform(0.20, 0.58)  # Slight human overshoot past start point
        ph_a = rng.uniform(0.0, 2.0 * math.pi)
        ph_b = rng.uniform(0.0, 2.0 * math.pi)
        amp_a = rng.uniform(0.04, 0.10)
        amp_b = rng.uniform(0.03, 0.06)
        close_dr = rng.uniform(-0.09, 0.11)

        n_pts = 20
        pts_o: list[tuple[float, float]] = []
        for i in range(n_pts + 1):
            frac = i / float(n_pts)
            ang = start_ang + (2.0 * math.pi + overlap_rad) * frac
            wob = 1.0 + amp_a * math.sin(2.0 * ang + ph_a) + amp_b * math.cos(3.0 * ang + ph_b)
            # Subtle spiral offset so start and end don't fuse mathematically
            spiral = 1.0 + close_dr * (frac - 0.5)
            lx = rx * wob * spiral * math.cos(ang)
            ly = ry * wob * spiral * math.sin(ang)
            px = cx + lx * cs - ly * sn + rng.gauss(0.0, 0.65)
            py = cy + lx * sn + ly * cs + rng.gauss(0.0, 0.65)
            pts_o.append((px, py))

        _draw_ballpoint_stroke(
            canvas,
            pts_o,
            base_radius=base_r * rng.uniform(0.90, 0.99),
            rng=rng,
            base_alpha=base_alpha * rng.uniform(0.92, 0.99),
            taper_start=0.07,
            taper_end=0.14,
        )
