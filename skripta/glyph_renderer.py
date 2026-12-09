"""Glyph primitives shared by the engine, math layout and annotation markup.

``RenderedGlyph`` is a cropped float32 ink-alpha strip (``[H, W]`` in ``[0, 1]``)
with a baseline offset measured from the top. ``hand_drawn_polyline`` draws
natural low-frequency pen strokes with 2x supersampling.
"""

from __future__ import annotations

import math
import random
from typing import Optional

import cv2
import numpy as np


def hand_drawn_polyline(
    canvas: np.ndarray,
    pts: list[tuple[float, float]],
    thickness: float = 1.8,
    rng: Optional[random.Random] = None,
    wobble: float = 0.7,
) -> None:
    """Draw a smooth hand-drawn pen stroke along ``pts`` into a float32 alpha ``canvas``.

    The stroke follows a gentle two-harmonic wrist arc (no high-frequency jitter)
    and is rendered at 2x resolution, then downsampled for a continuous thin line.
    """
    r = rng or random.Random()
    if len(pts) < 2:
        return
    h, w = canvas.shape
    ss = 2
    mask = np.zeros((h * ss, w * ss), dtype=np.uint8)
    dense: list[tuple[int, int]] = []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        dist = max(1.0, math.hypot(dx, dy))
        nx, ny = -dy / dist, dx / dist
        bow_amp = min(3.2, max(0.35, dist * 0.006)) * wobble
        bow1 = r.gauss(0.0, bow_amp)
        bow2 = r.gauss(0.0, bow_amp * 0.35)
        steps = max(4, int(dist / 5.0))
        for s in range(steps + 1):
            u = s / steps
            offset = bow1 * math.sin(math.pi * u) + bow2 * math.sin(2.0 * math.pi * u)
            px = int(round((x0 + dx * u + nx * offset) * ss))
            py = int(round((y0 + dy * u + ny * offset) * ss))
            dense.append((px, py))
    arr_pts = np.array(dense, dtype=np.int32).reshape(-1, 1, 2)
    th_ss = max(1, int(round(thickness * ss)))
    cv2.polylines(mask, [arr_pts], False, 255, thickness=th_ss, lineType=cv2.LINE_AA)
    down = cv2.resize(mask.astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_AREA)
    soft = cv2.GaussianBlur(down, (3, 3), 0.42)
    pressure = r.uniform(0.86, 0.95)
    np.maximum(canvas, np.clip(soft * pressure, 0.0, 1.0), out=canvas)


# Backward-compatible private alias used by ported layout code.
_hand_drawn_polyline = hand_drawn_polyline


class RenderedGlyph:
    """Cropped ink alpha ``[H, W]`` in ``[0, 1]`` with a baseline offset from the top."""

    __slots__ = ("alpha", "baseline_y", "is_2d_math")

    def __init__(self, alpha: np.ndarray, baseline_y: float, is_2d_math: bool = False) -> None:
        self.alpha = alpha.astype(np.float32)
        self.baseline_y = float(baseline_y)
        self.is_2d_math = bool(is_2d_math)

    @property
    def h(self) -> int:
        return int(self.alpha.shape[0])

    @property
    def w(self) -> int:
        return int(self.alpha.shape[1])

    def scaled(self, scale: float) -> "RenderedGlyph":
        if abs(scale - 1.0) < 1e-3:
            return RenderedGlyph(self.alpha.copy(), self.baseline_y, is_2d_math=self.is_2d_math)
        nw = max(2, int(round(self.w * scale)))
        nh = max(2, int(round(self.h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        arr = np.clip(cv2.resize(self.alpha, (nw, nh), interpolation=interp), 0.0, 1.0)
        if scale > 1.35:
            # Recover crisp thin pen edges when scaling 64 px strips up to page scale.
            blur = cv2.GaussianBlur(arr, (0, 0), 1.0)
            arr = np.clip(arr * 1.40 - blur * 0.40, 0.0, 1.0)
            arr = np.clip((arr - 0.08) / 0.86, 0.0, 1.0)
            arr = np.clip(arr ** 1.03, 0.0, 1.0)
            arr = np.where(arr < 0.04, 0.0, arr)
        return RenderedGlyph(arr, self.baseline_y * scale, is_2d_math=self.is_2d_math)


def paste_alpha(dst: np.ndarray, src: np.ndarray, x: int, y: int) -> None:
    """Max-blend ``src`` alpha into ``dst`` at top-left ``(x, y)`` with clipping."""
    h, w = src.shape
    H, W = dst.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub_src = src[y0 - y : y1 - y, x0 - x : x1 - x]
    sub_dst = dst[y0:y1, x0:x1]
    np.maximum(sub_dst, sub_src, out=sub_dst)


def rotate_glyph(glyph: RenderedGlyph, angle_deg: float) -> RenderedGlyph:
    """Rotate a glyph around its centre and trim the horizontal rotation padding."""
    if abs(angle_deg) < 0.05:
        return glyph
    pad = 8
    padded = np.pad(glyph.alpha, ((pad, pad), (pad, pad)), mode="constant", constant_values=0.0)
    ph, pw = padded.shape
    M = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle_deg, 1.0)
    rot = np.clip(cv2.warpAffine(padded, M, (pw, ph), flags=cv2.INTER_LINEAR, borderValue=0.0), 0.0, 1.0)
    xs = np.where(rot.max(axis=0) > 0.08)[0]
    if xs.size >= 2:
        x0 = max(0, int(xs[0]) - 1)
        x1 = min(pw, int(xs[-1]) + 2)
        rot = rot[:, x0:x1]
    return RenderedGlyph(rot, glyph.baseline_y + pad, is_2d_math=glyph.is_2d_math)


def render_hand_symbol(sym: str, height: int = 64, rng: Optional[random.Random] = None) -> RenderedGlyph:
    """Draw punctuation, operators and simple math symbols as organic pen strokes on a ``height`` px strip."""
    r = rng or random.Random()
    # True 1.2px thin gel-pen stroke via 2x supersampled smooth polyline
    th = 1.22
    w = max(22, int(height * 0.46))
    buf = np.zeros((height, w), dtype=np.float32)
    cy = height * 0.54
    cx = w * 0.5
    if sym == "+":
        # Slightly organic hand-drawn plus (subtle vertical lean & crossing asymmetry)
        dy_c = r.uniform(-1.2, 1.2)
        lean = r.uniform(-1.4, 1.8)
        hw = r.uniform(6.5, 8.8)
        hh = r.uniform(6.5, 8.8)
        hand_drawn_polyline(buf, [(cx - hw, cy + dy_c + r.uniform(-0.8, 0.8)), (cx + hw, cy + dy_c + r.uniform(-1.0, 0.6))], th, r, 0.35)
        hand_drawn_polyline(buf, [(cx + lean, cy + dy_c - hh), (cx - lean * 0.6, cy + dy_c + hh)], th, r, 0.35)
    elif sym == "—":
        # Organic handwritten dash: varied length, natural flick slant & gentle curved arc (never ruler-straight)
        w2 = r.randint(21, 31)
        buf = np.zeros((height, w2), dtype=np.float32)
        y_l = cy + r.uniform(-2.0, 2.2)
        y_r = y_l + r.uniform(-2.8, 1.8)
        hand_drawn_polyline(buf, [(2.5, y_l), (w2 - 2.5, y_r)], th * r.uniform(0.90, 1.12), r, 1.55)
    elif sym in ("-", "−", "–"):
        # Crisp math binary minus matching '=' bar length & solid black weight
        w2 = r.randint(20, 25)
        buf = np.zeros((height, w2), dtype=np.float32)
        y_l = cy + r.uniform(-1.5, 1.5)
        y_r = y_l + r.uniform(-1.8, 1.0)
        hand_drawn_polyline(buf, [(2.5, y_l), (w2 - 2.5, y_r)], th * r.uniform(1.04, 1.18), r, 1.15)
    elif sym == "-hy":
        # Compact end-of-line syllable hyphen
        w2 = r.randint(13, 17)
        buf = np.zeros((height, w2), dtype=np.float32)
        y_l = cy + r.uniform(-1.4, 1.6)
        y_r = y_l + r.uniform(-1.8, 1.0)
        hand_drawn_polyline(buf, [(2.0, y_l), (w2 - 2.0, y_r)], th * r.uniform(0.95, 1.12), r, 1.05)
    elif sym == "=":
        # Organic handwritten equals: varied bar lengths, rising slant, curved wrist stroke, slight offset
        gap = r.uniform(2.9, 4.5)
        y_mid = cy + r.uniform(-1.6, 1.6)
        tilt = r.uniform(-2.2, 0.7)
        len1 = r.uniform(6.8, 10.0)
        len2 = r.uniform(6.8, 10.0)
        sh1 = r.uniform(-1.6, 1.6)
        sh2 = r.uniform(-1.8, 1.8)
        hand_drawn_polyline(buf, [(cx - len1 + sh1, y_mid - gap - tilt * 0.5), (cx + len1 + sh1, y_mid - gap + tilt * 0.5 + r.uniform(-0.8, 0.8))], th * r.uniform(0.92, 1.08), r, 1.10)
        hand_drawn_polyline(buf, [(cx - len2 + sh2, y_mid + gap - tilt * 0.5), (cx + len2 + sh2, y_mid + gap + tilt * 0.5 + r.uniform(-0.8, 0.8))], th * r.uniform(0.92, 1.08), r, 1.10)
    elif sym in ("·", "*", "⋅"):
        w2 = 12
        buf = np.zeros((height, w2), dtype=np.float32)
        cv2.circle(buf, (6, int(cy)), 2, 0.94, -1, cv2.LINE_AA)
        buf = cv2.GaussianBlur(buf, (3, 3), 0.35)
    elif sym == "×":
        hand_drawn_polyline(buf, [(cx - 7, cy - 7), (cx + 7, cy + 7)], th, r, 0.35)
        hand_drawn_polyline(buf, [(cx + 7, cy - 7), (cx - 7, cy + 7)], th, r, 0.35)
    elif sym == "(":
        w2 = 16
        buf = np.zeros((height, w2), dtype=np.float32)
        hand_drawn_polyline(buf, [(12, cy - 17), (6, cy - 5), (6, cy + 6), (11, cy + 17)], th, r, 0.45)
    elif sym == ")":
        w2 = 16
        buf = np.zeros((height, w2), dtype=np.float32)
        hand_drawn_polyline(buf, [(5, cy - 17), (10, cy - 5), (10, cy + 6), (4, cy + 17)], th, r, 0.45)
    elif sym == "[":
        w2 = 16
        buf = np.zeros((height, w2), dtype=np.float32)
        hand_drawn_polyline(buf, [(12, cy - 17), (5, cy - 17), (5, cy + 16), (12, cy + 16)], th, r, 0.35)
    elif sym == "]":
        w2 = 16
        buf = np.zeros((height, w2), dtype=np.float32)
        hand_drawn_polyline(buf, [(4, cy - 17), (11, cy - 17), (11, cy + 16), (4, cy + 16)], th, r, 0.35)
    elif sym == "|":
        w2 = 12
        buf = np.zeros((height, w2), dtype=np.float32)
        hand_drawn_polyline(buf, [(7, cy - 16), (5, cy + 16)], th, r, 0.30)
    elif sym == "«":
        # Low opening quote „ (two tiny slanted strokes on the baseline)
        w2 = 16
        buf = np.zeros((height, w2), dtype=np.float32)
        hand_drawn_polyline(buf, [(6, height * 0.62), (4, height * 0.72), (3, height * 0.78)], th, r, 0.25)
        hand_drawn_polyline(buf, [(12, height * 0.62), (10, height * 0.72), (9, height * 0.78)], th, r, 0.25)
    elif sym == "»":
        # High closing quote “ (two tiny slanted strokes in the ascender zone)
        w2 = 16
        buf = np.zeros((height, w2), dtype=np.float32)
        hand_drawn_polyline(buf, [(6, height * 0.22), (4.5, height * 0.31)], th, r, 0.25)
        hand_drawn_polyline(buf, [(12, height * 0.22), (10.5, height * 0.31)], th, r, 0.25)
    elif sym == "−u":
        # Crisp unary minus matching binary minus length & thickness ('-1', never tiny hyphen)
        w2 = r.randint(18, 22)
        buf = np.zeros((height, w2), dtype=np.float32)
        y_l = cy + r.uniform(-1.3, 1.4)
        y_r = y_l + r.uniform(-1.5, 1.0)
        hand_drawn_polyline(buf, [(2.0, y_l), (w2 - 2.0, y_r)], th * r.uniform(1.04, 1.16), r, 1.0)
    elif sym == "→":
        # Organic quick handwritten reaction arrow (slight slant & hand-drawn hook)
        w2 = r.randint(28, 34)
        buf = np.zeros((height, w2), dtype=np.float32)
        y_l = cy + r.uniform(-1.4, 1.4)
        y_r = y_l + r.uniform(-1.8, 1.2)
        hand_drawn_polyline(buf, [(3, y_l), (w2 - 4, y_r)], th, r, 0.9)
        hand_drawn_polyline(buf, [(w2 - 10, y_r - r.uniform(3.5, 5.0)), (w2 - 3.5, y_r), (w2 - 10.5, y_r + r.uniform(3.2, 4.8))], th, r, 0.45)
    elif sym == "∠":
        # Slightly cursive tilted angle sign (not CAD-perfect)
        w2 = r.randint(25, 29)
        buf = np.zeros((height, w2), dtype=np.float32)
        hand_drawn_polyline(buf, [(w2 - r.uniform(2, 5), cy - r.uniform(9.5, 12.0)), (r.uniform(3.5, 5.5), cy + r.uniform(7.5, 9.5)), (w2 - r.uniform(2, 4), cy + r.uniform(7.5, 9.8))], th, r, 0.75)
    elif sym == "Z":
        # Organic handwritten slanted capital Latin 'Z' matching a 33 px capital height & baseline (foot y=47)
        w2 = r.randint(25, 29)
        buf = np.zeros((height, w2), dtype=np.float32)
        top_y = r.uniform(14.5, 16.5)
        bot_y = r.uniform(46.0, 47.5)
        tl_x = r.uniform(5.5, 7.5)
        tr_x = w2 - r.uniform(2.5, 4.2)
        bl_x = r.uniform(2.5, 4.2)
        br_x = w2 - r.uniform(4.5, 6.5)
        hand_drawn_polyline(buf, [(tl_x, top_y + r.uniform(-0.8, 0.8)), (tr_x, top_y + r.uniform(-1.0, 0.6))], th * 1.08, r, 0.70)
        hand_drawn_polyline(buf, [(tr_x - 0.4, top_y + 0.5), (bl_x + 0.4, bot_y - 0.5)], th * 1.12, r, 0.65)
        hand_drawn_polyline(buf, [(bl_x, bot_y + r.uniform(-0.6, 0.6)), (br_x, bot_y + r.uniform(-1.0, 0.6))], th * 1.08, r, 0.75)
        return RenderedGlyph(buf, bot_y - 0.5)
    elif sym == "△":
        # Organic slanted handwritten triangle (leans right slightly like cursive, slight corner overshoot)
        w2 = r.randint(26, 31)
        buf = np.zeros((height, w2), dtype=np.float32)
        top_x = w2 * r.uniform(0.55, 0.65)
        top_y = cy - r.uniform(10.0, 12.2)
        bl_x, bl_y = r.uniform(3.0, 5.5), cy + r.uniform(7.8, 9.8)
        br_x, br_y = w2 - r.uniform(2.5, 4.5), cy + r.uniform(7.5, 9.5)
        hand_drawn_polyline(buf, [(top_x, top_y), (bl_x, bl_y)], th, r, 0.65)
        hand_drawn_polyline(buf, [(bl_x - 0.8, bl_y + 0.4), (br_x + 0.8, br_y)], th, r, 0.65)
        hand_drawn_polyline(buf, [(br_x, br_y), (top_x + 0.5, top_y - 0.5)], th, r, 0.65)
    elif sym == "⊥":
        hand_drawn_polyline(buf, [(cx, cy - 11), (cx, cy + 9)], th, r, 0.35)
        hand_drawn_polyline(buf, [(cx - 9, cy + 9), (cx + 9, cy + 9)], th, r, 0.35)
    elif sym == "∥":
        hand_drawn_polyline(buf, [(cx - 3.5, cy - 12), (cx - 5.5, cy + 10)], th, r, 0.3)
        hand_drawn_polyline(buf, [(cx + 4.5, cy - 12), (cx + 2.5, cy + 10)], th, r, 0.3)
    elif sym == "°":
        # Small hand-drawn oval degree ring (polyline loop instead of geometric cv2.circle)
        w2 = 12
        buf = np.zeros((height, w2), dtype=np.float32)
        ox, oy = 5.5 + r.uniform(-0.6, 0.6), cy - r.uniform(11.0, 13.0)
        rx, ry = r.uniform(2.4, 3.1), r.uniform(2.6, 3.4)
        ring = [(ox + rx * math.cos(a), oy + ry * math.sin(a)) for a in np.linspace(0, 2 * math.pi + 0.3, 10)]
        hand_drawn_polyline(buf, ring, max(0.95, th * 0.85), r, 0.30)
    elif sym == ".":
        w2 = 10
        buf = np.zeros((height, w2), dtype=np.float32)
        # Slightly randomized organic ballpoint dot (never an identical bitmap across periods)
        dx_d, dy_d = r.uniform(-0.8, 0.8), r.uniform(-0.9, 0.9)
        rx_d, ry_d = r.uniform(1.6, 2.3), r.uniform(1.6, 2.3)
        ang_d = r.uniform(0, 180)
        cv2.ellipse(buf, (int(round(5 + dx_d)), int(round(height * 0.69 + dy_d))), (max(1, int(round(rx_d))), max(1, int(round(ry_d)))), ang_d, 0, 360, 0.94, -1, cv2.LINE_AA)
        buf = cv2.GaussianBlur(buf, (3, 3), 0.35)
    elif sym == ",":
        w2 = 12
        buf = np.zeros((height, w2), dtype=np.float32)
        hand_drawn_polyline(buf, [(7.5, height * 0.70), (5.8, height * 0.77), (3.5, height * 0.84)], th, r, 0.28)
    elif sym == ";":
        w2 = 12
        buf = np.zeros((height, w2), dtype=np.float32)
        cv2.ellipse(buf, (6, int(round(height * 0.50 + r.uniform(-0.8, 0.8)))), (2, max(1, int(round(r.uniform(1.6, 2.2))))), r.uniform(0, 180), 0, 360, 0.93, -1, cv2.LINE_AA)
        buf = cv2.GaussianBlur(buf, (3, 3), 0.35)
        hand_drawn_polyline(buf, [(7.5, height * 0.70), (5.8, height * 0.77), (3.5, height * 0.84)], th, r, 0.28)
    elif sym == "!":
        w2 = 14
        buf = np.zeros((height, w2), dtype=np.float32)
        hand_drawn_polyline(buf, [(8, cy - 15), (6.5, cy + 4)], th, r, 0.3)
        cv2.ellipse(buf, (6, int(round(cy + 11 + r.uniform(-0.7, 0.7)))), (2, max(1, int(round(r.uniform(1.6, 2.2))))), r.uniform(0, 180), 0, 360, 0.94, -1, cv2.LINE_AA)
        buf = cv2.GaussianBlur(buf, (3, 3), 0.35)
    elif sym == "/":
        w2 = 16
        buf = np.zeros((height, w2), dtype=np.float32)
        hand_drawn_polyline(buf, [(12.5, height * 0.28), (3.5, height * 0.74)], th, r, 0.30)
    elif sym == ":":
        w2 = 10
        buf = np.zeros((height, w2), dtype=np.float32)
        cv2.ellipse(buf, (int(round(5 + r.uniform(-0.6, 0.6))), int(round(height * 0.48 + r.uniform(-0.8, 0.8)))), (2, max(1, int(round(r.uniform(1.6, 2.2))))), r.uniform(0, 180), 0, 360, 0.94, -1, cv2.LINE_AA)
        cv2.ellipse(buf, (int(round(5 + r.uniform(-0.6, 0.6))), int(round(height * 0.69 + r.uniform(-0.8, 0.8)))), (2, max(1, int(round(r.uniform(1.6, 2.2))))), r.uniform(0, 180), 0, 360, 0.94, -1, cv2.LINE_AA)
        buf = cv2.GaussianBlur(buf, (3, 3), 0.35)
    elif sym == "?":
        w2 = 20
        buf = np.zeros((height, w2), dtype=np.float32)
        hand_drawn_polyline(
            buf,
            [(5, cy - 12), (9, cy - 16), (14, cy - 13), (13, cy - 6), (9, cy - 1), (9, cy + 5)],
            th, r, 0.4,
        )
        cv2.circle(buf, (9, int(cy + 11)), 2, 0.94, -1, cv2.LINE_AA)
        buf = cv2.GaussianBlur(buf, (3, 3), 0.3)
    else:
        hand_drawn_polyline(buf, [(cx - 5, cy), (cx + 5, cy)], th, r, 0.35)
    return RenderedGlyph(buf, height * 0.72)
