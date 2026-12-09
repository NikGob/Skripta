"""Physical ink compositing, flatbed scanner simulation and multi-page PDF export."""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Ballpoint / gel pen colours in BGR (OpenCV order).
PEN_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "black": (8, 9, 12),
    "dark_blue": (128, 52, 28),
    "blue": (165, 72, 34),
}


def pen_color_bgr(name: str) -> tuple[int, int, int]:
    return PEN_COLORS_BGR.get(name, PEN_COLORS_BGR["black"])


def composite_ink_on_blank(
    blank_rgb: np.ndarray,
    ink_alpha: np.ndarray,
    pen_color_bgr: tuple[int, int, int] = (8, 9, 12),
    ink_opacity: float = 0.985,
    seed: int | None = None,
) -> np.ndarray:
    """Multiply-blend ink onto paper so rules, grid and paper texture show through strokes.

    Adds a subtle multi-scale pen-flow field (about +/-4 %) and fine fibre grain
    inside the ink so long strokes never look like flat digital fills.
    """
    h, w = blank_rgb.shape[:2]
    np_rng = np.random.default_rng(seed)
    coarse = np_rng.normal(1.0, 0.032, size=(max(4, h // 160), max(4, w // 160))).astype(np.float32)
    medium = np_rng.normal(0.0, 0.022, size=(max(8, h // 40), max(8, w // 40))).astype(np.float32)
    flow = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC) + cv2.resize(medium, (w, h), interpolation=cv2.INTER_CUBIC)
    flow = np.clip(flow, 0.91, 1.05)
    fiber = np.clip(np_rng.normal(1.0, 0.015, size=(h, w)).astype(np.float32), 0.96, 1.04)

    blank_f = blank_rgb.astype(np.float32)
    pen = np.array(pen_color_bgr[::-1], dtype=np.float32)[None, None, :]
    alpha = np.clip(ink_alpha.astype(np.float32) * ink_opacity * flow * fiber, 0.0, 1.0)[:, :, None]
    blended = blank_f * (1.0 - alpha) + (blank_f / 255.0) * pen * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def simulate_scanner(
    page_rgb: np.ndarray,
    seed: int | None = None,
    max_angle_deg: float = 0.75,
    grayscale_scan: bool = False,
    noise_sigma: float = 1.3,
    real_scanned_blank: bool = False,
) -> np.ndarray:
    """Simulate a CIS flatbed scan of a composited page.

    - slight sheet placement tilt and shift (never exactly 0 degrees)
    - gentle single-side illumination slope (no artificial vignette)
    - mild optical softness and luminance-only sensor grain damped on white paper
    - document tone curve: paper lifts to 252-255 while ink stays deep

    When the page already sits on a real scanned blank, the paper is left untouched
    to avoid double blurring; only grayscale conversion is applied if requested.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    h, w = page_rgb.shape[:2]

    if real_scanned_blank:
        out = page_rgb.copy()
        if grayscale_scan:
            gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        return out

    sign = rng.choice([-1.0, 1.0])
    angle = sign * rng.uniform(0.16, max(0.17, max_angle_deg))
    tx = rng.uniform(-w * 0.005, w * 0.005)
    ty = rng.uniform(-h * 0.004, h * 0.004)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, rng.uniform(0.994, 1.002))
    M[0, 2] += tx
    M[1, 2] += ty
    lid_val = rng.randint(248, 253)
    out = cv2.warpAffine(
        page_rgb,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(lid_val, lid_val, lid_val),
    ).astype(np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 1.0 + rng.uniform(-0.015, 0.015) * ((xx / w) - 0.5) + rng.uniform(-0.012, 0.012) * ((yy / h) - 0.5)
    out = out * grad[:, :, None]

    out = cv2.GaussianBlur(out, (3, 3), sigmaX=0.35)

    if noise_sigma > 0:
        lum = out.mean(axis=2, keepdims=True)
        damp = np.clip((258.0 - lum) / 140.0, 0.15, 1.0)
        out = out + np_rng.normal(0.0, noise_sigma, size=(h, w, 1)).astype(np.float32) * damp

    out = np.clip((out - 10.0) * 1.06, 0, 255).astype(np.uint8)

    if grayscale_scan:
        gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return out


def save_pages_as_pdf(pages_rgb: list[np.ndarray], out_pdf: Path, dpi: int = 250) -> None:
    """Write RGB pages into a single PDF at ``dpi`` (A4 at 250 DPI = 2067 x 2924 px)."""
    pil_pages = [Image.fromarray(p).convert("RGB") for p in pages_rgb]
    if not pil_pages:
        raise ValueError("No pages to save")
    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    pil_pages[0].save(out_pdf, format="PDF", resolution=float(dpi), save_all=True, append_images=pil_pages[1:])
