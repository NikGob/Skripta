"""Page-level cleaning of scanned handwriting pages.

Given a raw scan (photo or flatbed), produce a grayscale page that is easy to
segment: deskewed, illumination-flattened and with the printed furniture
(ruled lines, grid lines and grid ticks, margin frames) inpainted away.

The cleaning is intentionally generic: it never assumes a particular notebook
brand, page header or paper format. The optional ``strip_header`` only
removes a generic header band (a text block at the very top separated from the
body by a printed rule or a wide empty gap).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# Ink cleaning operates on grayscale pages; colour is preserved only for the
# deskewed RGB copy returned in :class:`CleanResult`.
MIN_RULE_LENGTH_FRAC = 1 / 30
MIN_TICK_LENGTH_PX = 17
SPECK_AREA_PER_MPIXEL = 12
MAX_DESKEW_DEG = 6.0


@dataclass
class CleanResult:
    """Result of :func:`clean_page`."""

    gray: np.ndarray
    """Cleaned grayscale page (uint8, deskewed, illumination-flattened, furniture removed)."""

    rgb: np.ndarray | None = None
    """Deskewed + illumination-flattened colour page, when the input had colour."""

    angle: float = 0.0
    """Deskew angle that was applied, in degrees."""

    header_stripped: bool = False
    """Whether a generic header band was detected and removed."""

    cut_y: int | None = None
    """Row below which the page body starts (set when a header was stripped)."""

    stats: dict[str, int] = field(default_factory=dict)
    """Small audit counters (removed line pixels, specks, ticks...)."""


def read_image(path: Path | str) -> np.ndarray:
    """Read an image as BGR (Unicode-safe on Windows, where ``cv2.imread`` is not)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def binarize_ink(gray: np.ndarray) -> np.ndarray:
    """Binarize a cleaned page into an ink mask (255 = ink, 0 = paper)."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _th, ink = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # A nearly empty page would make Otsu binarize noise; fall back to a fixed level.
    if cv2.countNonZero(ink) > 0.6 * ink.size:
        _th, ink = cv2.threshold(blurred, 170, 255, cv2.THRESH_BINARY_INV)
    return ink


def estimate_skew(gray: np.ndarray) -> float:
    """Estimate the page rotation angle (degrees, positive = lines descend to the right).

    Uses a length-weighted mean of near-horizontal Hough segments, which is
    dominated by the printed rules / baselines rather than by pen strokes.
    """
    ink = binarize_ink(gray)
    scale = max(1.0, min(ink.shape[0], ink.shape[1]) / 1400.0)
    small = cv2.resize(ink, None, fx=1.0 / scale, fy=1.0 / scale, interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(small, 40, 120)
    w = small.shape[1]
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720.0, threshold=120, minLineLength=max(60, w // 8), maxLineGap=20)
    if lines is None:
        return 0.0
    angles: list[tuple[float, float]] = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        ang = float(np.degrees(np.arctan2(int(y2) - int(y1), int(x2) - int(x1))))
        if abs(ang) <= 12.0:
            length = float(np.hypot(int(x2) - int(x1), int(y2) - int(y1)))
            angles.append((ang, length))
    if not angles:
        return 0.0
    weights = np.array([l for _, l in angles], dtype=np.float64)
    angs = np.array([a for a, _ in angles], dtype=np.float64)
    angle = float(np.average(angs, weights=weights))
    return float(np.clip(angle, -MAX_DESKEW_DEG, MAX_DESKEW_DEG))


def deskew(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate a page so that lines measuring ``angle`` degrees become horizontal."""
    if abs(angle) < 0.05:
        return img.copy()
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255) if img.ndim == 3 else 255)


def _illumination_gain(gray: np.ndarray) -> np.ndarray:
    """Compute a multiplicative illumination-flattening gain field from a grayscale page."""
    h, w = gray.shape
    k = int(max(31, min(h, w) / 24.0))
    k += (k + 1) % 2  # odd
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (0, 0), max(3.0, k / 6.0))
    return 255.0 / np.maximum(bg.astype(np.float32), 30.0)


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Flatten illumination: divide by a slowly-varying paper-background estimate."""
    norm = gray.astype(np.float32) * _illumination_gain(gray)
    return np.clip(norm, 0.0, 255.0).astype(np.uint8)


def _rect_kernel(w: int, h: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, w), max(1, h)))


def printed_furniture_mask(ink: np.ndarray, mode: str = "text") -> np.ndarray:
    """Mask of printed furniture: ruled lines, grid lines and (in stem mode) margin grid ticks.

    Ruled/grid lines are long straight runs; grid ticks are shorter straight
    runs confined to the page margins (math notebook margins).
    """
    h, w = ink.shape
    long_h = max(41, int(w * MIN_RULE_LENGTH_FRAC))
    long_v = max(41, int(h * MIN_RULE_LENGTH_FRAC))
    mask = cv2.bitwise_or(
        cv2.morphologyEx(ink, cv2.MORPH_OPEN, _rect_kernel(long_h, 1)),
        cv2.morphologyEx(ink, cv2.MORPH_OPEN, _rect_kernel(1, long_v)),
    )
    if mode == "stem":
        tick = cv2.bitwise_or(
            cv2.morphologyEx(ink, cv2.MORPH_OPEN, _rect_kernel(MIN_TICK_LENGTH_PX, 1)),
            cv2.morphologyEx(ink, cv2.MORPH_OPEN, _rect_kernel(1, MIN_TICK_LENGTH_PX)),
        )
        margin = max(16, min(h, w) // 90)
        border = np.zeros_like(ink)
        border[:margin, :] = 255
        border[-margin:, :] = 255
        border[:, :margin] = 255
        border[:, -margin:] = 255
        mask = cv2.bitwise_or(mask, cv2.bitwise_and(tick, border))
    return mask


def speck_mask(ink: np.ndarray, min_area: int | None = None) -> np.ndarray:
    """Mask of isolated specks / dust: tiny components with no large neighbours."""
    h, w = ink.shape
    min_area = int(max(6.0, SPECK_AREA_PER_MPIXEL * (h * w) / 1_000_000.0)) if min_area is None else int(min_area)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    # Letter dots etc. always sit next to a much larger stroke; isolated tiny
    # components are dust. Pre-filter to the few large components for speed.
    big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 8 * min_area]
    big_boxes = [(stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]) for i in big]
    keep = np.zeros_like(ink)
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area > min_area:
            continue
        touches_big = any(x - 6 < bx + bbw and bx - 6 < x + bw and y - 6 < by + bhh and by - 6 < y + bh for bx, by, bbw, bhh in big_boxes)
        if not touches_big:
            keep[labels == i] = 255
    return keep


def detect_header_cut(ink: np.ndarray, max_share: float = 0.28) -> int | None:
    """Find the row where a generic page header ends, or ``None``.

    A header is any text band in the top fraction of the page that is separated
    from the body by a printed horizontal rule, or by a clear empty gap of at
    least a quarter of the header height. No assumption is made about its
    content or style.
    """
    h, w = ink.shape
    top_limit = int(max_share * h)
    top = ink[:top_limit, :]
    row_ink = (top > 0).sum(axis=1).astype(np.float32)
    if row_ink.max() < 0.01 * w:
        return None
    # A printed rule: a row with ink spanning > 60% of the width.
    rule_rows = np.where(row_ink > 0.6 * w)[0]
    if rule_rows.size:
        rule_y = int(rule_rows[0])
        # There must be some ink above the rule for it to delimit a header.
        if row_ink[:rule_y].max() > 0.01 * w:
            return min(top_limit - 1, rule_y + 2)
    # Otherwise look for a dense band followed by a wide empty gap.
    thresh = max(2.0, 0.02 * w)
    rows_with_ink = row_ink > thresh
    if not rows_with_ink.any():
        return None
    first = int(np.argmax(rows_with_ink))
    gap_needed = max(18, int(0.25 * h * max_share))
    y = first
    band_end = first
    while y < top_limit:
        if rows_with_ink[y]:
            band_end = y
        elif y - band_end > gap_needed:
            break
        y += 1
    if band_end < 4 or band_end > top_limit - 8:
        return None
    return min(top_limit - 1, band_end + gap_needed // 2)


def clean_page(path: Path | str, strip_header: bool = False, mode: str = "text") -> CleanResult:
    """Clean one scanned page.

    Pipeline: read -> deskew -> flatten illumination -> binarize -> inpaint
    printed furniture and specks -> optionally strip a generic header band.

    ``mode`` selects which furniture is removed: ``"text"`` targets ruled
    notebook lines and dust specks, ``"stem"`` additionally strips margin grid
    ticks typical of math/graph paper.
    """
    bgr = read_image(Path(path))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    stats: dict[str, int] = {}

    angle = estimate_skew(gray)
    if abs(angle) >= 0.05:
        gray = deskew(gray, angle)
        bgr = deskew(bgr, angle)
    stats["deskew_deg_centis"] = int(round(abs(angle) * 100))

    gain = _illumination_gain(gray)
    gray = np.clip(gray.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
    rgb_flat = None
    if bgr.ndim == 3:
        # Reuse the luminance gain field so colour ink stays faithful while paper flattens to white.
        rgb_flat = cv2.cvtColor(np.clip(bgr.astype(np.float32) * gain[:, :, None], 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)

    ink = binarize_ink(gray)
    furniture = printed_furniture_mask(ink, mode=mode)
    furniture = cv2.bitwise_or(furniture, speck_mask(ink))
    stats["furniture_px"] = int(cv2.countNonZero(furniture))

    if cv2.countNonZero(furniture):
        dil = cv2.dilate(furniture, np.ones((3, 3), np.uint8))
        gray = cv2.inpaint(gray, dil, 3, cv2.INPAINT_TELEA)

    cut_y: int | None = None
    header_stripped = False
    if strip_header:
        ink2 = binarize_ink(gray)
        cut = detect_header_cut(ink2)
        if cut is not None:
            paper = float(np.median(gray[cut:, :])) if cut < gray.shape[0] else 255.0
            gray[: cut + 1, :] = np.clip(int(paper), 200, 255)
            if rgb_flat is not None:
                rgb_flat[: cut + 1, :, :] = np.clip(int(paper), 200, 255)
            cut_y = cut
            header_stripped = True
            stats["header_px"] = int(gray.shape[1] * (cut + 1))

    return CleanResult(gray=gray, rgb=rgb_flat, angle=angle, header_stripped=header_stripped, cut_y=cut_y, stats=stats)
