"""Text line and word segmentation for cleaned handwriting pages.

Lines are found with a smoothed horizontal-ink projection (robust after
:func:`skripta.dataset.ink_cleaner.clean_page` removed the printed
rules); words are found as ink runs separated by valleys in the column profile.
Both helpers are resolution-agnostic: thresholds scale with the page and the
line height, never with fixed pixel constants for a specific scan size.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .ink_cleaner import binarize_ink

# Share of the page area that a component's bounding box must cover to be
# treated as a diagram (a drawn plot, table frame or sketch) rather than
# writing; very wide/tall components count as diagram axes and frames too.
DIAGRAM_AREA_FRAC = 0.05
DIAGRAM_WIDE_FRAC = 0.5
DIAGRAM_TALL_FRAC = 0.35
DIAGRAM_BAND_MAX_INK_SHARE = 0.6
MIN_LINE_HEIGHT_PX = 14
MIN_LINE_INK_PER_MPIXEL = 140
LINE_MERGE_GAP_FRAC = 0.35  # of the median line height


@dataclass
class LineSegment:
    """One detected text line.

    Coordinates are page-relative; ``strip`` is the grayscale line crop with
    horizontal margins trimmed to the ink.
    """

    x0: int
    y0: int
    x1: int
    y1: int
    strip: np.ndarray
    ink_px: int = 0

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


@dataclass
class WordSegment:
    """One detected word inside a line strip.

    ``x0``/``x1`` are relative to the parent line strip.
    """

    x0: int
    x1: int
    strip: np.ndarray
    gap_before: int = 0

    @property
    def width(self) -> int:
        return self.x1 - self.x0


def _smooth(profile: np.ndarray, sigma: float) -> np.ndarray:
    k = int(max(3, round(4 * sigma)))
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(profile.reshape(-1, 1), (k, 1), sigma).reshape(-1)


def _diagram_mask(ink: np.ndarray) -> np.ndarray:
    """Mask of diagram-like components (large boxes, plots, sketches)."""
    h, w = ink.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    mask = np.zeros_like(ink)
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        big_area = bw * bh > DIAGRAM_AREA_FRAC * h * w
        very_wide = bw > DIAGRAM_WIDE_FRAC * w and bh > 0.03 * h
        very_tall = bh > DIAGRAM_TALL_FRAC * h and bw > 0.03 * w
        if big_area or very_wide or very_tall:
            mask[labels == i] = 255
    return mask


def _bands(active_rows: np.ndarray, merge_gap: int) -> list[tuple[int, int]]:
    """Group boolean rows into ``(start, end)`` bands, merging gaps < ``merge_gap``."""
    bands: list[tuple[int, int]] = []
    y = 0
    n = len(active_rows)
    while y < n:
        if not active_rows[y]:
            y += 1
            continue
        start = y
        end = y
        gap = 0
        y += 1
        while y < n:
            if active_rows[y]:
                end = y
                gap = 0
            else:
                gap += 1
                if gap > merge_gap:
                    break
            y += 1
        bands.append((start, end + 1))
    return bands


def segment_page(cleaned_gray: np.ndarray, mask_diagrams: bool = False) -> list[LineSegment]:
    """Segment a cleaned page into text lines, top to bottom.

    ``mask_diagrams`` excludes diagram-like components (plots, frames) from
    both the row projection and the output, which is what STEM pages need.
    """
    gray = np.asarray(cleaned_gray)
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    ink = binarize_ink(gray)
    if not cv2.countNonZero(ink):
        return []

    diagram = _diagram_mask(ink) if mask_diagrams else np.zeros_like(ink)
    proj_ink = cv2.bitwise_and(ink, cv2.bitwise_not(diagram))
    if not cv2.countNonZero(proj_ink):
        return []

    row_ink = (proj_ink > 0).sum(axis=1).astype(np.float32)
    row_smooth = _smooth(row_ink, 2.0)
    row_thresh = max(3.0, 0.006 * w)
    active = row_smooth > row_thresh

    candidate_bands = _bands(active, merge_gap=12)
    if not candidate_bands:
        return []

    heights = [b - a for a, b in candidate_bands if b - a >= MIN_LINE_HEIGHT_PX]
    median_h = float(np.median(heights)) if heights else 30.0
    merge_gap = max(6, int(LINE_MERGE_GAP_FRAC * median_h))
    merged = _bands(active, merge_gap=merge_gap)

    min_ink = max(60.0, MIN_LINE_INK_PER_MPIXEL * (h * w) / 1_000_000.0)
    segments: list[LineSegment] = []
    for y0, y1 in merged:
        if y1 - y0 < MIN_LINE_HEIGHT_PX:
            continue
        band = ink[y0:y1, :]
        band_ink = int(cv2.countNonZero(band))
        if band_ink < min_ink:
            continue
        if mask_diagrams:
            diag_share = cv2.countNonZero(cv2.bitwise_and(band, diagram[y0:y1, :])) / max(1, band_ink)
            if diag_share > DIAGRAM_BAND_MAX_INK_SHARE:
                continue

        # Trim the band vertically to its true ink extent.
        rows = np.where((band > 0).sum(axis=1) > 0)[0]
        if rows.size == 0:
            continue
        by0 = y0 + int(rows[0])
        by1 = y0 + int(rows[-1]) + 1

        cols = np.where((ink[by0:by1, :] > 0).sum(axis=0) > 0)[0]
        if cols.size == 0:
            continue
        x0 = max(0, int(cols[0]) - 4)
        x1 = min(w, int(cols[-1]) + 5)
        if x1 - x0 < 20:
            continue
        strip = gray[by0:by1, x0:x1]
        segments.append(
            LineSegment(
                x0=x0,
                y0=by0,
                x1=x1,
                y1=by1,
                strip=strip,
                ink_px=int(cv2.countNonZero(ink[by0:by1, x0:x1])),
            )
        )
    segments.sort(key=lambda s: (s.y0, s.x0))
    return segments


def segment_words(line: "LineSegment | np.ndarray", min_gap: int | None = None) -> list[WordSegment]:
    """Split a line strip into words at ink-free column valleys.

    ``min_gap`` is the minimum empty-column run that counts as a word
    boundary; it defaults to roughly 16% of the line height, which matches
    natural inter-word spacing at any scan resolution. Narrower valleys are
    collapsed and the adjacent runs stay in the same word.
    """
    strip = np.asarray(line.strip if isinstance(line, LineSegment) else line)
    if strip.ndim != 2 or strip.shape[1] < 8:
        return []
    h, w = strip.shape
    if min_gap is None:
        min_gap = max(5, int(round(0.16 * h)))
    ink = binarize_ink(strip)
    col_ink = (ink > 0).sum(axis=0).astype(np.float32)
    col_smooth = _smooth(col_ink, 1.2)
    empty = col_smooth < 0.5

    # Column runs that contain ink; wide empty runs separate words.
    runs: list[tuple[int, int]] = []
    x = 0
    while x < w:
        if not empty[x]:
            start = x
            while x < w and not empty[x]:
                x += 1
            runs.append((start, x))
        else:
            x += 1

    words: list[WordSegment] = []
    prev_end: int | None = None
    for start, end in runs:
        gap = 0 if prev_end is None else start - prev_end
        if prev_end is None or gap >= min_gap:
            words.append(WordSegment(x0=start, x1=end, strip=strip[:, start:end], gap_before=gap))
        else:
            last = words[-1]
            words[-1] = WordSegment(x0=last.x0, x1=end, strip=strip[:, last.x0:end], gap_before=last.gap_before)
        prev_end = end

    return [wrd for wrd in words if wrd.width >= 6 and cv2.countNonZero(ink[:, wrd.x0 : wrd.x1]) >= 6]
