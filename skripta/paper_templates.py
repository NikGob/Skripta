"""Procedural 250 DPI A4 paper templates, custom blanks and calibrated scanned paper.

Built-in templates are generated with NumPy/OpenCV at 2067 x 2924 px:

``lined``    classic ruled paper with a subtle margin line
``grid``     light ~5 mm squared grid
``dotgrid``  bullet-journal dot grid
``blank``    plain paper with generous margins
``oblique``  calligraphy paper: ruled lines, waist lines and slanted guides

Custom blanks: drop ``*.png`` / ``*.jpg`` files into ``<DATA_DIR>/templates`` and
select them as ``custom:<filename>``. An optional ``<filename>.json`` sidecar
overrides the layout geometry, e.g. ``{"base": "lined", "x_left": 240,
"line_pitch": 80, "y_start": 380}``.

Real scanned paper: put scans into ``<DATA_DIR>/scanned_paper`` with an optional
``alignment.json`` mapping ``<paper>_p1`` / ``<paper>_p2`` to scan variants and
``digital_to_scan_affine`` matrices that map canonical ink onto each scan.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from . import config

BUILTIN_PAPERS: tuple[str, ...] = ("lined", "grid", "dotgrid", "blank", "oblique")

PAPER_ALIASES: dict[str, str] = {
    "liniya": "lined",
    "kletka": "grid",
    "pustoe": "blank",
    "kosaya": "oblique",
    "ruled": "lined",
    "squared": "grid",
    "dots": "dotgrid",
    "dot": "dotgrid",
    "plain": "blank",
    "calligraphy": "oblique",
}

CUSTOM_PREFIX = "custom:"

W, H = config.A4_WIDTH_PX, config.A4_HEIGHT_PX

# Geometry constants (pixels at 250 DPI; ~9.84 px per mm)
_RULE_TOP = 300.0
_RULE_PITCH = 88.5          # ~9 mm ruling; matches the 64 px strip -> page scale used by the engine
_LINED_MARGIN_X = 236.0     # ~24 mm left margin line
_GRID_STEP = 47.0           # ~4.8 mm squares
_GRID_COLS = 43
_GRID_ROWS = 61
_GRID_X0 = (W - _GRID_STEP * _GRID_COLS) / 2.0
_GRID_Y0 = (H - _GRID_STEP * _GRID_ROWS) / 2.0
_OBLIQUE_PITCH = 90.0
_OBLIQUE_TOP = 300.0


@dataclass(frozen=True)
class PaperSpec:
    """Writing geometry of a sheet (all values in 250 DPI pixels)."""

    kind: str
    x_left: float
    x_right: float
    y_start: float
    """Baseline of the first body line on the first page."""
    y_start_next: float
    """Baseline of the first body line on following pages."""
    y_bottom: float
    line_pitch: float
    grid_step: Optional[float] = None
    """When set, baselines snap to multiples of this step (grid papers and ruled lines)."""
    word_scale: float = 1.88
    """Scale from 64 px engine strips to page pixels."""
    word_gap: tuple[int, int] = (12, 20)
    header_y: float = 0.0
    """Baseline of the first header line (used only when a header is shown)."""
    header_lines: int = 0
    """Number of body lines reserved for the header block."""
    extra: dict = field(default_factory=dict, compare=False)


_BASE_SPECS: dict[str, PaperSpec] = {
    "lined": PaperSpec(
        kind="lined",
        x_left=_LINED_MARGIN_X + 22.0,
        x_right=W - 96.0,
        y_start=_RULE_TOP + _RULE_PITCH,
        y_start_next=_RULE_TOP + _RULE_PITCH,
        y_bottom=H - 150.0,
        line_pitch=_RULE_PITCH,
        grid_step=_RULE_PITCH,
        word_scale=2.04,
        word_gap=(17, 23),
        header_y=_RULE_TOP + _RULE_PITCH,
        header_lines=3,
    ),
    "grid": PaperSpec(
        kind="grid",
        x_left=_GRID_X0 + 2 * _GRID_STEP,
        x_right=_GRID_X0 + (_GRID_COLS - 2) * _GRID_STEP,
        y_start=_GRID_Y0 + 6 * _GRID_STEP,
        y_start_next=_GRID_Y0 + 4 * _GRID_STEP,
        y_bottom=_GRID_Y0 + (_GRID_ROWS - 3) * _GRID_STEP,
        line_pitch=2 * _GRID_STEP,
        grid_step=_GRID_STEP,
        word_scale=1.70,
        word_gap=(12, 20),
        header_y=_GRID_Y0 + 4 * _GRID_STEP,
        header_lines=3,
    ),
    "dotgrid": PaperSpec(
        kind="dotgrid",
        x_left=_GRID_X0 + 2 * _GRID_STEP,
        x_right=_GRID_X0 + (_GRID_COLS - 2) * _GRID_STEP,
        y_start=_GRID_Y0 + 6 * _GRID_STEP,
        y_start_next=_GRID_Y0 + 4 * _GRID_STEP,
        y_bottom=_GRID_Y0 + (_GRID_ROWS - 3) * _GRID_STEP,
        line_pitch=2 * _GRID_STEP,
        grid_step=_GRID_STEP,
        word_scale=1.74,
        word_gap=(12, 20),
        header_y=_GRID_Y0 + 4 * _GRID_STEP,
        header_lines=3,
    ),
    "blank": PaperSpec(
        kind="blank",
        x_left=150.0,
        x_right=W - 150.0,
        y_start=330.0,
        y_start_next=300.0,
        y_bottom=H - 160.0,
        line_pitch=90.0,
        grid_step=None,
        word_scale=1.88,
        word_gap=(12, 20),
        header_y=300.0,
        header_lines=3,
    ),
    "oblique": PaperSpec(
        kind="oblique",
        x_left=150.0,
        x_right=W - 110.0,
        y_start=_OBLIQUE_TOP + _OBLIQUE_PITCH,
        y_start_next=_OBLIQUE_TOP + _OBLIQUE_PITCH,
        y_bottom=H - 160.0,
        line_pitch=_OBLIQUE_PITCH,
        grid_step=_OBLIQUE_PITCH,
        word_scale=1.85,
        word_gap=(12, 20),
        header_y=_OBLIQUE_TOP + _OBLIQUE_PITCH,
        header_lines=3,
    ),
}


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------


def normalize_paper_kind(name: str) -> str:
    """Return the canonical paper id.

    Built-in ids and aliases are lower-cased and resolved (``liniya`` -> ``lined``).
    ``custom:<file>`` ids pass through unchanged. Unknown names raise ``ValueError``.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Paper name must be a non-empty string")
    raw = name.strip()
    if raw.lower().startswith(CUSTOM_PREFIX):
        fname = raw[len(CUSTOM_PREFIX):].strip()
        if not fname or "/" in fname or "\\" in fname or fname.startswith("."):
            raise ValueError(f"Invalid custom template name: {name!r}")
        return CUSTOM_PREFIX + fname
    key = raw.lower()
    key = PAPER_ALIASES.get(key, key)
    if key not in BUILTIN_PAPERS:
        raise ValueError(f"Unknown paper template {name!r}; expected one of {', '.join(BUILTIN_PAPERS)} or custom:<file>")
    return key


def is_custom(kind: str) -> bool:
    return kind.startswith(CUSTOM_PREFIX)


def list_custom_templates(directory: Optional[Path] = None) -> list[Path]:
    """Custom blank images available in ``<DATA_DIR>/templates`` (sorted by name)."""
    d = Path(directory) if directory is not None else config.templates_dir()
    if not d.exists():
        return []
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in config.IMAGE_EXTENSIONS)


def list_papers() -> dict:
    """Builtin + custom paper ids, plus whether scanned paper is available."""
    return {
        "builtin": [{"id": k, "custom": False} for k in BUILTIN_PAPERS],
        "custom": [{"id": CUSTOM_PREFIX + p.name, "file": p.name, "custom": True} for p in list_custom_templates()],
        "scanned_available": scanned_paper_available(),
        "aliases": dict(PAPER_ALIASES),
    }


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def _custom_sidecar(path: Path) -> dict:
    for cand in (path.with_suffix(path.suffix + ".json"), path.with_suffix(".json")):
        if cand.exists():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
            except (OSError, ValueError):
                return {}
    return {}


def get_paper_spec(kind: str, show_header: bool = False) -> PaperSpec:
    """Layout geometry for a paper id. With ``show_header`` the body starts below the header block."""
    canon = normalize_paper_kind(kind)
    if is_custom(canon):
        path = config.templates_dir() / canon[len(CUSTOM_PREFIX):]
        side = _custom_sidecar(path)
        base_kind = side.get("base", "blank")
        try:
            base_kind = normalize_paper_kind(base_kind)
        except ValueError:
            base_kind = "blank"
        if is_custom(base_kind):
            base_kind = "blank"
        spec = replace(_BASE_SPECS[base_kind], kind=canon)
        allowed = {"x_left", "x_right", "y_start", "y_start_next", "y_bottom", "line_pitch", "grid_step", "word_scale", "header_y", "header_lines"}
        overrides = {k: side[k] for k in allowed if k in side}
        if "word_gap" in side and isinstance(side["word_gap"], (list, tuple)) and len(side["word_gap"]) == 2:
            overrides["word_gap"] = (int(side["word_gap"][0]), int(side["word_gap"][1]))
        if overrides:
            spec = replace(spec, **overrides)
    else:
        spec = _BASE_SPECS[canon]
    if show_header and spec.header_lines > 0:
        shift = spec.line_pitch * spec.header_lines
        spec = replace(spec, y_start=spec.y_start + shift)
    return spec


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _paper_base(seed: int, tone: float = 252.5) -> np.ndarray:
    """Off-white paper with a faint low-frequency tone drift and fibre grain."""
    rng = np.random.default_rng(seed)
    low = rng.normal(0.0, 0.5, size=(H // 180 + 2, W // 180 + 2)).astype(np.float32)
    low = cv2.resize(low, (W, H), interpolation=cv2.INTER_CUBIC)
    grain = rng.normal(0.0, 0.55, size=(H, W)).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (0, 0), 0.7)
    base = np.clip(tone + low + grain, 238.0, 255.0)
    rgb = np.stack([base + 0.4, base + 0.2, base - 0.6], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.float32)


def _ink_line_mask(lines: list[tuple[float, float, float, float]], thickness: float) -> np.ndarray:
    """Anti-aliased mask of straight lines rendered at 4x subpixel precision."""
    mask = np.zeros((H, W), dtype=np.uint8)
    shift = 2
    mul = 1 << shift
    th = max(1, int(round(thickness)))
    for x0, y0, x1, y1 in lines:
        cv2.line(
            mask,
            (int(round(x0 * mul)), int(round(y0 * mul))),
            (int(round(x1 * mul)), int(round(y1 * mul))),
            255,
            thickness=th,
            lineType=cv2.LINE_AA,
            shift=shift,
        )
    return mask.astype(np.float32) / 255.0


def _apply_ink(rgb: np.ndarray, mask: np.ndarray, color_rgb: tuple[int, int, int], strength: float) -> None:
    a = np.clip(mask * strength, 0.0, 1.0)[:, :, None]
    col = np.array(color_rgb, dtype=np.float32)[None, None, :]
    rgb *= 1.0 - a
    rgb += col * a


def _render_lined(rgb: np.ndarray, rng: random.Random) -> None:
    lines = []
    y = _RULE_TOP
    while y < H - 120:
        wob = rng.uniform(-0.25, 0.25)
        lines.append((0.0, y + wob, float(W), y + wob + rng.uniform(-0.3, 0.3)))
        y += _RULE_PITCH
    _apply_ink(rgb, _ink_line_mask(lines, 2.0), (150, 176, 214), 0.62)
    margin = [(_LINED_MARGIN_X, 0.0, _LINED_MARGIN_X + rng.uniform(-0.6, 0.6), float(H))]
    _apply_ink(rgb, _ink_line_mask(margin, 2.0), (222, 120, 128), 0.55)


def _render_grid(rgb: np.ndarray, rng: random.Random) -> None:
    lines = []
    for i in range(_GRID_COLS + 1):
        x = _GRID_X0 + i * _GRID_STEP
        lines.append((x, _GRID_Y0, x + rng.uniform(-0.2, 0.2), _GRID_Y0 + _GRID_ROWS * _GRID_STEP))
    for j in range(_GRID_ROWS + 1):
        y = _GRID_Y0 + j * _GRID_STEP
        lines.append((_GRID_X0, y, _GRID_X0 + _GRID_COLS * _GRID_STEP, y + rng.uniform(-0.2, 0.2)))
    _apply_ink(rgb, _ink_line_mask(lines, 1.0), (150, 175, 210), 0.50)


def _render_dotgrid(rgb: np.ndarray, rng: random.Random) -> None:
    mask = np.zeros((H, W), dtype=np.uint8)
    shift = 2
    mul = 1 << shift
    for i in range(_GRID_COLS + 1):
        for j in range(_GRID_ROWS + 1):
            x = _GRID_X0 + i * _GRID_STEP
            y = _GRID_Y0 + j * _GRID_STEP
            cv2.circle(mask, (int(round(x * mul)), int(round(y * mul))), int(2.3 * mul), 255, -1, lineType=cv2.LINE_AA, shift=shift)
    _apply_ink(rgb, mask.astype(np.float32) / 255.0, (150, 155, 165), 0.55)


def _render_blank(rgb: np.ndarray, rng: random.Random) -> None:
    return None


def _render_oblique(rgb: np.ndarray, rng: random.Random) -> None:
    main, helper = [], []
    y = _OBLIQUE_TOP
    while y < H - 140:
        main.append((0.0, y, float(W), y + rng.uniform(-0.3, 0.3)))
        helper.append((0.0, y - _OBLIQUE_PITCH * 0.36, float(W), y - _OBLIQUE_PITCH * 0.36 + rng.uniform(-0.3, 0.3)))
        y += _OBLIQUE_PITCH
    _apply_ink(rgb, _ink_line_mask(main, 2.0), (150, 176, 214), 0.60)
    _apply_ink(rgb, _ink_line_mask(helper, 1.4), (170, 190, 220), 0.40)
    slant = np.tan(np.deg2rad(25.0))  # guides lean 65 degrees from horizontal
    y_top, y_bot = _OBLIQUE_TOP - _OBLIQUE_PITCH * 0.36, y - _OBLIQUE_PITCH
    span = y_bot - y_top
    guides = []
    x = -span * slant
    while x < W:
        guides.append((x, y_bot, x + span * slant, y_top))
        x += 120.0
    _apply_ink(rgb, _ink_line_mask(guides, 1.3), (170, 190, 220), 0.34)


_RENDERERS = {
    "lined": _render_lined,
    "grid": _render_grid,
    "dotgrid": _render_dotgrid,
    "blank": _render_blank,
    "oblique": _render_oblique,
}


@lru_cache(maxsize=12)
def _render_builtin_cached(canon: str, page_seed: int) -> np.ndarray:
    rgb = _paper_base(page_seed)
    _RENDERERS[canon](rgb, random.Random(page_seed))
    out = np.clip(rgb, 0, 255).astype(np.uint8)
    out.setflags(write=False)
    return out


def render_paper(kind: str, page_index: int = 0, seed: int = 0) -> np.ndarray:
    """Render a blank sheet as an RGB uint8 array of shape ``(2924, 2067, 3)``.

    Built-in papers are procedural (``seed`` and ``page_index`` vary the paper grain);
    ``custom:<file>`` loads and resizes the user's template.
    """
    canon = normalize_paper_kind(kind)
    if is_custom(canon):
        return load_custom_template(config.templates_dir() / canon[len(CUSTOM_PREFIX):])
    page_seed = (int(seed) * 7919 + int(page_index) * 104729 + sum(ord(c) for c in canon)) & 0x7FFFFFFF
    return _render_builtin_cached(canon, page_seed).copy()


def load_custom_template(path: Path) -> np.ndarray:
    """Load a user template image and fit it to A4 at 250 DPI."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Custom template not found: {path}")
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"))
    if arr.shape[:2] != (H, W):
        interp = cv2.INTER_AREA if arr.shape[0] > H else cv2.INTER_CUBIC
        arr = cv2.resize(arr, (W, H), interpolation=interp)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def paper_preview(kind: str, width: int = 360) -> np.ndarray:
    """Downscaled RGB preview of a paper (for UI thumbnails)."""
    width = int(max(64, min(W, width)))
    rgb = render_paper(kind, 0, seed=1)
    height = int(round(H * width / float(W)))
    return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Scanned paper
# ---------------------------------------------------------------------------


def scanned_paper_available(directory: Optional[Path] = None) -> bool:
    d = Path(directory) if directory is not None else config.scanned_paper_dir()
    return d.exists() and any(p.suffix.lower() in config.IMAGE_EXTENSIONS for p in d.iterdir() if p.is_file())


def _normalize_slot_key(key: str) -> str:
    base, _, page = key.rpartition("_")
    if not base or page not in ("p1", "p2"):
        return key
    try:
        return f"{normalize_paper_kind(base)}_{page}"
    except ValueError:
        return key


def load_scanned_alignment(directory: Optional[Path] = None) -> dict[str, list[dict]]:
    """Read ``alignment.json`` (keys normalized through :data:`PAPER_ALIASES`)."""
    d = Path(directory) if directory is not None else config.scanned_paper_dir()
    path = d / "alignment.json"
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, list[dict]] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, list):
                out.setdefault(_normalize_slot_key(str(k)), []).extend(x for x in v if isinstance(x, dict) and "file" in x)
    return out


@dataclass
class PageBackground:
    rgb: np.ndarray
    affine: Optional[np.ndarray]
    """2x3 matrix mapping canonical ink coordinates onto the background, or ``None``."""
    is_scan: bool
    source: str


class PaperBook:
    """Hands out page backgrounds for one document.

    Scan variants for each slot are drawn without replacement (shuffled deck) so
    consecutive pages use different physical sheets when several are available.
    """

    def __init__(self, kind: str, use_scanned: bool = False, seed: int = 0, scanned_dir: Optional[Path] = None) -> None:
        self.kind = normalize_paper_kind(kind)
        self.seed = int(seed)
        self.rng = random.Random(self.seed ^ 0x5CA1AB1E)
        self.scanned_dir = Path(scanned_dir) if scanned_dir is not None else config.scanned_paper_dir()
        self.use_scanned = bool(use_scanned) and scanned_paper_available(self.scanned_dir)
        self._align = load_scanned_alignment(self.scanned_dir) if self.use_scanned else {}
        self._decks: dict[str, list[dict]] = {}
        self._cache: dict[int, PageBackground] = {}

    def _scan_candidates(self, slot: str) -> list[dict]:
        if slot in self._align:
            return [v for v in self._align[slot] if (self.scanned_dir / v["file"]).exists()]
        # No alignment entry: fall back to files named after the slot or paper kind.
        base = self.kind[len(CUSTOM_PREFIX):] if is_custom(self.kind) else self.kind
        files = [p for p in sorted(self.scanned_dir.iterdir()) if p.is_file() and p.suffix.lower() in config.IMAGE_EXTENSIONS]
        named = [p for p in files if p.stem.lower().startswith(slot)] or [p for p in files if p.stem.lower().startswith(base)]
        return [{"file": p.name} for p in named]

    def page(self, page_index: int) -> PageBackground:
        if page_index in self._cache:
            return self._cache[page_index]
        bg: Optional[PageBackground] = None
        if self.use_scanned:
            slot = f"{self.kind}_{'p1' if page_index == 0 else 'p2'}"
            cands = self._scan_candidates(slot)
            if not cands and page_index > 0:
                cands = self._scan_candidates(f"{self.kind}_p1")
            if cands:
                deck = self._decks.get(slot)
                if not deck:
                    deck = list(cands)
                    self.rng.shuffle(deck)
                    self._decks[slot] = deck
                chosen = deck.pop()
                path = self.scanned_dir / chosen["file"]
                with Image.open(path) as im:
                    rgb = np.asarray(im.convert("RGB")).copy()
                aff = chosen.get("digital_to_scan_affine")
                affine = np.asarray(aff, dtype=np.float32).reshape(2, 3).copy() if aff is not None else None
                sh, sw = rgb.shape[:2]
                if (sh, sw) != (H, W):
                    rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
                    if affine is not None:
                        affine[0, :] *= float(W) / float(max(1, sw))
                        affine[1, :] *= float(H) / float(max(1, sh))
                bg = PageBackground(rgb=rgb, affine=affine, is_scan=True, source=str(path))
        if bg is None:
            bg = PageBackground(rgb=render_paper(self.kind, page_index, self.seed), affine=None, is_scan=False, source=self.kind)
        self._cache[page_index] = bg
        return bg

    def map_ink(self, ink: np.ndarray, bg: PageBackground) -> np.ndarray:
        """Warp canonical page ink onto the background coordinate frame."""
        h, w = bg.rgb.shape[:2]
        if bg.affine is not None:
            out = cv2.warpAffine(ink.astype(np.float32), bg.affine, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            return np.clip(out, 0.0, 1.0)
        if ink.shape[:2] != (h, w):
            return np.clip(cv2.resize(ink.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
        return ink
