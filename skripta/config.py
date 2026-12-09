"""Central configuration: data locations, page geometry and model identifiers.

Every path is resolved at call time from the ``SKRIPTA_DATA_DIR`` environment
variable so the same code works from a source checkout, a pip install, the
desktop app, or a test run with a temporary directory.

Data directory layout (all optional; created on demand)::

    <DATA_DIR>/
      models/            fine-tuned Emuru checkpoints (*.pt) and CRNN aligners
      styles/            style reference pool (style_refs.json or *.png + *.txt pairs)
      glyph_bank/        optional spotless glyph bank (manifest.json + crops)
      templates/         custom blank paper images (*.png / *.jpg)
      scanned_paper/     real scanned blank sheets + optional alignment.json
      datasets/          dataset builder outputs
      outputs/           CLI generation outputs
      app/               desktop studio database, jobs and issue crops
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Page geometry
# ---------------------------------------------------------------------------
PAGE_DPI = 250
A4_WIDTH_PX = 2067
A4_HEIGHT_PX = 2924
A4_SIZE_PX = (A4_WIDTH_PX, A4_HEIGHT_PX)
MM_PER_INCH = 25.4


def mm_to_px(mm: float, dpi: int = PAGE_DPI) -> float:
    """Convert millimetres to pixels at ``dpi``."""
    return float(mm) * dpi / MM_PER_INCH


# ---------------------------------------------------------------------------
# Model identifiers
# ---------------------------------------------------------------------------
EMURU_REPO_ID = "blowing-up-groundhogs/emuru"
DEFAULT_TROCR_MODELS = {
    "ru": "kazars24/trocr-base-handwritten-ru",
    "en": "microsoft/trocr-base-handwritten",
}
CLIPSTRAL_MODEL_ID = "mistralai/Mistral-Multimodal-Embed-1B"

# ---------------------------------------------------------------------------
# Desktop studio
# ---------------------------------------------------------------------------
DEFAULT_STUDIO_HOST = "127.0.0.1"
DEFAULT_STUDIO_PORT = 8795

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

_PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _PACKAGE_DIR.parent


def studio_port() -> int:
    try:
        return int(os.environ.get("SKRIPTA_PORT", DEFAULT_STUDIO_PORT))
    except ValueError:
        return DEFAULT_STUDIO_PORT


def get_data_dir() -> Path:
    """Resolve the data root.

    Priority: ``SKRIPTA_DATA_DIR`` env var, then ``./data`` next to a source
    checkout (when ``pyproject.toml`` sits beside the package), then
    ``~/.skripta``.
    """
    env = os.environ.get("SKRIPTA_DATA_DIR", "").strip()
    if env:
        p = Path(env).expanduser()
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        return p
    if (PROJECT_ROOT / "pyproject.toml").exists():
        return PROJECT_ROOT / "data"
    return Path.home() / ".skripta"


def models_dir() -> Path:
    return get_data_dir() / "models"


def styles_dir() -> Path:
    return get_data_dir() / "styles"


def style_refs_path() -> Path:
    return styles_dir() / "style_refs.json"


def glyph_bank_dir() -> Path:
    return get_data_dir() / "glyph_bank"


def templates_dir() -> Path:
    return get_data_dir() / "templates"


def scanned_paper_dir() -> Path:
    return get_data_dir() / "scanned_paper"


def datasets_dir() -> Path:
    return get_data_dir() / "datasets"


def outputs_dir() -> Path:
    return get_data_dir() / "outputs"


def app_data_dir() -> Path:
    return get_data_dir() / "app"


def ensure_data_dirs() -> Path:
    """Create the standard data sub-directories and return the data root."""
    root = get_data_dir()
    for d in (
        root,
        models_dir(),
        styles_dir(),
        glyph_bank_dir(),
        templates_dir(),
        scanned_paper_dir(),
        datasets_dir(),
        outputs_dir(),
        app_data_dir(),
    ):
        d.mkdir(parents=True, exist_ok=True)
    return root


from dataclasses import dataclass

_INTERMEDIATE_NAMES = {"best_ema_val.pt", "best_val.pt", "checkpoint.pt", "latest.pt"}
_INTERMEDIATE_TOKENS = ("_latest", "_stage", "_step", "ema_val", "tmp_")


@dataclass(frozen=True)
class CheckpointInfo:
    """Metadata for a discovered Emuru checkpoint under ``models/``."""

    path: Path
    kind: str  # "text" or "stem"
    version: str
    size_mb: float
    modified_at: float
    folder: str
    is_intermediate: bool = False


def is_intermediate_checkpoint(path: Path) -> bool:
    """Return True for intermediate training snapshots that should not auto-select over finished models."""
    name = path.name.lower()
    if name in _INTERMEDIATE_NAMES:
        return True
    if any(tok in name for tok in _INTERMEDIATE_TOKENS):
        return True
    return False


def classify_checkpoint_kind(path: Path, models_root: Path | None = None) -> str:
    """Classify a checkpoint as ``stem`` or ``text`` from filename and relative folder path."""
    rel = path.name.lower()
    if models_root is not None:
        try:
            rel = path.relative_to(models_root).as_posix().lower()
        except ValueError:
            rel = path.as_posix().lower()
    else:
        rel = f"{path.parent.name}/{path.name}".lower()
    if "stem" in rel or "math" in rel:
        return "stem"
    return "text"


def _checkpoint_version_tag(name: str) -> str:
    low = name.lower()
    for tag in ("v5", "v4", "v3", "v2", "v1"):
        if tag in low:
            return tag
    return "custom"


def discover_checkpoints(
    models_root: Path | None = None,
    *,
    min_bytes: int = 0,
    include_intermediate: bool = False,
) -> list[CheckpointInfo]:
    """Scan ``models/`` for Emuru checkpoints, excluding CRNN aligners and (by default) training intermediates."""
    root = Path(models_root) if models_root is not None else models_dir()
    if not root.exists():
        return []
    found: list[CheckpointInfo] = []
    for p in root.rglob("*.pt"):
        if not p.is_file():
            continue
        name = p.name.lower()
        if "crnn" in name or "aligner" in name:
            continue
        intermediate = is_intermediate_checkpoint(p)
        if intermediate and not include_intermediate:
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        if min_bytes > 0 and st.st_size < min_bytes:
            continue
        found.append(
            CheckpointInfo(
                path=p,
                kind=classify_checkpoint_kind(p, root),
                version=_checkpoint_version_tag(p.name),
                size_mb=round(st.st_size / 1e6, 1),
                modified_at=st.st_mtime,
                folder=p.parent.name,
                is_intermediate=intermediate,
            )
        )
    found.sort(key=lambda c: c.modified_at, reverse=True)
    return found


def pick_preferred_checkpoint(candidates: list[CheckpointInfo], preferred_id: str = "") -> CheckpointInfo | None:
    """Select the active checkpoint from ``candidates`` (honouring explicit selection, else newest master/final)."""
    if not candidates:
        return None
    if preferred_id:
        for c in candidates:
            if str(c.path) == preferred_id:
                return c
    non_inter = [c for c in candidates if not c.is_intermediate]
    pool = non_inter or candidates
    for ver in ("v5", "v4", "v3", "v2", "v1"):
        for c in pool:
            if c.version == ver and ("master" in c.path.name.lower() or "final" in c.path.name.lower()):
                return c
        for c in pool:
            if c.version == ver:
                return c
    return pool[0]


def default_checkpoint(kind: str = "text", models_root: Path | None = None) -> Path | None:
    """Return the best finished checkpoint in ``models/`` matching ``kind`` (``text`` or ``stem``)."""
    all_ckpts = discover_checkpoints(models_root, include_intermediate=False)
    matching = [c for c in all_ckpts if c.kind == kind]
    picked = pick_preferred_checkpoint(matching)
    return picked.path if picked is not None else None


def default_aligner(kind: str = "text") -> Path | None:
    """Return a CRNN aligner checkpoint for OCR reranking, if one exists in ``models/``."""
    root = models_dir()
    if not root.exists():
        return None
    preferred = ["crnn_stem.pt", "aligner_crnn_stem.pt"] if kind == "stem" else ["crnn_text.pt", "aligner_crnn.pt"]
    for name in preferred:
        p = root / name
        if p.exists():
            return p
    cands = [p for p in root.rglob("*.pt") if "crnn" in p.name.lower() and (("stem" in p.name.lower()) == (kind == "stem"))]
    if not cands:
        cands = [p for p in root.rglob("*.pt") if "crnn" in p.name.lower()]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None
