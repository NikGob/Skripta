"""Paths and settings for the optional scan library.

Everything lives under ``<data dir>/library`` (see
:func:`skripta.config.get_data_dir`), so the library never depends
on personal folders: scan sources are user-added rows in the library database.
The only optional default suggestion is the current user's Downloads folder,
and only when it exists.
"""

from __future__ import annotations

import os
from pathlib import Path

from ... import config

DEFAULT_LIBRARY_HOST = "127.0.0.1"
DEFAULT_LIBRARY_PORT = 8789
EMBED_DIM_FALLBACK = 512
PDF_RENDER_DPI = 110
THUMB_SIZE = 224


def library_dir() -> Path:
    """Root directory of the scan library (under the shared data dir)."""
    return config.get_data_dir() / "library"


def db_path() -> Path:
    """SQLite database file holding sources, scans, pages, crops, embeddings."""
    return library_dir() / "library.sqlite3"


def pages_cache_dir() -> Path:
    """Rendered page PNGs for PDF imports (cache, safe to delete)."""
    return library_dir() / "pages"


def crops_dir() -> Path:
    """Curated word crops exported for dataset building."""
    return library_dir() / "crops"


def embed_model_id() -> str:
    """Hugging Face id of the multimodal embedding model."""
    return config.CLIPSTRAL_MODEL_ID


def host() -> str:
    return str(os.environ.get("SKRIPTA_LIBRARY_HOST", DEFAULT_LIBRARY_HOST))


def port() -> int:
    try:
        return int(os.environ.get("SKRIPTA_LIBRARY_PORT", DEFAULT_LIBRARY_PORT))
    except ValueError:
        return DEFAULT_LIBRARY_PORT


def ensure_library_dirs() -> Path:
    """Create the library directories and return the library root."""
    root = library_dir()
    for d in (root, pages_cache_dir(), crops_dir()):
        d.mkdir(parents=True, exist_ok=True)
    return root


def suggested_source_dirs() -> list[Path]:
    """Neutral suggestions for the 'add source' dialog (never auto-added).

    Sources themselves always come from the database; this list only
    pre-fills a picker with the user's own Downloads folder when present.
    """
    candidates = [Path.home() / "Downloads"]
    return [p for p in candidates if p.is_dir()]


def is_pdf(path: Path | str) -> bool:
    return str(path).lower().endswith((".pdf",))
