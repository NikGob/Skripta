"""Optional scan library: source indexing, semantic search and crop curation.

The library turns folders of scans (PDFs and images) into a searchable,
curatable collection:

- :mod:`.library_config` -- paths and server settings (under the data dir)
- :mod:`.embedder` -- multimodal text/image embeddings (lazy torch import)
- :mod:`.storage` -- SQLite persistence for sources, scans, pages and crops
- :mod:`.indexer` -- incremental import + embedding pipeline (CLI)
- :mod:`.server` -- FastAPI curation UI (``python -m skripta.dataset.library.server``)

Importing this package is cheap; torch and PyMuPDF are imported lazily by the
modules that use them.
"""

from __future__ import annotations

__all__ = ["library_config", "embedder", "storage", "indexer", "server"]
