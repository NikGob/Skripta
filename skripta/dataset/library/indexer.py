"""Incremental import of scan sources: file discovery, page rendering, embeddings.

For every enabled source the indexer walks its folder, imports new or changed
files (PDFs are rendered to page PNGs with PyMuPDF; images are used in place),
embeds each page and stores everything in the library database. Re-running
only touches files whose mtime/size changed.

CLI::

    python -m skripta.dataset.library.indexer --add-source NAME PATH
    python -m skripta.dataset.library.indexer --scan
    python -m skripta.dataset.library.indexer --search "physics notes"
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ... import config
from . import library_config
from .embedder import ClipstralEmbedder
from .storage import LibraryStorage

__all__ = ["ImportStats", "IncrementalIndexer", "main"]

SUPPORTED_SUFFIXES = {".pdf"} | config.IMAGE_EXTENSIONS


@dataclass
class ImportStats:
    """Counters for one indexing run."""

    files_seen: int = 0
    files_imported: int = 0
    pages_indexed: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "files_seen": self.files_seen,
            "files_imported": self.files_imported,
            "pages_indexed": self.pages_indexed,
            "errors": list(self.errors),
        }


def _render_pdf_pages(pdf_path: Path, out_dir: Path, dpi: int = library_config.PDF_RENDER_DPI) -> list[Path]:
    """Render every PDF page to a PNG in ``out_dir`` (lazy PyMuPDF import)."""
    import fitz  # PyMuPDF

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            out = out_dir / f"page_{i:04d}.png"
            pix.save(str(out))
            written.append(out)
    return written


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return int(im.width), int(im.height)


class IncrementalIndexer:
    """Walks sources, imports new/changed scans and keeps page embeddings fresh."""

    def __init__(self, storage: "LibraryStorage | None" = None, embedder: "ClipstralEmbedder | None" = None) -> None:
        self.storage = storage or LibraryStorage()
        self.embedder = embedder or ClipstralEmbedder()

    # -- import ------------------------------------------------------------------

    def scan_source(self, source: dict, stats: ImportStats) -> None:
        """Index one source row (folder or single file)."""
        root = Path(source["path"])
        source_id = int(source["id"])
        if not root.exists():
            stats.errors.append(f"missing source path: {root}")
            return

        files: list[Path] = []
        if root.is_file():
            files = [root] if root.suffix.lower() in SUPPORTED_SUFFIXES else []
        else:
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES:
                    files.append(p)

        for path in files:
            stats.files_seen += 1
            scan_id: int | None = None
            try:
                st = path.stat()
                existing = self.storage.get_scan_by_path(path)
                active_mid = self.embedder.active_model_id
                if (
                    existing
                    and existing.get("status") == "ok"
                    and abs(float(existing["mtime"]) - st.st_mtime) < 1.0
                    and int(existing["size"]) == st.st_size
                ):
                    if self.storage.scan_has_embeddings(int(existing["id"]), active_mid):
                        continue  # unchanged and already embedded in the active model space
                    # Re-embed existing pages under the newly active model without re-rendering
                    pages = self.storage.list_pages(int(existing["id"]))
                    if pages:
                        self._embed_pages([int(p["id"]) for p in pages], [Path(p["image_path"]) for p in pages])
                        stats.pages_indexed += len(pages)
                        continue
                rel = str(path.relative_to(root)) if path != root else path.name
                scan_id = self.storage.upsert_scan(source_id, path, rel, st.st_mtime, st.st_size, 0, status="pending")
                self._import_pages(scan_id, path, stats)
            except Exception as exc:  # keep indexing the rest of the folder
                if scan_id is not None:
                    self.storage.set_scan_status(scan_id, "error")
                stats.errors.append(f"{path.name}: {exc}")
        self.storage.touch_source(source_id)

    def _import_pages(self, scan_id: int, path: Path, stats: ImportStats) -> None:
        """Render (if PDF) and index the pages of one scan file."""
        cache_root = library_config.pages_cache_dir().resolve()
        if library_config.is_pdf(path):
            page_paths = _render_pdf_pages(path, library_config.pages_cache_dir() / f"scan_{scan_id}")
        else:
            page_paths = [path]

        page_ids: list[int] = []
        for idx, page_path in enumerate(page_paths):
            try:
                w, h = _image_size(page_path)
            except Exception:
                w = h = 0
            page_id = self.storage.add_page(scan_id, idx, page_path, w, h)
            page_ids.append(page_id)

        stale = self.storage.prune_scan_pages(scan_id, len(page_paths))
        for row in stale:
            try:
                stale_img = Path(row["image_path"]).resolve()
                if stale_img.is_file() and cache_root in stale_img.parents:
                    stale_img.unlink(missing_ok=True)
            except Exception:
                pass

        # Invalidate old embeddings from every model space before writing the refreshed vectors.
        self.storage.delete_page_embeddings(page_ids)
        if page_ids:
            self._embed_pages(page_ids, page_paths)
            stats.pages_indexed += len(page_ids)
        stats.files_imported += 1
        self.storage.set_scan_pages(scan_id, len(page_paths))
        self.storage.set_scan_status(scan_id, "ok")

    def _embed_pages(self, page_ids: list[int], page_paths: list[Path]) -> None:
        """Embed page images (L2-normalized) and persist the vectors under the actual active model space."""
        vectors = self.embedder.embed_images(page_paths)
        model_id = self.embedder.active_model_id
        for page_id, vec in zip(page_ids, vectors):
            self.storage.save_embedding("page", page_id, model_id, vec)

    def scan_all(self, source_id: "int | None" = None) -> ImportStats:
        """Index every enabled source (or one source when ``source_id`` is given)."""
        stats = ImportStats()
        sources = self.storage.list_sources()
        for source in sources:
            if source_id is not None and int(source["id"]) != int(source_id):
                continue
            if not source.get("enabled", 1):
                continue
            self.scan_source(source, stats)
        return stats

    # -- search --------------------------------------------------------------------

    def search(self, query: str, k: int = 24) -> list[dict]:
        """Semantic search over indexed pages; returns page rows with scores."""
        if not query.strip():
            return self.recent_pages(k)
        q = self.embedder.embed_texts([query])[0]
        model_id = self.embedder.active_model_id
        ids, matrix = self.storage.load_embeddings("page", model_id, expected_dim=int(q.shape[0]))
        if matrix.size == 0:
            return self.recent_pages(k)
        scores = matrix @ q.astype(matrix.dtype)
        order = np.argsort(-scores)[:k]
        pages = {p["id"]: p for p in self.storage.list_pages()}
        results = []
        for i in order:
            page = pages.get(int(ids[int(i)]))
            if page:
                page = dict(page)
                page["score"] = float(scores[int(i)])
                results.append(page)
        return results

    def recent_pages(self, k: int = 24) -> list[dict]:
        """Most recently indexed pages (used when no embeddings exist yet)."""
        pages = self.storage.list_pages()
        return list(reversed(pages[-k:]))

    def reindex_embeddings(self) -> int:
        """Recompute every page embedding (e.g. after switching embed models)."""
        pages = self.storage.list_pages()
        pairs = [(int(p["id"]), Path(p["image_path"])) for p in pages if Path(p["image_path"]).exists()]
        if not pairs:
            return 0
        self._embed_pages([i for i, _p in pairs], [p for _i, p in pairs])
        return len(pairs)


def main(argv: "list[str] | None" = None) -> int:
    """CLI: add sources, run incremental scans, or search the library."""
    parser = argparse.ArgumentParser(
        prog="python -m skripta.dataset.library.indexer",
        description="Incremental scan-library indexer (sources are stored in the library DB).",
    )
    parser.add_argument("--add-source", nargs=2, metavar=("NAME", "PATH"), help="Register a source folder/file and index it")
    parser.add_argument("--scan", action="store_true", help="Index all enabled sources incrementally")
    parser.add_argument("--source-id", type=int, default=None, help="Restrict --scan to one source id")
    parser.add_argument("--rebuild-embeddings", action="store_true", help="Recompute all page embeddings")
    parser.add_argument("--search", default=None, metavar="QUERY", help="Semantic search over indexed pages")
    parser.add_argument("--top", type=int, default=10, help="Results for --search (default 10)")
    parser.add_argument("--db", default=None, help="Override the library database path")
    args = parser.parse_args(argv)

    library_config.ensure_library_dirs()
    storage = LibraryStorage(Path(args.db)) if args.db else LibraryStorage()
    try:
        if args.add_source:
            name, path = args.add_source
            source_id = storage.add_source(name, path)
            print(f"added source '{name}' (id {source_id})")
            indexer = IncrementalIndexer(storage)
            stats = indexer.scan_all(source_id=source_id)
            print(f"indexed: {stats.as_dict()}")
            return 0
        if args.scan or args.source_id is not None:
            indexer = IncrementalIndexer(storage)
            stats = indexer.scan_all(source_id=args.source_id)
            print(f"indexed: {stats.as_dict()}")
            return 0
        if args.rebuild_embeddings:
            indexer = IncrementalIndexer(storage)
            n = indexer.reindex_embeddings()
            print(f"re-embedded {n} pages")
            return 0
        if args.search:
            indexer = IncrementalIndexer(storage)
            for page in indexer.search(args.search, k=args.top):
                print(f"{page['score'] if 'score' in page else 0.0: .3f}  {page['image_path']}")
            return 0
        parser.print_help()
        sources = storage.list_sources()
        if sources:
            print("\nregistered sources:")
            for s in sources:
                print(f"  [{s['id']}] {s['name']}: {s['path']}")
        else:
            print("\nno sources registered yet; use --add-source NAME PATH")
        return 0
    finally:
        storage.close()


if __name__ == "__main__":
    raise SystemExit(main())
