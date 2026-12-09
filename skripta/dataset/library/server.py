"""FastAPI curation server for the scan library.

Serves a small single-file UI (``static/index.html``) and a JSON API over the
library database: source management, incremental scans, semantic page search,
page browsing, crop drawing/rating and dataset export.

Run with::

    python -m skripta.dataset.library.server [--port 8789]
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import re
import threading
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from . import library_config
from .indexer import ImportStats, IncrementalIndexer
from .storage import LibraryStorage

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_ALLOWED_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$", re.IGNORECASE)
_ALLOWED_HOST_RE = re.compile(r"^(127\.0\.0\.1|localhost|\[::1\]|testserver)(:\d+)?$", re.IGNORECASE)


def _referer_origin(referer: str) -> str:
    if not referer:
        return ""
    parsed = urlsplit(referer)
    if not parsed.scheme or not parsed.netloc:
        return ""
    return f"{parsed.scheme}://{parsed.netloc}"


class SourceIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    path: str = Field(min_length=1)


class SourcePatch(BaseModel):
    enabled: bool


class CropIn(BaseModel):
    page_id: int
    x0: int
    y0: int
    x1: int
    y1: int
    text: str = ""
    tags: list[str] = Field(default_factory=list)
    split: str = "unsorted"


class CropPatch(BaseModel):
    text: "str | None" = None
    rating: "int | None" = None
    split: "str | None" = None
    tags: "list[str] | None" = None
    notes: "str | None" = None


class ExportIn(BaseModel):
    out_dir: "str | None" = None
    min_rating: int = 1
    split: "str | None" = None


class ScanRunner:
    """Runs one incremental scan at a time in a worker thread."""

    def __init__(self, storage: LibraryStorage) -> None:
        self._storage = storage
        self._lock = threading.Lock()
        self._thread: "threading.Thread | None" = None
        self.last: "dict | None" = None

    def start(self) -> bool:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
            return True

    def _run(self) -> None:
        indexer = IncrementalIndexer(self._storage)
        try:
            stats: ImportStats = indexer.scan_all()
            self.last = stats.as_dict()
        except Exception as exc:  # surface the failure in the status payload
            self.last = {"files_seen": 0, "files_imported": 0, "pages_indexed": 0, "errors": [str(exc)]}

    def status(self) -> dict:
        running = bool(self._thread is not None and self._thread.is_alive())
        return {"running": running, "last": self.last}


def create_app(db_path: "Path | str | None" = None) -> FastAPI:
    """Build the FastAPI app (separate storage path keeps tests isolated)."""
    library_config.ensure_library_dirs()
    storage = LibraryStorage(db_path) if db_path else LibraryStorage()
    runner = ScanRunner(storage)
    indexer = IncrementalIndexer(storage)
    app = FastAPI(title="Skripta scan library", docs_url="/api/docs")

    @app.middleware("http")
    async def _local_security_guard(request: Request, call_next):
        host = (request.headers.get("host") or "").strip()
        if host and not _ALLOWED_HOST_RE.match(host):
            return JSONResponse({"detail": "Invalid Host header"}, status_code=403)
        origin = (request.headers.get("origin") or "").strip()
        if origin and not _ALLOWED_ORIGIN_RE.match(origin):
            return JSONResponse({"detail": "Cross-origin requests are not allowed"}, status_code=403)
        ref_origin = _referer_origin((request.headers.get("referer") or "").strip())
        if ref_origin and not _ALLOWED_ORIGIN_RE.match(ref_origin):
            return JSONResponse({"detail": "Cross-origin referer is not allowed"}, status_code=403)
        fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if fetch_site == "cross-site":
            return JSONResponse({"detail": "Cross-site requests are not allowed"}, status_code=403)
        expected_token = (os.environ.get("SKRIPTA_TOKEN") or "").strip()
        if expected_token and request.url.path.startswith("/api/"):
            provided = (request.headers.get("x-skripta-token") or request.query_params.get("token") or "").strip()
            if not hmac.compare_digest(provided, expected_token):
                return JSONResponse({"detail": "Missing or invalid studio token"}, status_code=401)
        return await call_next(request)

    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    # -- UI -------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(_STATIC_DIR / "index.html")

    # -- state ------------------------------------------------------------------

    @app.get("/api/state")
    def state() -> dict:
        return {
            "counts": storage.counts(),
            "sources": storage.list_sources(),
            "suggestions": [str(p) for p in library_config.suggested_source_dirs()],
            "data_dir": str(library_config.library_dir()),
        }

    # -- sources -----------------------------------------------------------------

    @app.post("/api/sources")
    def add_source(payload: SourceIn) -> dict:
        try:
            source_id = storage.add_source(payload.name, payload.path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"source exists or invalid: {exc}") from exc
        return {"id": source_id, "sources": storage.list_sources()}

    @app.patch("/api/sources/{source_id}")
    def patch_source(source_id: int, payload: SourcePatch) -> dict:
        storage.set_source_enabled(source_id, payload.enabled)
        return {"sources": storage.list_sources()}

    @app.delete("/api/sources/{source_id}")
    def delete_source(source_id: int) -> dict:
        if not storage.remove_source(source_id):
            raise HTTPException(status_code=404, detail="source not found")
        return {"sources": storage.list_sources()}

    # -- scanning -------------------------------------------------------------------

    @app.post("/api/scan")
    def start_scan() -> dict:
        started = runner.start()
        return {"started": started, **runner.status()}

    @app.get("/api/scan/status")
    def scan_status() -> dict:
        return runner.status()

    @app.get("/api/scans")
    def scans(source_id: "int | None" = None) -> list[dict]:
        return storage.list_scans(source_id)

    # -- pages ---------------------------------------------------------------------

    @app.get("/api/pages")
    def pages(query: str = "", limit: int = 60) -> list[dict]:
        if query.strip():
            return indexer.search(query, k=limit)
        return indexer.recent_pages(limit)

    @app.get("/api/page_image/{page_id}")
    def page_image(page_id: int) -> FileResponse:
        page = storage.get_page(page_id)
        if page is None:
            raise HTTPException(status_code=404, detail="page not found")
        path = Path(page["image_path"])
        if not path.exists():
            raise HTTPException(status_code=410, detail="page image missing on disk")
        return FileResponse(path, media_type="image/png")

    # -- crops ------------------------------------------------------------------------

    @app.get("/api/crops")
    def crops(split: "str | None" = None, page_id: "int | None" = None) -> list[dict]:
        return storage.list_crops(split=split, page_id=page_id)

    @app.post("/api/crops")
    def add_crop(payload: CropIn) -> dict:
        page = storage.get_page(payload.page_id)
        if page is None:
            raise HTTPException(status_code=404, detail="page not found")
        crop_id = storage.add_crop(
            payload.page_id,
            payload.x0,
            payload.y0,
            payload.x1,
            payload.y1,
            payload.text.strip(),
            tags=payload.tags,
            split=payload.split,
        )
        return {"id": crop_id, "crops": storage.list_crops()}

    @app.patch("/api/crops/{crop_id}")
    def patch_crop(crop_id: int, payload: CropPatch) -> dict:
        if not storage.update_crop(
            crop_id,
            text=payload.text,
            rating=payload.rating,
            split=payload.split,
            tags=payload.tags,
            notes=payload.notes,
        ):
            raise HTTPException(status_code=404, detail="crop not found or nothing to update")
        return storage.list_crops()

    @app.delete("/api/crops/{crop_id}")
    def delete_crop(crop_id: int) -> dict:
        if not storage.delete_crop(crop_id):
            raise HTTPException(status_code=404, detail="crop not found")
        return storage.list_crops()

    # -- export -------------------------------------------------------------------------

    @app.post("/api/export")
    def export(payload: ExportIn) -> dict:
        """Write curated crops as PNG + txt pairs for dataset tools."""
        out_dir = Path(payload.out_dir) if payload.out_dir else library_config.crops_dir()
        crops_dir = out_dir / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)
        selected = [c for c in storage.list_crops(split=payload.split) if c["rating"] >= payload.min_rating]
        written = 0
        for crop in selected:
            page = storage.get_page(crop["page_id"])
            if page is None:
                continue
            src = Path(page["image_path"])
            if not src.exists():
                continue
            with Image.open(src) as im:
                arr = im.convert("L").crop((crop["x0"], crop["y0"], crop["x1"], crop["y1"]))
            arr.save(crops_dir / f"crop_{crop['id']:06d}.png")
            (crops_dir / f"crop_{crop['id']:06d}.txt").write_text(crop["text"], encoding="utf-8")
            written += 1
        manifest = {
            "count": written,
            "split": payload.split,
            "min_rating": payload.min_rating,
            "tags": sorted({t for c in selected for t in c["tags"]}),
            "crops": [
                {"id": c["id"], "text": c["text"], "rating": c["rating"], "split": c["split"], "tags": c["tags"]}
                for c in selected
            ],
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"written": written, "out_dir": str(out_dir)}

    return app


app = create_app()


def main(argv: "list[str] | None" = None) -> int:
    """Run the curation server on the configured host/port."""
    parser = argparse.ArgumentParser(
        prog="python -m skripta.dataset.library.server",
        description="Scan-library curation server (sources, semantic search, crop curation).",
    )
    parser.add_argument("--host", default=library_config.host())
    parser.add_argument("--port", type=int, default=library_config.port())
    parser.add_argument("--db", default=None, help="Override the library database path")
    args = parser.parse_args(argv)

    import uvicorn

    uvicorn.run(create_app(args.db) if args.db else app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
