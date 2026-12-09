"""Local FastAPI backend for the desktop studio (default ``http://127.0.0.1:8795``).

Startup is intentionally light: no torch / transformers / diffusers imports and
no model loading. Models load on the first generation (or an explicit preload),
image libraries load inside the endpoints that need them.
"""

from __future__ import annotations

import asyncio
import hmac
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parents[1]
for _p in (str(BACKEND_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi import FastAPI, HTTPException, Query, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse  # noqa: E402
from pydantic import BaseModel, Field, field_validator  # noqa: E402

try:
    from .app_db import StudioDB
    from .gpu_manager import GPUModelManager
    from .live_generator import EventHub, LiveGenerationWorker
except ImportError:
    from app_db import StudioDB  # type: ignore[no-redef]  # noqa: E402
    from gpu_manager import GPUModelManager  # type: ignore[no-redef]  # noqa: E402
    from live_generator import EventHub, LiveGenerationWorker  # type: ignore[no-redef]  # noqa: E402

from skripta import __version__, config  # noqa: E402

APP_PORT = config.studio_port()

MODE_ALIASES = {"rus": "text", "ru": "text", "text": "text", "stem": "stem", "math": "stem"}
PEN_COLORS = ("black", "dark_blue", "blue")
MCP_TOOLS = [
    ("generate_document", "Render a handwritten PDF from text, save it to history and return PDF and page PNG paths",
     "Сгенерировать рукописный PDF из текста, сохранить в историю и вернуть пути к PDF и PNG-страницам"),
    ("list_documents", "List recent documents from the studio history", "Список последних документов из истории"),
    ("get_document", "Details of one document: PDF, pages and review issues", "Подробности документа: PDF, страницы и замечания"),
    ("get_gpu_status", "Live GPU load, VRAM usage and loaded models", "Нагрузка GPU, занятая видеопамять и загруженные модели"),
    ("unload_vram", "Unload all models from GPU memory", "Выгрузить все модели из видеопамяти"),
    ("list_issues", "Open review issues circled with the pencil tool (with crop paths)", "Открытые замечания, обведённые карандашом (с путями к кропам)"),
    ("resolve_issue", "Mark a review issue as fixed with a note", "Отметить замечание исправленным с комментарием"),
    ("list_models", "Available and active model checkpoints", "Доступные и активные чекпоинты моделей"),
]

db = StudioDB()
gpu = GPUModelManager()
hub = EventHub()
worker = LiveGenerationWorker(db, gpu, hub)

ALLOWED_ORIGIN_RE = re.compile(
    r"^(https?://(127\.0\.0\.1|localhost|\[::1\]|wails\.localhost)(:\d+)?|wails://wails\.localhost)$",
    re.IGNORECASE,
)
ALLOWED_HOST_RE = re.compile(
    r"^(127\.0\.0\.1|localhost|\[::1\]|wails\.localhost|testserver)(:\d+)?$",
    re.IGNORECASE,
)

app = FastAPI(title="Skripta Backend", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=ALLOWED_ORIGIN_RE.pattern,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Skripta-Token"],
)


def _referer_origin(referer: str) -> str:
    if not referer:
        return ""
    parsed = urlsplit(referer)
    if not parsed.scheme or not parsed.netloc:
        return ""
    return f"{parsed.scheme}://{parsed.netloc}"


@app.middleware("http")
async def _local_security_guard(request: Request, call_next):
    host = (request.headers.get("host") or "").strip()
    if host and not ALLOWED_HOST_RE.match(host):
        return JSONResponse({"detail": "Invalid Host header"}, status_code=403)
    origin = (request.headers.get("origin") or "").strip()
    if origin and not ALLOWED_ORIGIN_RE.match(origin):
        return JSONResponse({"detail": "Cross-origin requests are not allowed"}, status_code=403)
    ref_origin = _referer_origin((request.headers.get("referer") or "").strip())
    if ref_origin and not ALLOWED_ORIGIN_RE.match(ref_origin):
        return JSONResponse({"detail": "Cross-origin referer is not allowed"}, status_code=403)
    fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if fetch_site == "cross-site":
        return JSONResponse({"detail": "Cross-site requests are not allowed"}, status_code=403)
    expected_token = (os.environ.get("SKRIPTA_TOKEN") or "").strip()
    if expected_token and request.url.path != "/api/health" and request.method != "OPTIONS":
        provided = (request.headers.get("x-skripta-token") or request.query_params.get("token") or "").strip()
        if not hmac.compare_digest(provided, expected_token):
            return JSONResponse({"detail": "Missing or invalid studio token"}, status_code=401)
    return await call_next(request)

_preview_cache: dict[tuple[str, int], bytes] = {}


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class CreateJobRequest(BaseModel):
    title: str = ""
    source: str = "ui"
    mode: str = "text"
    engine: str = Field(default="emuru", pattern="^(emuru|draft)$")
    paper: str = "lined"
    use_scanned_paper: bool = False
    pen: str = "black"
    language: str = Field(default="auto", pattern="^(auto|en|ru)$")
    show_header: bool = False
    author: str = ""
    topic: str = ""
    subtitle: str = ""
    tag: str = ""
    date_str: str = ""
    text_body: str = ""
    seed: int = 42
    copy_to_downloads: bool = False

    @field_validator("mode")
    @classmethod
    def _mode(cls, v: str) -> str:
        m = MODE_ALIASES.get((v or "").strip().lower())
        if m is None:
            raise ValueError("mode must be 'text' or 'stem'")
        return m

    @field_validator("pen")
    @classmethod
    def _pen(cls, v: str) -> str:
        if v not in PEN_COLORS:
            raise ValueError(f"pen must be one of {', '.join(PEN_COLORS)}")
        return v


class SelectModelRequest(BaseModel):
    kind: str = Field(pattern="^(text|stem|rus)$")
    model_id: str


class ImportModelRequest(BaseModel):
    path: str
    kind: str = Field(default="text", pattern="^(text|stem|rus)$")
    overwrite: bool = False


class CreateIssueRequest(BaseModel):
    job_id: str
    page_num: int = Field(ge=1)
    strokes: list[list[list[float]]] = Field(default_factory=list)
    bbox: list[float] = Field(min_length=4, max_length=4)
    note: str = ""
    category: str = "letter"


class UpdateIssueRequest(BaseModel):
    note: Optional[str] = None
    category: Optional[str] = None
    status: Optional[str] = None
    resolution_note: Optional[str] = None


class PathRequest(BaseModel):
    path: str


def _kind(v: str) -> str:
    return "stem" if v == "stem" else "text"


def _settings_models() -> dict[str, Any]:
    s = db.get_settings()
    return gpu.scan_models(s.get("active_text_model", ""), s.get("active_stem_model", ""))


# ---------------------------------------------------------------------------
# Health, GPU and models
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "port": APP_PORT, "version": __version__, "active_job_id": worker.active_job_id, "ts": time.time()}


@app.get("/api/gpu")
def get_gpu() -> dict[str, Any]:
    return gpu.get_gpu_status()


@app.post("/api/gpu/unload")
def unload_gpu() -> dict[str, Any]:
    res = gpu.unload_all(force=False)
    hub.publish("gpu_stats", gpu.get_gpu_status(force_poll=True))
    return res


@app.post("/api/gpu/preload")
def preload_gpu(kind: str = Query(default="text", pattern="^(text|stem|rus)$")) -> dict[str, Any]:
    if gpu.busy:
        raise HTTPException(status_code=409, detail="A generation is running")
    info = _settings_models()
    k = _kind(kind)
    target = info["active_text"] if k == "text" else info["active_stem"]
    if not target:
        raise HTTPException(status_code=404, detail=f"No {k} checkpoint found in {info['models_dir']}")
    if k == "text":
        gpu.get_text_engine(Path(target))
    else:
        gpu.get_stem_engine(Path(target), keep_text=False)
    st = gpu.get_gpu_status(force_poll=True)
    hub.publish("gpu_stats", st)
    return {"ok": True, "gpu": st}


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    return _settings_models()


@app.post("/api/models/select")
def select_model(req: SelectModelRequest) -> dict[str, Any]:
    if not Path(req.model_id).is_file():
        raise HTTPException(status_code=404, detail="Model file not found")
    key = "active_text_model" if _kind(req.kind) == "text" else "active_stem_model"
    db.update_settings({key: req.model_id})
    if not gpu.busy:
        gpu.unload_all(force=False)
    return _settings_models()


@app.post("/api/models/import")
def import_model(req: ImportModelRequest) -> dict[str, Any]:
    try:
        res = gpu.import_model(req.path, _kind(req.kind), overwrite=req.overwrite)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    key = "active_text_model" if _kind(req.kind) == "text" else "active_stem_model"
    db.update_settings({key: res["imported_path"]})
    return {"ok": True, **res, "models": _settings_models()}


# ---------------------------------------------------------------------------
# Settings and papers
# ---------------------------------------------------------------------------


@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    return db.get_settings()


@app.put("/api/settings")
def put_settings(patch: dict[str, Any]) -> dict[str, Any]:
    if "ui_language" in patch and patch["ui_language"] not in ("en", "ru"):
        raise HTTPException(status_code=400, detail="ui_language must be 'en' or 'ru'")
    s = db.update_settings(patch)
    hub.publish("settings_updated", {"settings": s})
    return s


@app.get("/api/papers")
def list_papers() -> dict[str, Any]:
    from skripta.paper_templates import list_papers as _list

    return _list()


@app.get("/api/papers/{paper_id}/preview")
def paper_preview(paper_id: str, width: int = Query(default=360, ge=64, le=1200)) -> Response:
    from skripta.paper_templates import normalize_paper_kind, paper_preview as _preview

    try:
        canon = normalize_paper_kind(paper_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    key = (canon, width)
    if key not in _preview_cache:
        from PIL import Image

        try:
            arr = _preview(canon, width=width)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG", optimize=True)
        _preview_cache[key] = buf.getvalue()
    return Response(content=_preview_cache[key], media_type="image/png", headers={"Cache-Control": "max-age=3600"})


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


@app.post("/api/jobs")
def create_job(req: CreateJobRequest) -> dict[str, Any]:
    if not req.text_body.strip():
        raise HTTPException(status_code=400, detail="Document text must not be empty")
    from skripta.paper_templates import normalize_paper_kind

    try:
        paper = normalize_paper_kind(req.paper)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    s = db.get_settings()
    data = req.model_dump()
    data["paper"] = paper
    if data["show_header"] and not data["author"]:
        data["author"] = s.get("default_author", "")
    if data["show_header"] and not data["date_str"]:
        data["date_str"] = time.strftime("%d.%m.%Y")
    job = db.create_job(data)
    worker.enqueue(job["id"], copy_to_downloads=bool(req.copy_to_downloads))
    hub.publish("job_queued", {"job": job})
    return job


@app.get("/api/jobs")
def list_jobs(
    limit: int = 60,
    offset: int = 0,
    q: str = "",
    status: str = "",
    source: str = "",
    has_issues: bool = False,
) -> list[dict[str, Any]]:
    return db.list_jobs(limit=limit, offset=offset, query=q, status=status, source=source, has_issues=has_issues)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Document not found")
    job["issues"] = db.list_issues(job_id=job_id)
    return job


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict[str, Any]:
    if worker.active_job_id == job_id:
        raise HTTPException(status_code=409, detail="Cancel the running generation first")
    if not db.delete_job(job_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"ok": True}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    return {"ok": worker.request_cancel(job_id), "job_id": job_id}


@app.post("/api/jobs/{job_id}/copy-downloads")
def copy_job_to_downloads(job_id: str) -> dict[str, Any]:
    job = db.get_job(job_id)
    if not job or not job.get("pdf_exists"):
        raise HTTPException(status_code=404, detail="PDF is not ready yet")
    s = db.get_settings()
    dl_dir = Path(s.get("downloads_dir") or str(Path.home() / "Downloads"))
    dl_dir.mkdir(parents=True, exist_ok=True)
    src = Path(job["pdf_path"])
    dst = dl_dir / src.name
    shutil.copy2(src, dst)
    db.update_job(job_id, downloads_copy_path=str(dst))
    return {"ok": True, "path": str(dst)}


@app.get("/api/jobs/{job_id}/pdf")
def download_job_pdf(job_id: str) -> FileResponse:
    job = db.get_job(job_id)
    if not job or not job.get("pdf_exists"):
        raise HTTPException(status_code=404, detail="PDF not found")
    p = Path(job["pdf_path"])
    return FileResponse(str(p), media_type="application/pdf", filename=p.name)


def _page_path(job: dict[str, Any], page_num: int) -> Path:
    pdir = Path(job["pages_dir"])
    pages = sorted(pdir.glob("page_*.png")) if pdir.exists() else []
    if page_num < 1 or page_num > len(pages):
        raise HTTPException(status_code=404, detail="Page not found")
    return pages[page_num - 1]


@app.get("/api/jobs/{job_id}/pages/{page_num}")
def get_job_page_image(job_id: str, page_num: int) -> FileResponse:
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Document not found")
    return FileResponse(str(_page_path(job, page_num)), media_type="image/png")


# ---------------------------------------------------------------------------
# Review issues
# ---------------------------------------------------------------------------


def _make_issue_crop(page_path: Path, req: CreateIssueRequest) -> str:
    """Crop the circled region with generous context and overlay the pencil strokes."""
    import cv2
    import numpy as np
    from PIL import Image

    im = Image.open(page_path).convert("RGB")
    arr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    H, W = arr.shape[:2]
    x0n, y0n, x1n, y1n = [float(np.clip(v, 0.0, 1.0)) for v in req.bbox]
    x0n, x1n = min(x0n, x1n), max(x0n, x1n)
    y0n, y1n = min(y0n, y1n), max(y0n, y1n)
    overlay = arr.copy()
    for poly in req.strokes:
        if len(poly) >= 2:
            pts = np.array([[int(round(px * W)), int(round(py * H))] for px, py in poly], dtype=np.int32)
            cv2.polylines(overlay, [pts], isClosed=False, color=(65, 70, 230), thickness=4, lineType=cv2.LINE_AA)
    blended = cv2.addWeighted(arr, 0.45, overlay, 0.55, 0.0)
    pad_x = max(70, int((x1n - x0n) * W * 0.45))
    pad_y = max(55, int((y1n - y0n) * H * 0.55))
    cx0, cy0 = max(0, int(x0n * W) - pad_x), max(0, int(y0n * H) - pad_y)
    cx1, cy1 = min(W, int(x1n * W) + pad_x), min(H, int(y1n * H) + pad_y)
    crop = blended[cy0:cy1, cx0:cx1]
    if crop.size == 0:
        return ""
    out = db.issues_dir / f"issue_{req.job_id}_p{req.page_num}_{int(time.time() * 1000)}.png"
    Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).save(out)
    return str(out)


@app.post("/api/issues")
def create_issue(req: CreateIssueRequest) -> dict[str, Any]:
    job = db.get_job(req.job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Document not found")
    page_path = _page_path(job, req.page_num)
    try:
        crop_path = _make_issue_crop(page_path, req)
    except Exception:
        crop_path = ""
    model_used = " + ".join(x for x in (job.get("model_text"), job.get("model_stem")) if x) or job.get("engine", "")
    issue = db.create_issue(
        job_id=req.job_id,
        page_num=req.page_num,
        strokes=req.strokes,
        bbox=req.bbox,
        crop_path=crop_path,
        note=req.note,
        category=req.category,
        model_name=model_used,
    )
    hub.publish("issue_created", {"issue": issue})
    return issue


@app.get("/api/issues")
def list_issues(status: str = "", job_id: str = "", limit: int = 200) -> list[dict[str, Any]]:
    return db.list_issues(status=status, job_id=job_id, limit=limit)


@app.patch("/api/issues/{issue_id}")
def patch_issue(issue_id: int, req: UpdateIssueRequest) -> dict[str, Any]:
    upd = db.update_issue(issue_id, **{k: v for k, v in req.model_dump().items() if v is not None})
    if not upd:
        raise HTTPException(status_code=404, detail="Issue not found")
    return upd


@app.delete("/api/issues/{issue_id}")
def delete_issue(issue_id: int) -> dict[str, Any]:
    if not db.delete_issue(issue_id):
        raise HTTPException(status_code=404, detail="Issue not found")
    return {"ok": True}


@app.get("/api/issues/{issue_id}/crop")
def get_issue_crop(issue_id: int) -> FileResponse:
    iss = db.get_issue(issue_id)
    if not iss or not iss.get("crop_path") or not Path(iss["crop_path"]).exists():
        raise HTTPException(status_code=404, detail="Issue crop not found")
    return FileResponse(iss["crop_path"], media_type="image/png")


# ---------------------------------------------------------------------------
# System and MCP
# ---------------------------------------------------------------------------


@app.post("/api/system/reveal")
def reveal_in_file_manager(req: PathRequest) -> dict[str, Any]:
    p = Path(req.path)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Path not found")
    if os.name == "nt":
        subprocess.Popen(["explorer", "/select,", str(p)] if p.is_file() else ["explorer", str(p)])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p.parent if p.is_file() else p)])
    return {"ok": True}


@app.get("/api/system/paths")
def system_paths() -> dict[str, str]:
    return {
        "data_dir": str(config.get_data_dir()),
        "models_dir": str(config.models_dir()),
        "templates_dir": str(config.templates_dir()),
        "scanned_paper_dir": str(config.scanned_paper_dir()),
        "styles_dir": str(config.styles_dir()),
        "glyph_bank_dir": str(config.glyph_bank_dir()),
    }


@app.post("/api/system/shutdown")
def shutdown() -> dict[str, Any]:
    """Unload models and stop the worker; the desktop shell calls this before exiting."""
    worker.stop()
    res = gpu.unload_all(force=True)
    return {"ok": True, "unloaded": res.get("freed_models", [])}


@app.get("/api/mcp/config")
def get_mcp_config() -> dict[str, Any]:
    mcp_script = str(BACKEND_DIR / "mcp_server.py")
    py_exe = sys.executable
    env_map = {"SKRIPTA_PORT": str(APP_PORT), "SKRIPTA_DATA_DIR": str(config.get_data_dir())}
    studio_token = (os.environ.get("SKRIPTA_TOKEN") or "").strip()
    if studio_token:
        env_map["SKRIPTA_TOKEN"] = studio_token
    snippet = {
        "mcpServers": {
            "skripta": {
                "command": py_exe,
                "args": [mcp_script],
                "env": env_map,
            }
        }
    }
    return {
        "server_name": "skripta",
        "backend_url": f"http://127.0.0.1:{APP_PORT}",
        "python_exe": py_exe,
        "mcp_script": mcp_script,
        "config_json": json.dumps(snippet, ensure_ascii=False, indent=2),
        "tools": [{"name": n, "desc_en": en, "desc_ru": ru} for n, en, ru in MCP_TOOLS],
    }


@app.get("/api/events")
async def sse_events() -> StreamingResponse:
    loop = asyncio.get_running_loop()
    q = hub.subscribe(loop)

    async def gen():
        try:
            init_gpu = await asyncio.to_thread(gpu.get_gpu_status)
            payload = {"gpu": init_gpu, "active_job_id": worker.active_job_id, "latest_live": hub.latest_live_state}
            yield f"event: init\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
            last_gpu = time.time()
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=2.0)
                    yield f"event: {msg['event']}\ndata: {json.dumps(msg['data'], ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                if time.time() - last_gpu >= 2.0:
                    last_gpu = time.time()
                    st = await asyncio.to_thread(gpu.get_gpu_status)
                    yield f"event: gpu_stats\ndata: {json.dumps(st, ensure_ascii=False)}\n\n"
        finally:
            hub.unsubscribe(q)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


_BACKEND_LOCK_FILE = None


def _acquire_backend_lock() -> bool:
    """Acquire an exclusive per-data-dir lock so only one backend owns DB recovery and jobs."""
    global _BACKEND_LOCK_FILE
    lock_dir = config.app_data_dir()
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / "backend.lock"
    fh = open(lock_path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            if lock_path.stat().st_size == 0:
                fh.write(b"\0")
                fh.flush()
                fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return False
    _BACKEND_LOCK_FILE = fh
    return True


def run(host: str = config.DEFAULT_STUDIO_HOST, port: Optional[int] = None) -> None:
    import uvicorn

    if not _acquire_backend_lock():
        # Another backend already owns this data directory; exit without failing its live jobs.
        return
    db.recover_interrupted()
    # Plain asyncio + h11 and no websocket stack keep the cold start short.
    uvicorn.run(app, host=host, port=port or APP_PORT, log_level="warning", loop="asyncio", http="h11", ws="none", access_log=False)


if __name__ == "__main__":
    run()
