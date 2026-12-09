"""MCP stdio server exposing the desktop studio to MCP clients.

The server talks to the local studio backend over HTTP and starts the backend in
the background if it is not running yet. Register it in your MCP client with the
JSON snippet shown in the studio's MCP settings (or ``GET /api/mcp/config``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

from mcp.server.fastmcp import FastMCP

BACKEND_DIR = Path(__file__).resolve().parent
APP_PORT = int(os.environ.get("SKRIPTA_PORT", "8795"))
BASE_URL = f"http://127.0.0.1:{APP_PORT}"

mcp = FastMCP("skripta")

_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_json(method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 30.0) -> Any:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    headers: dict[str, str] = {"Content-Type": "application/json"} if data is not None else {}
    token = (os.environ.get("SKRIPTA_TOKEN") or "").strip()
    if token:
        headers["X-Skripta-Token"] = token
    req = urllib.request.Request(f"{BASE_URL}{path}", data=data, headers=headers, method=method)
    with _NO_PROXY.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _ensure_backend_running() -> None:
    try:
        _http_json("GET", "/api/health", timeout=2.0)
        return
    except Exception:
        pass
    creationflags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
    subprocess.Popen(
        [sys.executable, str(BACKEND_DIR / "api_server.py")],
        cwd=str(BACKEND_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    deadline = time.time() + 30.0
    while time.time() < deadline:
        try:
            _http_json("GET", "/api/health", timeout=2.0)
            return
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(f"Could not start the Skripta backend at {BASE_URL}")


def _summary(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": job["id"],
        "status": job["status"],
        "title": job["title"],
        "page_count": job.get("page_count", 0),
        "duration_sec": job.get("duration_sec"),
        "pdf_path": job.get("pdf_path", "") if job.get("pdf_exists") else "",
        "downloads_copy_path": job.get("downloads_copy_path", ""),
        "page_png_paths": [p["path"] for p in job.get("pages", [])],
        "error_msg": job.get("error_msg", ""),
    }


@mcp.tool()
def generate_document(
    text_body: str,
    title: str = "",
    mode: str = "text",
    paper: str = "lined",
    pen: str = "black",
    language: str = "auto",
    show_header: bool = False,
    author: str = "",
    topic: str = "",
    subtitle: str = "",
    tag: str = "",
    date_str: str = "",
    use_scanned_paper: bool = False,
    engine: str = "emuru",
    seed: int = 42,
    copy_to_downloads: bool = False,
    wait: bool = True,
) -> dict[str, Any]:
    """Render text as a realistic handwritten PDF and store it in the studio history.

    - mode: 'text' (prose) or 'stem' (prose plus a formula specialist model).
    - paper: 'lined' | 'grid' | 'dotgrid' | 'blank' | 'oblique' | 'custom:<file>'.
    - engine: 'emuru' (trained handwriting model) or 'draft' (fast font-based layout preview).
    - Input syntax: '# Heading', 4-space indent, inline math $...$ (\\frac, \\sqrt, ^, _),
      two-column blocks ::given / ::find / ::solution / ::end, annotation markup
      [u1:word], [u2:...], [dash:...], [wave:...], [dot:...], [circle:...], [top:word|label]
      (Russian aliases [подл:], [сказ:], [доп:], [опр:], [обст:], [круг:], [над:] also work).
    - The header block (topic, author, date, subtitle, tag) is drawn only when show_header is true.
    Returns the PDF path and 250 DPI page PNG paths for visual checking.
    """
    _ensure_backend_running()
    job = _http_json(
        "POST",
        "/api/jobs",
        {
            "source": "mcp",
            "title": title,
            "mode": mode,
            "engine": engine,
            "paper": paper,
            "pen": pen,
            "language": language,
            "show_header": show_header,
            "author": author,
            "topic": topic,
            "subtitle": subtitle,
            "tag": tag,
            "date_str": date_str,
            "use_scanned_paper": use_scanned_paper,
            "text_body": text_body,
            "seed": seed,
            "copy_to_downloads": copy_to_downloads,
        },
    )
    if not wait:
        return {"job_id": job["id"], "status": job["status"]}
    job_id = quote(job["id"])
    while True:
        cur = _http_json("GET", f"/api/jobs/{job_id}", timeout=15.0)
        if cur["status"] in ("done", "failed", "cancelled"):
            return _summary(cur)
        time.sleep(2.0)


@mcp.tool()
def list_documents(limit: int = 20, query: str = "") -> list[dict[str, Any]]:
    """List recent documents from the studio history (newest first)."""
    _ensure_backend_running()
    rows = _http_json("GET", f"/api/jobs?{urlencode({'limit': limit, 'q': query})}", timeout=15.0)
    return [
        {
            "id": r["id"],
            "title": r["title"],
            "status": r["status"],
            "source": r["source"],
            "mode": r["mode"],
            "paper": r.get("paper", ""),
            "page_count": r["page_count"],
            "issue_count": r.get("issue_count", 0),
            "pdf_path": r.get("pdf_path", "") if r.get("pdf_exists") else "",
            "created_at": r.get("created_at"),
        }
        for r in rows
    ]


@mcp.tool()
def get_document(job_id: str) -> dict[str, Any]:
    """Full details of one document: settings, PDF path, page PNG paths and review issues."""
    _ensure_backend_running()
    return _http_json("GET", f"/api/jobs/{quote(job_id)}", timeout=15.0)


@mcp.tool()
def get_gpu_status() -> dict[str, Any]:
    """Live GPU utilization, VRAM usage, temperature and loaded handwriting models."""
    _ensure_backend_running()
    return _http_json("GET", "/api/gpu", timeout=10.0)


@mcp.tool()
def unload_vram() -> dict[str, Any]:
    """Unload all handwriting models from GPU memory."""
    _ensure_backend_running()
    return _http_json("POST", "/api/gpu/unload", {}, timeout=30.0)


@mcp.tool()
def list_issues(status: str = "open") -> list[dict[str, Any]]:
    """Review issues circled with the pencil tool, including paths to the context crops."""
    _ensure_backend_running()
    qs = urlencode({"status": status}) if status else ""
    return _http_json("GET", f"/api/issues?{qs}", timeout=15.0)


@mcp.tool()
def resolve_issue(issue_id: int, resolution_note: str = "") -> dict[str, Any]:
    """Mark a review issue as fixed, with an optional note."""
    _ensure_backend_running()
    return _http_json("PATCH", f"/api/issues/{int(issue_id)}", {"status": "fixed", "resolution_note": resolution_note}, timeout=15.0)


@mcp.tool()
def list_models() -> dict[str, Any]:
    """Available text and STEM checkpoints and which ones are active."""
    _ensure_backend_running()
    return _http_json("GET", "/api/models", timeout=10.0)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
