"""Cold-start import test and REST API tests for the desktop studio backend.

The backend module (``desktop_app/backend/api_server.py``) is imported only
after ``SKRIPTA_DATA_DIR`` points at a temporary directory, and it is
reloaded per test so no state leaks between tests. The whole suite skips with
a clear reason while the backend file has not landed yet.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "desktop_app" / "backend"
API_SERVER_FILE = BACKEND_DIR / "api_server.py"

pytestmark = pytest.mark.skipif(
    not API_SERVER_FILE.exists(),
    reason="desktop_app/backend/api_server.py has not landed yet",
)

SHORT_TEXT = (
    "A short studio note. It has a ==marked word==, a bit of math $x^2 + y_0$ "
    "and enough words for the layout engine to wrap a line or two on the page.\n"
) * 3


def _record_id(record: dict) -> object:
    for key in ("id", "job_id", "issue_id"):
        if isinstance(record, dict) and key in record and record[key] is not None:
            return record[key]
    raise AssertionError(f"record has no id field: {record!r}")


def _as_list(payload: object) -> list:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("items", "issues", "jobs", "papers", "results", "list", "data", "builtin"):
            if isinstance(payload.get(key), list):
                return payload[key]
        values = [v for v in payload.values() if isinstance(v, dict)]
        if values and len(values) == len(payload):
            return values
    raise AssertionError(f"cannot interpret payload as a list: {payload!r}")


def _paper_ids(payload: object) -> list[str]:
    items: list
    if isinstance(payload, dict) and isinstance(payload.get("builtin"), list):
        items = list(payload["builtin"])
        if isinstance(payload.get("custom"), list):
            items += payload["custom"]
    else:
        items = _as_list(payload)
    ids: list[str] = []
    for item in items:
        if isinstance(item, str):
            ids.append(item)
        elif isinstance(item, dict):
            for key in ("id", "name", "kind"):
                if key in item:
                    ids.append(str(item[key]))
                    break
    return ids


# ---------------------------------------------------------------------------
# (a) subprocess cold-start
# ---------------------------------------------------------------------------


def test_api_server_import_is_fast_and_ml_free(tmp_path):
    code = "\n".join(
        [
            "import sys, time",
            f"sys.path.insert(0, {str(BACKEND_DIR)!r})",
            f"sys.path.insert(0, {str(REPO_ROOT)!r})",
            "t0 = time.perf_counter()",
            "import api_server",
            "elapsed = time.perf_counter() - t0",
            "heavy = [m for m in ('torch', 'transformers', 'diffusers') if m in sys.modules]",
            "print('ELAPSED', elapsed)",
            "print('HEAVY', heavy)",
        ]
    )
    env = os.environ.copy()
    env["SKRIPTA_DATA_DIR"] = str(tmp_path)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, f"cold-start snippet failed:\n{proc.stderr}"

    elapsed = None
    heavy_line = None
    for line in proc.stdout.splitlines():
        if line.startswith("ELAPSED"):
            elapsed = float(line.split()[1])
        elif line.startswith("HEAVY"):
            heavy_line = line.split(None, 1)[1].strip()
    assert elapsed is not None, f"no ELAPSED line in output:\n{proc.stdout}"
    assert elapsed < 2.0, f"cold import took {elapsed:.2f}s (> 2.0s budget)"
    assert heavy_line == "[]", f"heavy ML modules imported: {heavy_line}"


# ---------------------------------------------------------------------------
# (b) TestClient against the app
# ---------------------------------------------------------------------------


@pytest.fixture
def api_server(tmp_data_dir):
    """Import the backend fresh, after SKRIPTA_DATA_DIR is set."""
    if "api_server" in sys.modules:
        return importlib.reload(sys.modules["api_server"])
    return importlib.import_module("api_server")


@pytest.fixture
def client(api_server):
    testclient_mod = pytest.importorskip(
        "fastapi.testclient",
        reason="fastapi.testclient (needs httpx) is not installed",
    )
    return testclient_mod.TestClient(api_server.app)


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert "ok" in json.dumps(r.json()).lower()


def test_settings_ui_language_roundtrip(client):
    r = client.get("/api/settings")
    assert r.status_code == 200
    settings = r.json()
    assert "ui_language" in settings
    assert settings["ui_language"] in ("en", "ru")

    r = client.put("/api/settings", json={"ui_language": "ru"})
    assert r.status_code == 200
    assert client.get("/api/settings").json()["ui_language"] == "ru"

    r = client.put("/api/settings", json={"ui_language": "en"})
    assert r.status_code == 200
    assert client.get("/api/settings").json()["ui_language"] == "en"


def test_papers_lists_the_five_builtins(client):
    r = client.get("/api/papers")
    assert r.status_code == 200
    names = _paper_ids(r.json())
    assert {"lined", "grid", "dotgrid", "blank", "oblique"} <= set(names)
    assert len(names) == 5


def test_paper_preview_returns_png(client):
    r = client.get("/api/papers/lined/preview")
    assert r.status_code == 200
    assert r.headers.get("content-type", "").startswith("image/png")
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_post_job_with_empty_text_is_rejected(client):
    r = client.post("/api/jobs", json={"text_body": "", "engine": "draft"})
    assert r.status_code == 400


def test_full_studio_api_flow(client, tmp_data_dir):
    # -- create a job: mode alias "rus" normalizes to "text" ----------------
    r = client.post(
        "/api/jobs",
        json={"text_body": SHORT_TEXT, "mode": "rus", "engine": "draft", "paper": "lined"},
    )
    assert r.status_code in (200, 201)
    job = r.json()
    job_id = _record_id(job)
    assert job.get("mode") == "text"

    # -- poll until the draft engine finishes --------------------------------
    final = None
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        rr = client.get(f"/api/jobs/{job_id}")
        assert rr.status_code == 200
        final = rr.json()
        if final.get("status") in ("done", "failed"):
            break
        time.sleep(0.25)
    assert final is not None
    assert final.get("status") == "done", f"job did not finish: {final!r}"
    assert int(final.get("page_count", 0)) >= 1

    # -- the rendered PDF is downloadable -------------------------------------
    pdf = client.get(f"/api/jobs/{job_id}/pdf")
    assert pdf.status_code == 200
    assert pdf.content[:5] == b"%PDF-"
    assert len(pdf.content) > 500

    # -- issues: report, fix, list, delete ------------------------------------
    r = client.post(
        "/api/issues",
        json={
            "job_id": job_id,
            "page_num": 1,
            "bbox": [0.1, 0.1, 0.6, 0.4],
            "note": "test issue",
            "category": "letter",
        },
    )
    assert r.status_code in (200, 201)
    issue = r.json()
    issue_id = _record_id(issue)

    r = client.patch(f"/api/issues/{issue_id}", json={"status": "fixed"})
    assert r.status_code == 200
    assert r.json().get("status") == "fixed"

    r = client.get("/api/issues")
    if r.status_code != 200:
        r = client.get("/api/issues", params={"job_id": job_id})
    assert r.status_code == 200
    listed_ids = [_record_id(x) for x in _as_list(r.json())]
    assert issue_id in listed_ids

    r = client.delete(f"/api/issues/{issue_id}")
    assert r.status_code == 200

    r = client.get("/api/issues")
    if r.status_code == 200:
        listed_ids = [_record_id(x) for x in _as_list(r.json())]
        assert issue_id not in listed_ids

    # -- MCP config ------------------------------------------------------------
    r = client.get("/api/mcp/config")
    assert r.status_code == 200
    cfg = r.json()
    assert "config_json" in cfg
    raw = cfg["config_json"]
    if isinstance(raw, str):
        raw = json.loads(raw)
    assert "mcpServers" in raw

    # -- system paths reflect the temporary data directory ---------------------
    r = client.get("/api/system/paths")
    assert r.status_code == 200
    paths = r.json()
    assert isinstance(paths, dict)
    assert len(paths) >= 4
    string_values = [v for v in paths.values() if isinstance(v, str)]
    assert string_values, "system paths should expose path strings"
    assert any(str(tmp_data_dir) in v for v in string_values), (
        "system paths should point into SKRIPTA_DATA_DIR"
    )

    # -- delete the job ----------------------------------------------------------
    r = client.delete(f"/api/jobs/{job_id}")
    assert r.status_code == 200
