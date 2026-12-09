"""Regression tests for security, storage, layout, packaging, and indexing."""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from skripta import config
from skripta.dataset.library.embedder import ClipstralEmbedder
from skripta.dataset.library.indexer import IncrementalIndexer
from skripta.dataset.library.storage import LibraryStorage
from skripta.document_generator import generate_document
from skripta.draft_engine import DraftEngine
from skripta.paper_templates import PaperBook
from skripta.scanner_compositor import save_pages_as_pdf

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "desktop_app" / "backend"


@pytest.fixture
def studio_client(tmp_data_dir, monkeypatch):
    """Fresh FastAPI TestClient wired to an isolated data directory."""
    testclient_mod = pytest.importorskip("fastapi.testclient")
    monkeypatch.delenv("SKRIPTA_TOKEN", raising=False)
    for p in (str(BACKEND_DIR), str(REPO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    if "api_server" in sys.modules:
        mod = importlib.reload(sys.modules["api_server"])
    else:
        mod = importlib.import_module("api_server")
    return testclient_mod.TestClient(mod.app), mod


# ---------------------------------------------------------------------------
# Local API security guard & CORS
# ---------------------------------------------------------------------------


def test_foreign_origin_and_cross_site_requests_are_blocked(studio_client):
    client, _mod = studio_client

    r_get = client.get("/api/jobs", headers={"Origin": "https://attacker.example"})
    assert r_get.status_code == 403
    assert "access-control-allow-origin" not in r_get.headers

    r_preflight = client.options(
        "/api/jobs/nonexistent",
        headers={
            "Origin": "https://attacker.example",
            "Access-Control-Request-Method": "DELETE",
        },
    )
    assert r_preflight.status_code == 403
    assert "access-control-allow-origin" not in r_preflight.headers

    r_del = client.delete(
        "/api/jobs/nonexistent",
        headers={"Origin": "https://attacker.example"},
    )
    assert r_del.status_code == 403

    r_sec = client.get("/api/jobs", headers={"Sec-Fetch-Site": "cross-site"})
    assert r_sec.status_code == 403

    r_host = client.get("/api/jobs", headers={"Host": "attacker.example:8795"})
    assert r_host.status_code == 403

    r_ok = client.get("/api/jobs", headers={"Origin": "http://localhost:5173"})
    assert r_ok.status_code == 200
    assert r_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_optional_studio_token_enforced(studio_client, monkeypatch):
    client, _mod = studio_client
    monkeypatch.setenv("SKRIPTA_TOKEN", "secret-local-token")

    assert client.get("/api/health").status_code == 200
    assert client.get("/api/jobs").status_code == 401
    assert client.get("/api/jobs", headers={"X-Skripta-Token": "wrong"}).status_code == 401
    assert client.get("/api/jobs", headers={"X-Skripta-Token": "secret-local-token"}).status_code == 200


# ---------------------------------------------------------------------------
# Model import collision safety & checkpoint selection
# ---------------------------------------------------------------------------


def test_model_import_preserves_existing_checkpoint_on_name_collision(studio_client, tmp_path):
    client, _mod = studio_client
    src_a = tmp_path / "dir_a" / "model.pt"
    src_b = tmp_path / "dir_b" / "model.pt"
    src_a.parent.mkdir(parents=True)
    src_b.parent.mkdir(parents=True)
    src_a.write_bytes(b"weights-A" * 1024)
    src_b.write_bytes(b"weights-B" * 1024)

    r1 = client.post("/api/models/import", json={"path": str(src_a), "kind": "text"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["name"] == "model.pt"
    assert d1["renamed"] is False

    r2 = client.post("/api/models/import", json={"path": str(src_b), "kind": "text"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["name"] == "model_2.pt"
    assert d2["renamed"] is True

    p1 = Path(d1["imported_path"])
    p2 = Path(d2["imported_path"])
    assert p1.exists() and p2.exists()
    assert p1.read_bytes().startswith(b"weights-A")
    assert p2.read_bytes().startswith(b"weights-B")


def test_default_checkpoint_ignores_intermediate_stem_runs(tmp_data_dir):
    models_dir = config.models_dir()
    models_dir.mkdir(parents=True, exist_ok=True)
    text_final = models_dir / "emuru_text_personal.pt"
    stem_final = models_dir / "emuru_stem_personal.pt"
    run_dir = models_dir / "runs" / "emuru_stem_run01"
    run_dir.mkdir(parents=True, exist_ok=True)
    stem_mid = run_dir / "best_ema_val.pt"
    stage1_mid = run_dir / "stage1_corpus_ema_latest.pt"

    payload = b"0" * (2 * 1024 * 1024)
    text_final.write_bytes(payload)
    stem_final.write_bytes(payload)
    stem_mid.write_bytes(payload)
    stage1_mid.write_bytes(payload)

    now = time.time()
    os.utime(text_final, (now - 100, now - 100))
    os.utime(stem_final, (now - 90, now - 90))
    os.utime(stem_mid, (now, now))
    os.utime(stage1_mid, (now + 5, now + 5))

    assert config.default_checkpoint("text") == text_final
    assert config.default_checkpoint("stem") == stem_final
    assert config.classify_checkpoint_kind(stem_mid) == "stem"


# ---------------------------------------------------------------------------
# Server-side history filtering & pagination
# ---------------------------------------------------------------------------


def test_history_filtering_and_pagination_in_sqlite(studio_client):
    client, mod = studio_client
    for i in range(6):
        jid = f"job_{i:02d}"
        mod.db.create_job(
            {
                "id": jid,
                "created_at": 1000.0 + i,
                "source": "mcp" if i in (0, 1) else "ui",
                "title": f"Doc {i}",
                "mode": "text",
                "engine": "draft",
                "paper": "lined",
                "pen": "black",
                "language": "en",
                "text_body": f"Body {i}",
            }
        )
        if i == 0:
            mod.db.create_issue(
                job_id=jid,
                page_num=1,
                strokes=[[[0.1, 0.1], [0.2, 0.2]]],
                bbox=[0.1, 0.1, 0.2, 0.2],
                note="bad stroke",
                category="letter",
            )

    # First page of 2 UI jobs does not contain the older MCP / issue jobs
    page0 = client.get("/api/jobs", params={"limit": 2, "offset": 0}).json()
    page1 = client.get("/api/jobs", params={"limit": 2, "offset": 2}).json()
    assert [j["id"] for j in page0] == ["job_05", "job_04"]
    assert [j["id"] for j in page1] == ["job_03", "job_02"]

    # Server-side filters find records beyond the first page
    mcp_jobs = client.get("/api/jobs", params={"source": "mcp", "limit": 2}).json()
    assert [j["id"] for j in mcp_jobs] == ["job_01", "job_00"]

    issue_jobs = client.get("/api/jobs", params={"has_issues": "true", "limit": 2}).json()
    assert [j["id"] for j in issue_jobs] == ["job_00"]


# ---------------------------------------------------------------------------
# Two-column pagination, split-math annotations, and calibrated PDF A4 sizing
# ---------------------------------------------------------------------------


def test_long_two_column_block_paginates_across_pages(tmp_path):
    lines = ["::given"] + [f"x_{i} = {i} m" for i in range(1, 35)] + ["::find", "S - ?", "::solution"]
    lines += [f"Step {i}: compute value {i} carefully on the sheet." for i in range(1, 42)]
    lines.append("::end")
    out_pdf = tmp_path / "long_block.pdf"
    pages_dir = tmp_path / "pages"
    res = generate_document(
        "\n".join(lines),
        out_pdf=out_pdf,
        save_page_pngs=pages_dir,
        mode="stem",
        paper="grid",
        engine="draft",
        language="en",
        seed=17,
        scan_sim=False,
        preloaded_engine=DraftEngine(),
    )
    assert res.page_count >= 2
    assert len(res.page_pngs) >= 2
    assert out_pdf.exists()


def test_split_math_chain_preserves_line_annotations(tmp_path):
    engine = DraftEngine()
    dir_plain = tmp_path / "plain"
    dir_marked = tmp_path / "marked"
    res_plain = generate_document(
        "hello $a = b = c = d$",
        out_pdf=tmp_path / "plain.pdf",
        save_page_pngs=dir_plain,
        mode="stem",
        paper="blank",
        engine="draft",
        language="en",
        seed=42,
        scan_sim=False,
        preloaded_engine=engine,
    )
    res_marked = generate_document(
        "[u1:hello] $a = b = c = d$",
        out_pdf=tmp_path / "marked.pdf",
        save_page_pngs=dir_marked,
        mode="stem",
        paper="blank",
        engine="draft",
        language="en",
        seed=42,
        scan_sim=False,
        preloaded_engine=engine,
    )
    img_plain = np.array(Image.open(res_plain.page_pngs[0]).convert("L"), dtype=np.int16)
    img_marked = np.array(Image.open(res_marked.page_pngs[0]).convert("L"), dtype=np.int16)
    diff_pixels = int((np.abs(img_plain - img_marked) > 15).sum())
    assert diff_pixels > 80


def test_calibrated_300dpi_scan_outputs_a4_pdf(tmp_data_dir, tmp_path):
    scan_dir = config.scanned_paper_dir()
    scan_dir.mkdir(parents=True, exist_ok=True)
    scan_path = scan_dir / "lined_p1_300dpi.png"
    img = np.full((3508, 2480, 3), 245, dtype=np.uint8)
    cv2.imwrite(str(scan_path), img)
    alignment = {
        "lined_p1": [
            {
                "file": "lined_p1_300dpi.png",
                "digital_to_scan_affine": [[1.2, 0.0, 12.0], [0.0, 1.2, 18.0]],
            }
        ]
    }
    (scan_dir / "alignment.json").write_text(json.dumps(alignment), encoding="utf-8")

    book = PaperBook("lined", use_scanned=True, seed=1)
    bg = book.page(0)
    assert bg.is_scan is True
    assert bg.rgb.shape[:2] == (config.A4_HEIGHT_PX, config.A4_WIDTH_PX)
    assert bg.affine is not None
    assert bg.affine[0, 0] == pytest.approx(1.2 * (config.A4_WIDTH_PX / 2480.0), rel=1e-4)
    assert bg.affine[0, 2] == pytest.approx(12.0 * (config.A4_WIDTH_PX / 2480.0), rel=1e-4)
    assert bg.affine[1, 1] == pytest.approx(1.2 * (config.A4_HEIGHT_PX / 3508.0), rel=1e-4)
    assert bg.affine[1, 2] == pytest.approx(18.0 * (config.A4_HEIGHT_PX / 3508.0), rel=1e-4)

    out_pdf = tmp_path / "scan_a4.pdf"
    save_pages_as_pdf([bg.rgb], out_pdf)
    raw_pdf = out_pdf.read_bytes()
    assert b"%PDF-" in raw_pdf
    # Canonical A4 dimensions (2067x2924 @ 250 DPI -> ~595.3 x 842.1 pt)
    assert b"595." in raw_pdf and b"842." in raw_pdf


# ---------------------------------------------------------------------------
# Library indexer fallback model namespace & error retry
# ---------------------------------------------------------------------------


def test_library_indexer_uses_fallback_namespace_and_retries_errors(tmp_path):
    db_path = tmp_path / "library.sqlite3"
    scans_dir = tmp_path / "scans"
    scans_dir.mkdir()
    img_path = scans_dir / "note_01.png"
    Image.new("RGB", (120, 160), (250, 250, 250)).save(img_path)

    embedder = ClipstralEmbedder(model_id="nonexistent/offline-model-id")
    embedder._load_failed = True
    assert embedder.active_model_id == f"fallback-hashing-{embedder.dim}"

    storage = LibraryStorage(db_path)
    try:
        src_id = storage.add_source("local", scans_dir)
        indexer = IncrementalIndexer(storage=storage, embedder=embedder)

        # Simulate a transient failure on the first scan attempt
        original_import = indexer._import_pages
        calls = {"n": 0}

        def flaky_import(scan_id, path, stats):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("transient read error")
            return original_import(scan_id, path, stats)

        indexer._import_pages = flaky_import  # type: ignore[method-assign]
        s1 = indexer.scan_all(source_id=src_id)
        assert s1.errors and s1.files_imported == 0
        row_err = storage.get_scan_by_path(img_path)
        assert row_err is not None and row_err["status"] == "error"

        # Second run retries the failed scan instead of skipping it
        s2 = indexer.scan_all(source_id=src_id)
        assert not s2.errors and s2.files_imported == 1
        row_ok = storage.get_scan_by_path(img_path)
        assert row_ok is not None and row_ok["status"] == "ok"

        # Embeddings are saved under the fallback namespace, never the neural model id
        ids_fb, mat_fb = storage.load_embeddings("page", embedder.active_model_id, expected_dim=embedder.dim)
        ids_neural, _ = storage.load_embeddings("page", "nonexistent/offline-model-id")
        assert len(ids_fb) == 1 and mat_fb.shape == (1, embedder.dim)
        assert len(ids_neural) == 0
    finally:
        storage.close()


# ---------------------------------------------------------------------------
# Studio entry points import packaged backend cleanly
# ---------------------------------------------------------------------------


def test_packaged_studio_backend_module_importable():
    import skripta.studio_entry as studio_entry

    assert hasattr(studio_entry, "run_api")
    assert hasattr(studio_entry, "run_mcp")


def test_second_studio_db_instance_does_not_fail_running_jobs(tmp_data_dir):
    for p in (str(BACKEND_DIR), str(REPO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from app_db import StudioDB

    db1 = StudioDB()
    db1.create_job(
        {
            "id": "live_job_1",
            "created_at": 1000.0,
            "source": "mcp",
            "title": "Running",
            "mode": "text",
            "engine": "draft",
            "paper": "lined",
            "pen": "black",
            "language": "en",
            "text_body": "hello",
        }
    )
    db1.update_job("live_job_1", status="running")

    # Opening another StudioDB connection (e.g. second startup before lock check) must keep live jobs intact.
    db2 = StudioDB()
    assert db2.get_job("live_job_1")["status"] == "running"

    # Explicit recovery after winning the single-instance lock marks crashed jobs failed.
    assert db2.recover_interrupted() == 1
    assert db2.get_job("live_job_1")["status"] == "failed"


def test_import_preserves_stem_kind_handles_intermediate_names_and_blocks_busy_overwrite(studio_client, tmp_path, monkeypatch):
    client, mod = studio_client
    monkeypatch.setattr("gpu_manager.MIN_CHECKPOINT_BYTES", 1024)

    stem_src = tmp_path / "stem" / "best.pt"
    stem_src.parent.mkdir(parents=True)
    stem_src.write_bytes(b"stem-weights" * 512)
    r_stem = client.post("/api/models/import", json={"path": str(stem_src), "kind": "stem"})
    assert r_stem.status_code == 200
    d_stem = r_stem.json()
    assert d_stem["kind"] == "stem"
    assert any(m["id"] == d_stem["imported_path"] for m in d_stem["models"]["stem"])
    assert d_stem["models"]["active_stem"] == d_stem["imported_path"]

    mid_src = tmp_path / "runs" / "custom_run" / "best_ema_val.pt"
    mid_src.parent.mkdir(parents=True)
    mid_src.write_bytes(b"text-weights" * 512)
    r_mid = client.post("/api/models/import", json={"path": str(mid_src), "kind": "text"})
    assert r_mid.status_code == 200
    d_mid = r_mid.json()
    assert any(m["id"] == d_mid["imported_path"] for m in d_mid["models"]["text"])
    assert d_mid["models"]["active_text"] == d_mid["imported_path"]

    # Overwriting while a generation is active must be rejected with 409 Conflict.
    mod.gpu.busy = True
    try:
        r_busy = client.post("/api/models/import", json={"path": str(mid_src), "kind": "text", "overwrite": True})
        assert r_busy.status_code == 409
    finally:
        mod.gpu.busy = False


def test_mcp_config_forwards_studio_token_when_set(studio_client, monkeypatch):
    client, _mod = studio_client
    monkeypatch.setenv("SKRIPTA_TOKEN", "tok-abc-123")
    r = client.get("/api/mcp/config", headers={"X-Skripta-Token": "tok-abc-123"})
    assert r.status_code == 200
    cfg = json.loads(r.json()["config_json"])
    assert cfg["mcpServers"]["skripta"]["env"]["SKRIPTA_TOKEN"] == "tok-abc-123"


def test_library_server_blocks_dns_rebinding_and_foreign_origin(tmp_path, monkeypatch):
    testclient_mod = pytest.importorskip("fastapi.testclient")
    from skripta.dataset.library.server import create_app

    monkeypatch.delenv("SKRIPTA_TOKEN", raising=False)
    app = create_app(db_path=tmp_path / "lib.sqlite3")
    client = testclient_mod.TestClient(app)

    assert client.get("/api/state").status_code == 200
    assert client.get("/api/state", headers={"Host": "attacker.example:8789"}).status_code == 403
    assert client.get("/api/state", headers={"Origin": "https://attacker.example"}).status_code == 403
    assert client.get("/api/state", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403

    monkeypatch.setenv("SKRIPTA_TOKEN", "lib-secret")
    assert client.get("/api/state").status_code == 401
    assert client.get("/api/state", headers={"X-Skripta-Token": "lib-secret"}).status_code == 200


def test_clipstral_embed_texts_handles_single_query_batch_dim():
    torch = pytest.importorskip("torch")

    class _DummyModel:
        def parameters(self):
            return iter([torch.zeros(1)])

        def get_text_features(self, **kwargs):
            return torch.tensor([[3.0, 4.0, 0.0]], dtype=torch.float32)

    class _DummyProcessor:
        text = True

        def __call__(self, text=None, **kwargs):
            return {"input_ids": torch.ones((len(text), 2), dtype=torch.long)}

    emb = ClipstralEmbedder(model_id="dummy/model", dim=3)
    emb._model = _DummyModel()
    emb._processor = _DummyProcessor()
    emb._torch = torch
    out = emb.embed_texts(["single query"])
    assert out.shape == (1, 3)
    assert out[0, 0] == pytest.approx(0.6, abs=1e-5)
    assert out[0, 1] == pytest.approx(0.8, abs=1e-5)


def test_library_reimport_prunes_removed_pages_and_invalidates_other_models(tmp_path):
    db_path = tmp_path / "lib.sqlite3"
    scans_dir = tmp_path / "scans"
    scans_dir.mkdir()
    img = scans_dir / "sheet.png"
    Image.new("RGB", (100, 140), (245, 245, 245)).save(img)

    emb = ClipstralEmbedder(model_id="offline/a")
    emb._load_failed = True
    storage = LibraryStorage(db_path)
    try:
        src_id = storage.add_source("local", scans_dir)
        indexer = IncrementalIndexer(storage=storage, embedder=emb)
        indexer.scan_all(source_id=src_id)
        scan = storage.get_scan_by_path(img)
        assert scan is not None
        pages = storage.list_pages(scan["id"])
        assert len(pages) == 1
        pid0 = pages[0]["id"]

        # Seed a stale second page + crop + another model's embedding, then modify the file and rescan.
        pid1 = storage.add_page(scan["id"], 1, img, 100, 140)
        storage.add_crop(pid1, 0, 0, 10, 10, "old")
        storage.save_embedding("page", pid0, "other-model", np.ones(4, dtype=np.float32))
        storage.save_embedding("page", pid1, "other-model", np.ones(4, dtype=np.float32))

        Image.new("RGB", (120, 160), (230, 230, 230)).save(img)
        future = time.time() + 10.0
        os.utime(img, (future, future))

        indexer.scan_all(source_id=src_id)
        refreshed = storage.list_pages(scan["id"])
        assert len(refreshed) == 1
        assert storage.list_crops(page_id=pid1) == []
        other_ids, _ = storage.load_embeddings("page", "other-model")
        assert other_ids == []
    finally:
        storage.close()


def test_two_column_left_wraps_inside_divider(tmp_path):
    long_given = " ".join(["mass_value_very_long"] * 12)
    doc = f"::given\n{long_given}\n::solution\n::end"
    res = generate_document(
        doc,
        out_pdf=tmp_path / "wrap_left.pdf",
        save_page_pngs=tmp_path / "pages",
        mode="stem",
        paper="blank",
        engine="draft",
        language="en",
        seed=5,
        scan_sim=False,
        preloaded_engine=DraftEngine(),
    )
    arr = np.array(Image.open(res.page_pngs[0]).convert("L"))
    # Divider sits at x <= 145 + 540 = 685; below the first-row 'Solution:' heading,
    # the wrapped left-column lines must never spill into the right column (x >= 760).
    ink_right_below_hdr = int((arr[380:, 760:] < 220).sum())
    assert ink_right_below_hdr == 0
    # And the wrapped left column must actually occupy multiple rows below y=380.
    ink_left_below_hdr = int((arr[380:, :670] < 220).sum())
    assert ink_left_below_hdr > 200

