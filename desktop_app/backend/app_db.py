"""SQLite persistence for the desktop studio: settings, generation history and review issues."""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skripta import config  # noqa: E402  (light module: no ML imports)

JOB_COLUMNS = (
    "id", "title", "source", "status", "mode", "engine", "paper", "use_scanned_paper", "pen", "language",
    "show_header", "author", "topic", "subtitle", "tag", "date_str", "text_body", "seed",
    "model_text", "model_stem", "pdf_path", "pages_dir", "page_count", "progress_pct", "current_stage",
    "current_line", "error_msg", "downloads_copy_path", "created_at", "started_at", "finished_at", "duration_sec",
)
BOOL_JOB_COLUMNS = ("use_scanned_paper", "show_header")
ISSUE_EDITABLE = ("note", "category", "status", "resolution_note")


def default_settings() -> dict[str, Any]:
    return {
        "ui_language": "en",
        "theme_mode": "light",
        "theme_accent": "indigo",
        "default_author": "",
        "default_pen": "black",
        "default_paper": "lined",
        "default_mode": "text",
        "default_language": "auto",
        "default_show_header": False,
        "default_use_scanned_paper": False,
        "auto_copy_downloads": False,
        "auto_unload_minutes": 15,
        "downloads_dir": str(Path.home() / "Downloads"),
        "active_text_model": "",
        "active_stem_model": "",
        "trocr_enabled": True,
        "trocr_model_id": "",
    }


class StudioDB:
    """Thread-safe wrapper around the studio database in ``<DATA_DIR>/app``."""

    def __init__(self, app_dir: Optional[Path] = None) -> None:
        self.app_dir = Path(app_dir) if app_dir is not None else config.app_data_dir()
        self.jobs_dir = self.app_dir / "jobs"
        self.issues_dir = self.app_dir / "issues"
        self.db_path = self.app_dir / "skripta.db"
        for d in (self.app_dir, self.jobs_dir, self.issues_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'ui',
                    status TEXT NOT NULL DEFAULT 'queued',
                    mode TEXT NOT NULL DEFAULT 'text',
                    engine TEXT NOT NULL DEFAULT 'emuru',
                    paper TEXT NOT NULL DEFAULT 'lined',
                    use_scanned_paper INTEGER NOT NULL DEFAULT 0,
                    pen TEXT NOT NULL DEFAULT 'black',
                    language TEXT NOT NULL DEFAULT 'auto',
                    show_header INTEGER NOT NULL DEFAULT 0,
                    author TEXT NOT NULL DEFAULT '',
                    topic TEXT NOT NULL DEFAULT '',
                    subtitle TEXT NOT NULL DEFAULT '',
                    tag TEXT NOT NULL DEFAULT '',
                    date_str TEXT NOT NULL DEFAULT '',
                    text_body TEXT NOT NULL DEFAULT '',
                    seed INTEGER NOT NULL DEFAULT 42,
                    model_text TEXT NOT NULL DEFAULT '',
                    model_stem TEXT NOT NULL DEFAULT '',
                    pdf_path TEXT NOT NULL DEFAULT '',
                    pages_dir TEXT NOT NULL DEFAULT '',
                    page_count INTEGER NOT NULL DEFAULT 0,
                    progress_pct REAL NOT NULL DEFAULT 0.0,
                    current_stage TEXT NOT NULL DEFAULT 'queued',
                    current_line TEXT NOT NULL DEFAULT '',
                    error_msg TEXT NOT NULL DEFAULT '',
                    downloads_copy_path TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    started_at REAL DEFAULT NULL,
                    finished_at REAL DEFAULT NULL,
                    duration_sec REAL DEFAULT NULL
                );
                CREATE TABLE IF NOT EXISTS issues (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    page_num INTEGER NOT NULL,
                    strokes_json TEXT NOT NULL,
                    bbox_json TEXT NOT NULL,
                    crop_path TEXT NOT NULL DEFAULT '',
                    note TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL DEFAULT 'letter',
                    model_name TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'open',
                    resolution_note TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at);
                CREATE INDEX IF NOT EXISTS idx_issues_job ON issues(job_id);
                """
            )

    def recover_interrupted(self) -> int:
        """Mark leftover queued/running jobs from a previous crashed server as failed.

        Call only once the current process holds the exclusive backend instance lock for
        this data directory, so a second overlapping startup never fails live jobs.
        """
        with self._lock, self._conn() as conn:
            cur = conn.execute(
                "UPDATE jobs SET status='failed', current_stage='failed', error_msg='Interrupted by application restart' "
                "WHERE status IN ('queued','running')"
            )
            return int(cur.rowcount or 0)

    # ------------------------------------------------------------------ settings

    def get_settings(self) -> dict[str, Any]:
        out = default_settings()
        with self._lock, self._conn() as conn:
            for row in conn.execute("SELECT key, value_json FROM settings").fetchall():
                try:
                    out[row["key"]] = json.loads(row["value_json"])
                except ValueError:
                    out[row["key"]] = row["value_json"]
        return out

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        known = default_settings()
        with self._lock, self._conn() as conn:
            for k, v in patch.items():
                if k not in known:
                    continue
                conn.execute(
                    "INSERT INTO settings(key, value_json) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
                    (str(k), json.dumps(v, ensure_ascii=False)),
                )
        return self.get_settings()

    # ------------------------------------------------------------------ jobs

    def create_job(self, data: dict[str, Any]) -> dict[str, Any]:
        job_id = data.get("id") or f"doc_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job_dir = self.jobs_dir / job_id
        pages_dir = job_dir / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        title = (data.get("title") or "").strip()
        if not title:
            title = (data.get("topic") or "").strip()
        if not title:
            first = next((ln.strip().lstrip("#").strip() for ln in str(data.get("text_body", "")).splitlines() if ln.strip()), "")
            title = (first[:60] + ("…" if len(first) > 60 else "")) or "Untitled document"
        safe = "".join(c if (c.isalnum() or c in " _-.") else "_" for c in title).strip().replace(" ", "_")[:48] or "document"
        rec: dict[str, Any] = {
            "id": job_id,
            "title": title,
            "source": data.get("source", "ui"),
            "status": "queued",
            "mode": data.get("mode", "text"),
            "engine": data.get("engine", "emuru"),
            "paper": data.get("paper", "lined"),
            "use_scanned_paper": 1 if data.get("use_scanned_paper") else 0,
            "pen": data.get("pen", "black"),
            "language": data.get("language", "auto"),
            "show_header": 1 if data.get("show_header") else 0,
            "author": data.get("author", ""),
            "topic": data.get("topic", ""),
            "subtitle": data.get("subtitle", ""),
            "tag": data.get("tag", ""),
            "date_str": str(data.get("date_str", "")),
            "text_body": data.get("text_body", ""),
            "seed": int(data.get("seed", 42)),
            "model_text": data.get("model_text", ""),
            "model_stem": data.get("model_stem", ""),
            "pdf_path": str(job_dir / f"{safe}_{job_id[-6:]}.pdf"),
            "pages_dir": str(pages_dir),
            "page_count": 0,
            "progress_pct": 0.0,
            "current_stage": "queued",
            "current_line": "",
            "error_msg": "",
            "downloads_copy_path": "",
            "created_at": time.time(),
        }
        cols = list(rec.keys())
        with self._lock, self._conn() as conn:
            conn.execute(f"INSERT INTO jobs({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})", [rec[c] for c in cols])
        job = self.get_job(job_id)
        assert job is not None
        return job

    def update_job(self, job_id: str, **fields: Any) -> Optional[dict[str, Any]]:
        fields = {k: v for k, v in fields.items() if k in JOB_COLUMNS and k != "id"}
        if not fields:
            return self.get_job(job_id)
        sets = ", ".join(f"{k}=?" for k in fields)
        with self._lock, self._conn() as conn:
            conn.execute(f"UPDATE jobs SET {sets} WHERE id=?", list(fields.values()) + [job_id])
        return self.get_job(job_id)

    def _enrich_job(self, row: sqlite3.Row, issue_count: int = 0) -> dict[str, Any]:
        d = {k: row[k] for k in row.keys() if not k.startswith("_")}
        for k in BOOL_JOB_COLUMNS:
            d[k] = bool(d.get(k, 0))
        pdir = Path(d["pages_dir"]) if d.get("pages_dir") else None
        pages: list[dict[str, Any]] = []
        if pdir and pdir.exists():
            for idx, p in enumerate(sorted(pdir.glob("page_*.png")), 1):
                pages.append({"page_num": idx, "filename": p.name, "path": str(p), "url": f"/api/jobs/{d['id']}/pages/{idx}"})
        d["pages"] = pages
        if pages and not d.get("page_count"):
            d["page_count"] = len(pages)
        d["pdf_exists"] = bool(d.get("pdf_path") and Path(d["pdf_path"]).exists())
        d["pdf_url"] = f"/api/jobs/{d['id']}/pdf" if d["pdf_exists"] else ""
        d["issue_count"] = issue_count
        return d

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not row:
                return None
            cnt = conn.execute("SELECT COUNT(*) FROM issues WHERE job_id=?", (job_id,)).fetchone()[0]
            return self._enrich_job(row, int(cnt))

    def list_jobs(
        self,
        limit: int = 60,
        offset: int = 0,
        query: str = "",
        status: str = "",
        source: str = "",
        has_issues: bool = False,
    ) -> list[dict[str, Any]]:
        sql = "SELECT j.*, (SELECT COUNT(*) FROM issues i WHERE i.job_id = j.id) AS _icnt FROM jobs j WHERE 1=1"
        params: list[Any] = []
        if query.strip():
            q = f"%{query.strip()}%"
            sql += " AND (j.title LIKE ? OR j.topic LIKE ? OR j.text_body LIKE ? OR j.tag LIKE ? OR j.author LIKE ?)"
            params.extend([q, q, q, q, q])
        if status.strip():
            sql += " AND j.status=?"
            params.append(status.strip())
        if source.strip():
            sql += " AND j.source=?"
            params.append(source.strip())
        if has_issues:
            sql += " AND EXISTS (SELECT 1 FROM issues i WHERE i.job_id = j.id)"
        sql += " ORDER BY j.created_at DESC LIMIT ? OFFSET ?"
        params.append(max(1, min(1000, int(limit))))
        params.append(max(0, int(offset)))
        with self._lock, self._conn() as conn:
            return [self._enrich_job(r, int(r["_icnt"])) for r in conn.execute(sql, params).fetchall()]

    def delete_job(self, job_id: str) -> bool:
        if not self.get_job(job_id):
            return False
        with self._lock, self._conn() as conn:
            for row in conn.execute("SELECT crop_path FROM issues WHERE job_id=?", (job_id,)).fetchall():
                cp = Path(row["crop_path"]) if row["crop_path"] else None
                if cp and cp.exists():
                    cp.unlink(missing_ok=True)
            conn.execute("DELETE FROM issues WHERE job_id=?", (job_id,))
            conn.execute("DELETE FROM jobs WHERE id=?", (job_id,))
        shutil.rmtree(self.jobs_dir / job_id, ignore_errors=True)
        return True

    # ------------------------------------------------------------------ issues

    def create_issue(
        self,
        job_id: str,
        page_num: int,
        strokes: list[list[list[float]]],
        bbox: list[float],
        crop_path: str = "",
        note: str = "",
        category: str = "letter",
        model_name: str = "",
    ) -> dict[str, Any]:
        with self._lock, self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO issues(job_id, page_num, strokes_json, bbox_json, crop_path, note, category, model_name, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)",
                (job_id, int(page_num), json.dumps(strokes), json.dumps(bbox), crop_path, note.strip(), category.strip() or "letter", model_name.strip(), time.time()),
            )
            iid = int(cur.lastrowid)
        issue = self.get_issue(iid)
        assert issue is not None
        return issue

    def _enrich_issue(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["strokes"] = json.loads(d.pop("strokes_json", "[]"))
        except ValueError:
            d["strokes"] = []
        try:
            d["bbox"] = json.loads(d.pop("bbox_json", "[0,0,1,1]"))
        except ValueError:
            d["bbox"] = [0, 0, 1, 1]
        d["crop_url"] = f"/api/issues/{d['id']}/crop" if (d.get("crop_path") and Path(d["crop_path"]).exists()) else ""
        return d

    def get_issue(self, issue_id: int) -> Optional[dict[str, Any]]:
        with self._lock, self._conn() as conn:
            row = conn.execute(
                "SELECT i.*, j.title AS job_title FROM issues i LEFT JOIN jobs j ON j.id = i.job_id WHERE i.id=?",
                (int(issue_id),),
            ).fetchone()
            return self._enrich_issue(row) if row else None

    def list_issues(self, status: str = "", job_id: str = "", limit: int = 200) -> list[dict[str, Any]]:
        sql = "SELECT i.*, j.title AS job_title FROM issues i LEFT JOIN jobs j ON j.id = i.job_id WHERE 1=1"
        params: list[Any] = []
        if status.strip():
            sql += " AND i.status=?"
            params.append(status.strip())
        if job_id.strip():
            sql += " AND i.job_id=?"
            params.append(job_id.strip())
        sql += " ORDER BY i.created_at DESC LIMIT ?"
        params.append(max(1, min(2000, int(limit))))
        with self._lock, self._conn() as conn:
            return [self._enrich_issue(r) for r in conn.execute(sql, params).fetchall()]

    def update_issue(self, issue_id: int, **fields: Any) -> Optional[dict[str, Any]]:
        allowed = {k: v for k, v in fields.items() if k in ISSUE_EDITABLE}
        if not self.get_issue(issue_id):
            return None
        if allowed:
            sets = ", ".join(f"{k}=?" for k in allowed)
            with self._lock, self._conn() as conn:
                conn.execute(f"UPDATE issues SET {sets} WHERE id=?", list(allowed.values()) + [int(issue_id)])
        return self.get_issue(issue_id)

    def delete_issue(self, issue_id: int) -> bool:
        iss = self.get_issue(issue_id)
        if not iss:
            return False
        cp = Path(iss["crop_path"]) if iss.get("crop_path") else None
        if cp and cp.exists():
            cp.unlink(missing_ok=True)
        with self._lock, self._conn() as conn:
            conn.execute("DELETE FROM issues WHERE id=?", (int(issue_id),))
        return True
