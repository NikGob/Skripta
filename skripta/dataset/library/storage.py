"""SQLite persistence for the scan library.

One file (``library.sqlite3``) holds user-added sources, imported scans and
their rendered pages, curated word crops and page embeddings. The class is
thread-safe (FastAPI handlers run in a threadpool) and creates its schema on
first use.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import library_config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    path TEXT NOT NULL,
    added_at TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    last_scan_at TEXT
);
CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    path TEXT NOT NULL UNIQUE,
    rel_path TEXT NOT NULL,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    page_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ok',
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    page_index INTEGER NOT NULL,
    image_path TEXT NOT NULL,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    UNIQUE (scan_id, page_index)
);
CREATE TABLE IF NOT EXISTS crops (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    page_id INTEGER NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
    x0 INTEGER NOT NULL, y0 INTEGER NOT NULL, x1 INTEGER NOT NULL, y1 INTEGER NOT NULL,
    text TEXT NOT NULL DEFAULT '',
    rating INTEGER NOT NULL DEFAULT 0,
    split TEXT NOT NULL DEFAULT 'unsorted',
    tags TEXT NOT NULL DEFAULT '[]',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    item_type TEXT NOT NULL,
    item_id INTEGER NOT NULL,
    model_id TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (item_type, item_id, model_id)
);
CREATE INDEX IF NOT EXISTS idx_scans_source ON scans(source_id);
CREATE INDEX IF NOT EXISTS idx_pages_scan ON pages(scan_id);
CREATE INDEX IF NOT EXISTS idx_crops_page ON crops(page_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class LibraryStorage:
    """Thread-safe access to the library database."""

    def __init__(self, db_path: "Path | str | None" = None) -> None:
        self.db_path = Path(db_path) if db_path else library_config.db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    # -- lifecycle ------------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "LibraryStorage":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _exec(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    # -- sources ---------------------------------------------------------------

    def add_source(self, name: str, path: "Path | str") -> int:
        """Register a scan source folder (or a single file) by name."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"source path not found: {p}")
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO sources (name, path, added_at) VALUES (?, ?, ?)",
                (str(name), str(p.resolve()), _now()),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_sources(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM sources ORDER BY name").fetchall()
            return [dict(r) for r in rows]

    def get_source(self, source_id: int) -> "dict | None":
        with self._lock:
            row = self._conn.execute("SELECT * FROM sources WHERE id=?", (int(source_id),)).fetchone()
            return dict(row) if row else None

    def remove_source(self, source_id: int) -> bool:
        """Remove a source and every scan/page/crop imported from it."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM sources WHERE id=?", (int(source_id),))
            # Embeddings carry no FK; drop the ones whose pages just cascaded away.
            self._conn.execute("DELETE FROM embeddings WHERE item_type='page' AND item_id NOT IN (SELECT id FROM pages)")
            self._conn.commit()
            return cur.rowcount > 0

    def set_source_enabled(self, source_id: int, enabled: bool) -> None:
        self._exec("UPDATE sources SET enabled=? WHERE id=?", (1 if enabled else 0, int(source_id)))

    def touch_source(self, source_id: int) -> None:
        self._exec("UPDATE sources SET last_scan_at=? WHERE id=?", (_now(), int(source_id)))

    # -- scans and pages ---------------------------------------------------------

    def upsert_scan(self, source_id: int, path: Path, rel_path: str, mtime: float, size: int, page_count: int, status: str = "ok") -> int:
        """Insert or refresh a scan row; returns the scan id."""
        with self._lock:
            cur = self._conn.execute(
                """INSERT INTO scans (source_id, path, rel_path, mtime, size, page_count, status, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (path) DO UPDATE SET
                     mtime=excluded.mtime, size=excluded.size, page_count=excluded.page_count,
                     status=excluded.status, updated_at=excluded.updated_at""",
                (int(source_id), str(path), rel_path, float(mtime), int(size), int(page_count), status, _now()),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT id FROM scans WHERE path=?", (str(path),)).fetchone()
            return int(row["id"])

    def list_scans(self, source_id: "int | None" = None) -> list[dict]:
        with self._lock:
            if source_id is None:
                rows = self._conn.execute("SELECT * FROM scans ORDER BY rel_path").fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM scans WHERE source_id=? ORDER BY rel_path", (int(source_id),)).fetchall()
            return [dict(r) for r in rows]

    def get_scan_by_path(self, path: "Path | str") -> "dict | None":
        with self._lock:
            row = self._conn.execute("SELECT * FROM scans WHERE path=?", (str(path),)).fetchone()
            return dict(row) if row else None

    def set_scan_pages(self, scan_id: int, page_count: int, status: str = "ok") -> None:
        self._exec("UPDATE scans SET page_count=?, status=?, updated_at=? WHERE id=?", (int(page_count), status, _now(), int(scan_id)))

    def add_page(self, scan_id: int, page_index: int, image_path: "Path | str", width: int, height: int) -> int:
        """Insert or refresh one rendered page; returns the page id."""
        with self._lock:
            self._conn.execute(
                """INSERT INTO pages (scan_id, page_index, image_path, width, height)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT (scan_id, page_index) DO UPDATE SET
                     image_path=excluded.image_path, width=excluded.width, height=excluded.height""",
                (int(scan_id), int(page_index), str(image_path), int(width), int(height)),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT id FROM pages WHERE scan_id=? AND page_index=?", (int(scan_id), int(page_index))
            ).fetchone()
            return int(row["id"])

    def list_pages(self, scan_id: "int | None" = None) -> list[dict]:
        with self._lock:
            if scan_id is None:
                rows = self._conn.execute("SELECT * FROM pages ORDER BY scan_id, page_index").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM pages WHERE scan_id=? ORDER BY page_index", (int(scan_id),)
                ).fetchall()
            return [dict(r) for r in rows]

    def get_page(self, page_id: int) -> "dict | None":
        with self._lock:
            row = self._conn.execute("SELECT * FROM pages WHERE id=?", (int(page_id),)).fetchone()
            return dict(row) if row else None

    # -- embeddings ----------------------------------------------------------------

    def save_embedding(self, item_type: str, item_id: int, model_id: str, vector: np.ndarray) -> None:
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        self._exec(
            "INSERT OR REPLACE INTO embeddings (item_type, item_id, model_id, dim, vector) VALUES (?, ?, ?, ?, ?)",
            (item_type, int(item_id), model_id, int(vec.size), vec.tobytes()),
        )

    def load_embeddings(
        self,
        item_type: str,
        model_id: str,
        expected_dim: "int | None" = None,
    ) -> tuple[list[int], np.ndarray]:
        """Return ``(item_ids, matrix)`` of stored embeddings for one model and vector dimension."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT item_id, dim, vector FROM embeddings WHERE item_type=? AND model_id=? ORDER BY item_id",
                (item_type, model_id),
            ).fetchall()
        if expected_dim is not None:
            rows = [r for r in rows if int(r["dim"]) == int(expected_dim)]
        elif rows:
            first_dim = int(rows[0]["dim"])
            rows = [r for r in rows if int(r["dim"]) == first_dim]
        ids = [int(r["item_id"]) for r in rows]
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        return ids, np.stack([np.frombuffer(r["vector"], dtype=np.float32) for r in rows])

    def set_scan_status(self, scan_id: int, status: str) -> None:
        self._exec("UPDATE scans SET status=?, updated_at=? WHERE id=?", (str(status), _now(), int(scan_id)))

    def delete_page_embeddings(self, page_ids: "Sequence[int]") -> None:
        """Invalidate stored embeddings across every model space for the given page ids."""
        ids = [int(i) for i in page_ids]
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            self._conn.execute(
                f"DELETE FROM embeddings WHERE item_type='page' AND item_id IN ({placeholders})",
                ids,
            )
            self._conn.commit()

    def prune_scan_pages(self, scan_id: int, keep_count: int) -> list[dict]:
        """Remove pages with ``page_index >= keep_count`` plus their crops and embeddings."""
        with self._lock:
            stale_rows = self._conn.execute(
                "SELECT * FROM pages WHERE scan_id=? AND page_index>=? ORDER BY page_index",
                (int(scan_id), int(keep_count)),
            ).fetchall()
            stale = [dict(r) for r in stale_rows]
            if not stale:
                return []
            stale_ids = [int(r["id"]) for r in stale]
            placeholders = ",".join("?" for _ in stale_ids)
            self._conn.execute(
                f"DELETE FROM embeddings WHERE item_type='page' AND item_id IN ({placeholders})",
                stale_ids,
            )
            self._conn.execute(f"DELETE FROM crops WHERE page_id IN ({placeholders})", stale_ids)
            self._conn.execute(f"DELETE FROM pages WHERE id IN ({placeholders})", stale_ids)
            self._conn.commit()
            return stale

    def scan_has_embeddings(self, scan_id: int, model_id: str) -> bool:
        with self._lock:
            total = int(self._conn.execute("SELECT COUNT(*) FROM pages WHERE scan_id=?", (int(scan_id),)).fetchone()[0])
            if total == 0:
                return False
            embedded = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM embeddings e JOIN pages p ON p.id = e.item_id "
                    "WHERE e.item_type='page' AND e.model_id=? AND p.scan_id=?",
                    (model_id, int(scan_id)),
                ).fetchone()[0]
            )
            return embedded >= total

    # -- crops -------------------------------------------------------------------

    def add_crop(self, page_id: int, x0: int, y0: int, x1: int, y1: int, text: str, tags: "Sequence[str] | None" = None, split: str = "unsorted") -> int:
        now = _now()
        with self._lock:
            cur = self._conn.execute(
                """INSERT INTO crops (page_id, x0, y0, x1, y1, text, rating, split, tags, notes, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, '', ?, ?)""",
                (int(page_id), int(x0), int(y0), int(x1), int(y1), str(text), split, json.dumps(list(tags or [])), now, now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def update_crop(
        self,
        crop_id: int,
        text: "str | None" = None,
        rating: "int | None" = None,
        split: "str | None" = None,
        tags: "Sequence[str] | None" = None,
        notes: "str | None" = None,
    ) -> bool:
        sets: list[str] = []
        params: list[Any] = []
        if text is not None:
            sets.append("text=?")
            params.append(str(text))
        if rating is not None:
            sets.append("rating=?")
            params.append(int(rating))
        if split is not None:
            sets.append("split=?")
            params.append(str(split))
        if tags is not None:
            sets.append("tags=?")
            params.append(json.dumps(list(tags)))
        if notes is not None:
            sets.append("notes=?")
            params.append(str(notes))
        if not sets:
            return False
        sets.append("updated_at=?")
        params.append(_now())
        params.append(int(crop_id))
        cur = self._exec(f"UPDATE crops SET {', '.join(sets)} WHERE id=?", params)
        return cur.rowcount > 0

    def delete_crop(self, crop_id: int) -> bool:
        cur = self._exec("DELETE FROM crops WHERE id=?", (int(crop_id),))
        return cur.rowcount > 0

    def list_crops(self, split: "str | None" = None, page_id: "int | None" = None) -> list[dict]:
        with self._lock:
            sql = "SELECT * FROM crops"
            where: list[str] = []
            params: list[Any] = []
            if split is not None:
                where.append("split=?")
                params.append(split)
            if page_id is not None:
                where.append("page_id=?")
                params.append(int(page_id))
            if where:
                sql += " WHERE " + " AND ".join(where)
            sql += " ORDER BY id DESC"
            rows = self._conn.execute(sql, params).fetchall()
        crops = []
        for r in rows:
            d = dict(r)
            d["tags"] = json.loads(d.get("tags") or "[]")
            crops.append(d)
        return crops

    def counts(self) -> dict[str, int]:
        with self._lock:
            out = {}
            for table in ("sources", "scans", "pages", "crops"):
                out[table] = int(self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            return out
