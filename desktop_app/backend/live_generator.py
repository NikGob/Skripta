"""Sequential generation queue with live preview streaming over server-sent events."""

from __future__ import annotations

import asyncio
import queue
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Optional

try:
    from .app_db import StudioDB
    from .gpu_manager import GPUModelManager
except ImportError:
    from app_db import StudioDB  # type: ignore[no-redef]
    from gpu_manager import GPUModelManager  # type: ignore[no-redef]

LIVE_EVENTS = ("job_progress", "job_started", "job_done", "job_failed", "job_cancelled")


class EventHub:
    """Thread-safe fan-out from the worker thread into asyncio SSE subscriber queues."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []
        self.latest_live_state: dict[str, Any] = {}

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=64)
        with self._lock:
            self._subs.append((loop, q))
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subs = [(lp, qq) for lp, qq in self._subs if qq is not q]

    def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        msg = {"event": event_type, "data": payload, "ts": time.time()}
        if event_type in LIVE_EVENTS:
            self.latest_live_state = msg
        with self._lock:
            subs = list(self._subs)
        for loop, q in subs:
            if loop.is_closed():
                continue

            def _put(qq: asyncio.Queue = q, m: dict[str, Any] = msg) -> None:
                if qq.full():
                    try:
                        qq.get_nowait()
                    except Exception:
                        pass
                try:
                    qq.put_nowait(m)
                except Exception:
                    pass

            try:
                loop.call_soon_threadsafe(_put)
            except RuntimeError:
                pass


class LiveGenerationWorker:
    """Runs one generation at a time on a background thread (started on first use)."""

    def __init__(self, db: StudioDB, gpu: GPUModelManager, hub: EventHub) -> None:
        self.db = db
        self.gpu = gpu
        self.hub = hub
        self._q: "queue.Queue[str]" = queue.Queue()
        self._cancel_ids: set[str] = set()
        self._copy_dl_ids: set[str] = set()
        self._lock = threading.Lock()
        self.active_job_id: Optional[str] = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # ------------------------------------------------------------------ lifecycle

    def _ensure_started(self) -> None:
        with self._lock:
            if self._threads:
                return
            for target, name in ((self._run_loop, "studio-worker"), (self._idle_loop, "studio-auto-unload")):
                t = threading.Thread(target=target, name=name, daemon=True)
                t.start()
                self._threads.append(t)

    def stop(self) -> None:
        self._stop.set()

    def enqueue(self, job_id: str, copy_to_downloads: bool = False) -> None:
        if copy_to_downloads:
            self._copy_dl_ids.add(job_id)
        self._ensure_started()
        self._q.put(job_id)

    def request_cancel(self, job_id: str) -> bool:
        with self._lock:
            self._cancel_ids.add(job_id)
        job = self.db.get_job(job_id)
        if job and job["status"] == "queued":
            self.db.update_job(job_id, status="cancelled", current_stage="cancelled", finished_at=time.time())
            self.hub.publish("job_cancelled", {"job_id": job_id})
            return True
        return bool(job and job["status"] == "running")

    def _is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._cancel_ids

    # ------------------------------------------------------------------ loops

    def _idle_loop(self) -> None:
        while not self._stop.wait(30.0):
            try:
                mins = float(self.db.get_settings().get("auto_unload_minutes", 15) or 0)
                if mins > 0 and self.gpu.maybe_auto_unload(mins):
                    self.hub.publish("gpu_stats", self.gpu.get_gpu_status(force_poll=True))
            except Exception:
                pass

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            try:
                job_id = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._process_job(job_id)
            except Exception as exc:  # report every failure to the UI instead of killing the worker
                msg = f"{type(exc).__name__}: {exc}"
                self.db.update_job(job_id, status="failed", current_stage="failed", error_msg=msg, finished_at=time.time())
                self.hub.publish("job_failed", {"job_id": job_id, "error": msg})
            finally:
                self.active_job_id = None
                self.gpu.busy = False
                self._q.task_done()

    # ------------------------------------------------------------------ job

    def _process_job(self, job_id: str) -> None:
        job = self.db.get_job(job_id)
        if not job or job["status"] == "cancelled" or self._is_cancelled(job_id):
            return
        from skripta.document_generator import DocumentHeader, GenerationCancelled, generate_document, has_math_content
        from skripta.text_utils import detect_language

        self.active_job_id = job_id
        t0 = time.time()
        settings = self.db.get_settings()
        engine_kind = job.get("engine") or "emuru"
        is_stem = job["mode"] == "stem"
        lang = job.get("language") or "auto"
        if lang == "auto":
            lang = detect_language(job["text_body"])

        text_ckpt: Optional[Path] = None
        stem_ckpt: Optional[Path] = None
        if engine_kind == "emuru":
            info = self.gpu.scan_models(settings.get("active_text_model", ""), settings.get("active_stem_model", ""))
            text_ckpt = Path(info["active_text"]) if info["active_text"] else None
            stem_ckpt = Path(info["active_stem"]) if info["active_stem"] else None
            if text_ckpt is None and stem_ckpt is not None:
                text_ckpt, stem_ckpt = stem_ckpt, None
            if text_ckpt is None:
                raise RuntimeError(f"No Emuru checkpoint found in {info['models_dir']}. Import one on the Models tab or use the Draft engine.")

        self.gpu.busy = engine_kind == "emuru"
        self.db.update_job(
            job_id,
            status="running",
            started_at=t0,
            progress_pct=2.0,
            current_stage="loading_model",
            current_line="",
            model_text=text_ckpt.name if text_ckpt else "",
            model_stem=stem_ckpt.name if (is_stem and stem_ckpt) else "",
        )
        self.hub.publish("job_started", {"job_id": job_id, "title": job["title"], "mode": job["mode"]})

        last_db_write = [0.0]

        def on_progress(ev: dict[str, Any]) -> None:
            pct = float(ev.get("pct", 0.0))
            stage = str(ev.get("stage", "rendering"))
            cur_txt = str(ev.get("current_text") or "")
            elapsed = time.time() - t0
            eta = int(max(0.0, elapsed * (100.0 - pct) / max(5.0, pct))) if pct >= 8.0 else None
            now = time.time()
            if now - last_db_write[0] > 0.8 or stage != "rendering":
                self.db.update_job(job_id, progress_pct=pct, current_stage=stage, current_line=cur_txt)
                last_db_write[0] = now
            self.hub.publish("job_progress", {
                "job_id": job_id,
                "stage": stage,
                "pct": pct,
                "page_num": ev.get("page_num", 1),
                "total_pages_so_far": ev.get("total_pages_so_far", 1),
                "current_text": cur_txt,
                "elapsed_sec": round(elapsed, 1),
                "eta_sec": eta,
                "preview_jpg_b64": ev.get("preview_jpg_b64", ""),
            })

        trocr_id: Optional[str] = None
        if not settings.get("trocr_enabled", True):
            trocr_id = ""
        elif (settings.get("trocr_model_id") or "").strip():
            trocr_id = settings["trocr_model_id"].strip()

        prose_eng = None
        math_eng = None
        if engine_kind == "emuru" and text_ckpt is not None:
            needs_math = bool(is_stem and has_math_content(job["text_body"] or ""))
            prose_eng, math_eng = self.gpu.prepare_generation_engines(
                text_ckpt,
                stem_ckpt,
                language=lang,
                trocr_model_id=trocr_id,
                needs_math=needs_math,
                on_loading=lambda pct, name: on_progress({"stage": "loading_model", "pct": pct, "current_text": name}),
            )

        out_pdf = Path(job["pdf_path"])
        pages_dir = Path(job["pages_dir"])
        pages_dir.mkdir(parents=True, exist_ok=True)
        header = DocumentHeader(author=job["author"], topic=job["topic"], subtitle=job["subtitle"], tag=job["tag"], date=job["date_str"])
        try:
            res = generate_document(
                job["text_body"],
                out_pdf,
                mode=job["mode"],
                paper=job["paper"],
                pen=job["pen"],
                header=header,
                show_header=bool(job["show_header"]),
                use_scanned_paper=bool(job["use_scanned_paper"]),
                language=lang,
                seed=int(job["seed"]),
                save_page_pngs=pages_dir,
                engine=engine_kind,
                preloaded_engine=prose_eng,
                preloaded_math_engine=math_eng,
                on_progress=on_progress,
                cancel_check=lambda: self._is_cancelled(job_id),
            )
        except GenerationCancelled:
            self.db.update_job(job_id, status="cancelled", current_stage="cancelled", finished_at=time.time())
            self.hub.publish("job_cancelled", {"job_id": job_id})
            return

        dl_copy = ""
        want_dl = (job_id in self._copy_dl_ids) or bool(settings.get("auto_copy_downloads"))
        self._copy_dl_ids.discard(job_id)
        if want_dl:
            dl_dir = Path(settings.get("downloads_dir") or str(Path.home() / "Downloads"))
            if dl_dir.exists() and out_pdf.exists():
                dst = dl_dir / out_pdf.name
                shutil.copy2(out_pdf, dst)
                dl_copy = str(dst)

        done_job = self.db.update_job(
            job_id,
            status="done",
            page_count=res.page_count,
            progress_pct=100.0,
            current_stage="done",
            current_line="",
            downloads_copy_path=dl_copy,
            finished_at=time.time(),
            duration_sec=round(time.time() - t0, 1),
        )
        self.hub.publish("job_done", {"job_id": job_id, "job": done_job})
