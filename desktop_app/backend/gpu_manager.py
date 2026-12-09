"""Lazy, VRAM-aware model manager for the desktop studio.

Nothing heavy is imported at module import time: ``torch`` and the Emuru engine
are imported the first time a model is actually loaded. GPU telemetry comes from
``nvidia-smi`` so the UI can show live load before torch is ever touched.
"""

from __future__ import annotations

import gc
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skripta import config  # noqa: E402

MIN_CHECKPOINT_BYTES = 50_000_000  # Emuru checkpoints are ~1.4 GB; skip aligners and stray files
SMALL_GPU_GB = 14.0


def _torch_if_loaded():
    """Return the torch module only if something already imported it."""
    return sys.modules.get("torch")


class _SwappingEngineProxy:
    """Keeps at most one Emuru model resident in CUDA VRAM on small (<14 GB) GPUs."""

    def __init__(self, gpu: "GPUModelManager", engine: Any) -> None:
        self._gpu = gpu
        self._engine = engine

    @property
    def is_stem(self) -> bool:
        return bool(self._engine.is_stem)

    def reset_page_memory(self) -> None:
        self._engine.reset_page_memory()

    def render_symbol_fallback(self, *args: Any, **kwargs: Any) -> Any:
        return self._engine.render_symbol_fallback(*args, **kwargs)

    def render_text_strip(self, *args: Any, **kwargs: Any) -> Any:
        self._gpu.activate_engine(self._engine)
        return self._engine.render_text_strip(*args, **kwargs)

    def render_words_batch(self, *args: Any, **kwargs: Any) -> Any:
        self._gpu.activate_engine(self._engine)
        return self._engine.render_words_batch(*args, **kwargs)


class GPUModelManager:
    """Holds at most one text engine and one STEM engine; starts with nothing loaded."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.text_engine: Any = None
        self.text_key: Optional[tuple] = None
        self.stem_engine: Any = None
        self.stem_key: Optional[tuple] = None
        self._resident_engine: Any = None
        self.last_used_ts = 0.0
        self.busy = False
        self._last_poll = 0.0
        self._cached: dict[str, Any] = {}
        self._smi_missing = False

    # ------------------------------------------------------------------ checkpoints

    def scan_models(self, active_text: str = "", active_stem: str = "") -> dict[str, Any]:
        root = config.models_dir()
        ckpts = config.discover_checkpoints(root, min_bytes=MIN_CHECKPOINT_BYTES, include_intermediate=False)
        text_ckpts = [c for c in ckpts if c.kind == "text"]
        stem_ckpts = [c for c in ckpts if c.kind == "stem"]
        sel_text_c = config.pick_preferred_checkpoint(text_ckpts, active_text)
        sel_stem_c = config.pick_preferred_checkpoint(stem_ckpts, active_stem)
        sel_text = str(sel_text_c.path) if sel_text_c else ""
        sel_stem = str(sel_stem_c.path) if sel_stem_c else ""

        def _serialize(items: list[config.CheckpointInfo], active_id: str) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            for c in items:
                loaded_key = self.stem_key if c.kind == "stem" else self.text_key
                cid = str(c.path)
                out.append({
                    "id": cid,
                    "name": c.path.name,
                    "folder": c.folder,
                    "kind": c.kind,
                    "size_mb": c.size_mb,
                    "modified_at": c.modified_at,
                    "loaded": bool(loaded_key and loaded_key[0] == cid),
                    "active": cid == active_id,
                })
            return out

        return {
            "text": _serialize(text_ckpts, sel_text),
            "stem": _serialize(stem_ckpts, sel_stem),
            "active_text": sel_text,
            "active_stem": sel_stem,
            "models_dir": str(root),
        }

    def import_model(self, src_path: str, kind: str = "text", overwrite: bool = False) -> dict[str, Any]:
        src = Path(src_path).expanduser()
        if not src.is_file() or src.suffix.lower() != ".pt":
            raise ValueError("Select an existing checkpoint file (.pt)")
        kind = "stem" if str(kind).strip().lower() in ("stem", "math") else "text"
        dst_dir = config.models_dir()
        dst_dir.mkdir(parents=True, exist_ok=True)

        stem = src.stem
        if config.is_intermediate_checkpoint(dst_dir / f"{stem}.pt"):
            parent_hint = re.sub(r"[^a-zA-Z0-9_-]+", "_", src.parent.name).strip("_")
            if parent_hint and parent_hint.lower() not in ("models", "runs", "downloads", "tmp", "temp", "stem", "text"):
                if parent_hint.lower().startswith(f"emuru_{kind}"):
                    stem = parent_hint
                else:
                    stem = f"emuru_{kind}_{parent_hint}"
            else:
                stem = f"emuru_{kind}_imported"
        if kind == "stem" and config.classify_checkpoint_kind(dst_dir / f"{stem}.pt", dst_dir) != "stem":
            stem = f"{stem}_stem"
        elif kind == "text" and config.classify_checkpoint_kind(dst_dir / f"{stem}.pt", dst_dir) != "text":
            cleaned = re.sub(r"(?i)(?:^|[_-])?(?:stem|math)(?:[_-])?", "_", stem).strip("_")
            stem = cleaned or "emuru_text_imported"
            if config.classify_checkpoint_kind(dst_dir / f"{stem}.pt", dst_dir) != "text":
                stem = "emuru_text_imported"
        if config.is_intermediate_checkpoint(dst_dir / f"{stem}.pt"):
            stem = f"emuru_{kind}_imported"

        dst = dst_dir / f"{stem}{src.suffix}"
        same_file = dst.exists() and src.resolve() == dst.resolve()
        renamed = dst.name != src.name
        with self._lock:
            if not same_file and dst.exists():
                if overwrite:
                    if self.busy:
                        raise RuntimeError("Cannot overwrite a checkpoint while generation is running")
                    if self.text_key and Path(self.text_key[0]).resolve() == dst.resolve():
                        self._drop_text()
                    if self.stem_key and Path(self.stem_key[0]).resolve() == dst.resolve():
                        self._drop_stem()
                else:
                    base_stem = dst.stem
                    suffix = dst.suffix
                    idx = 2
                    while dst.exists():
                        dst = dst_dir / f"{base_stem}_{idx}{suffix}"
                        idx += 1
                    renamed = True
            if not same_file:
                shutil.copy2(src, dst)
        return {
            "imported_path": str(dst),
            "name": dst.name,
            "kind": kind,
            "renamed": renamed,
            "size_mb": round(dst.stat().st_size / 1e6, 1),
        }

    # ------------------------------------------------------------------ engines

    @staticmethod
    def _vram_gb() -> float:
        torch = _torch_if_loaded()
        if torch is None:
            import torch  # noqa: F811
        try:
            return torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
        except Exception:
            return 0.0

    def _evict_peer_for_small_gpu(self, target_kind: str, *, offload_only: bool) -> None:
        if not self.is_small_gpu():
            return
        peer = self.stem_engine if target_kind == "text" else self.text_engine
        if peer is None:
            return
        if offload_only:
            self._to_cpu(peer)
            if self._resident_engine is peer:
                self._resident_engine = None
            self._release()
        elif target_kind == "text":
            self._drop_stem()
        else:
            self._drop_text()

    def activate_engine(self, engine: Any) -> None:
        """Ensure ``engine`` is resident on CUDA while keeping small GPUs single-resident."""
        with self._lock:
            if not self.is_small_gpu() or self._resident_engine is engine:
                return
            for peer in (self.text_engine, self.stem_engine):
                if peer is not None and peer is not engine:
                    self._to_cpu(peer)
            self._release()
            self._to_device(engine)
            self._resident_engine = engine

    def get_text_engine(
        self,
        ckpt: Path,
        language: str = "ru",
        trocr_model_id: Optional[str] = None,
        style_source: Any = None,
        *,
        keep_stem: bool = False,
    ) -> Any:
        key = (str(ckpt), language, trocr_model_id, str(style_source) if style_source else "")
        with self._lock:
            self.last_used_ts = time.time()
            self._evict_peer_for_small_gpu("text", offload_only=keep_stem)
            if self.text_engine is not None and self.text_key == key:
                self._to_device(self.text_engine)
                self._resident_engine = self.text_engine
                return self.text_engine
            self._drop_text()
            from skripta.emuru_engine import EmuruHandwritingEngine

            self.text_engine = EmuruHandwritingEngine(Path(ckpt), style_source, trocr_model_id=trocr_model_id, language=language, is_stem=False)
            self.text_key = key
            self._resident_engine = self.text_engine
            self.last_used_ts = time.time()
            return self.text_engine

    def get_stem_engine(self, ckpt: Path, keep_text: bool = True, style_source: Any = None) -> Any:
        key = (str(ckpt), str(style_source) if style_source else "")
        with self._lock:
            self.last_used_ts = time.time()
            self._evict_peer_for_small_gpu("stem", offload_only=keep_text)
            if self.stem_engine is not None and self.stem_key == key:
                self._to_device(self.stem_engine)
                self._resident_engine = self.stem_engine
                return self.stem_engine
            self._drop_stem()
            from skripta.emuru_engine import EmuruHandwritingEngine

            stem_styles = config.styles_dir() / "stem"
            src = stem_styles if stem_styles.exists() else style_source
            self.stem_engine = EmuruHandwritingEngine(Path(ckpt), src, trocr_model_id="", is_stem=True)
            self.stem_key = key
            self._resident_engine = self.stem_engine
            self.last_used_ts = time.time()
            return self.stem_engine

    def prepare_generation_engines(
        self,
        text_ckpt: Path,
        stem_ckpt: Optional[Path] = None,
        *,
        language: str = "ru",
        trocr_model_id: Optional[str] = None,
        needs_math: bool = False,
        on_loading: Optional[Callable[[float, str], None]] = None,
    ) -> tuple[Any, Any]:
        """Prepare prose and optional STEM engines, wrapping them in VRAM-swapping proxies on small GPUs."""
        want_stem = bool(needs_math and stem_ckpt is not None and stem_ckpt.exists() and stem_ckpt != text_ckpt)
        if on_loading is not None:
            on_loading(3.0, text_ckpt.name)
        raw_prose = self.get_text_engine(text_ckpt, language=language, trocr_model_id=trocr_model_id, keep_stem=want_stem)
        if not want_stem or stem_ckpt is None:
            return raw_prose, None
        if on_loading is not None:
            on_loading(6.0, stem_ckpt.name)
        raw_math = self.get_stem_engine(stem_ckpt, keep_text=True)
        if self.is_small_gpu():
            return _SwappingEngineProxy(self, raw_prose), _SwappingEngineProxy(self, raw_math)
        return raw_prose, raw_math

    def is_small_gpu(self) -> bool:
        """Return True when running on a CUDA GPU with less than SMALL_GPU_GB VRAM."""
        vram = self._vram_gb()
        return 0.0 < vram < SMALL_GPU_GB

    @staticmethod
    def _to_cpu(engine: Any) -> None:
        try:
            engine.to_device("cpu")
        except Exception:
            pass

    @staticmethod
    def _to_device(engine: Any) -> None:
        torch = _torch_if_loaded()
        if torch is not None and torch.cuda.is_available():
            engine.to_device("cuda")

    def _release(self) -> None:
        gc.collect()
        torch = _torch_if_loaded()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

    def _drop_text(self) -> None:
        if self._resident_engine is self.text_engine:
            self._resident_engine = None
        if self.text_engine is not None:
            try:
                self.text_engine.unload()
            except Exception:
                pass
        self.text_engine = None
        self.text_key = None
        self._release()

    def _drop_stem(self) -> None:
        if self._resident_engine is self.stem_engine:
            self._resident_engine = None
        if self.stem_engine is not None:
            try:
                self.stem_engine.unload()
            except Exception:
                pass
        self.stem_engine = None
        self.stem_key = None
        self._release()

    def unload_all(self, force: bool = False) -> dict[str, Any]:
        with self._lock:
            if self.busy and not force:
                return {"unloaded": False, "reason": "busy"}
            had = [Path(k[0]).name for k in (self.text_key, self.stem_key) if k]
            self._drop_text()
            self._drop_stem()
            return {"unloaded": True, "freed_models": had, "gpu": self.get_gpu_status(force_poll=True)}

    def maybe_auto_unload(self, idle_minutes: float) -> bool:
        if idle_minutes <= 0:
            return False
        with self._lock:
            if self.busy or (self.text_engine is None and self.stem_engine is None):
                return False
            if self.last_used_ts > 0 and (time.time() - self.last_used_ts) >= idle_minutes * 60.0:
                self._drop_text()
                self._drop_stem()
                return True
        return False

    # ------------------------------------------------------------------ telemetry

    def get_gpu_status(self, force_poll: bool = False) -> dict[str, Any]:
        now = time.time()
        if force_poll or not self._cached or (now - self._last_poll) >= 1.5:
            self._cached = self._poll_nvidia_smi()
            self._last_poll = now
        info = dict(self._cached)
        loaded = []
        if self.text_key:
            loaded.append({"kind": "text", "name": Path(self.text_key[0]).name, "path": self.text_key[0]})
        if self.stem_key:
            loaded.append({"kind": "stem", "name": Path(self.stem_key[0]).name, "path": self.stem_key[0]})
        info["loaded_models"] = loaded
        info["busy"] = self.busy
        torch = _torch_if_loaded()
        info["torch_loaded"] = torch is not None
        if torch is not None and torch.cuda.is_available():
            info["torch_vram_mb"] = round(torch.cuda.memory_allocated() / 1e6, 1)
            info["torch_reserved_mb"] = round(torch.cuda.memory_reserved() / 1e6, 1)
        else:
            info["torch_vram_mb"] = 0.0
            info["torch_reserved_mb"] = 0.0
        info["idle_seconds"] = int(max(0, now - self.last_used_ts)) if (loaded and self.last_used_ts > 0) else 0
        return info

    def _poll_nvidia_smi(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "available": False,
            "name": "CPU",
            "util_pct": 0,
            "vram_used_mb": 0,
            "vram_total_mb": 0,
            "temp_c": 0,
            "power_w": 0.0,
            "pid": os.getpid(),
        }
        if self._smi_missing:
            return out
        exe = shutil.which("nvidia-smi")
        if exe is None:
            self._smi_missing = True
            return out
        try:
            kwargs: dict[str, Any] = {"stderr": subprocess.DEVNULL, "timeout": 3}
            if os.name == "nt":
                si = subprocess.STARTUPINFO()
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                kwargs["startupinfo"] = si
                kwargs["creationflags"] = 0x08000000
            raw = subprocess.check_output(
                [exe, "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                **kwargs,
            ).decode("utf-8", errors="ignore").strip().splitlines()
            if raw:
                parts = [p.strip() for p in raw[0].split(",")]
                if len(parts) >= 6:

                    def _num(s: str, cast=float, default=0):
                        try:
                            return cast(float(s))
                        except ValueError:
                            return default

                    out.update(
                        available=True,
                        name=parts[0],
                        util_pct=_num(parts[1], int),
                        vram_used_mb=_num(parts[2], int),
                        vram_total_mb=_num(parts[3], int),
                        temp_c=_num(parts[4], int),
                        power_w=round(_num(parts[5], float, 0.0), 1),
                    )
        except Exception:
            pass
        return out
