"""Multimodal embeddings for the scan library.

:class:`ClipstralEmbedder` wraps the configured CLIP-style model (default from
``config.CLIPSTRAL_MODEL_ID``) and produces L2-normalized vectors for texts
and page images. torch/transformers are imported lazily inside the model
loading path, so importing this module stays cheap.

When the heavy stack (or the model download) is unavailable, the library falls
back to :class:`HashingEmbedder`, a deterministic offline embedder: character
n-gram hashing for text and luminance-thumbnail pooling for images. It is
weaker than the neural model but keeps the whole curation UI functional
offline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from . import library_config


class HashingEmbedder:
    """Deterministic offline embedder used when the neural model is unavailable."""

    def __init__(self, dim: int = library_config.EMBED_DIM_FALLBACK) -> None:
        self.dim = int(dim)
        self.model_id = "hashing-fallback"

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for n in (2, 3, 4):
                for k in range(max(0, len(text) - n + 1)):
                    gram = text[k : k + n].lower()
                    out[i, _hash(gram, self.dim)] += 1.0
        return _l2(out)

    def embed_images(self, image_paths: Sequence[Path]) -> np.ndarray:
        from PIL import Image

        out = np.zeros((len(image_paths), self.dim), dtype=np.float32)
        for i, path in enumerate(image_paths):
            try:
                with Image.open(path) as im:
                    arr = np.array(im.convert("L").resize((16, 16)), dtype=np.float32) / 255.0
            except Exception:
                continue
            pooled = arr.reshape(-1)
            if pooled.size:
                out[i, : min(self.dim, pooled.size)] = pooled[: self.dim]
        return _l2(out)


def _hash(text: str, dim: int) -> int:
    h = 2166136261
    for ch in text:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h % dim


def _l2(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-8)


class ClipstralEmbedder:
    """Text and image embeddings via a CLIP-style multimodal model.

    The model is loaded on first use (lazy torch/transformers import) and its
    API is probed defensively, since CLIP-like checkpoints expose slightly
    different method names across families.
    """

    def __init__(
        self,
        model_id: "str | None" = None,
        device: "str | None" = None,
        dim: int = library_config.EMBED_DIM_FALLBACK,
    ) -> None:
        self.model_id = model_id or library_config.embed_model_id()
        self._device = device
        self._dim = int(dim)
        self._model = None
        self._processor = None
        self._torch = None
        self._load_failed = False

    # -- lazy loading ---------------------------------------------------------

    def _ensure_loaded(self) -> bool:
        """Load the model; returns ``False`` when the heavy stack is unavailable."""
        if self._model is not None:
            return True
        if self._load_failed:
            return False
        try:
            import torch
            from transformers import AutoModel, AutoProcessor

            device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._torch = torch
            self._model = AutoModel.from_pretrained(self.model_id, trust_remote_code=True).to(device)
            self._model.eval()
            try:
                self._processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
            except Exception:
                self._processor = None
            return True
        except Exception:
            self._model = None
            self._load_failed = True
            return False

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def active_model_id(self) -> str:
        """Identifier of the vector space actually emitted by this embedder."""
        if self._ensure_loaded():
            return self.model_id
        return f"fallback-hashing-{self._dim}"

    # -- embedding ------------------------------------------------------------

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed query strings; falls back to :class:`HashingEmbedder` offline."""
        texts = [str(t) for t in texts]
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        if not self._ensure_loaded():
            return _match_dim(HashingEmbedder(self._dim).embed_texts(texts), self._dim)
        with self._torch.no_grad():
            feats = _extract_text_features(self._model, self._processor, texts)
        return _l2(np.asarray(feats, dtype=np.float32))

    def embed_images(self, image_paths: "Sequence[Path]") -> np.ndarray:
        """Embed page images (any mode); falls back to hashing offline."""
        paths = [Path(p) for p in image_paths]
        if not paths:
            return np.zeros((0, self._dim), dtype=np.float32)
        if not self._ensure_loaded():
            return _match_dim(HashingEmbedder(self._dim).embed_images(paths), self._dim)
        from PIL import Image

        feats = []
        zero = None
        with self._torch.no_grad():
            for path in paths:
                try:
                    with Image.open(path) as im:
                        vec = _extract_image_features(self._model, self._processor, im.convert("RGB"))
                except Exception:
                    vec = np.zeros(self._dim, dtype=np.float32) if zero is None else zero
                    zero = vec
                feats.append(vec)
        return _l2(np.asarray(feats, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single user query (text)."""
        return self.embed_texts([text])[0]


def _extract_text_features(model, processor, texts: list[str]) -> np.ndarray:
    """Call whichever text-feature API the model family exposes (always returns ``[B, D]``)."""
    if processor is not None and hasattr(processor, "text"):
        batch = processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        batch = {k: v.to(next(model.parameters()).device) for k, v in batch.items() if hasattr(v, "to")}
        out = model.get_text_features(**batch) if hasattr(model, "get_text_features") else model(**batch).pooler_output
    elif hasattr(model, "embed_texts"):
        arr = np.asarray(model.embed_texts(texts), dtype=np.float32)
        return arr[None, :] if arr.ndim == 1 else arr
    else:
        raise RuntimeError("model exposes no text API")
    return _pool(out, keep_batch=True)


def _extract_image_features(model, processor, pil_image) -> np.ndarray:
    """Call whichever image-feature API the model family exposes (always returns ``[D]``)."""
    if processor is not None and hasattr(processor, "images"):
        batch = processor(images=pil_image, return_tensors="pt")
        batch = {k: v.to(next(model.parameters()).device) for k, v in batch.items() if hasattr(v, "to")}
        out = model.get_image_features(**batch) if hasattr(model, "get_image_features") else model.vision_model(**batch).pooler_output
    elif hasattr(model, "embed_images"):
        arr = np.asarray(model.embed_images([pil_image]), dtype=np.float32)
        return arr[0] if arr.ndim >= 2 else arr
    else:
        raise RuntimeError("model exposes no image API")
    return _pool(out, keep_batch=False)


def _pool(tensor, *, keep_batch: bool = False) -> np.ndarray:
    """Pool sequence dims and preserve ``[B, D]`` for batches or reduce to ``[D]`` for a single item."""
    t = tensor
    if t.ndim == 3:
        t = t.mean(dim=1)
    arr = t.detach().float().cpu().numpy()
    if keep_batch:
        return arr[None, :] if arr.ndim == 1 else arr
    if arr.ndim == 2 and arr.shape[0] == 1:
        return arr[0]
    return arr


def _match_dim(mat: np.ndarray, dim: int) -> np.ndarray:
    """Project/zero-pad a fallback embedding to the requested dimension."""
    if mat.shape[1] == dim:
        return mat
    out = np.zeros((mat.shape[0], dim), dtype=np.float32)
    out[:, : min(dim, mat.shape[1])] = mat[:, :dim]
    return out
