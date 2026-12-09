"""Losses and metrics used by the Emuru trainer."""

from __future__ import annotations

import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F

__all__ = [
    "sobel_edge_loss",
    "laplacian_edge_loss",
    "differentiable_ctc_loss",
    "measure_64px_crispness",
]


def sobel_edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 between Sobel gradient maps of ``[B, 1, H, W]`` images."""
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=pred.device).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3)
    gx_p, gy_p = F.conv2d(pred, kx, padding=1), F.conv2d(pred, ky, padding=1)
    gx_t, gy_t = F.conv2d(target, kx, padding=1), F.conv2d(target, ky, padding=1)
    return F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t)


def laplacian_edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 between Laplacian responses of ``[B, 1, H, W]`` images."""
    kl = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]], device=pred.device).view(1, 1, 3, 3)
    return F.l1_loss(F.conv2d(pred, kl, padding=1), F.conv2d(target, kl, padding=1))


def differentiable_ctc_loss(
    model,
    crnn: torch.nn.Module,
    c2i: dict[str, int],
    pred_lat: torch.Tensor,
    texts: list[str],
    raw_ws: list[int],
    sub_k: int = 4,
    native_64: bool = True,
) -> torch.Tensor:
    """CTC legibility loss: decode predicted latents with the frozen VAE and read them with the frozen CRNN.

    Only ``sub_k`` samples with a plausible text/width ratio are decoded per call
    to keep the extra VRAM small. Gradients flow through the VAE decoder into the
    predicted latents.
    """
    B, T, _ = pred_lat.shape
    cands = []
    for i in range(B):
        t_ids = [c2i[c] for c in texts[i] if c in c2i]
        t_cols = min(T, (raw_ws[i] + 7) // 8)
        if 3 <= len(t_ids) <= 48 and 8 <= t_cols <= 108 and (t_cols * 2) >= (len(t_ids) + 4):
            cands.append((i, t_ids, t_cols))
    if not cands:
        return pred_lat.new_zeros(())

    picks = random.sample(cands, min(sub_k, len(cands)))
    max_tc = max(p[2] for p in picks)
    sub_lat = pred_lat[[p[0] for p in picks], :max_tc, :].float()
    rec = model.vae.decode(model.z_rearrange(sub_lat)).sample[:, :1, :, :].clamp(-1.0, 1.0)
    K, _, _, W = rec.shape

    if native_64:
        w_pad = ((W + 3) // 4) * 4
        inp = rec if w_pad == W else torch.ones((K, 1, 64, w_pad), device=rec.device, dtype=torch.float32)
        if w_pad != W:
            inp[:, :, :, :W] = rec
        scale_t = 1.0
    else:
        nw = max(8, int(round(W * (52.0 / 64.0))))
        nw_pad = ((nw + 3) // 4) * 4
        rs = F.interpolate(rec, size=(52, nw), mode="bilinear", align_corners=False)
        inp = torch.ones((K, 1, 64, nw_pad), device=rec.device, dtype=torch.float32)
        inp[:, :, 6:58, :nw] = rs
        scale_t = 52.0 / 64.0

    with torch.backends.cudnn.flags(enabled=False):
        log_probs = crnn(inp)
    T_ctc = log_probs.size(0)
    inp_lens = torch.tensor([min(T_ctc, max(1, int(round((p[2] * 8) * scale_t / 4.0)) + 2)) for p in picks], device=rec.device, dtype=torch.long)
    tgt_lens = torch.tensor([len(p[1]) for p in picks], device=rec.device, dtype=torch.long)
    targets = torch.tensor([c for p in picks for c in p[1]], device=rec.device, dtype=torch.long)
    if (inp_lens < tgt_lens).any():
        return pred_lat.new_zeros(())
    return F.ctc_loss(log_probs, targets, inp_lens, tgt_lens, blank=0, zero_infinity=True)


def measure_64px_crispness(arr_u8: np.ndarray) -> tuple[float, float]:
    """Return ``(r75, blot5)`` for a 64 px strip: stroke radius percentile and dense-smudge fraction."""
    ink = np.clip((255.0 - arr_u8.astype(np.float32)) / 255.0, 0.0, 1.0)
    bm = (ink > 0.28).astype(np.uint8)
    if int(bm.sum()) < 24:
        return 0.0, 0.0
    dt = cv2.distanceTransform(bm, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dt_nz = dt[bm > 0]
    r75 = float(np.percentile(dt_nz, 75)) if dt_nz.size >= 16 else 0.0
    loc = cv2.filter2D((ink > 0.35).astype(np.float32), -1, np.ones((5, 5), dtype=np.float32) / 25.0)
    blot5 = float((loc[bm > 0] > 0.72).mean())
    return r75, blot5
