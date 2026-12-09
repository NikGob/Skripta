"""Optimizers and weight averaging for full-parameter Emuru fine-tuning.

* :class:`CPUOffloadAdamW` keeps FP32 master weights and Adam moments in system
  RAM while the GPU holds BF16 weights and gradients (ZeRO-Offload style). It is
  mathematically the same AdamW update and lets the ~705M-parameter T5-Large
  train on an 8 GB GPU (peak VRAM around 4.5-5.5 GB).
* :class:`ModelEMA` keeps an FP32 exponential moving average of trainable
  weights (on the GPU for large cards, on the CPU otherwise).
* :func:`build_optimizer` picks between them from the available VRAM.
"""

from __future__ import annotations

import math
from typing import Iterable, Union

import torch
import torch.nn as nn

__all__ = ["CPUOffloadAdamW", "ModelEMA", "build_optimizer", "detect_vram_gb", "OFFLOAD_BELOW_GB"]

OFFLOAD_BELOW_GB = 20.0


class CPUOffloadAdamW:
    """Exact FP32-master AdamW on the CPU for BF16 parameters living on the GPU."""

    def __init__(
        self,
        gpu_params: Iterable[nn.Parameter],
        lr: float = 3.2e-5,
        betas: tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        seen: set[int] = set()
        self.gpu_params: list[nn.Parameter] = []
        self.cpu_params: list[nn.Parameter] = []
        for p in gpu_params:
            # Tied parameters (shared T5 embeddings) are updated once.
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            self.gpu_params.append(p)
            self.cpu_params.append(nn.Parameter(p.detach().to("cpu", dtype=torch.float32)))
        self.opt = torch.optim.AdamW(self.cpu_params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    @property
    def param_groups(self):
        return self.opt.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.gpu_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self, max_grad_norm: float = 1.0) -> float:
        """Move grads to the CPU, clip by global norm, step AdamW, copy weights back. Returns the grad norm."""
        sq_norm = 0.0
        for gp, cp in zip(self.gpu_params, self.cpu_params):
            if gp.grad is None:
                cp.grad = None
                continue
            g_cpu = gp.grad.detach().to("cpu", dtype=torch.float32)
            sq_norm += float(g_cpu.pow(2).sum().item())
            cp.grad = g_cpu
            gp.grad = None
        total_norm = math.sqrt(sq_norm)
        if max_grad_norm > 0 and math.isfinite(total_norm) and total_norm > max_grad_norm:
            coef = max_grad_norm / (total_norm + 1e-6)
            for cp in self.cpu_params:
                if cp.grad is not None:
                    cp.grad.mul_(coef)
        if math.isfinite(total_norm):
            self.opt.step()
            for gp, cp in zip(self.gpu_params, self.cpu_params):
                gp.copy_(cp.data.to(device=gp.device, dtype=gp.dtype))
        self.opt.zero_grad(set_to_none=True)
        return total_norm


class ModelEMA:
    """FP32 exponential moving average of trainable parameters with a warm-up ramp."""

    def __init__(self, model: nn.Module, decay: float = 0.995, on_cpu: bool = False) -> None:
        self.decay = decay
        self.on_cpu = on_cpu
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {}
        self.backup: dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                t = p.detach().float().clone()
                self.shadow[name] = t.cpu() if on_cpu else t

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for name, p in model.named_parameters():
            if name not in self.shadow:
                continue
            src = p.detach().float()
            if self.on_cpu:
                src = src.cpu()
            self.shadow[name].mul_(d).add_(src, alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        """Swap EMA weights in (keeps a backup for :meth:`restore`)."""
        self.backup.clear()
        for name, p in model.named_parameters():
            if name not in self.shadow:
                continue
            self.backup[name] = p.detach().clone()
            p.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if name in self.backup:
                p.copy_(self.backup[name])
        self.backup.clear()


def detect_vram_gb(device: Union[str, torch.device, None] = None) -> float:
    if not torch.cuda.is_available():
        return 0.0
    idx = torch.device(device).index if device is not None and torch.device(device).type == "cuda" else 0
    return torch.cuda.get_device_properties(idx or 0).total_memory / 1e9


def build_optimizer(
    params: Iterable[nn.Parameter],
    lr: float,
    weight_decay: float = 0.015,
    vram_gb: float | None = None,
    force_offload: bool = False,
) -> Union[CPUOffloadAdamW, torch.optim.AdamW]:
    """CPU-offload AdamW below :data:`OFFLOAD_BELOW_GB` of VRAM, GPU FP32 AdamW above it."""
    vram = detect_vram_gb() if vram_gb is None else vram_gb
    params = list(params)
    if force_offload or (0.0 < vram < OFFLOAD_BELOW_GB):
        return CPUOffloadAdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    kwargs = {"fused": True} if torch.cuda.is_available() else {}
    try:
        return torch.optim.AdamW([p for p in params if p.requires_grad], lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98), **kwargs)
    except (RuntimeError, TypeError):
        return torch.optim.AdamW([p for p in params if p.requires_grad], lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
