"""Fine-tuning package for Skripta.

Multi-stage trainers that adapt Emuru to a personal handwriting style using
the JSONL datasets produced by :mod:`skripta.dataset.build_dataset`:

- :mod:`.optimizers` -- CPU-offload AdamW, EMA and VRAM detection
- :mod:`.losses` -- edge losses, differentiable CTC OCR loss, crispness metrics
- :mod:`.train_emuru` -- the main three-stage trainer (CLI)
- :mod:`.train_stem` -- the STEM specialist trainer (CLI)

The package imports torch at module level; the desktop backend and CLI entry
points that must stay light should import it lazily.
"""

from __future__ import annotations

__all__ = ["optimizers", "losses", "train_emuru", "train_stem"]
