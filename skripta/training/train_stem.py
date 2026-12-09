"""STEM specialist fine-tuning (CLI entry point ``skripta-train-stem``).

Same three-stage trainer as :mod:`skripta.training.train_emuru`, with
STEM defaults: formula diagnostic prompts, a STEM rare-character set (Latin
capitals, operators, scripts, radicals) and a lighter OCR loss. Build the dataset
with ``build_dataset --mode stem`` (grid ticks stripped, phrase crops bounded by
wide gaps) and, ideally, warm-start from your text checkpoint with ``--resume``.
At generation time ``--mode stem`` pairs this model (formulas) with the text model
(prose and units).
"""

from __future__ import annotations

from typing import Optional

from .train_emuru import main as _train_main


def main(argv: Optional[list[str]] = None) -> int:
    return _train_main(argv, default_mode="stem", prog="skripta-train-stem")


if __name__ == "__main__":
    raise SystemExit(main())
