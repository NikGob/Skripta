#!/usr/bin/env python3
"""Fine-tune Emuru on a text dataset (same as skripta-train)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skripta.training.train_emuru import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
