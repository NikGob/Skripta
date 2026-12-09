"""Dataset construction pipeline for Skripta.

Turns scanned, transcribed handwriting pages into lossless 64 px word and
phrase crops with CTC forced alignment, then packages them as page-level-split
``train``/``val`` JSONL shards that the trainers in
:mod:`skripta.training` consume.

The sub-package is intentionally split into small, importable pieces:

- :mod:`.ink_cleaner` -- page-level cleaning (deskew, illumination, rules/grid)
- :mod:`.segmenter` -- text line and word segmentation
- :mod:`.ctc_align` -- CRNN-CTC aligner training and forced alignment
- :mod:`.build_dataset` -- end-to-end dataset builder (CLI)
- :mod:`.build_glyph_bank` -- spotless glyph bank extractor (CLI)
- :mod:`.library` -- optional scan library, embedder and curation server

Importing this package is cheap: heavy dependencies (torch, transformers) are
imported lazily by the modules that actually need them.
"""

from __future__ import annotations

__all__ = [
    "ink_cleaner",
    "segmenter",
    "ctc_align",
    "build_dataset",
    "build_glyph_bank",
    "library",
]
