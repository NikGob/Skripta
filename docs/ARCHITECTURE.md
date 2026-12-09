# Architecture

This document describes how Skripta is put together: the
design rules the code follows, the module map, the page generation pipeline,
and the contracts between the layers.

## What the system does

You give it plain text (notes, physics solutions, sentence-analysis cards)
and it produces a realistic scanned-looking, hand-written multi-page PDF in
your own handwriting. Around that core it ships:

- a **fine-tuning pipeline** that teaches the public Emuru model your hand,
- a **page compositor** (paper templates, layout, physical ink, scanner
  simulation),
- a **desktop studio** (Wails app + FastAPI backend) for browsing, queueing
  and correcting jobs,
- an **MCP server** so any MCP-capable client can submit texts.

## Design principles

1. **One canonical page.** Everything is composed at 250 DPI on an A4 canvas
   of exactly `2067 x 2924` pixels (`config.A4_SIZE_PX`). Engine strips are
   64 px tall and scaled up by each paper's `word_scale`.
2. **Cheap imports.** Importing `skripta` never pulls in torch,
   transformers or diffusers. Heavy ML modules (`emuru_model`,
   `emuru_engine`) are imported lazily by the code paths that need them, so
   the CLI help, the desktop backend and the test-suite start in well under
   two seconds.
3. **Two interchangeable engines.** `DraftEngine` (font-based, no ML
   dependencies) and `EmuruHandwritingEngine` (the fine-tuned model) expose
   the same small interface (`render_text_strip`, `render_words_batch`,
   `render_symbol_fallback`, `reset_page_memory`), so layout, compositing,
   the backend and the tests run end-to-end with or without a GPU.
4. **One data root.** Every path resolves at call time from the
   `SKRIPTA_DATA_DIR` environment variable (then `./data` next to a
   source checkout, then `~/.skripta`). Nothing hard-codes a
   machine-specific location.
5. **Deterministic by seed.** Templates, stroke jitter, engine candidates
   and scanner simulation all key off explicit integer seeds, which makes
   pages reproducible and tests stable.
6. **Realistic physical model.** Ink is multiply-blended onto the paper so
   rules, grid and paper grain show through strokes; the scanner simulation
   adds sheet tilt, illumination slope, optical softness and sensor grain.

## Module map

```text
skripta/
  config.py             data roots, page geometry, model identifiers
  text_utils.py         language detection, hyphenation candidates
  markup.py             inline annotation markup parser + freehand stroke rasterizer
  math_layout.py        mini-LaTeX parser, 2D math composition and wrapping
  glyph_renderer.py     RenderedGlyph, hand-drawn stroke primitives, symbols
  draft_engine.py       font-based draft engine (no torch)
  emuru_engine.py       Emuru engine: candidate batches, OCR reranking, cleanup
  emuru_model.py        torch wrapper around the Emuru T5 + VAE checkpoint
  model_crnn.py         personal CRNN reader used for candidate reranking
  paper_templates.py    procedural papers, custom blanks, scanned paper book
  scanner_compositor.py ink compositing, scanner simulation, PDF export
  document_generator.py CLI pipeline (skripta-generate) and generate_document()
  dataset/              segmentation, ink cleaning, dataset builder
  training/             fine-tuning entry points (skripta-train, -stem)
  studio_entry.py       desktop API + MCP server entry points
desktop_app/
  backend/              FastAPI application (api_server.py)
  frontend/             React 19 + TypeScript + Vite UI (English / Russian, src/i18n)
  app.go, main.go       Wails shell: backend discovery, native dialogs, shutdown
```

## The page pipeline

```mermaid
flowchart LR
    A[input text\n# heading, markup, $math$] --> B[parser\nmarkup + math AST]
    B --> C[page layout\nPaperSpec geometry]
    C --> D[engine strips\n64 px ink alpha]
    D --> E[glyph placement\nscale + baseline align]
    E --> F[annotation strokes\nunderlines, ovals, labels]
    F --> G[ink alpha canvas\n2067 x 2924 float]
    G --> H[compositing\npaper + pen physics]
    H --> I[scanner simulation\ntilt, grain, tone curve]
    I --> J[PDF export\n250 DPI A4]
```

Stage by stage:

1. **Parsing.** Lines are split into plain words, annotation spans
   (`[u1:...]`, `==...==`, `~~...~~`, Russian aliases) and inline math
   segments (`$...$`). Math becomes a small AST (`math_layout.Node`).
2. **Layout.** The page builder walks `PaperSpec` geometry: first baseline
   `y_start` (moved below the header block when `show_header` is set), line
   `line_pitch`, margins `x_left..x_right`, bottom limit `y_bottom`. Long
   words are hyphenated (`text_utils`), long equations are split at `=` and
   `,` boundaries (`split_math_ast_for_wrapping`).
3. **Engine strips.** Each word is rendered as a `RenderedGlyph`: a cropped
   float32 ink-alpha strip `[H, W]` in `[0, 1]` with `baseline_y` measured
   from the top. Math nodes are composed recursively
   (`render_math_node`) with hand-drawn fraction bars, radicals and vectors;
   scripts are compact 0.56x glyphs that never collide with the base.
4. **Placement.** Strips are scaled to page size (`word_scale`), placed on
   baselines with natural per-word gaps (`word_gap`) and slight rotation.
5. **Annotation strokes.** `markup.draw_hand_markup` rasterizes authentic
   freehand ballpoint underlines, ovals and dash-dot rhythms directly into
   the page ink canvas, complete with pressure waves, entry tapers and
   lift-off flicks.
6. **Compositing.** `composite_ink_on_blank` multiply-blends the ink alpha
   onto the chosen background with a pen-flow field and fibre grain, using a
   physical pen colour (black / dark blue / blue).
7. **Scanning.** `simulate_scanner` applies sheet tilt and shift, a gentle
   illumination slope, optical softness, damped sensor grain and a document
   tone curve that lifts paper to 252-255 while ink stays deep. Grayscale
   scans are supported. Pages already sitting on a real scanned blank are
   left untouched apart from the optional grayscale pass.
8. **Export.** `save_pages_as_pdf` writes all pages into one 250 DPI PDF.

## Backgrounds: three sources

`paper_templates.PaperBook` hands out a `PageBackground` per page:

- **Procedural built-ins** (`lined`, `grid`, `dotgrid`, `blank`, `oblique`)
  are rendered with NumPy/OpenCV from an integer seed and cached.
- **Custom blanks**: drop `*.png` / `*.jpg` into `<DATA_DIR>/templates` and
  select them as `custom:<filename>`; an optional `<filename>.json` sidecar
  overrides the layout geometry on top of a base paper.
- **Real scanned sheets**: put scans into `<DATA_DIR>/scanned_paper` with an
  `alignment.json` mapping `<paper>_p1` / `<paper>_p2` slots to files and
  `digital_to_scan_affine` matrices; the book draws scan variants without
  replacement so consecutive pages use different physical sheets.

## Engines

| | `DraftEngine` | `EmuruHandwritingEngine` |
|---|---|---|
| Dependencies | none beyond Pillow/OpenCV | torch, transformers, diffusers |
| Speed | milliseconds per strip | batched BF16 decode on CUDA |
| Quality | neat font with slant and jitter | your handwriting |
| Extras | symbol fallback strokes | CRNN reranking, TrOCR verification, anatomy checks, style rotation, glyph bank safety net |

Both engines speak in `RenderedGlyph` strips, which is what lets the rest of
the pipeline stay engine-agnostic. The Emuru path additionally keeps
repeated words visually distinct (style rotation, latent noise, an
aligned-IoU clone detector and a smooth "living hand" warp).

## Desktop backend and MCP

The FastAPI backend (`desktop_app/backend/api_server.py`, started through
`skripta-api` or `studio_entry.run_api`) exposes `/api/*` routes:
health, settings, paper catalogue and previews, a job queue with PDF
download, a page-issue workflow and MCP/system endpoints. It imports in well
under two seconds and never touches ML libraries at import time. The Wails
frontend talks to it over HTTP; the MCP server exposes the same job pipeline
to external clients. See `docs/DESKTOP_AND_MCP.md` for the full route
reference.

## Data directory

Everything the package writes or reads lives under one root (see
`docs/DATASET_AND_TRAINING.md` for the training-side layout):

```text
<DATA_DIR>/
  models/          fine-tuned Emuru checkpoints (*.pt) and CRNN aligners
  styles/          style reference pool (style_refs.json or PNG+TXT pairs)
  glyph_bank/      optional spotless glyph bank (manifest.json + crops)
  templates/       custom blank paper images (+ optional .json sidecars)
  scanned_paper/   real scanned blank sheets + optional alignment.json
  datasets/        dataset builder outputs
  outputs/         CLI generation outputs
  app/             desktop studio database, jobs and issue crops
```

## Testing strategy

The test-suite (`tests/`) favours tests that need no network, no GPU and no
model weights: paper template rendering is verified by pixel statistics
(rule spacing, grid directions, dot coverage), math and markup by AST/token
assertions, compositing by exact-pixel checks, and the REST API through an
in-process `TestClient` with `SKRIPTA_DATA_DIR` pointed at a temporary
directory. A privacy audit walks the repository and fails on personal
identifiers or tool-trace markers.
