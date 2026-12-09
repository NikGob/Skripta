[![Русская версия](https://img.shields.io/badge/README-%D0%A0%D1%83%D1%81%D1%81%D0%BA%D0%B0%D1%8F%20%D0%B2%D0%B5%D1%80%D1%81%D0%B8%D1%8F-red)](README.ru.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

# Skripta

Personal handwriting synthesis built around **Emuru** (Pippi et al., CVPR
2025): an open-source training pipeline, a 250 DPI page compositor, a
desktop studio and an MCP server that together turn plain text into
realistic, scanned-looking handwritten pages in **your own handwriting**.

Give it a note, a physics solution or a Russian sentence-analysis card and
it composes A4 pages with your line spacing and slant, draws hand-drawn
underlines and ovals, renders fractions and radicals like a real notebook,
prints the ink onto ruled/grid/dot paper with physical pen colours, and
exports a multi-page PDF that looks like it came off a flatbed scanner.

## Features

- **Your handwriting, fine-tuned** - adapts the public Emuru checkpoint
  (T5 + VAE) to 30-50+ scanned pages of your writing.
- **Two engines, one interface** - a torch-free `draft` engine for instant
  previews on any machine, and the full Emuru engine with CRNN reranking,
  TrOCR verification and anatomy checks for final pages.
- **Real page composition** - five procedural 250 DPI paper templates
  (lined, grid, dot grid, blank, oblique), custom scanned blanks with
  alignment matrices, headers, hyphenation and natural line wrapping.
- **Annotation markup** - hand-drawn single/double/dashed/wavy/dash-dot
  underlines, ovals and superscript labels, with English tags and Russian
  sentence-analysis aliases (`[подл:]`, `[сказ:]`, `[круг:]`, ...).
- **Inline math and chemistry** - a mini-LaTeX subset (`\frac`, `\sqrt`,
  `\vec`, scripts, Unicode sub/superscripts) composed from handwritten
  strokes; long equations wrap at `=` boundaries like a real notebook.
- **Physical ink model** - multiply-blended ballpoint ink with pen-flow and
  fibre grain, plus a CIS flatbed scanner simulation (tilt, illumination,
  grain, tone curve).
- **Desktop studio** - a Wails app with a FastAPI backend: paper previews,
  a job queue, live sheet preview, PDF download, a pencil review workflow,
  GPU/model management and full English/Russian UI. The backend answers its
  health check about a second after launch: ML libraries load only when the
  first document is generated.
- **MCP server** - queue and poll render jobs from any MCP-capable client.

## Architecture

```mermaid
flowchart LR
    A[input text\nmarkup + $math$] --> B[parsers]
    B --> C[page layout\n250 DPI A4 geometry]
    C --> D{engine}
    D -->|draft: fonts| E[64 px ink strips]
    D -->|emuru: your model| E
    E --> F[ink canvas]
    F --> G[paper template\nor scanned blank]
    G --> H[scanner simulation]
    H --> I[PDF]
    I --> J[desktop studio / MCP / CLI]
    subgraph apps
        J
    end
```

Read [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full module map
and data flow.

## Quickstart

### Install

```bash
py -3.11 -m pip install -e ".[all]"            # everything: ML, studio, library, tests
# or without the ML stack (draft engine, layout, studio, tests):
py -3.11 -m pip install -e ".[studio,dev]"
```

Python 3.10+ (3.11 recommended). On Windows use the `py` launcher; on
Linux/macOS substitute `python3`. Install the CUDA build of PyTorch that
matches your driver before `.[ml]`/`.[all]` if you want GPU generation.

### Render your first page

Draft preview without a model or GPU (font-based, runs anywhere):

```bash
skripta-generate --input examples/note_en.txt --out out.pdf --paper lined --engine draft
```

With your fine-tuned model (newest `*.pt` in `<DATA_DIR>/models`) and a style
pool in `<DATA_DIR>/styles` (or `--style-refs <dataset dir>`):

```bash
skripta-generate --input examples/note_en.txt --out out.pdf --paper lined     --show-header --topic "Weekly notes" --author "A. Writer" --date 2026-01-15
```

Try the other examples: `examples/note_ru.txt` (Russian note),
`examples/stem_physics.txt` (physics problem with fractions and a
`::given/::find/::solution` block) and `examples/syntax_preset_ru.txt`
(sentence analysis with Russian markup aliases).

### Desktop studio

```bash
py -3.11 -m pip install -e ".[studio]"   # fastapi, uvicorn, mcp
skripta-api                    # backend only, serves on 127.0.0.1:8795

cd desktop_app
wails dev                                 # desktop app in dev mode (Wails v2, Go, Node.js + pnpm)
wails build                               # build/bin/Skripta(.exe)
```

### MCP client

The studio ships an MCP server exposing the same job pipeline:

```json
{
  "mcpServers": {
    "skripta": {
      "command": "skripta-mcp",
      "args": [],
      "env": { "SKRIPTA_DATA_DIR": "/path/to/handwriting-data" }
    }
  }
}
```

See [`docs/DESKTOP_AND_MCP.md`](docs/DESKTOP_AND_MCP.md) for the full REST
route reference and studio workflow.

## Training on your own handwriting

1. **Write 30-50 clean pages minimum (80-100+ recommended)** with one
   consistent pen: prose, digits, capitals, quotes, dashes. Add formula pages
   on grid paper if you also want a STEM specialist.
2. **Scan at 200-300 DPI** and save `page_001.png` + `page_001.txt` pairs
   (the transcript has one line of text per handwritten line).
3. **Build the dataset** (cleaning, line segmentation, CRNN-CTC alignment,
   lossless 64 px word/phrase crops, page-level train/val split):

   ```bash
   python -m skripta.dataset.build_dataset --pages scans/ --out data/datasets/mine --mode text
   ```
4. **Fine-tune** (Stage 1 corpus, optional Stage 2 focus mix via page tags,
   Stage 3 anti-smudge decoder polish):

   ```bash
   skripta-train --data-dir data/datasets/mine
   ```

   Measured wall times: **~30-40 minutes on an A100 80 GB**; about **2 hours
   on an 8 GB consumer RTX GPU** with CPU-offload AdamW. The checkpoint lands
   in `<DATA_DIR>/models/` and is picked up automatically.
5. **Reranking and style.** Copy `<dataset>/aligner_crnn.pt` to
   `<DATA_DIR>/models/` (the engine uses it to rerank candidates) and point
   `--style-refs` at the dataset (or curate `<DATA_DIR>/styles/style_refs.json`).

Full guide with data formats (`style_refs.json`, glyph bank manifest,
scanned-paper alignment): [`docs/DATASET_AND_TRAINING.md`](docs/DATASET_AND_TRAINING.md).

## Paper templates

| Id | Paper | Aliases |
|---|---|---|
| `lined` | ruled, ~9 mm ruling, margin line | `liniya`, `ruled` |
| `grid` | ~5 mm squared grid | `kletka`, `squared` |
| `dotgrid` | bullet-journal dots | `dots`, `dot` |
| `blank` | plain paper | `pustoe`, `plain` |
| `oblique` | calligraphy slant guides | `kosaya`, `calligraphy` |

Drop your own `*.png`/`*.jpg` into `<DATA_DIR>/templates` and use
`--paper custom:<filename>`; real scanned sheets go into
`<DATA_DIR>/scanned_paper` with an `alignment.json`.
Details: [`docs/TEMPLATES_AND_MARKUP.md`](docs/TEMPLATES_AND_MARKUP.md).

## Markup cheat sheet

```text
[u1:word]          single underline        ==word==     shorthand single
[u2:phrase]        double underline        ~~word~~     shorthand wavy
[dash:phrase]      dashed underline
[wave:word]        wavy underline
[dot:phrase]       dash-dot underline
[circle:word]      hand-drawn oval
[top:word|label]   superscript label only

Russian aliases: подл u1 | сказ u2 | доп dash | опр wave
                 обст dot | круг circle | над top

$...$             inline math: \frac{a}{b}, \sqrt{2}, x^2, v_0, м/с², √D
# Heading         heading line
::given ::find ::solution ::end    STEM problem block
::dano            Russian alias for ::given
```

## Data directory

Everything lives under one root, set with `SKRIPTA_DATA_DIR`
(defaults to `./data` next to a source checkout, then `~/.skripta`):

```text
<DATA_DIR>/
  models/          fine-tuned Emuru checkpoints (*.pt) and CRNN aligners
  styles/           style reference pool (style_refs.json or PNG+TXT pairs)
  glyph_bank/      optional spotless glyph bank (manifest.json + crops)
  templates/       custom blank paper images
  scanned_paper/   real scanned blank sheets + alignment.json
  datasets/        dataset builder outputs (train.jsonl + strips)
  outputs/         CLI generation outputs
  app/             desktop studio database, jobs and issue crops
```

Example data files: [`examples/style_refs.example.json`](examples/style_refs.example.json),
[`examples/glyph_specs.example.json`](examples/glyph_specs.example.json),
[`examples/template_alignment.example.json`](examples/template_alignment.example.json).

## Project layout

```text
skripta/   core package: config, text utils, markup, math layout,
                      glyph renderer, engines (draft + Emuru), paper templates,
                      scanner compositor, document generator, dataset, training
desktop_app/           Wails desktop app (backend FastAPI + web frontend)
docs/                  architecture, dataset/training, templates/markup, desktop/MCP
examples/              sample texts and example data files
tests/                 pytest suite (paper templates, math/markup, scanner,
                      backend API, privacy audit)
scripts/               CLI wrappers and studio launchers (start_skripta.bat / .sh)
```

## Credits and citation

This project is an independent open-source wrapper around
[Emuru](https://github.com/aimagelab/Emuru), the handwriting synthesis model
by Pippi et al., presented at CVPR 2025 (checkpoint on Hugging Face:
[`blowing-up-groundhogs/emuru`](https://huggingface.co/blowing-up-groundhogs/emuru)).
If you use this work in research, please cite the Emuru paper by Pippi et
al., CVPR 2025 (see the [Emuru repository](https://github.com/aimagelab/Emuru)
for the current BibTeX entry).

```bibtex
@inproceedings{pippi2025emuru,
  title     = {Zero-Shot Styled Text Image Generation, but Make It Autoregressive},
  author    = {Pippi, Vittorio and Quattrini, Fabio and Cascianelli, Silvia and Tonioni, Alessio and Cucchiara, Rita},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025}
}
```

Also relied upon: **TrOCR** handwritten-recognizer checkpoints
(`microsoft/trocr-base-handwritten` and the community Russian model
`kazars24/trocr-base-handwritten-ru`) as optional OCR verifiers, and the
**Clipstral** multimodal embedding model (`mistralai/Mistral-Multimodal-Embed-1B`)
in the optional scan-library curation UI. The CRNN reader used for candidate
reranking is a small network trained on your own dataset.

## Responsible use

This tool reproduces **your own** handwriting from text you provide. Please
do not use it to forge signatures, imitate another person's hand, or submit
machine-written work as human work where that would be dishonest. Keep your
fine-tuned checkpoints private - they are, functionally, your hand.

## License

MIT - see [LICENSE](LICENSE).
