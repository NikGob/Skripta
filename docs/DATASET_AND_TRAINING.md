# Dataset and training

How to go from a stack of your own scanned pages to a fine-tuned model that
writes like you, and the exact formats every step reads and writes.

All commands below assume the package is installed with the ML extras
(`pip install -e ".[ml]"`) and use `<DATA_DIR>` for the data directory
(`SKRIPTA_DATA_DIR`, otherwise `./data` inside a source checkout,
otherwise `~/.skripta`).

## 1. Collect your handwriting

The single biggest quality factor is the input paper.

- **Volume**: 30-50 clean pages is the practical minimum; 80-100+ pages is
  recommended. With less the model still writes, but rare letters, digits
  and capitals look noticeably less like you.
- **Pen**: one consistent ballpoint or gel pen for the whole corpus.
- **Content variety**: prose, digits, dates, capitals, quotes, dashes and
  parentheses. For the STEM model add pages with fractions, scripts and
  physics notation; for the markup feature add a few pages with underlined
  words.
- **Paper**: ruled, squared and plain sheets all work. Use `--mode text`
  for ruled/plain pages and `--mode stem` for squared pages (it also removes
  grid ticks). Avoid shadows and strong skew.
- **Scanning**: 250 DPI (the canonical resolution of the project),
  grayscale or colour, PNG or JPG.

## 2. Transcribe the pages

Put every page into one folder together with a transcript of the same name:

```text
my_pages/
  page_001.png
  page_001.txt        one written line per non-empty text line, in order
  page_002.jpg
  page_002.txt
  metadata.json       optional: {"page_002": {"tags": ["digits", "capitals"]}}
```

Every transcript line must match the handwriting **exactly** - the model
learns to draw the text it is given, so transcription errors become
handwriting errors. Tags from `metadata.json` are copied to every crop of
that page and are the only way to define focus subsets for training
(`--focus-tags`).

## 3. Build the dataset

```bash
python -m skripta.dataset.build_dataset \
    --pages my_pages --out data/datasets/my_hand --mode text \
    [--val-frac 0.08] [--epochs-aligner 40] [--trocr none|auto|<model id>]
```

Pipeline: ink cleaning (`ink_cleaner`) → line segmentation (`segmenter`) →
matching segments to transcript lines → training a small CRNN-CTC aligner on
the matched lines → CTC forced alignment → lossless 64 px word/phrase crops →
optional OCR agreement filter → page-level train/val split.

Output:

```text
data/datasets/my_hand/
  words_64px/<page>_L<nn>_P<nn>.png   64 px word / phrase crops
  lines_64px/<page>_L<nn>.png         64 px line strips
  train.jsonl, val.jsonl              one record per crop
  lines.jsonl                         the same schema for line strips
  aligner_crnn.pt                     the CRNN aligner / personal reader
  dataset_info.json                   split, counts, vocabulary, audit
```

A record looks like:

```json
{"image": "words_64px/page_001_L03_P02.png", "text": "letter", "page_id": "page_001",
 "line": 3, "kind": "word", "w": 214, "tags": [], "category": "text", "ocr_ed": 0, "split": "train"}
```

Validation always uses whole pages that never appear in training, so the
validation metrics reflect unseen handwriting.

## 4. Fine-tune Emuru

The base model is Emuru (Pippi et al., CVPR 2025): a T5-Large
encoder-decoder over the ByT5 byte tokenizer that autoregressively predicts
latent columns of a 1-channel handwriting VAE, conditioned on a style
prefix (a reference strip + its text). The public weights are downloaded
from the Hugging Face Hub on first use.

```bash
skripta-train --data-dir data/datasets/my_hand
skripta-train-stem --data-dir data/datasets/my_stem_pages   # STEM model
```

Training runs in three stages:

1. **Corpus** (`--stage1-epochs 16`, `--stage1-samples 3600`): same-page
   style/target strip pairs, column-weighted latent MSE+L1, scheduled
   sampling and a small differentiable CTC loss through the VAE decoder
   using the frozen dataset CRNN.
2. **Focus mix** (`--stage2-epochs 10`, only with `--focus-tags`): oversamples
   pages with the given tags while keeping `--anchor-frac` of the whole
   corpus.
3. **Decoder polish** (`--polish-steps 1400`, `0` disables): fine-tunes the
   VAE decoder against smudged/blurred strokes on your crops.

The best EMA weights by validation score are kept between stages. Memory is
picked automatically:

| GPU memory | Optimizer | Notes |
|---|---|---|
| < 20 GB (e.g. 8 GB consumer cards) | CPU-offload AdamW (FP32 master weights in RAM) | BF16 weights on GPU, gradient checkpointing, small batches with accumulation |
| 40-80 GB | GPU AdamW + EMA | larger batches, no offload |

`--cpu-offload` forces the offload path on any GPU. Useful extra flags:
`--resume <ckpt>` (warm-start from a previous fine-tune), `--batch-size` /
`--grad-accum` (override the automatic choice), `--lr`, `--ocr-weight`,
`--seed`, and `--smoke-steps N` (runs N optimizer steps and exits - a quick
pipeline check).

Outputs:

```text
<DATA_DIR>/models/emuru_text_my_hand.pt     final checkpoint (BF16 weights + polished FP16 VAE decoder)
<DATA_DIR>/models/crnn_text.pt              copy of the dataset CRNN, used to rerank candidates
<DATA_DIR>/models/runs/emuru_text_my_hand/  previews before/after each stage, best_ema_val.pt
```

Use `--out-name` to choose the checkpoint file name. The engine treats
checkpoints whose name contains `stem` as STEM checkpoints; the desktop app
lists both kinds and lets you pick the active one.

Rough wall time for a 30-50 page dataset with default settings: well under
an hour on a 40-80 GB data-centre GPU, a few hours on an 8 GB card with
CPU offload.

## 5. Style references

The engine conditions every word on a reference strip of your handwriting.
It rotates through a pool so repeated words stay visually distinct. Sources,
in order of preference:

- `--style-refs <path>` on the CLI (a JSON file, a folder or a dataset dir),
- `<DATA_DIR>/styles/style_refs.json` (or a folder of `*.png` + `*.txt`),
- otherwise the most recently built dataset under `<DATA_DIR>/datasets/`
  (its `train.jsonl` crops are used directly).

```json
{
  "styles": [
    {"image": "strip_0001.png", "text": "the quick brown fox jumps over the lazy dog", "prepared": false},
    {"image": "strip_0002.png", "text": "pack my box with five dozen liquor jugs", "prepared": true}
  ]
}
```

Paths are relative to the JSON file. `prepared: true` marks tight 64 px
strips straight from the dataset builder (the engine then skips ink
enhancement). See `examples/style_refs.example.json`.

## 6. Optional: spotless glyph bank

A bank of clean crops for rare capitals, digits and symbols, used as a
safety net when generation and reranking are not confident enough:

```bash
python -m skripta.dataset.build_glyph_bank \
    --auto-from-dataset data/datasets/my_hand --symbols "AQXZ0123456789"
# or with a spec file listing several sources:
python -m skripta.dataset.build_glyph_bank --spec examples/glyph_specs.example.json
```

It writes `<DATA_DIR>/glyph_bank/` (`crops/`, `manifest.json`, `audit.png`).
Check `audit.png` and delete bad crops from `manifest.json` → `glyphs`.
You can also add whole header words by hand under `headers`:

```json
{
  "glyphs": {"A": ["crops/A_0000.png"], "5": ["crops/5_0000.png"]},
  "headers": {"Report": ["headers/report_01.png"]}
}
```

## 7. Try it

```bash
skripta-generate --input examples/note_en.txt --out test.pdf --paper lined
```

and open the result in the desktop studio (History) to mark problems with
the pencil tool; the crops end up in the Issues database for the next
training round.

## Data layout summary

```text
<DATA_DIR>/
  datasets/<name>/       dataset builder output
  styles/                style_refs.json + reference strips (optional)
  glyph_bank/            manifest.json + crops (optional)
  models/                fine-tuned checkpoints + crnn_text.pt / crnn_stem.pt
  templates/             custom paper templates (see TEMPLATES_AND_MARKUP.md)
  scanned_paper/         real blank sheets + alignment.json
  outputs/               CLI output default
  app/                   desktop studio state (jobs, issues, settings)
```

## Optional: the dataset library

`skripta.dataset.library` is a small local web UI for browsing and
searching a large collection of page scans by meaning (CLIP-style
embeddings) when you are picking pages for a dataset. Install the
`library` extra, index a folder with
`python -m skripta.dataset.library.indexer --help` and browse it
with `python -m skripta.dataset.library.server --help`.
