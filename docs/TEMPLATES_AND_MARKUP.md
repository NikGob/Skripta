# Paper templates and markup

Everything you can write in an input text file: paper templates, the
inline annotation markup, the mini-LaTeX math subset and the block
directives used by the presets.

## 1. Paper templates

Papers are selected by id on the CLI (`--paper lined`), in the API
(`"paper": "lined"`) and by the page builder. Five built-ins are rendered
procedurally at 250 DPI (2067 x 2924 px):

| Id | Looks like |
|---|---|
| `lined` | classic ruled paper, ~9 mm ruling, subtle red margin line |
| `grid` | light ~5 mm squared grid |
| `dotgrid` | bullet-journal dot grid |
| `blank` | plain paper with generous margins |
| `oblique` | calligraphy practice sheet: ruled lines, waist lines, 65-degree slant guides |

Aliases are accepted everywhere a paper id is:

| Alias | Resolves to |
|---|---|
| `liniya`, `ruled` | `lined` |
| `kletka`, `squared` | `grid` |
| `dots`, `dot` | `dotgrid` |
| `pustoe`, `plain` | `blank` |
| `kosaya`, `calligraphy` | `oblique` |

Unknown ids raise `ValueError`.

### PaperSpec geometry

Each paper carries its writing geometry (all values in 250 DPI pixels):

| Field | Meaning |
|---|---|
| `x_left`, `x_right` | left/right writing margins |
| `y_start` | baseline of the first body line on the first page |
| `y_start_next` | first baseline on following pages |
| `y_bottom` | last usable baseline |
| `line_pitch` | baseline-to-baseline distance |
| `grid_step` | when set, baselines snap to multiples of this step |
| `word_scale` | scale from 64 px engine strips to page pixels |
| `word_gap` | `(min, max)` extra space between words |
| `header_y`, `header_lines` | header block baseline and reserved lines |

With `show_header=True` the body start moves down by
`line_pitch * header_lines` (the header block gets its own lines); margins
and the bottom limit stay unchanged.

### Custom blanks

Drop `*.png` / `*.jpg` files into `<DATA_DIR>/templates` and select them as
`custom:<filename>`:

```bash
skripta-generate --input note.txt --out out.pdf --paper custom:my_letter.png
```

An optional sidecar `<filename>.json` (or `<filename>.png.json`) overrides
the layout geometry on top of a base paper:

```json
{
  "base": "lined",
  "x_left": 240,
  "line_pitch": 80,
  "y_start": 380
}
```

Recognized override keys: `base`, `x_left`, `x_right`, `y_start`,
`y_start_next`, `y_bottom`, `line_pitch`, `grid_step`, `word_scale`,
`header_y`, `header_lines`, `word_gap`.

### Real scanned paper

Put scans of real blank sheets into `<DATA_DIR>/scanned_paper` and add an
`alignment.json` mapping page slots to scan variants with a
`digital_to_scan_affine` matrix (2x3, maps canonical ink coordinates onto
the scan):

```json
{
  "lined_p1": [
    {"file": "sheet_a01.png", "digital_to_scan_affine": [[1.0004, -0.0031, -5.2], [0.0029, 0.9998, 8.6]]}
  ],
  "lined_p2": [
    {"file": "sheet_b01.png"}
  ]
}
```

Keys use the canonical paper id plus `_p1` / `_p2` (first / later pages);
aliases are normalized, so `liniya_p1` also works. Scan variants are drawn
without replacement so consecutive pages use different physical sheets. See
`examples/template_alignment.example.json`. When a scan is used, the
compositor warps the ink onto the sheet and the scanner simulation leaves
the paper untouched.

## 2. Annotation markup

Inline markup turns words into annotated words; the parser
(`markup.parse_markup`) splits a line into per-word `AnnotatedToken`s, and
multi-word spans share one `span_id` so the layout can wrap lines freely
while the stroke is drawn once per physical line.

| English tag | Russian alias | Stroke |
|---|---|---|
| `[u1:...]` | `[подл:...]` | single underline |
| `[u2:...]` | `[сказ:...]` | double underline |
| `[dash:...]` | `[доп:...]` | dashed underline |
| `[wave:...]` | `[опр:...]` | wavy underline |
| `[dot:...]` | `[обст:...]` | dash-dot underline |
| `[circle:...]` | `[круг:...]` | hand-drawn oval around the span |
| `[top:word\|label]` | `[над:word\|label]` | small superscript label only |

Shorthands: `==text==` is a single underline, `~~text~~` is a wavy
underline. Any span may carry a `|label` suffix; the label is drawn as a
small superscript above the middle word of the span.

```text
[подл:Мама] [сказ:мыла] [круг:раму].
[над:Кажется|вводн.], [подл:дождь] [сказ:кончится] [обст:к вечеру].
The [dash:quick brown] fox ==jumps== over the ~~lazy dog~~.
```

Strokes are rasterized as authentic freehand ballpoint pen work - natural
slope, wrist bows, pressure waves, entry tapers and lift-off flicks - and
they steer around letter descenders the way a real hand does.

## 3. Inline math

Wrap math in dollar signs: `$E = \frac{1}{2} m v^2$`. The parser
(`math_layout.parse_inline_math`) understands a small, school-notebook
subset of LaTeX:

- constructs: `\frac{a}{b}`, `\sqrt{x}`, `\vec{F}`
- scripts: `x^2`, `v_0`, braced `H_{2}SO_{4}`
- Unicode shortcuts: `₀₁₂₃₄₅₆₇₈₉` and `⁰¹²³⁴⁵⁶⁷⁸⁹` subscripts and
  superscripts, bare `√` radicals (so `м/с²` and `√2` just work)
- named symbols: `\cdot` `\times` `\angle` `\triangle` `\perp`
  `\parallel` `\to` `\rightarrow` `\deg` `\le` `\ge` `\pi` `\alpha` `\beta`
  `\gamma` `\Delta`
- operators and delimiters as-is: `+ - = ( ) / : , . · × → ∠ △ ⊥ ∥ °`

Fraction bars and radical signs are drawn as hand strokes, scripts render at
a compact 0.56x scale so they never collide with the base, and long
equation chains wrap at `=` and `,` boundaries with the operator starting
the next line, like a real notebook.

## 4. Headings and block directives

| Line | Effect |
|---|---|
| `# Heading` | a centred heading line |
| `::given` (`::dano`) | starts a two-column block; following lines go to the left column |
| `::find` (`::naiti`) | following lines go below a rule in the left column |
| `::solution` (`::reshenie`) | following lines go to the right column |
| `::end` | closes the block |

The left column is titled "Given:" and the right one "Solution:" ("Дано:" /
"Решение:" for Russian documents). Keep left-column lines short - one
quantity per line. Example (see `examples/stem_physics.txt` and
`examples/syntax_preset_ru.txt`):

```text
::given
$m = 3 kg$
$g = 10 m/s^2$
::find
$F$ — ?
::solution
$F = m \cdot g = 30 N$
::end
```

Inside the blocks, markup, math and plain text all work as usual. Every
other source line is one handwritten paragraph: long lines wrap
automatically, so do not hard-wrap paragraphs in the input file.

## 5. Preview

`paper_preview(kind, width=360)` renders a downscaled RGB thumbnail for UI
use; the REST API exposes it at `GET /api/papers/{kind}/preview` as a PNG.
