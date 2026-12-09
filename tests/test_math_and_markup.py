"""Tests for inline math parsing/layout and the annotation markup engine."""

from __future__ import annotations

import random

import numpy as np
import pytest

from skripta import markup, math_layout
from skripta.draft_engine import DraftEngine
from skripta.glyph_renderer import RenderedGlyph


def _texts(node: math_layout.Node) -> list[str]:
    out: list[str] = []
    math_layout.collect_text_tokens(node, out)
    return out


# ---------------------------------------------------------------------------
# Inline math parsing
# ---------------------------------------------------------------------------


def test_parse_inline_math_frac():
    ast = math_layout.parse_inline_math(r"\frac{a}{b}")
    assert ast.kind == "seq"
    fracs = [c for c in ast.children if c.kind == "frac"]
    assert len(fracs) == 1
    num, den = fracs[0].children
    assert num.kind == "seq" and den.kind == "seq"
    assert _texts(num) == ["a"]
    assert _texts(den) == ["b"]


def test_parse_inline_math_sup_and_sub():
    ast = math_layout.parse_inline_math("x^2 + y_0")
    kinds = [c.kind for c in ast.children]
    assert "sup" in kinds and "sub" in kinds
    sup = next(c for c in ast.children if c.kind == "sup")
    sub = next(c for c in ast.children if c.kind == "sub")
    assert sup.children[1].kind == "seq" and _texts(sup.children[1]) == ["2"]
    assert sub.children[1].kind == "seq" and _texts(sub.children[1]) == ["0"]
    pluses = [c for c in ast.children if c.kind == "sym" and c.text == "+"]
    assert len(pluses) == 1
    # Text tokens are collected in reading order: base, then script.
    assert _texts(ast) == ["x", "2", "y", "0"]


def test_parse_inline_math_chemistry_subscripts():
    ast = math_layout.parse_inline_math("H_2SO_4")
    subs = [c for c in ast.children if c.kind == "sub"]
    assert len(subs) == 2
    assert _texts(subs[0]) == ["H", "2"]
    assert _texts(subs[1]) == ["SO", "4"]
    assert _texts(ast) == ["H", "2", "SO", "4"]


def test_parse_inline_math_sqrt():
    ast = math_layout.parse_inline_math(r"\sqrt{2}")
    sqrts = [c for c in ast.children if c.kind == "sqrt"]
    assert len(sqrts) == 1
    assert _texts(sqrts[0]) == ["2"]
    # The bare Unicode radical is normalized to the same node kind.
    uni = math_layout.parse_inline_math("√2")
    assert [c.kind for c in uni.children] == ["sqrt"]


def test_split_math_ast_for_wrapping_long_chain():
    ast = math_layout.parse_inline_math("a = b = c = d")
    parts = math_layout.split_math_ast_for_wrapping(ast)
    assert len(parts) >= 2
    assert all(p.kind == "seq" for p in parts)
    joined: list[str] = []
    for part in parts:
        joined.extend(_texts(part))
    # Operators are symbol nodes (drawn by hand), so only operands are text tokens.
    assert joined == ["a", "b", "c", "d"]
    syms = [c.text for part in parts for c in part.children if c.kind == "sym"]
    assert syms.count("=") == 3
    # A short expression is never split.
    short = math_layout.parse_inline_math("a = b")
    assert math_layout.split_math_ast_for_wrapping(short) == [short]


# ---------------------------------------------------------------------------
# Markup parsing
# ---------------------------------------------------------------------------


def test_has_markup():
    assert markup.has_markup("[u1:word]")
    assert markup.has_markup("==underlined==")
    assert markup.has_markup("~~wavy~~")
    assert markup.has_markup("[подл:слово]")
    assert markup.has_markup("plain [circle:word] tail")
    assert not markup.has_markup("just plain words, nothing marked")
    assert not markup.has_markup("[broken word")


ALIAS_PARITY = [
    ("u1", "подл", "single"),
    ("u2", "сказ", "double"),
    ("dash", "доп", "dashed"),
    ("wave", "опр", "wavy"),
    ("dot", "обст", "dashdot"),
    ("circle", "круг", "oval"),
    ("top", "над", "sup_only"),
]


@pytest.mark.parametrize("en_tag,ru_tag,expected_kind", ALIAS_PARITY)
def test_english_tags_and_russian_aliases_produce_same_kinds(en_tag, ru_tag, expected_kind):
    word = "sample"
    en = markup.parse_markup(f"[{en_tag}:{word}]")
    ru = markup.parse_markup(f"[{ru_tag}:{word}]")
    assert en and ru
    assert en[0].kind == expected_kind
    assert ru[0].kind == expected_kind
    assert en[0].text == ru[0].text == word


def test_pipe_label_parses_superscript():
    toks = markup.parse_markup("[u1:they|pron.]")
    assert toks[0].kind == "single"
    assert toks[0].text == "they"
    assert toks[0].sup == "pron."
    sup_only = markup.parse_markup("[top:word|label]")
    assert sup_only[0].kind == "sup_only"
    assert sup_only[0].sup == "label"


def test_multi_word_span_shares_span_id():
    toks = markup.parse_markup("[u2:very long phrase here]")
    marked = [t for t in toks if t.kind == "double"]
    assert len(marked) == 4
    ids = {t.span_id for t in marked}
    assert len(ids) == 1
    assert None not in ids
    assert all(t.sup is None for t in marked)


def test_multi_word_span_label_attaches_to_middle_word():
    toks = markup.parse_markup("[u1:they were walking|pred.]")
    marked = [t for t in toks if t.kind == "single"]
    assert len(marked) == 3
    assert {t.span_id for t in marked} == {1}
    with_sup = [t for t in marked if t.sup is not None]
    assert len(with_sup) == 1
    assert with_sup[0].text == "were"
    assert with_sup[0].sup == "pred."


def test_plain_and_marked_tokens_mix():
    toks = markup.parse_markup("The [dash:quick brown] fox jumps")
    kinds = [t.kind for t in toks]
    assert kinds == [None, "dashed", "dashed", None, None]
    texts = [t.text for t in toks]
    assert texts == ["The", "quick", "brown", "fox", "jumps"]
    strip = markup.strip_markup("The [dash:quick brown] fox")
    assert strip == "The quick brown fox"


def test_shorthand_underline_and_wave():
    toks = markup.parse_markup("==note this== and ~~wavy text~~")
    marked = [t for t in toks if t.kind]
    assert [t.kind for t in marked] == ["single", "single", "wavy", "wavy"]
    assert [t.text for t in marked] == ["note", "this", "wavy", "text"]
    plain = [t for t in toks if not t.kind]
    assert [t.text for t in plain] == ["and"]


# ---------------------------------------------------------------------------
# Markup drawing
# ---------------------------------------------------------------------------

INKING_KINDS = ("single", "double", "dashed", "wavy", "dashdot", "oval")


@pytest.mark.parametrize("kind", INKING_KINDS)
def test_draw_hand_markup_inks_float32_canvas(kind):
    canvas = np.zeros((200, 460), dtype=np.float32)
    rng = random.Random(1234)
    markup.draw_hand_markup(canvas, x0=40.0, x1=330.0, baseline_y=64.0, kind=kind, rng=rng, top_y=12.0)
    assert canvas.dtype == np.float32
    assert float(canvas.sum()) > 5.0, f"no ink drawn for kind {kind!r}"
    assert float(canvas.max()) > 0.05
    # Ink stays inside the canvas.
    ink_rows = np.where((canvas > 0.05).any(axis=1))[0]
    assert ink_rows.size > 0
    assert ink_rows[0] >= 0
    assert ink_rows[-1] <= 198


def test_draw_hand_markup_sup_only_draws_no_ink():
    canvas = np.zeros((200, 460), dtype=np.float32)
    markup.draw_hand_markup(canvas, x0=40.0, x1=330.0, baseline_y=64.0, kind="sup_only", rng=random.Random(0), top_y=12.0)
    assert float(canvas.sum()) == 0.0


# ---------------------------------------------------------------------------
# Draft engine strips and math rendering
# ---------------------------------------------------------------------------


def test_draft_engine_render_text_strip_returns_glyph_with_ink():
    engine = DraftEngine()
    glyph = engine.render_text_strip("handwriting", seed=7)
    assert isinstance(glyph, RenderedGlyph)
    assert glyph.alpha.dtype == np.float32
    assert glyph.alpha.ndim == 2
    assert glyph.h > 0 and glyph.w > 0
    assert 0.0 <= float(glyph.alpha.min())
    assert float(glyph.alpha.max()) > 0.1
    assert 0.0 <= glyph.baseline_y <= glyph.h


def test_draft_engine_renders_cyrillic_with_system_font():
    engine = DraftEngine()
    if engine.font_path is None:
        pytest.skip("no system handwriting font available for Cyrillic")
    glyph = engine.render_text_strip("привет", seed=3)
    assert float(glyph.alpha.max()) > 0.1


def test_draft_engine_symbol_fallback():
    engine = DraftEngine()
    glyph = engine.render_symbol_fallback("+", height=64, rng=random.Random(1))
    assert isinstance(glyph, RenderedGlyph)
    assert glyph.alpha.dtype == np.float32
    assert float(glyph.alpha.max()) > 0.1


def _ink_row_span(glyph: RenderedGlyph) -> int:
    rows = np.where((glyph.alpha > 0.16).any(axis=1))[0]
    assert rows.size >= 2, "glyph has no ink"
    return int(rows[-1] - rows[0] + 1)


def test_render_math_node_fraction_is_taller_than_plain_digit():
    engine = DraftEngine()
    rng = random.Random(11)

    one_ast = math_layout.parse_inline_math("1")
    one_iter = [engine.render_text_strip("1", seed=21)]
    one_glyph = math_layout.render_math_node(one_ast, one_iter, engine, rng)
    assert isinstance(one_glyph, RenderedGlyph)

    frac_ast = math_layout.parse_inline_math(r"\frac{1}{2}")
    frac_iter = [engine.render_text_strip("1", seed=22), engine.render_text_strip("2", seed=23)]
    frac_glyph = math_layout.render_math_node(frac_ast, frac_iter, engine, rng)
    assert isinstance(frac_glyph, RenderedGlyph)
    assert frac_glyph.alpha.dtype == np.float32
    assert float(frac_glyph.alpha.max()) > 0.1

    # A fraction stacks numerator, bar and denominator: its ink occupies
    # clearly more vertical space than a single plain digit.
    assert _ink_row_span(frac_glyph) > 1.5 * _ink_row_span(one_glyph)
    assert frac_glyph.h >= one_glyph.h * 0.85
