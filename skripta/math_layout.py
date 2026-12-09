"""2D layout for inline math and chemistry (``$...$`` segments).

Parses a small LaTeX subset (``\frac``, ``\sqrt``, ``\vec``, ``^``/``_`` scripts,
Greek letters, operators and Unicode sub/superscripts) into a tiny AST and
composes it from handwritten glyph strips: hand-drawn fraction bars and radical
signs, compact 0.56x scripts that never collide with the base, and crisp
binary/unary minus signs.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Optional, Protocol

import numpy as np

from .glyph_renderer import RenderedGlyph, hand_drawn_polyline as _hand_drawn_polyline, paste_alpha as _paste_alpha


class GlyphEngine(Protocol):
    def render_symbol_fallback(self, sym: str, height: int = 64, rng: Optional[random.Random] = None) -> RenderedGlyph: ...

# Standalone math/geometry symbols that look cleaner with organic hand-drawn strokes
HAND_DRAWN_SYMBOLS = {
    "+", "-", "−", "–", "=", "·", "*", "⋅", "×", "(", ")", "→", "∠", "△", "⊥", "∥", "°", "/", ":", ",", ";", "?",
}

_UNICODE_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_UNICODE_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


@dataclass
class Node:
    kind: str  # "text" | "sym" | "frac" | "sqrt" | "sup" | "sub" | "vec" | "seq"
    text: str = ""
    children: list["Node"] = field(default_factory=list)
    space_before: bool = False


def _normalize_unicode_math(expr: str) -> str:
    """Convert Unicode subscripts/superscripts and bare √x into uniform mini-LaTeX for exact 2D layout."""
    s = expr
    # Convert contiguous Unicode subscripts (e.g. H₂SO₄ -> H_{2}SO_{4})
    s = re.sub(r"[₀₁₂₃₄₅₆₇₈₉]+", lambda m: "_{" + m.group(0).translate(_UNICODE_SUB) + "}", s)
    # Convert contiguous Unicode superscripts (e.g. 3x² -> 3x^{2}, м/с² -> м/с^{2})
    s = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "^{" + m.group(0).translate(_UNICODE_SUP) + "}", s)
    # Convert bare √D or √3 into \sqrt{D} / \sqrt{3}
    s = re.sub(r"√\{([^{}]+)\}", r"\\sqrt{\1}", s)
    s = re.sub(r"√([A-Za-zА-Яа-яЁё0-9]+)", r"\\sqrt{\1}", s)
    return s


def _read_braced(s: str, pos: int) -> tuple[str, int]:
    """Read `{...}` with balanced nesting, or single char/token if unbraced."""
    n = len(s)
    while pos < n and s[pos] == " ":
        pos += 1
    if pos >= n:
        return "", pos
    if s[pos] == "{":
        depth = 0
        start = pos + 1
        i = pos
        while i < n:
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
                if depth == 0:
                    return s[start:i], i + 1
            i += 1
        return s[start:], n
    # Unbraced argument: a run of digits (x^10, v_0) or a single character (H_2SO_4 -> H_{2}SO_{4})
    m = re.match(r"([0-9]+|.)", s[pos:])
    if m:
        return m.group(0), pos + len(m.group(0))
    return s[pos], pos + 1


def parse_inline_math(expr: str) -> Node:
    """
    Parse a mini-LaTeX inline expression (text, math, chemistry, units):
      - \\frac{a}{b}, \\sqrt{x}, \\vec{F}
      - base^{exp}, base_{idx} (plus Unicode ₀..₉, ⁰..⁹, √)
      - inline operators & delimiters (+, -, =, /, (, ), →, ∠, △, ⊥, ∥, °, ·, ×, :, ,)
      - preserves tight kerning when there was no whitespace (e.g. m(H₂SO₄), м/с², △ABC:, 60°)
    """
    expr = _normalize_unicode_math(expr.strip())
    nodes: list[Node] = []
    i, n = 0, len(expr)
    buf: list[str] = []
    pending_space = False

    def flush_buf() -> None:
        nonlocal pending_space
        if not buf:
            return
        chunk = "".join(buf).strip()
        buf.clear()
        if not chunk:
            return
        # Handle trailing sentence period cleanly (e.g. "57,5 м." -> "м" + ".")
        trail_dot = False
        if len(chunk) >= 2 and chunk.endswith(".") and not chunk[-2].isdigit():
            chunk = chunk[:-1]
            trail_dot = True
        if chunk in HAND_DRAWN_SYMBOLS:
            nodes.append(Node("sym", text=chunk, space_before=pending_space))
        elif chunk:
            # Split leading numeric coefficient from variables/formulas (e.g. '3x' -> '3'+'x', '2HCl' -> '2'+'HCl')
            # so digits always use the uniform digit bank and never smudge into adjacent letters
            m_coef = re.match(r"^(\d+(?:,\d+)?)([A-Za-zА-Яа-яЁё]+)$", chunk)
            if m_coef:
                nodes.append(Node("text", text=m_coef.group(1), space_before=pending_space))
                nodes.append(Node("text", text=m_coef.group(2), space_before=False))
            else:
                nodes.append(Node("text", text=chunk, space_before=pending_space))
        pending_space = False
        if trail_dot:
            nodes.append(Node("sym", text=".", space_before=False))

    while i < n:
        ch = expr[i]
        if ch.isspace():
            flush_buf()
            pending_space = True
            i += 1
            continue

        if ch == "\\":
            flush_buf()
            m = re.match(r"\\(frac|sqrt|vec|cdot|times|angle|triangle|perp|parallel|to|rightarrow|le|ge|pi|alpha|beta|gamma|Delta|deg)\b", expr[i:])
            if m:
                cmd = m.group(1)
                i += len(m.group(0))
                sp = pending_space
                pending_space = False
                if cmd == "frac":
                    num_s, i = _read_braced(expr, i)
                    den_s, i = _read_braced(expr, i)
                    nodes.append(Node("frac", children=[parse_inline_math(num_s), parse_inline_math(den_s)], space_before=sp))
                elif cmd == "sqrt":
                    inner_s, i = _read_braced(expr, i)
                    nodes.append(Node("sqrt", children=[parse_inline_math(inner_s)], space_before=sp))
                elif cmd == "vec":
                    inner_s, i = _read_braced(expr, i)
                    nodes.append(Node("vec", children=[parse_inline_math(inner_s)], space_before=sp))
                else:
                    sym_map = {
                        "cdot": "·", "times": "×", "angle": "∠", "triangle": "△",
                        "perp": "⊥", "parallel": "∥", "to": "→", "rightarrow": "→", "deg": "°",
                        "le": "≤", "ge": "≥", "pi": "π", "alpha": "α",
                        "beta": "β", "gamma": "γ", "Delta": "Δ",
                    }
                    s_out = sym_map[cmd]
                    if s_out in HAND_DRAWN_SYMBOLS:
                        nodes.append(Node("sym", text=s_out, space_before=sp))
                    else:
                        nodes.append(Node("text", text=s_out, space_before=sp))
                continue
            else:
                i += 1
                continue

        if ch in ("^", "_"):
            flush_buf()
            kind = "sup" if ch == "^" else "sub"
            inner_s, i = _read_braced(expr, i + 1)
            base = nodes.pop() if nodes else Node("text", text="")
            nodes.append(Node(kind, children=[base, parse_inline_math(inner_s)], space_before=base.space_before))
            pending_space = False
            continue

        # Decimal comma inside numbers (e.g. "37,5") stays glued to the number
        if ch == "," and buf and buf[-1].isdigit() and (i + 1 < n and expr[i + 1].isdigit()):
            buf.append(ch)
            i += 1
            continue

        # Standalone hand-drawn operators & delimiters (always split cleanly even without spaces)
        if ch in HAND_DRAWN_SYMBOLS:
            # Keep minus sign glued only when negative number starts a sequence or follows '=' / '(' / ','
            if ch == "-" and not buf and (i + 1 < n and expr[i + 1].isdigit()) and (
                not nodes or (nodes[-1].kind == "sym" and nodes[-1].text in ("=", "(", ",", ";", "→"))
            ):
                sp = pending_space
                pending_space = False
                # Tag as unary minus ('−u') so no stray gap is inserted between '-' and the digit ('-1', not '- 1')
                nodes.append(Node("sym", text="−u", space_before=sp))
                i += 1
                continue
            flush_buf()
            sp = pending_space
            pending_space = False
            nodes.append(Node("sym", text=ch, space_before=sp))
            i += 1
            continue

        buf.append(ch)
        i += 1

    flush_buf()
    return Node("seq", children=nodes)


def split_math_ast_for_wrapping(ast: Node) -> list[Node]:
    """
    Split a long top-level math sequence at ',' or '=' boundaries so PageBuilder can
    wrap long equation chains naturally (putting '=' at the start of the wrapped line,
    just like real notebook physics solutions) instead of clipping past the right margin.
    """
    if ast.kind != "seq" or len(ast.children) <= 4:
        return [ast]
    segments: list[list[Node]] = []
    cur: list[Node] = []
    eq_seen = 0
    for child in ast.children:
        if child.kind == "sym" and child.text == "=" and cur:
            eq_seen += 1
            if eq_seen >= 2:
                segments.append(cur)
                cur = [child]
                continue
        cur.append(child)
        if child.kind == "sym" and child.text in (",", ";") and len(cur) >= 3:
            segments.append(cur)
            cur = []
    if cur:
        segments.append(cur)
    if len(segments) <= 1:
        return [ast]
    return [Node("seq", children=seg) for seg in segments]


def collect_text_tokens(node: Node, out: list[str]) -> None:
    if node.kind == "text" and node.text.strip():
        out.append(node.text.strip())
    for c in node.children:
        collect_text_tokens(c, out)


def _ink_y_bounds(alpha: np.ndarray) -> tuple[float, float]:
    ys = np.where((alpha > 0.16).any(axis=1))[0]
    if ys.size >= 2:
        return float(ys[0]), float(ys[-1])
    h = alpha.shape[0]
    return float(h * 0.28), float(h * 0.72)


def compose_horizontal(
    glyphs: list[RenderedGlyph],
    gap_px: int = 8,
    rng: Optional[random.Random] = None,
    space_flags: Optional[list[bool]] = None,
) -> RenderedGlyph:
    """Align a horizontal sequence of RenderedGlyphs along a shared baseline with tight natural kerning."""
    if not glyphs:
        return RenderedGlyph(np.zeros((64, 10), dtype=np.float32), 46.0)
    r = rng or random.Random()
    max_above = max(g.baseline_y for g in glyphs)
    max_below = max(g.h - g.baseline_y for g in glyphs)
    tot_h = max(16, int(math.ceil(max_above + max_below)) + 6)
    pad_top = 3.0
    base_y = max_above + pad_top

    xs = []
    cur_x = 0
    for idx, g in enumerate(glyphs):
        xs.append(cur_x)
        if idx + 1 < len(glyphs):
            has_sp = space_flags[idx + 1] if (space_flags is not None and idx + 1 < len(space_flags)) else True
            eff_gap = gap_px if has_sp else max(1, min(3, gap_px // 4))
            step_gap = int(round(eff_gap * r.uniform(0.82, 1.18)))
            cur_x += g.w + step_gap
        else:
            cur_x += g.w
    tot_w = max(8, cur_x)

    canvas = np.zeros((tot_h, tot_w), dtype=np.float32)
    for x, g in zip(xs, glyphs):
        dy = int(round(base_y - g.baseline_y + r.uniform(-1.0, 1.0)))
        _paste_alpha(canvas, g.alpha, x, dy)
    return RenderedGlyph(canvas, base_y)


def render_math_node(
    node: Node,
    word_iter: list[RenderedGlyph],
    engine: GlyphEngine,
    rng: random.Random,
    base_gap: int = 8,
) -> RenderedGlyph:
    """Recursively render a parsed math AST into a crisp, thin-pen baseline-aligned ink-alpha patch."""
    if node.kind == "text":
        if not node.text.strip():
            return RenderedGlyph(np.zeros((64, 4), dtype=np.float32), 46.0)
        return word_iter.pop(0)

    if node.kind == "sym":
        return engine.render_symbol_fallback(node.text, height=64, rng=rng)

    if node.kind == "seq":
        parts = [render_math_node(c, word_iter, engine, rng, base_gap=base_gap) for c in node.children]
        sp_flags = [c.space_before for c in node.children]
        # Give operators like =, +, -, → breathing room even if input omitted spaces
        for idx, c in enumerate(node.children):
            if c.kind == "sym" and c.text in ("=", "+", "-", "−", "→", "·", "×"):
                sp_flags[idx] = True
                if idx + 1 < len(sp_flags):
                    sp_flags[idx + 1] = True
            elif c.kind == "sym" and c.text == "−u":
                sp_flags[idx] = True
                if idx + 1 < len(sp_flags):
                    sp_flags[idx + 1] = False
            elif c.kind == "sym" and c.text in (",", ":", ";"):
                sp_flags[idx] = False
                if idx + 1 < len(sp_flags):
                    sp_flags[idx + 1] = True
            elif c.kind == "sym" and c.text in ("(", "/", "△", "∠"):
                if idx + 1 < len(sp_flags):
                    sp_flags[idx + 1] = False
            elif c.kind == "sym" and c.text in (")", "°", "."):
                sp_flags[idx] = False
        return compose_horizontal(parts, gap_px=base_gap, rng=rng, space_flags=sp_flags)

    if node.kind == "frac":
        num_g = render_math_node(node.children[0], word_iter, engine, rng, base_gap=5).scaled(0.84)
        den_g = render_math_node(node.children[1], word_iter, engine, rng, base_gap=5).scaled(0.84)
        # Tight vertical crop around actual numerator/denominator ink so fractions look compact & natural
        ny0, ny1 = _ink_y_bounds(num_g.alpha)
        dy0, dy1 = _ink_y_bounds(den_g.alpha)
        num_c = num_g.alpha[max(0, int(ny0) - 2) : min(num_g.h, int(ny1) + 3), :]
        den_c = den_g.alpha[max(0, int(dy0) - 2) : min(den_g.h, int(dy1) + 3), :]
        bar_w = max(num_c.shape[1], den_c.shape[1]) + 12
        gap_bar = 6
        tot_h = num_c.shape[0] + gap_bar + den_c.shape[0] + 6
        canvas = np.zeros((tot_h, bar_w), dtype=np.float32)
        _paste_alpha(canvas, num_c, (bar_w - num_c.shape[1]) // 2, 2)
        bar_y = num_c.shape[0] + gap_bar // 2 + 2
        _hand_drawn_polyline(canvas, [(2, bar_y + rng.uniform(-0.6, 0.6)), (bar_w - 3, bar_y + rng.uniform(-0.6, 0.6))], 1.22, rng, 0.45)
        _paste_alpha(canvas, den_c, (bar_w - den_c.shape[1]) // 2, num_c.shape[0] + gap_bar + 3)
        # Math axis sits ~12px above text baseline (aligns cleanly with '=')
        return RenderedGlyph(canvas, bar_y + 12.0)

    if node.kind == "sqrt":
        inner_g = render_math_node(node.children[0], word_iter, engine, rng, base_gap=5)
        iy0, iy1 = _ink_y_bounds(inner_g.alpha)
        left_pad = 17
        top_pad = max(4, 9 - int(iy0))
        tot_w = inner_g.w + left_pad + 5
        tot_h = inner_g.h + top_pad + 2
        canvas = np.zeros((tot_h, tot_w), dtype=np.float32)
        _paste_alpha(canvas, inner_g.alpha, left_pad, top_pad)
        bar_top = max(2.0, iy0 + top_pad - 5.0)
        bot_y = min(tot_h - 3.0, iy1 + top_pad + 1.0)
        pts = [
            (2, (bar_top + bot_y) * 0.52),
            (6, (bar_top + bot_y) * 0.48),
            (10, bot_y),
            (left_pad - 1, bar_top),
            (tot_w - 2, bar_top + rng.uniform(-0.9, 0.9)),
        ]
        _hand_drawn_polyline(canvas, pts, 1.22, rng, 0.40)
        return RenderedGlyph(canvas, inner_g.baseline_y + top_pad)

    if node.kind == "vec":
        inner_g = render_math_node(node.children[0], word_iter, engine, rng, base_gap=4)
        iy0, _ = _ink_y_bounds(inner_g.alpha)
        top_pad = max(6, 12 - int(iy0))
        tot_w = max(inner_g.w + 4, 22)
        tot_h = inner_g.h + top_pad
        canvas = np.zeros((tot_h, tot_w), dtype=np.float32)
        _paste_alpha(canvas, inner_g.alpha, (tot_w - inner_g.w) // 2, top_pad)
        ay = max(3.5, iy0 + top_pad - 6.0)
        _hand_drawn_polyline(canvas, [(3, ay), (tot_w - 3, ay)], 1.45, rng, 0.35)
        _hand_drawn_polyline(canvas, [(tot_w - 8, ay - 3), (tot_w - 2, ay), (tot_w - 8, ay + 3)], 1.45, rng, 0.25)
        return RenderedGlyph(canvas, inner_g.baseline_y + top_pad)

    if node.kind in ("sup", "sub"):
        base_g = render_math_node(node.children[0], word_iter, engine, rng, base_gap=5)
        scr_g = render_math_node(node.children[1], word_iter, engine, rng, base_gap=3).scaled(0.56)
        # Re-boost downscaled subscript/superscript ink so thin strokes never look faded gray (e.g. v₀, t², SO₄)
        scr_alpha = np.clip((scr_g.alpha ** 0.70) * 1.22, 0.0, 1.0)
        scr_alpha = np.where(scr_alpha < 0.05, 0.0, scr_alpha)
        by0, by1 = _ink_y_bounds(base_g.alpha)
        sy0, sy1 = _ink_y_bounds(scr_alpha)
        scr_c = scr_alpha[max(0, int(sy0) - 1) : min(scr_alpha.shape[0], int(sy1) + 2), :]
        sh, sw = scr_c.shape
        if node.kind == "sup":
            x_join = max(0, base_g.w)
            tot_w = x_join + sw + 2
            target_y = int(round(by0 - sh * 0.45))
            pad_top = max(0, -target_y)
            tot_h = max(base_g.h + pad_top, target_y + pad_top + sh + 2)
            canvas = np.zeros((tot_h, tot_w), dtype=np.float32)
            _paste_alpha(canvas, base_g.alpha, 0, pad_top)
            _paste_alpha(canvas, scr_c, x_join, target_y + pad_top)
            return RenderedGlyph(canvas, base_g.baseline_y + pad_top)
        else:
            # Compact snug subscript sitting cleanly beside the lower-right foot of base ink (kills oversized dangling v₀)
            x_join = max(0, base_g.w - 2)
            tot_w = x_join + sw + 2
            target_y = int(round(by1 - sh * 0.62))
            tot_h = max(base_g.h, target_y + sh + 2)
            canvas = np.zeros((tot_h, tot_w), dtype=np.float32)
            _paste_alpha(canvas, base_g.alpha, 0, 0)
            _paste_alpha(canvas, scr_c, x_join, max(0, target_y))
            return RenderedGlyph(canvas, base_g.baseline_y)

    return RenderedGlyph(np.zeros((64, 10), dtype=np.float32), 46.0)
