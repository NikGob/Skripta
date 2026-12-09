"""Tests for the procedural paper templates (250 DPI A4, 2067 x 2924)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from skripta import paper_templates as pt
from skripta.config import A4_HEIGHT_PX, A4_WIDTH_PX

ALL_BUILTINS = ("lined", "grid", "dotgrid", "blank", "oblique")


def _cluster_centers(indicator: np.ndarray) -> list[float]:
    """Centers of consecutive True runs in a 1-D boolean indicator."""
    idx = np.where(indicator)[0]
    if idx.size == 0:
        return []
    centers: list[float] = []
    start = prev = int(idx[0])
    for raw in idx[1:]:
        cur = int(raw)
        if cur - prev > 3:
            centers.append((start + prev) / 2.0)
            start = cur
        prev = cur
    centers.append((start + prev) / 2.0)
    return centers


@pytest.mark.parametrize("kind", ALL_BUILTINS)
def test_builtin_paper_shape_dtype_and_whiteness(kind):
    img = pt.render_paper(kind, page_index=0, seed=0)
    assert isinstance(img, np.ndarray)
    assert img.shape == (A4_HEIGHT_PX, A4_WIDTH_PX, 3)
    assert img.dtype == np.uint8
    assert float(img.mean()) > 240.0
    assert float(np.median(img)) >= 245.0


def test_five_builtin_papers_are_listed(tmp_data_dir):
    papers = pt.list_papers()
    assert set(pt.BUILTIN_PAPERS) == set(ALL_BUILTINS)
    assert len(papers["builtin"]) == 5
    assert {b["id"] for b in papers["builtin"]} == set(ALL_BUILTINS)
    assert papers["custom"] == []
    assert papers["scanned_available"] is False
    assert papers["aliases"]["liniya"] == "lined"


def test_lined_has_horizontal_rules_at_line_pitch():
    img = pt.render_paper("lined", seed=0)
    spec = pt.get_paper_spec("lined")
    # Central columns avoid the vertical margin line.
    red = img[:, 800:1300, 0].astype(np.int32)
    row_dark_frac = (red < 235).mean(axis=1)
    centers = _cluster_centers(row_dark_frac > 0.5)
    assert len(centers) >= 20, f"expected many ruled lines, found {len(centers)}"
    gaps = np.diff(centers)
    assert np.all(np.abs(gaps - spec.line_pitch) <= 2.0), gaps[:5]
    # Rules start near the top margin area and run down the page.
    assert 250 <= centers[0] <= 350


def test_grid_has_lines_in_both_directions():
    img = pt.render_paper("grid", seed=0)
    spec = pt.get_paper_spec("grid")
    assert spec.grid_step is not None

    # Vertical lines: sample a horizontal band between two horizontal rules.
    band = img[1452:1480, :, 0].astype(np.int32)
    col_dark_frac = (band < 235).mean(axis=0)
    v_centers = _cluster_centers(col_dark_frac > 0.8)
    assert len(v_centers) >= 40
    v_gaps = np.diff(v_centers)
    assert np.all(np.abs(v_gaps - spec.grid_step) <= 2.0)

    # Horizontal lines: sample a vertical band between two vertical rules.
    strip = img[:, 125:158, 0].astype(np.int32)
    row_dark_frac = (strip < 235).mean(axis=1)
    h_centers = _cluster_centers(row_dark_frac > 0.8)
    assert len(h_centers) >= 55
    h_gaps = np.diff(h_centers)
    assert np.all(np.abs(h_gaps - spec.grid_step) <= 2.0)


def test_dotgrid_has_small_sparse_dots():
    img = pt.render_paper("dotgrid", seed=0)
    spec = pt.get_paper_spec("dotgrid")
    assert spec.grid_step is not None

    win = img[300:900, 300:900, 0].astype(np.int32)
    dark = win < 235
    frac = float(dark.mean())
    assert 0.0002 < frac < 0.05, f"dot coverage {frac} out of range"
    assert int(dark.sum()) >= 100

    # Dots repeat horizontally at the grid step.
    col_centers = _cluster_centers(dark.any(axis=0))
    assert len(col_centers) >= 10
    gaps = np.diff(col_centers)
    assert np.all(np.abs(gaps - spec.grid_step) <= 3.0)


def test_blank_is_near_uniform():
    img = pt.render_paper("blank", seed=0)
    assert float(img.std()) < 4.0
    assert float(img.mean()) > 245.0
    assert int((img < 200).sum()) == 0


def test_aliases_resolve_to_canonical_kinds():
    for alias, canonical in pt.PAPER_ALIASES.items():
        assert canonical in pt.BUILTIN_PAPERS
        assert pt.normalize_paper_kind(alias) == canonical
    assert pt.normalize_paper_kind("liniya") == "lined"
    assert pt.normalize_paper_kind("Liniya") == "lined"
    assert pt.normalize_paper_kind("kletka") == "grid"
    assert pt.normalize_paper_kind("pustoe") == "blank"
    assert pt.normalize_paper_kind("kosaya") == "oblique"
    assert pt.normalize_paper_kind("ruled") == "lined"
    assert pt.normalize_paper_kind("dots") == "dotgrid"
    assert pt.normalize_paper_kind("calligraphy") == "oblique"


def test_alias_renders_identical_pixels_to_canonical():
    via_alias = pt.render_paper("liniya", page_index=1, seed=5)
    direct = pt.render_paper("lined", page_index=1, seed=5)
    assert np.array_equal(via_alias, direct)


@pytest.mark.parametrize(
    "bad_name",
    ["polka", "squared-lux", "", "   ", "custom:", "custom:../escape.png", "custom:.hidden.png"],
)
def test_unknown_or_invalid_paper_raises_value_error(bad_name):
    with pytest.raises(ValueError):
        pt.normalize_paper_kind(bad_name)
    with pytest.raises(ValueError):
        pt.get_paper_spec(bad_name)
    with pytest.raises(ValueError):
        pt.render_paper(bad_name)


@pytest.mark.parametrize("kind", ALL_BUILTINS)
def test_paper_spec_margins_are_sane(kind):
    spec = pt.get_paper_spec(kind)
    assert 0 < spec.x_left
    assert spec.x_left < spec.x_right
    assert spec.x_right < A4_WIDTH_PX
    assert spec.y_start < spec.y_bottom
    assert spec.y_start_next < spec.y_bottom
    assert spec.line_pitch > 0
    assert spec.word_scale > 0
    assert len(spec.word_gap) == 2
    assert spec.word_gap[0] <= spec.word_gap[1]


@pytest.mark.parametrize("kind", ALL_BUILTINS)
def test_show_header_moves_body_start_down(kind):
    plain = pt.get_paper_spec(kind)
    headed = pt.get_paper_spec(kind, show_header=True)
    assert headed.y_start > plain.y_start
    assert headed.y_start == pytest.approx(plain.y_start + plain.line_pitch * plain.header_lines)
    # Only the first-page start moves; margins and the bottom stay put.
    assert headed.y_bottom == plain.y_bottom
    assert headed.x_left == plain.x_left
    assert headed.x_right == plain.x_right


def test_custom_template_discovery(tmp_data_dir):
    templates = tmp_data_dir / "templates"
    templates.mkdir()
    assert pt.list_custom_templates() == []

    Image.fromarray(np.full((140, 100, 3), 140, dtype=np.uint8)).save(templates / "my_blank.png")
    (templates / "readme.txt").write_text("not a template", encoding="utf-8")

    found = pt.list_custom_templates()
    assert [p.name for p in found] == ["my_blank.png"]

    papers = pt.list_papers()
    assert "custom:my_blank.png" in [c["id"] for c in papers["custom"]]

    spec = pt.get_paper_spec("custom:my_blank.png")
    assert spec.kind == "custom:my_blank.png"
    assert 0 < spec.x_left < spec.x_right < A4_WIDTH_PX

    img = pt.render_paper("custom:my_blank.png")
    assert img.shape == (A4_HEIGHT_PX, A4_WIDTH_PX, 3)
    assert img.dtype == np.uint8
    assert abs(float(img.mean()) - 140.0) < 10.0

    with pytest.raises(FileNotFoundError):
        pt.render_paper("custom:missing.png")


def test_custom_sidecar_overrides_geometry(tmp_data_dir):
    templates = tmp_data_dir / "templates"
    templates.mkdir()
    Image.fromarray(np.full((140, 100, 3), 200, dtype=np.uint8)).save(templates / "sheet.png")
    sidecar = {"base": "lined", "line_pitch": 80, "y_start": 380, "x_right": 1700}
    (templates / "sheet.png.json").write_text(json.dumps(sidecar), encoding="utf-8")

    spec = pt.get_paper_spec("custom:sheet.png")
    assert spec.line_pitch == 80
    assert spec.y_start == 380
    assert spec.x_right == 1700
    assert spec.x_left == pt.get_paper_spec("lined").x_left


@pytest.mark.parametrize("kind", ["lined", "grid", "dotgrid", "blank", "oblique"])
def test_paper_preview_width(kind):
    pv = pt.paper_preview(kind, width=300)
    assert pv.dtype == np.uint8
    assert pv.shape[2] == 3
    assert pv.shape[1] == 300
    expected_h = round(A4_HEIGHT_PX * 300 / A4_WIDTH_PX)
    assert abs(pv.shape[0] - expected_h) <= 1

    default_pv = pt.paper_preview(kind)
    assert default_pv.shape[1] == 360

    tiny = pt.paper_preview(kind, width=32)
    assert tiny.shape[1] == 64
