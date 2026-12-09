"""Tests for physical ink compositing, scanner simulation and PDF export."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from skripta.scanner_compositor import (
    composite_ink_on_blank,
    save_pages_as_pdf,
    simulate_scanner,
)


def test_composite_ink_darkens_only_inked_pixels():
    blank = np.full((200, 300, 3), 240, dtype=np.uint8)
    ink = np.zeros((200, 300), dtype=np.float32)
    ink[60:90, 50:120] = 1.0

    out = composite_ink_on_blank(blank, ink, pen_color_bgr=(8, 9, 12), seed=0)

    assert out.shape == blank.shape
    assert out.dtype == np.uint8
    inked = out[60:90, 50:120]
    assert int(inked.max()) < 100, "inked region should be clearly darker than paper"
    assert float(inked.mean()) < 60.0
    # Untouched regions stay exactly the original paper.
    assert np.array_equal(out[0:50, :], blank[0:50, :])
    assert np.array_equal(out[:, 150:, :], blank[:, 150:, :])


def test_simulate_scanner_keeps_shape_and_dtype():
    page = np.full((120, 160, 3), 240, dtype=np.uint8)
    page[20:40, 10:30] = 30

    scanned = simulate_scanner(page, seed=1)
    assert scanned.shape == page.shape
    assert scanned.dtype == np.uint8
    # Ink stays dark, paper stays light after the document tone curve.
    # (Sample the interior of the ink block: the sheet can shift ~2 px.)
    assert int(scanned[24:36, 14:26].max()) < 120
    assert int(scanned[0:10, 100:150].min()) > 200


def test_simulate_scanner_grayscale_has_equal_channels():
    page = np.full((120, 160, 3), 240, dtype=np.uint8)
    page[20:40, 10:30] = (10, 60, 200)

    gray = simulate_scanner(page, seed=2, grayscale_scan=True)
    assert gray.shape == page.shape
    assert gray.dtype == np.uint8
    assert np.array_equal(gray[..., 0], gray[..., 1])
    assert np.array_equal(gray[..., 1], gray[..., 2])
    assert int(gray[..., 0].min()) < 120
    assert int(gray[..., 0].max()) > 200


def _pdf_page_count(path: Path) -> int | None:
    try:
        import fitz  # PyMuPDF

        with fitz.open(path) as doc:
            return int(doc.page_count)
    except ImportError:
        pass
    data = path.read_bytes()
    m = re.search(rb"/Count\s+(\d+)", data)
    if m:
        return int(m.group(1))
    return None


def test_save_pages_as_pdf_writes_two_page_pdf(tmp_path):
    pages = [
        np.full((64, 48, 3), 250, dtype=np.uint8),
        np.full((64, 48, 3), 180, dtype=np.uint8),
    ]
    out_pdf = tmp_path / "scan.pdf"
    save_pages_as_pdf(pages, out_pdf)

    assert out_pdf.exists()
    data = out_pdf.read_bytes()
    assert data[:5] == b"%PDF-"
    assert len(data) > 0
    page_count = _pdf_page_count(out_pdf)
    assert page_count is None or page_count == 2


def _page_count_from_result(result, pdf_path: Path) -> int | None:
    if isinstance(result, int):
        return result
    if isinstance(result, (list, tuple)):
        return len(result)
    for attr in ("page_count", "pages"):
        if hasattr(result, attr):
            value = getattr(result, attr)
            if isinstance(value, int):
                return value
    if isinstance(result, dict):
        for key in ("page_count", "pages"):
            if isinstance(result.get(key), int):
                return result[key]
    return _pdf_page_count(pdf_path)


@pytest.fixture(scope="module")
def generate_document():
    mod = pytest.importorskip(
        "skripta.document_generator",
        reason="document_generator module has not landed yet",
    )
    func = getattr(mod, "generate_document", None)
    if func is None:
        pytest.skip("document_generator does not expose generate_document yet")
    return func


SHORT_TEXT = (
    "A short note for the end-to-end pipeline. It has a ==marked word==, "
    "a little math like $x^2 + y_0$ and enough words to wrap at least one line "
    "so the layout engine has real work to do on the page.\n"
) * 4


@pytest.mark.parametrize("show_header", [True, False])
def test_generate_document_end_to_end_draft_engine(tmp_data_dir, generate_document, show_header):
    out_pdf = tmp_data_dir / f"document_{int(show_header)}.pdf"
    result = generate_document(
        SHORT_TEXT,
        out_pdf,
        engine="draft",
        scan_sim=True,
        show_header=show_header,
    )

    assert out_pdf.exists(), "the CLI pipeline must produce the requested PDF"
    data = out_pdf.read_bytes()
    assert data[:5] == b"%PDF-"
    assert len(data) > 500

    page_count = _page_count_from_result(result, out_pdf)
    if page_count is None:
        pytest.fail("could not determine the page count of the produced document")
    assert page_count >= 1
