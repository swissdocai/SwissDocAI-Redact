"""One-column markdown tables become paragraphs in the analyze result.

The markdown rebuilds the structure an OCR model writes for a Swiss
QR-bill invoice (fictitious data): a key/value header table, a line-item
table, totals, one-column address and payment blocks, a 2x2
Waehrung/Betrag table and a lone image that has no text.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import swissdocai.result as result_module  # noqa: E402
from swissdocai.result import PageInput, build_analyze_result  # noqa: E402
from tests.test_result import words_from_lines  # noqa: E402

INVOICE_MD = """# Muster AG

## Rechnung

| Rechnungsnummer | 2026-0001 |
|---|---|
| Datum | 1. Januar 2026 |

| **Beschreibung** | **Menge** | **Preis** | **Betrag** |
|---|---|---|---|
| Papier | 2 | 5.00 | 10.00 |
| Toner | 1 | 80.00 | 80.00 |

## Empfangsschein

| Konto / Zahlbar an |
|---|
| CH00 0000 0000 0000 0 |
| Muster AG |
| Musterweg 1 |
|  |
| 0000 Musterort |

| **Waehrung** | **Betrag** |
|---|---|
| CHF | 90.00 |

## Zahlteil

| Zahlbar durch |
|---|
| Beispiel GmbH |

![QR Code](data:image/png;base64,AAAA)"""

INVOICE_WORDS = [
    "Muster AG",
    "Rechnung",
    "Rechnungsnummer 2026-0001",
    "Datum 1. Januar 2026",
    "Beschreibung Menge Preis Betrag",
    "Papier 2 5.00 10.00",
    "Toner 1 80.00 80.00",
    "Empfangsschein",
    "Konto / Zahlbar an",
    "CH00 0000 0000 0000 0",
    "Muster AG",
    "Musterweg 1",
    "0000 Musterort",
    "Waehrung Betrag",
    "CHF 90.00",
    "Zahlteil",
    "Zahlbar durch",
    "Beispiel GmbH",
]

ONE_COLUMN_TEXTS = [
    "Konto / Zahlbar an",
    "CH00 0000 0000 0000 0",
    "Muster AG",
    "Musterweg 1",
    "0000 Musterort",
    "Zahlbar durch",
    "Beispiel GmbH",
]


def build() -> dict:
    page = PageInput(1, INVOICE_MD, words_from_lines(INVOICE_WORDS), unit="inch", scale=1 / 150)
    return build_analyze_result([page], model_id="test")["analyzeResult"]


def test_no_one_column_table_remains():
    tables = build()["tables"]
    assert all(t["columnCount"] > 1 for t in tables)
    assert [(t["rowCount"], t["columnCount"]) for t in tables] == [(2, 2), (3, 4), (2, 2)]


def test_one_column_cells_become_paragraphs_in_reading_order():
    contents = [p["content"] for p in build()["paragraphs"]]
    assert contents == [
        "Muster AG",
        "Rechnung",
        "Empfangsschein",
        *ONE_COLUMN_TEXTS[:5],
        "Zahlteil",
        *ONE_COLUMN_TEXTS[5:],
    ]


def test_cell_paragraphs_have_spans_and_regions():
    result = build()
    content = result["content"]
    by_text = {p["content"]: p for p in result["paragraphs"]}
    for text in ONE_COLUMN_TEXTS:
        para = by_text[text]
        assert "role" not in para
        (span,) = para["spans"]
        assert content[span["offset"]:span["offset"] + span["length"]] == text
        (region,) = para["boundingRegions"]
        assert region["pageNumber"] == 1 and len(region["polygon"]) == 8
        assert para["grounding"] == 1.0


def test_no_empty_paragraph():
    for para in build()["paragraphs"]:
        assert para["content"].strip()
        assert para["spans"]


def test_all_spans_within_content():
    result = build()
    size = len(result["content"])
    items = result["paragraphs"] + result["tables"] + [c for t in result["tables"] for c in t["cells"]]
    for item in items:
        for span in item["spans"]:
            assert 0 <= span["offset"] and span["offset"] + span["length"] <= size


def test_multi_column_tables_unchanged():
    tables = build()["tables"]
    header, items, currency = tables
    cells = {(c["rowIndex"], c["columnIndex"]): c["content"] for c in items["cells"]}
    assert cells[(0, 0)] == "Beschreibung" and cells[(2, 3)] == "80.00"
    assert all(c["kind"] == "columnHeader" for c in items["cells"] if c["rowIndex"] == 0)
    cells = {(c["rowIndex"], c["columnIndex"]): c["content"] for c in currency["cells"]}
    assert cells == {(0, 0): "Waehrung", (0, 1): "Betrag", (1, 0): "CHF", (1, 1): "90.00"}
    for table in tables:
        assert table["boundingRegions"] and table["spans"]


def test_azure_sdk_parses_result():
    models = pytest.importorskip("azure.ai.documentintelligence.models")
    result = models.AnalyzeResult(build())
    assert len(result.tables) == 3
    assert result.tables[1].column_count == 4
    assert result.tables[1].cells[0].bounding_regions[0].page_number == 1
    assert all(p.content and p.spans[0].length > 0 for p in result.paragraphs)


def test_redaction_inputs_unchanged(monkeypatch):
    """Redaction (redact.py) reads only ``content`` and the pages' word
    spans: the fold must leave everything outside paragraphs and tables
    exactly as the plain table output had it."""
    after = build()
    monkeypatch.setattr(result_module, "_is_text_table", lambda block: False)
    before = build()
    assert any(t["columnCount"] == 1 for t in before["tables"])  # the switch did switch
    assert after["content"] == before["content"]
    assert after["pages"] == before["pages"]  # words, spans, lines, selection marks
    assert after["figures"] == before["figures"]
    assert after["swissdocai"] == before["swissdocai"]  # grounding stats


def test_visualize_draws_folded_result():
    from PIL import Image

    from swissdocai.visualize import draw_result

    page = PageInput(1, INVOICE_MD, words_from_lines(INVOICE_WORDS), unit="inch", scale=1 / 150)
    result = build_analyze_result([page], model_id="test")
    (image,) = draw_result(result, [Image.new("RGB", (1240, 1754), "white")])
    assert image.size == (1240, 1754)
