import io
from datetime import date

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

from processing import metadata
from processing.chunk import chunk_blocks
from processing.extract import Block, decode, extract
from rag.lifecycle import resolve
from tests.conftest import SAMPLE

UP = SAMPLE / "drive_upload"


def words(t):
    return len(t.split())


def test_pdf_headings_paragraphs_and_running_headers():
    blocks = extract((UP / "HR/Employee_Handbook.pdf").read_bytes(), "application/pdf", "h.pdf")
    text = "\n".join(b.text for b in blocks)
    assert sum(b.kind == "heading" for b in blocks) == 41  # title and 40 sections
    assert "Nimbus Retail (fictional) - Employee Handbook" not in text and "Page 1" not in text
    # Section 6 runs over the page break and stays one paragraph
    six = next(i for i, b in enumerate(blocks) if b.text.startswith("Section 6:"))
    assert blocks[six + 2].kind == "heading"


def test_table_continues_on_the_next_page():
    blocks = extract((UP / "Policies/Travel_Expense_Policy.pdf").read_bytes(), "application/pdf", "t.pdf")
    rows = [b for b in blocks if b.kind == "row"]
    assert len(rows) == 36
    assert rows[-1].text == "Grade and city tier: G12, Tier 3; Hotel (INR): 9650; Meals (INR): 2150; Local travel (INR): 1480"
    assert rows[-1].page == 2


def test_docx_keeps_table_where_it_stands():
    blocks = extract((UP / "HR/Leave_Policy.docx").read_bytes(), "", "Leave_Policy.docx")
    assert "Employment type: Intern; Earned: 6; Casual: 4; Sick: 4" in [b.text for b in blocks]


def test_text_encodings():
    raw = (UP / "Edge_Cases/Cafeteria_Notice_latin1.txt").read_bytes()
    assert "crème brûlée" in decode(raw) and "£2" in decode(raw)
    assert decode("\ufeffnaïve".encode("utf-8")) == "naïve"
    assert decode("naïve".encode("utf-16")) == "naïve"


def test_hyphenated_words_are_joined():
    buf = io.BytesIO()
    c = Canvas(buf, pagesize=A4)
    c.drawString(72, 700, "Every employee must complete the annual compli-")
    c.drawString(72, 686, "ance course.")
    c.save()
    assert extract(buf.getvalue(), "application/pdf", "x.pdf")[0].text.endswith("annual compliance course.")


def test_chunks_respect_limit_and_repeat_heading():
    text = " ".join(f"Sentence number {i} is right here." for i in range(60))
    chunks = chunk_blocks([Block("heading", "Rules"), Block("text", text)], words, 50, 20, 12)
    assert len(chunks) > 5
    assert all(words(c.text) <= 50 and c.text.startswith("Rules\n") and c.section == "Rules" for c in chunks)
    assert chunks[0].text.split(". ")[-1].rstrip(".") in chunks[1].text  # overlap


def test_heading_is_never_left_behind():
    blocks = [Block("heading", "A"), Block("text", "one two three. " * 5), Block("heading", "B"), Block("text", "four " * 30)]
    chunks = chunk_blocks(blocks, words, 40, 20, 5)
    assert not any(c.text.endswith("B") for c in chunks)
    assert any(c.text.startswith("B\nfour") and c.section == "B" for c in chunks)


def test_very_long_sentence_is_cut():
    chunks = chunk_blocks([Block("text", "word " * 500)], words, 50, 20, 10)
    assert max(words(c.text) for c in chunks) <= 50
    assert sum(words(c.text) for c in chunks) >= 500


def test_metadata():
    m = metadata.parse("Policy code POL-REF-002. Version 2.0. Effective 1 April 2026.")
    assert m == {"code": "POL-REF-002", "version": "2.0", "effective": "2026-04-01"}
    assert metadata.version_key("2.10") > metadata.version_key("2.9")
    assert metadata.parse("Refunds follow POL-REF-002.")["code"] is None


def test_future_version_waits_for_its_date():
    def doc(i, version, effective):
        return {"doc_id": i, "file_name": i, "path": "", "text_hash": i, "modified_time": "", "code": "POL-A-01", "version": version, "effective": effective}
    pair = [doc("old", "1.0", "2025-01-01"), doc("new", "2.0", "2026-06-01")]
    before = resolve(pair, set(), date(2026, 5, 1))
    after = resolve(pair, set(), date(2026, 6, 1))
    assert (before["old"][0], before["new"][0]) == ("current", "upcoming")
    assert (after["old"][0], after["new"][0]) == ("superseded", "current")
