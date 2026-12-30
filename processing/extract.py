"""Turns file bytes into structured blocks: headings, paragraphs and table rows."""
from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

PDF = "application/pdf"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
OCR_DPI = 300


@dataclass
class Block:
    kind: Literal["heading", "text", "row"]
    text: str
    page: int | None = None


class SkipFile(Exception):
    """The file cannot be indexed, for a known reason. With retry=True the next
    sync tries again even if the file did not change."""

    def __init__(self, reason: str, retry: bool = False):
        super().__init__(reason)
        self.retry = retry


def supported(mime: str, name: str) -> bool:
    return mime in (PDF, DOCX) or mime.startswith("text/plain") or name.lower().endswith((".pdf", ".docx", ".txt", ".md"))


def extract(data: bytes, mime: str, name: str, ocr: bool = True) -> list[Block]:
    if not data:
        raise SkipFile("empty file")
    lower = name.lower()
    if mime == PDF or lower.endswith(".pdf"):
        blocks = _pdf(data, ocr)
    elif mime == DOCX or lower.endswith(".docx"):
        blocks = _docx(data)
    elif mime.startswith("text/plain") or lower.endswith((".txt", ".md")):
        blocks = _txt(data)
    else:
        raise SkipFile(f"unsupported type {mime}")
    blocks = [Block(b.kind, clean(b.text), b.page) for b in blocks]
    blocks = [b for b in blocks if b.text]
    if not blocks:
        raise SkipFile("no text found")
    return blocks


def clean(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u00ad", "").replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _row(header: list[str], cells: list[str]) -> str:
    """'Hotel (INR): 6400' keeps each value next to its column name."""
    pairs = []
    for i, cell in enumerate(cells):
        cell = " ".join((cell or "").split())
        label = " ".join((header[i] or "").split()) if i < len(header) else ""
        if cell:
            pairs.append(f"{label}: {cell}" if label else cell)
    return "; ".join(pairs)


# TXT -----------------------------------------------------------------------

def decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _txt(data: bytes) -> list[Block]:
    text = decode(data).replace("\r\n", "\n").replace("\r", "\n")
    blocks = []
    for para in re.split(r"\n\s*\n", text):
        m = re.match(r"#{1,6}\s+(.+)\n?", para)  # markdown heading
        if m:
            blocks.append(Block("heading", m.group(1)))
            para = para[m.end():]
        blocks.append(Block("text", para))
    return blocks


# DOCX ----------------------------------------------------------------------

def _docx(data: bytes) -> list[Block]:
    import docx
    from docx.table import Table

    blocks = []
    for item in docx.Document(io.BytesIO(data)).iter_inner_content():
        if isinstance(item, Table):
            rows = [[c.text for c in r.cells] for r in item.rows]
            blocks += [Block("row", _row(rows[0], r)) for r in rows[1:]] if len(rows) > 1 else [
                Block("text", _row([], r)) for r in rows
            ]
        else:
            style = (item.style.name if item.style else "") or ""
            heading = style == "Title" or style.startswith("Heading")
            blocks.append(Block("heading" if heading else "text", item.text))
    return blocks


# PDF -----------------------------------------------------------------------

def _pdf(data: bytes, ocr: bool) -> list[Block]:
    import pdfplumber
    from pdfminer.pdfdocument import PDFPasswordIncorrect
    from pdfplumber.utils.exceptions import PdfminerException

    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            pages = [_page_items(p) for p in pdf.pages]
    except PdfminerException as e:
        if e.args and isinstance(e.args[0], PDFPasswordIncorrect):
            raise SkipFile("password protected") from e
        raise ValueError(f"damaged PDF: {e.args[0] if e.args else e}") from e

    repeated = _repeated_edges(pages)
    sizes = Counter()
    for items in pages:
        for it in items:
            if it["kind"] == "line":
                sizes[it["size"]] += len(it["text"])
    body = sizes.most_common(1)[0][0] if sizes else 0

    blocks: list[Block] = []
    header: list[str] = []
    for number, items in enumerate(pages, start=1):
        if not items:
            if ocr:
                blocks += [Block("text", t, number) for t in _ocr(data, number - 1)]
            continue
        prev = None  # last body line on this page
        for it in items:
            if it["kind"] == "table":
                rows = it["rows"]
                # A table that continues on the next page may or may not repeat its header.
                if not (header and rows[0] != header and len(rows[0]) == len(header) and it["first"] and number > 1):
                    header, rows = rows[0], rows[1:]
                blocks += [Block("row", _row(header, r), number) for r in rows]
                prev = None
                continue
            small_print = it["edge"] and it["size"] < body * 0.9
            if small_print or _edge_key(it) in repeated or re.fullmatch(r"(page )?\d+( (of|/) \d+)?", it["text"].lower()):
                continue
            if it["size"] > body * 1.1 or (it["bold"] and len(it["text"]) < 100):
                blocks.append(Block("heading", it["text"], number))
                prev = None
            elif blocks and blocks[-1].kind == "text" and _continues(prev, it):
                last = blocks[-1]
                if re.match(r"(\d+[.)]|[-*\u2022])\s", it["text"]):
                    last.text += "\n" + it["text"]
                elif re.search(r"[a-z]-$", last.text) and it["text"][0].islower():
                    last.text = last.text[:-1] + it["text"]
                else:
                    last.text += " " + it["text"]
                prev = it
            else:
                blocks.append(Block("text", it["text"], number))
                prev = it
    return blocks


def _continues(prev: dict | None, line: dict) -> bool:
    """True when the line belongs to the paragraph above. With no line above
    (new page) a lower case start means the sentence runs over the break."""
    if prev is None:
        return line["text"][0].islower()
    return line["top"] - prev["bottom"] < line["size"] * 0.9


def _page_items(page) -> list[dict]:
    tables = page.find_tables()
    boxes = [t.bbox for t in tables]

    def outside(obj) -> bool:
        x, y = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
        return not any(a <= x <= c and b <= y <= d for a, b, c, d in boxes)

    items = []
    for ln in page.filter(lambda o: o["object_type"] != "char" or outside(o)).extract_text_lines(return_chars=True):
        text = ln["text"].strip()
        if text:
            chars = ln["chars"]
            items.append({
                "kind": "line", "text": text, "top": ln["top"], "bottom": ln["bottom"],
                "size": round(Counter(c["size"] for c in chars).most_common(1)[0][0], 1),
                "bold": all("bold" in c["fontname"].lower() for c in chars if c["text"].strip()),
                "edge": ln["top"] < page.height * 0.08 or ln["bottom"] > page.height * 0.92,
            })
    for t in tables:
        rows = [[c or "" for c in r] for r in t.extract()]
        if rows:
            first = not any(i["top"] < t.bbox[1] and not i["edge"] for i in items)
            items.append({"kind": "table", "rows": rows, "top": t.bbox[1], "first": first})
    return sorted(items, key=lambda i: i["top"])


def _edge_key(it: dict) -> str | None:
    return re.sub(r"\d+", "#", it["text"]) if it["kind"] == "line" and it["edge"] else None


def _repeated_edges(pages: list[list[dict]]) -> set[str]:
    """Running headers and footers: same text (ignoring digits) at the page edge
    of at least half of the pages."""
    counts = Counter(k for items in pages for k in {_edge_key(i) for i in items} if k)
    return {k for k, n in counts.items() if n >= 2 and n >= len(pages) / 2}


def _ocr(data: bytes, index: int) -> list[str]:
    import pypdfium2
    import pytesseract

    doc = pypdfium2.PdfDocument(data)
    try:
        image = doc[index].render(scale=OCR_DPI / 72).to_pil()
    finally:
        doc.close()
    try:
        text = pytesseract.image_to_string(image)
    except pytesseract.TesseractNotFoundError as e:
        raise SkipFile("scanned PDF, and Tesseract is not installed", retry=True) from e
    return re.split(r"\n\s*\n", text)
