"""Structure aware chunking.

Blocks are packed under their heading. Small neighbouring sections share a chunk,
long sections are split at sentence ends with overlap, and table rows are never cut.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from processing.extract import Block

# A sentence end, but not the dot of a list marker such as "2. Report the loss".
SENTENCE = re.compile(r"(?<=[.!?])(?<!\b\d\.)(?<!\b\d\d\.)\s+(?=[A-Z0-9\"'(\u20b9])")


@dataclass
class Chunk:
    text: str
    section: str
    page: int | None


@dataclass
class _Piece:
    text: str
    kind: str
    page: int | None
    tokens: int
    inline: bool = False  # continues the line of the piece before it


def chunk_blocks(
    blocks: list[Block],
    count_tokens: Callable[[str], int],
    max_tokens: int = 200,
    min_tokens: int = 80,
    overlap_tokens: int = 40,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    pieces: list[_Piece] = []  # chunk being built
    section = first_section = ""

    def size() -> int:
        return sum(p.tokens for p in pieces)

    def flush() -> None:
        nonlocal pieces
        if any(p.kind != "heading" for p in pieces):
            text = pieces[0].text
            for before, p in zip(pieces, pieces[1:]):
                text += (" " if p.inline and before.kind == "text" else "\n") + p.text
            chunks.append(Chunk(text, first_section, pieces[0].page))
        pieces = []

    for block in blocks:
        if block.kind == "heading":
            # Headings with no body yet (a title) stay with what follows.
            if any(p.kind != "heading" for p in pieces) and size() >= min_tokens:
                flush()
            if not pieces:
                first_section = block.text
            section = block.text
            pieces.append(_Piece(block.text, "heading", block.page, count_tokens(block.text)))
            continue
        for text, inline in _split(block, count_tokens, max_tokens):
            n = count_tokens(text)
            if pieces and size() + n > max_tokens:
                previous = pieces
                trailing = []  # a heading must not be stranded at the end of a chunk
                while previous and previous[-1].kind == "heading":
                    trailing.insert(0, previous.pop())
                flush()
                first_section = section
                if trailing:
                    pieces = trailing
                else:
                    if section:
                        pieces = [_Piece(section, "heading", block.page, count_tokens(section))]
                    if block.kind == "text":
                        pieces += _overlap(previous, overlap_tokens, max_tokens - n - size())
            if not pieces:
                first_section = section
            pieces.append(_Piece(text, block.kind, block.page, n, inline))
    flush()
    return chunks


def _overlap(previous: list[_Piece], limit: int, room: int) -> list[_Piece]:
    out: list[_Piece] = []
    total = 0
    for p in reversed(previous):
        if p.kind != "text" or total + p.tokens > min(limit, room):
            break
        out.insert(0, p)
        total += p.tokens
    return out


def _split(block: Block, count: Callable[[str], int], limit: int) -> list[tuple[str, bool]]:
    """Returns (text, inline) pairs. Rows stay whole. Text becomes sentences, so that
    packing can cut at any sentence end. A very long sentence is cut at words."""
    if block.kind == "row":
        return [(block.text, False)]
    out: list[tuple[str, bool]] = []
    for line in block.text.split("\n"):
        inline = False
        for sentence in SENTENCE.split(line):
            if not sentence.strip():
                continue
            for part in _cut(sentence.strip(), count, limit // 2):
                out.append((part, inline))
                inline = True
    return out


def _cut(sentence: str, count: Callable[[str], int], limit: int) -> list[str]:
    if count(sentence) <= limit:
        return [sentence]
    out, current, size = [], [], 0
    for word in sentence.split():
        n = count(word)
        if current and size + n > limit:
            out.append(" ".join(current))
            current, size = [], 0
        current.append(word)
        size += n
    return out + [" ".join(current)]
