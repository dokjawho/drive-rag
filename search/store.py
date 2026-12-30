"""SQLite is the single source of truth: documents, chunks and cached embeddings.
The search index is rebuilt from it, so the two can never drift apart."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY, file_name TEXT NOT NULL, path TEXT NOT NULL, source TEXT NOT NULL,
    mime_type TEXT, fingerprint TEXT, modified_time TEXT, web_link TEXT,
    status TEXT NOT NULL,               -- indexed | skipped | failed
    reason TEXT,                        -- why it was skipped or failed
    state TEXT NOT NULL DEFAULT 'current',  -- current | archived | superseded | upcoming | duplicate
    state_note TEXT, text_hash TEXT, code TEXT, version TEXT, effective TEXT, synced_at TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL, text TEXT NOT NULL, section TEXT, page INTEGER, embedding_key TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""
DOC_COLUMNS = (
    "doc_id file_name path source mime_type fingerprint modified_time web_link status reason "
    "state state_note text_hash code version effective synced_at"
).split()


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:  # commit, or roll back on error
                yield db
        finally:
            db.close()

    # Documents
    def documents(self) -> dict[str, dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.doc_id) AS chunks "
                "FROM documents d ORDER BY path, file_name"
            )
            return {r["doc_id"]: dict(r) for r in rows}

    def save_document(self, doc: dict, chunks: list[dict]) -> None:
        """Replaces the document and all its chunks in one transaction."""
        marks = ",".join("?" * len(DOC_COLUMNS))
        with self.connect() as db:
            db.execute("DELETE FROM documents WHERE doc_id = ?", (doc["doc_id"],))
            row = {"state": "current", **doc}
            db.execute(
                f"INSERT INTO documents ({','.join(DOC_COLUMNS)}) VALUES ({marks})",
                [row.get(c) for c in DOC_COLUMNS],
            )
            db.executemany(
                "INSERT INTO chunks (doc_id, seq, text, section, page, embedding_key) VALUES (?,?,?,?,?,?)",
                [(doc["doc_id"], i, c["text"], c["section"], c["page"], c["embedding_key"]) for i, c in enumerate(chunks)],
            )

    def update_document(self, doc_id: str, **fields) -> None:
        with self.connect() as db:
            sets = ", ".join(f"{k} = ?" for k in fields)
            db.execute(f"UPDATE documents SET {sets} WHERE doc_id = ?", [*fields.values(), doc_id])

    def delete_documents(self, doc_ids: list[str]) -> None:
        with self.connect() as db:
            db.executemany("DELETE FROM documents WHERE doc_id = ?", [(d,) for d in doc_ids])

    # Chunks
    def chunks(self, doc_id: str | None = None) -> list[dict]:
        where, args = ("WHERE c.doc_id = ?", (doc_id,)) if doc_id else ("", ())
        with self.connect() as db:
            rows = db.execute(
                "SELECT c.id, c.doc_id, c.seq, c.text, c.section, c.page, c.embedding_key, d.file_name, d.path, "
                "d.source, d.mime_type, d.web_link, d.state, d.version, e.vector FROM chunks c "
                f"JOIN documents d USING (doc_id) JOIN embeddings e ON e.key = c.embedding_key {where} ORDER BY c.id",
                args,
            )
            return [dict(r) for r in rows]

    # Embedding cache
    def known_embeddings(self, keys: list[str]) -> set[str]:
        with self.connect() as db:
            return {k for k in set(keys) if db.execute("SELECT 1 FROM embeddings WHERE key = ?", (k,)).fetchone()}

    def save_embeddings(self, keys: list[str], vectors: np.ndarray) -> None:
        with self.connect() as db:
            db.executemany(
                "INSERT OR REPLACE INTO embeddings (key, vector) VALUES (?, ?)",
                [(k, v.astype("float32").tobytes()) for k, v in zip(keys, vectors)],
            )

    def prune_embeddings(self) -> None:
        """Text that is gone from Drive must not live on in the cache."""
        with self.connect() as db:
            db.execute("DELETE FROM embeddings WHERE key NOT IN (SELECT embedding_key FROM chunks)")

    # Meta
    def get_meta(self, key: str) -> str | None:
        with self.connect() as db:
            row = db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))
