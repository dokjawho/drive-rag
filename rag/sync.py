"""Incremental sync: list Drive, compare with the store, process only what changed.

Downloads and parsing run concurrently in threads, embeddings run in batches, and
each group of files is committed on its own, so an interrupted sync resumes.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from config import Settings
from connectors.base import AuthError, Connector, RemoteFile
from embedding.embedder import Embedder
from processing import metadata
from processing.chunk import chunk_blocks
from processing.extract import SkipFile, extract, supported
from rag.lifecycle import in_folder, resolve
from search.index import index_text
from search.store import Store

log = logging.getLogger(__name__)
GROUP = 16


class SyncPipeline:
    def __init__(self, settings: Settings, store: Store, embedder: Embedder):
        self.s = settings
        self.store = store
        self.embedder = embedder

    async def run(self, connector: Connector, full: bool = False, progress: Callable[[str], None] = lambda _: None) -> dict:
        report = {k: [] for k in ("added", "updated", "renamed", "deleted", "skipped", "failed")}
        progress("listing files")
        remote = await asyncio.to_thread(connector.list_files)
        # Excluded folders are dropped here: never downloaded, stored or logged by name.
        files = [f for f in remote if not in_folder(f.path, self.s.excluded_folder_names)]
        report["excluded"] = len(remote) - len(files)

        known = self.store.documents()
        if known and self.store.get_meta("index_config") != self.s.index_config:
            # Another model or chunk size: old and new chunks cannot be mixed.
            self.store.delete_documents(list(known))
            known = {}
        self.store.set_meta("index_config", self.s.index_config)

        gone = [d for d in known if d not in {f.doc_id for f in files}]
        self.store.delete_documents(gone)
        if self.s.files_dir.is_dir():  # stored copies follow Drive too
            keep = {self._raw_path(f.doc_id) for f in files}
            for p in self.s.files_dir.iterdir():
                if p not in keep:
                    p.unlink()
        report["deleted"] = [known[d]["file_name"] for d in gone]

        try:
            await self._process_changes(connector, files, known, full, report, progress)
        finally:
            # Also after a failure half way: what was saved must have the right state.
            states = self._resolve_states()
            self.store.prune_embeddings()
        self.store.set_meta("last_sync", _now())
        report["not_used_for_answers"] = states
        return report

    async def _process_changes(self, connector, files, known, full, report, progress) -> None:
        todo: list[RemoteFile] = []
        report["unchanged"] = 0
        for f in files:
            old = known.get(f.doc_id)
            if full or old is None or old["fingerprint"] != f.fingerprint:
                todo.append(f)
            elif (old["file_name"], old["path"]) != (f.name, f.path):
                if old["status"] != "indexed":  # the new name may have a type we can read
                    todo.append(f)
                    continue
                await asyncio.to_thread(self._rename, f, old)
                report["renamed"].append(f"{_label(old['path'], old['file_name'])} -> {_label(f.path, f.name)}")
            else:
                report["unchanged"] += 1

        gate = asyncio.Semaphore(self.s.download_concurrency)

        async def process(f: RemoteFile):
            async with gate:
                return await asyncio.to_thread(self._process, connector, f)

        for start in range(0, len(todo), GROUP):
            progress(f"processing {start + 1} to {min(start + GROUP, len(todo))} of {len(todo)} files")
            results = await asyncio.gather(*(process(f) for f in todo[start:start + GROUP]))
            await asyncio.to_thread(self._embed, [c for _, chunks, _ in results for c in chunks])
            for doc, chunks, outcome in results:
                name = _label(doc["path"], doc["file_name"])
                old = known.get(doc["doc_id"])
                if outcome == "unreachable" and old:
                    # Keep answering from the last good copy, and retry on the next sync.
                    self.store.update_document(doc["doc_id"], fingerprint="")
                else:
                    self.store.save_document(doc, chunks)
                if doc["status"] == "indexed":
                    report["updated" if old else "added"].append(name)
                else:
                    report["skipped" if doc["status"] == "skipped" else "failed"].append({"file": name, "reason": doc["reason"]})
        progress("building index")

    def _resolve_states(self) -> list[dict]:
        docs = [d for d in self.store.documents().values() if d["status"] == "indexed"]
        states = resolve(docs, self.s.archive_folder_names)
        out = []
        for d in docs:
            state, note = states[d["doc_id"]]
            if (d["state"], d["state_note"]) != (state, note):
                self.store.update_document(d["doc_id"], state=state, state_note=note)
            if state != "current":
                out.append({"file": _label(d["path"], d["file_name"]), "state": state, "note": note})
        return out

    def _process(self, connector: Connector, f: RemoteFile) -> tuple[dict, list[dict], str]:
        doc = {
            "doc_id": f.doc_id, "file_name": f.name, "path": f.path, "source": connector.source,
            "mime_type": f.mime_type, "fingerprint": f.fingerprint, "modified_time": f.modified_time,
            "web_link": f.web_link, "synced_at": _now(), "status": "indexed", "reason": None,
        }
        fetched = False
        try:
            google_doc = f.mime_type == "application/vnd.google-apps.document"
            if not google_doc and not supported(f.mime_type, f.name):
                raise SkipFile(f"unsupported type {f.mime_type}")
            if f.size > self.s.max_file_mb * 1024 * 1024:
                raise SkipFile(f"larger than {self.s.max_file_mb} MB")
            data, mime = connector.download(f)
            fetched = True
            raw = self._raw_path(f.doc_id)
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.write_bytes(data)
            blocks = extract(data, mime, f.name, self.s.ocr_enabled)
            text = "\n".join(b.text for b in blocks)
            doc |= metadata.parse(text)
            doc["text_hash"] = _hash(re.sub(r"\s+", " ", text))
            chunks = chunk_blocks(
                blocks, self.embedder.count_tokens, self.s.chunk_max_tokens,
                self.s.chunk_min_tokens, self.s.chunk_overlap_tokens,
            )
            return doc, [
                {"text": c.text, "section": c.section, "page": c.page, **self._key(f.name, c.text)} for c in chunks
            ], "ok"
        except SkipFile as e:
            doc |= {"status": "skipped", "reason": str(e)}
            if e.retry:
                doc["fingerprint"] = ""
            return doc, [], "skipped"
        except AuthError:
            raise  # nothing else will work either, so stop the sync
        except Exception as e:  # one bad file must not stop the sync
            log.warning("Could not process %s: %s", f.name, e)
            doc |= {"status": "failed", "reason": str(e)[:300]}
            if not fetched:
                doc["fingerprint"] = ""  # a network problem: retry next time
            return doc, [], "failed" if fetched else "unreachable"

    def _rename(self, f: RemoteFile, old: dict) -> None:
        """No download or parsing. Embeddings change because they carry the title."""
        chunks = [
            {"text": c["text"], "section": c["section"], "page": c["page"], **self._key(f.name, c["text"])}
            for c in self.store.chunks(f.doc_id)
        ]
        self._embed(chunks)
        self.store.save_document(
            old | {"file_name": f.name, "path": f.path, "modified_time": f.modified_time, "web_link": f.web_link}, chunks
        )

    def _embed(self, chunks: list[dict]) -> None:
        texts = {c["embedding_key"]: c["embedding_text"] for c in chunks}
        known = self.store.known_embeddings(list(texts))
        missing = [k for k in texts if k not in known]
        if missing:
            self.store.save_embeddings(missing, self.embedder.encode([texts[k] for k in missing]))

    def _key(self, file_name: str, text: str) -> dict:
        full = index_text(file_name, text)
        return {"embedding_text": full, "embedding_key": _hash(self.embedder.model_name + "\0" + full)}

    def _raw_path(self, doc_id: str) -> Path:
        return self.s.files_dir / re.sub(r"[^\w-]", "_", doc_id)


def _label(path: str, name: str) -> str:
    return f"{path}/{name}" if path else name


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
