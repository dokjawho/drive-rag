"""Decides which documents speak for the company today.

Drive folders collect old versions and copies. After each sync every indexed
document gets a state, and only 'current' ones answer questions by default.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date

from processing.metadata import in_force, version_key


def in_folder(path: str, names: set[str]) -> bool:
    return any(part.lower() in names for part in path.split("/"))


def resolve(docs: list[dict], archive_folders: set[str], today: date | None = None) -> dict[str, tuple[str, str | None]]:
    """Returns {doc_id: (state, note)}."""
    states: dict[str, tuple[str, str | None]] = {}

    def archived(d: dict) -> bool:
        return in_folder(d["path"], archive_folders)

    originals = []
    by_text = defaultdict(list)
    for d in docs:
        by_text[d["text_hash"]].append(d)
    for copies in by_text.values():
        copies.sort(key=lambda d: (archived(d), d["modified_time"] or "", d["doc_id"]))
        originals.append(copies[0])
        for d in copies[1:]:
            states[d["doc_id"]] = ("duplicate", f"same text as {copies[0]['file_name']}")

    by_code = defaultdict(list)
    for d in originals:
        if archived(d):
            states[d["doc_id"]] = ("archived", None)
        elif not in_force(d["effective"], today):
            states[d["doc_id"]] = ("upcoming", f"effective {d['effective']}")
        else:
            states[d["doc_id"]] = ("current", None)
            if d["code"]:
                by_code[d["code"]].append(d)
    for versions in by_code.values():
        newest = max(versions, key=lambda d: version_key(d["version"]))
        for d in versions:
            if version_key(d["version"]) < version_key(newest["version"]):
                states[d["doc_id"]] = ("superseded", f"replaced by {newest['file_name']} version {newest['version']}")
    return states
