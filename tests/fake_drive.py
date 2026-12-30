"""A small HTTP server that speaks the parts of the Drive v3 API the connector uses.
It serves a local folder, so the real connector code runs over real HTTP.

Try the app without Google:
    python -m tests.fake_drive path/to/folder 8099
    DRIVE_API_BASE=http://127.0.0.1:8099 DRIVE_FOLDER_ID=root uvicorn scripts.offline_app:app
"""
from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

FOLDER = "application/vnd.google-apps.folder"
GDOC = "application/vnd.google-apps.document"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
mimetypes.add_type(DOCX, ".docx")


class FakeDrive:
    def __init__(self, page_size: int = 3):
        self.items: dict[str, dict] = {"root": {"id": "root", "name": "root", "mimeType": FOLDER, "parent": None}}
        self.page_size = page_size  # small, so that paging is exercised
        self.requests: list[str] = []
        self.fail_next: list[tuple[int, str]] = []  # (status, body) served before anything else
        self._clock = 0

    def load(self, folder: Path, google_docs: bool = True) -> "FakeDrive":
        """google_docs=True turns .docx files into native Google Docs, as the sample README asks."""
        ids = {folder: "root"}
        for p in sorted(folder.rglob("*")):
            fid = "id_" + hashlib.md5(str(p.relative_to(folder)).encode()).hexdigest()[:12]
            if p.is_dir():
                ids[p] = fid
                self.items[fid] = {"id": fid, "name": p.name, "mimeType": FOLDER, "parent": ids[p.parent]}
            elif google_docs and p.suffix == ".docx":
                self.put(p.stem, p.read_bytes(), ids[p.parent], GDOC, fid)
            else:
                mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
                self.put(p.name, p.read_bytes(), ids[p.parent], mime, fid)
        return self

    def put(self, name, data: bytes, parent="root", mime="text/plain", fid=None) -> str:
        self._clock += 1
        fid = fid or f"id_{self._clock}"
        item = {
            "id": fid, "name": name, "mimeType": mime, "parent": parent, "data": data,
            "modifiedTime": f"2026-12-01T00:{self._clock // 60:02}:{self._clock % 60:02}.000Z",
            "webViewLink": f"https://drive.google.com/file/d/{fid}/view",
        }
        if mime != GDOC:  # like Drive, no checksum or size for native docs
            item |= {"md5Checksum": hashlib.md5(data).hexdigest(), "size": str(len(data))}
        self.items[fid] = item
        return fid

    def find(self, name: str) -> str:
        return next(i["id"] for i in self.items.values() if i["name"] == name)

    def folder(self, name: str) -> str:
        return self.find(name)

    def edit(self, name: str, data: bytes) -> None:
        old = self.items[self.find(name)]
        self.put(name, data, old["parent"], old["mimeType"], old["id"])

    def rename(self, name: str, new: str) -> None:
        self.items[self.find(name)]["name"] = new

    def trash(self, name: str) -> None:
        del self.items[self.find(name)]

    def downloads(self) -> list[str]:
        return [r for r in self.requests if "alt=media" in r or "/export" in r]

    def start(self, port: int = 0) -> str:
        drive = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, status, body, mime="application/json"):
                body = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode()
                self.send_response(status)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                drive.requests.append(self.path)
                if drive.fail_next:
                    return self.send(*drive.fail_next.pop(0))
                url = urlparse(self.path)
                q = {k: v[0] for k, v in parse_qs(url.query).items()}
                if url.path == "/files":
                    parent = re.match(r"'([^']+)' in parents and trashed = false", q["q"]).group(1)
                    found = [i for i in list(drive.items.values()) if i["parent"] == parent]
                    start = int(q.get("pageToken", 0))
                    page = {"files": [{k: v for k, v in i.items() if k not in ("data", "parent")} for i in found[start:start + drive.page_size]]}
                    if start + drive.page_size < len(found):
                        page["nextPageToken"] = str(start + drive.page_size)
                    return self.send(200, page)
                fid = url.path.split("/")[2]
                item = drive.items.get(fid)
                if not item:
                    return self.send(404, {"error": {"message": f"File not found: {fid}."}})
                if url.path.endswith("/export"):
                    return self.send(200, item["data"], q["mimeType"])
                if q.get("alt") == "media":
                    return self.send(200, item["data"], item["mimeType"])
                self.send(200, {"id": fid, "mimeType": item["mimeType"], "trashed": False})

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.server.server_address[1]}"


if __name__ == "__main__":
    drive = FakeDrive().load(Path(sys.argv[1]))
    print("Fake Drive at", drive.start(int(sys.argv[2]) if len(sys.argv) > 2 else 8099))
    threading.Event().wait()
