"""Read-only Google Drive connector on top of the Drive v3 REST API."""
from __future__ import annotations

import random
import threading
import time
from collections import deque
from typing import Callable

import requests

from connectors.base import AuthError, ConnectorError, RemoteFile

FOLDER = "application/vnd.google-apps.folder"
GOOGLE_DOC = "application/vnd.google-apps.document"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
FIELDS = "nextPageToken, files(id,name,mimeType,md5Checksum,modifiedTime,size,webViewLink)"
RETRY_STATUS = {429, 500, 502, 503, 504}
RATE_LIMIT_REASONS = ("rateLimitExceeded", "userRateLimitExceeded")


class GoogleDriveConnector:
    source = "gdrive"

    def __init__(
        self,
        folder_id: str,
        session_factory: Callable[[], requests.Session],
        api_base: str = "https://www.googleapis.com/drive/v3",
        max_retries: int = 5,
        backoff_s: float = 1.0,
    ):
        if not folder_id:
            raise ConnectorError("DRIVE_FOLDER_ID is not set.")
        self.folder_id = folder_id
        self.api_base = api_base.rstrip("/")
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self._session_factory = session_factory
        self._local = threading.local()  # requests sessions are not thread safe

    @classmethod
    def from_settings(cls, settings) -> "GoogleDriveConnector":
        from google.auth.transport.requests import AuthorizedSession

        from connectors.google_auth import load_credentials

        creds = load_credentials(settings)
        return cls(settings.drive_folder_id, lambda: AuthorizedSession(creds), settings.drive_api_base)

    def list_files(self) -> list[RemoteFile]:
        """Walks the folder tree. Any failure raises, so a partial listing can
        never be mistaken for deleted files."""
        root = self._get(f"/files/{self.folder_id}", {"fields": "id,mimeType,trashed", "supportsAllDrives": "true"}).json()
        if root.get("mimeType") != FOLDER or root.get("trashed"):
            raise ConnectorError("DRIVE_FOLDER_ID does not point to an active Drive folder.")
        files: dict[str, RemoteFile] = {}
        seen = {self.folder_id}
        queue = deque([(self.folder_id, "")])
        while queue:
            folder_id, path = queue.popleft()
            for f in self._list_folder(folder_id):
                if f["mimeType"] == FOLDER:
                    if f["id"] not in seen:
                        seen.add(f["id"])
                        queue.append((f["id"], f"{path}/{f['name']}".lstrip("/")))
                    continue
                files[f["id"]] = RemoteFile(
                    doc_id=f["id"],
                    name=f["name"],
                    mime_type=f["mimeType"],
                    path=path,
                    # Google Docs have no checksum, so fall back to the edit time.
                    fingerprint=f.get("md5Checksum") or f["modifiedTime"],
                    modified_time=f["modifiedTime"],
                    size=int(f.get("size", 0)),
                    web_link=f.get("webViewLink", ""),
                )
        return list(files.values())

    def download(self, file: RemoteFile) -> tuple[bytes, str]:
        if file.mime_type == GOOGLE_DOC:
            # Export as DOCX, not plain text: it keeps headings and tables.
            r = self._get(f"/files/{file.doc_id}/export", {"mimeType": DOCX})
            return r.content, DOCX
        r = self._get(f"/files/{file.doc_id}", {"alt": "media", "supportsAllDrives": "true"})
        return r.content, file.mime_type

    def _list_folder(self, folder_id: str):
        params = {
            "q": f"'{folder_id}' in parents and trashed = false",
            "fields": FIELDS,
            "pageSize": "1000",
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        while True:
            page = self._get("/files", params).json()
            yield from page.get("files", [])
            if not page.get("nextPageToken"):
                return
            params["pageToken"] = page["nextPageToken"]

    def _get(self, path: str, params: dict) -> requests.Response:
        if not hasattr(self._local, "session"):
            self._local.session = self._session_factory()
        for attempt in range(self.max_retries + 1):
            error = None
            try:
                r = self._local.session.get(self.api_base + path, params=params, timeout=60)
            except requests.RequestException as e:
                error = f"Google Drive could not be reached: {e}"
            except Exception as e:  # google.auth errors while refreshing the token
                raise AuthError(f"Google login failed: {e}") from e
            else:
                if r.ok:
                    return r
                error = f"Google Drive returned {r.status_code}: {_message(r)}"
                limited = r.status_code == 403 and any(x in r.text for x in RATE_LIMIT_REASONS)
                if r.status_code in (401, 403) and not limited:
                    raise AuthError(error)
                if r.status_code not in RETRY_STATUS and not limited:
                    raise ConnectorError(error)
            if attempt < self.max_retries:
                time.sleep(self.backoff_s * 2**attempt * (0.5 + random.random() / 2))
        raise ConnectorError(error)


def _message(r: requests.Response) -> str:
    try:
        return r.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return r.text[:200]
