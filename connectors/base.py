"""What the sync pipeline needs from a document source."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RemoteFile:
    doc_id: str
    name: str
    mime_type: str
    path: str  # folder path inside the synced folder, e.g. "HR" or "" for the root
    fingerprint: str  # changes only when the content changes
    modified_time: str
    size: int
    web_link: str


class ConnectorError(RuntimeError):
    """The source could not be reached or refused the request."""


class AuthError(ConnectorError):
    """Credentials are missing, expired or lack access."""


class Connector(Protocol):
    source: str

    def list_files(self) -> list[RemoteFile]: ...

    def download(self, file: RemoteFile) -> tuple[bytes, str]:
        """Returns (content, mime type of that content)."""
        ...
