import json
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import requests
from fastapi.testclient import TestClient

from api.main import create_app
from config import Settings
from connectors.google_drive import GoogleDriveConnector
from search.index import tokenize
from tests.fake_drive import FakeDrive

SAMPLE = Path(__file__).parent.parent / "sample_data"


class WordEmbedder:
    """Stands in for MiniLM: hashed bag of words. Fast, offline and repeatable."""

    model_name = "test-words"

    def __init__(self):
        self.encoded = 0

    def encode(self, texts):
        out = np.zeros((len(texts), 512), dtype="float32")
        for row, text in zip(out, texts):
            for t in tokenize(text):
                row[zlib.crc32(t.encode()) % 512] += 1
            row /= np.linalg.norm(row) or 1
        self.encoded += len(texts)
        return out

    def count_tokens(self, text):
        return len(text.split())


class FakeLLM:
    """An OpenAI compatible HTTP server. Set .reply, read .requests."""

    def __init__(self):
        self.requests, self.reply, self.status = [], "NOT_FOUND", 200
        llm = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, body):
                body = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._send(200, {"data": [{"id": "test-model:latest"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                llm.requests.append(body)
                user = body["messages"][1]["content"]
                reply = llm.reply(user) if callable(llm.reply) else llm.reply
                self._send(llm.status, {"choices": [{"message": {"content": reply}}]})

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{server.server_address[1]}/v1"

    @property
    def last_prompt(self):
        return self.requests[-1]["messages"][1]["content"]


@pytest.fixture
def drive():
    return FakeDrive().load(SAMPLE / "drive_upload")


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def embedder():
    return WordEmbedder()


@pytest.fixture
def make_client(tmp_path, drive, llm, embedder):
    base = drive.start()
    clients = []

    def make(**overrides):
        settings = Settings(_env_file=None, **{
            "data_dir": tmp_path / "data", "drive_folder_id": "root", "drive_api_base": base,
            "llm_base_url": llm.url, "llm_model": "test-model", "chunk_max_tokens": 120, "chunk_min_tokens": 50,
            "min_dense_score": 0.15, **overrides,
        })
        app = create_app(
            settings,
            lambda s: GoogleDriveConnector(s.drive_folder_id, requests.Session, s.drive_api_base, max_retries=2, backoff_s=0.01),
            embedder,
        )
        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()


def sync(client, **params):
    r = client.post("/sync-drive", params={"wait": "true", **params})
    assert r.status_code == 200, r.text
    return r.json()["report"]


def wait_for(client, job_id):
    for _ in range(200):
        job = client.get(f"/sync-drive/{job_id}").json()
        if job["status"] != "running":
            return job
        time.sleep(0.02)
    raise AssertionError("sync did not finish")
