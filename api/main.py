"""HTTP API. Start with:  uvicorn api.main:app"""
from __future__ import annotations

import asyncio
import logging
import secrets
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from config import Settings, get_settings
from connectors.base import AuthError, Connector, ConnectorError
from connectors.google_drive import GoogleDriveConnector
from embedding.embedder import Embedder
from rag.answer import AnswerService
from rag.llm import LLM
from rag.sync import SyncPipeline
from search.store import Store

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("api")


class Filters(BaseModel):
    file_name: str | None = Field(None, description="Part of the file name")
    folder: str | None = Field(None, description="Folder path, subfolders included")
    doc_id: str | None = None
    include_archived: bool = Field(False, description="Also search archived and superseded documents")


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000, examples=["What is our refund policy?"])
    filters: Filters = Filters()
    top_k: int | None = Field(None, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query is blank")
        return v.strip()


class Citation(BaseModel):
    file_name: str
    doc_id: str
    folder: str
    section: str | None
    page: int | None
    state: str
    similarity: float
    link: str | None
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    citations: list[Citation]
    mode: Literal["llm", "extractive", "not_found"]
    warning: str | None
    cached: bool


class SyncJob(BaseModel):
    job_id: str
    status: Literal["running", "done", "failed"]
    step: str
    started_at: str
    finished_at: str | None = None
    report: dict | None = None
    error: str | None = None


def create_app(
    settings: Settings | None = None,
    connector_factory: Callable[[Settings], Connector] = GoogleDriveConnector.from_settings,
    embedder: Embedder | None = None,
) -> FastAPI:
    s = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = Store(s.db_path)
        app.state.embedder = embedder or Embedder(s.embedding_model, s.embedding_batch_size)
        app.state.llm = LLM(s.llm_base_url, s.llm_model, s.llm_api_key, s.llm_timeout_s)
        app.state.answers = AnswerService(s, app.state.store, app.state.embedder, app.state.llm)
        app.state.pipeline = SyncPipeline(s, app.state.store, app.state.embedder)
        app.state.jobs = {}
        app.state.task = None
        yield
        if app.state.task and not app.state.task.done():
            app.state.task.cancel()

    def check_key(x_api_key: str = Header("")) -> None:
        if s.api_key and not secrets.compare_digest(x_api_key.encode(), s.api_key.encode()):
            raise HTTPException(401, "Missing or wrong X-API-Key header")

    app = FastAPI(title="Drive RAG", description="Ask questions about the documents in a Google Drive folder.", lifespan=lifespan)
    auth = [Depends(check_key)]

    async def run_sync(job: SyncJob, connector: Connector, full: bool) -> None:
        try:
            job.report = await app.state.pipeline.run(connector, full, lambda step: setattr(job, "step", step))
        except ConnectorError as e:
            job.error = str(e)
        except Exception as e:
            log.exception("Sync failed")
            job.error = f"{type(e).__name__}: {e}"
        # Swap in the new index first, so that "done" means "ready to answer".
        # After a failed sync this still drops files that were deleted from Drive.
        await asyncio.to_thread(app.state.answers.reload)
        job.status = "failed" if job.error else "done"
        job.step, job.finished_at = job.status, _now()

    @app.post("/sync-drive", status_code=202, response_model=SyncJob, dependencies=auth)
    async def sync_drive(
        response: Response,
        wait: bool = Query(False, description="Answer only when the sync is done"),
        full: bool = Query(False, description="Process every file again, changed or not"),
    ):
        """Starts a sync in the background. If one is running, returns that one."""
        st = app.state
        if st.task is None or st.task.done():
            try:
                connector = await asyncio.to_thread(connector_factory, s)
            except AuthError as e:
                raise HTTPException(503, str(e)) from e
            except ConnectorError as e:
                raise HTTPException(400, str(e)) from e
            if st.task is None or st.task.done():  # another request may have won the race
                job = SyncJob(job_id=uuid.uuid4().hex[:12], status="running", step="starting", started_at=_now())
                st.jobs[job.job_id] = job
                for old in list(st.jobs)[:-20]:
                    del st.jobs[old]
                st.task = asyncio.create_task(run_sync(job, connector, full))
        job = list(st.jobs.values())[-1]
        if wait:
            await asyncio.shield(st.task)
            response.status_code = 200 if job.status == "done" else 502
        return job

    @app.get("/sync-drive/{job_id}", response_model=SyncJob, dependencies=auth)
    async def sync_status(job_id: str):
        if job_id not in app.state.jobs:
            raise HTTPException(404, "Unknown job")
        return app.state.jobs[job_id]

    @app.post("/ask", response_model=AskResponse, dependencies=auth)
    def ask(body: AskRequest):
        """Answers from the synced documents only, and names the files used."""
        return app.state.answers.ask(body.query, body.filters.model_dump(), body.top_k)

    @app.get("/documents", dependencies=auth)
    def documents():
        """Every synced file, with its state and why it was skipped, if it was."""
        hidden = {"fingerprint", "text_hash"}
        return [{k: v for k, v in d.items() if k not in hidden} for d in app.state.store.documents().values()]

    @app.get("/health")
    def health():
        llm_ok, llm_note = app.state.llm.available()
        return {
            "status": "ok", "chunks": len(app.state.answers.index.chunks),
            "last_sync": app.state.store.get_meta("last_sync"),
            "llm": {"model": s.llm_model, "ok": llm_ok, "note": llm_note},
        }

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    return app


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


app = create_app()
