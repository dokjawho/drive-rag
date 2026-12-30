# Drive RAG

Ask questions about the documents in a Google Drive folder. The app syncs PDFs, Google Docs, Word and text files, indexes them, and answers from their content with the source files named.

```
POST /ask  {"query": "What is our refund policy?"}
        -> {"answer": "...", "sources": ["Refund_Policy.pdf"], "citations": [...], ...}
```

**[Watch the demo (2 minutes)](docs/demo.mp4)**: a sync with a real Drive folder, then all the sample questions. The same answers in text are in [docs/SAMPLE_QUERIES.md](docs/SAMPLE_QUERIES.md).

## Architecture

```mermaid
flowchart LR
  Drive[(Google Drive)] --> C[connectors/<br>list, download, export]
  C --> P[processing/<br>extract, OCR, chunk]
  P --> E[embedding/<br>MiniLM in batches]
  E --> S[(search/<br>SQLite, FAISS, BM25)]
  Q[POST /ask] --> R[rag/answer<br>retrieve, prompt, cite]
  S --> R
  R --> L[LLM]
  Y[POST /sync-drive] --> C
```

| Folder | Role |
| --- | --- |
| `connectors/` | Drive v3 REST client with paging and retries, and Google login |
| `processing/` | Text extraction, OCR, cleaning, chunking, version metadata |
| `embedding/` | SentenceTransformers `all-MiniLM-L6-v2` |
| `search/` | SQLite store and the hybrid index |
| `rag/` | Sync pipeline, document states, prompt and answers, LLM client |
| `api/` | FastAPI app and a small web page |

## Setup

You need Python 3.10+, a Google account and an LLM. The default LLM is a local [Ollama](https://ollama.com). Install Tesseract too if you have scanned PDFs (`brew install tesseract`).

**1. Google access.** In [Google Cloud](https://console.cloud.google.com), enable the *Google Drive API* in a project. Then pick one:

- **OAuth (your own Drive):** set up the OAuth consent screen, add your address as a test user, create an OAuth client of type *Desktop app*, and save its JSON as `secrets/credentials.json`.
- **Service account (servers):** create a service account, save its key as `secrets/service_account.json`, and share the Drive folder with its email address.

The app only asks for read access (`drive.readonly`). While the consent screen is in testing mode, Google ends the login after 7 days.

**2. Settings.** Copy `.env.example` to `.env` and set `DRIVE_FOLDER_ID`, the last part of the folder's URL.

**3. Run.**

```bash
./run.sh
```

It installs the requirements, gets the Ollama model, opens the Google login the first time, and serves http://127.0.0.1:8000. The API docs are at `/docs`.

By hand:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5-coder:7b
python -m connectors.google_auth
uvicorn api.main:app --port 8000
```

**Docker:** log in once with `python -m connectors.google_auth` (or use a service account), then `docker compose up --build`.

**Another LLM:** any OpenAI compatible API works. Set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`. `.env.example` lists the URLs for OpenAI, Groq and Gemini.

## API

| Call | What it does |
| --- | --- |
| `POST /sync-drive` | Starts a sync in the background and returns a job. `?wait=true` answers when it is done, `?full=true` processes every file again |
| `GET /sync-drive/{job_id}` | Progress, then a report of what was added, updated, renamed, deleted, skipped and why |
| `POST /ask` | Answers a question |
| `GET /documents` | Every synced file and its state |
| `GET /health` | Index size, last sync, and whether the LLM is ready |

```bash
curl -X POST "localhost:8000/sync-drive?wait=true"

curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{
  "query": "What is the hotel limit for grade G7 in a Tier 2 city?",
  "filters": {"folder": "Policies"}
}'
```

`filters` takes `folder`, `file_name`, `doc_id` and `include_archived`. In the reply, `mode` is `llm`, `not_found`, or `extractive` (the LLM was unavailable, so the closest passages are returned as they are).

## How it works

**Sync.** Each run lists the folder and compares it with the store. The MD5 checksum (or the edit time for Google Docs, which have no checksum) decides what is downloaded. A rename only updates the title. A file that is gone from Drive is removed with its text, vectors and stored copy. If the listing fails, nothing is deleted. Downloads and parsing run concurrently, and one bad file never stops the sync.

**Extraction.** PDFs keep their headings and tables, and running headers and footers are dropped. Pages without text go through OCR. Google Docs are exported as DOCX instead of plain text, because that keeps headings and tables.

**Chunking.** Chunks follow the document structure, up to 200 tokens, since MiniLM reads at most 256. Small neighbouring sections share a chunk, long ones are split at sentence ends with some overlap and their heading repeated. A table row is never cut, and each cell carries its column name (`Hotel (INR): 6400`), so a row makes sense on its own.

**Retrieval.** Vector search is good with paraphrases but weak on codes and table keys such as `SOP-SEC-014` or `G7, Tier 2`. BM25 is the opposite. The app runs both and merges them with reciprocal rank fusion. If nothing is similar enough and no code or most of the words match, it answers "not found" without calling the LLM. Passages far behind the best one are dropped, because filler misleads small models.

**Model choice.** I compared local models on the sample questions. `llama3.2:3b` is fast but mixed facts: it said interns may *carry forward* 6 leaves, when they *get* 6. It also skipped points in broad questions. `qwen2.5-coder:7b` got these right in about 5 seconds each, so it is the default.

**Versions and copies.** Only current documents answer questions. An older version of the same policy code is *superseded*, a version that is not effective yet is *upcoming*, a file with the same text is a *duplicate*, and anything in `Archive` is *archived*. `include_archived` searches all of them except duplicates.

**Safety.**
- Folders named in `EXCLUDED_FOLDERS` (default `Restricted`) are never downloaded. This is one setting for all users, not a permission per user.
- Text in a document that gives orders to an AI is removed from the prompt, and the prompt treats passages as data.
- Sources are the files the answer cites, not everything that was retrieved. A figure in the answer that is not in the passages adds a `warning`.
- Set `API_KEY` before exposing the server outside your machine.

**Caching.** Embeddings are cached by content, so a small edit only embeds the chunks that changed. Answers are cached until the next sync.

## Why FAISS and not OpenSearch

A Drive folder gives thousands of chunks, not millions. An exact FAISS index over SQLite answers in milliseconds and needs no extra server. SQLite holds the data and the index is rebuilt from it, so they cannot drift apart. With many users or a much larger corpus, OpenSearch would replace `search/index.py`, which is the only file that knows about FAISS and BM25.

## Tests and samples

```bash
pip install -r requirements-dev.txt
pytest
```

The tests run offline: the real connector talks over HTTP to a small fake Drive that serves `sample_data/`, the fictional Nimbus Retail files. They cover the edit, rename and delete steps of `sample_data/sync_changes/INSTRUCTIONS.txt`, and the locked, damaged, empty, scanned, restricted and hostile files.

To record the sample questions with real answers, start the server, sync, and run:

```bash
python -m scripts.run_samples   # writes docs/SAMPLE_QUERIES.md
```

## Limits

- Sheets, Slides, images and Drive shortcuts are skipped, with the reason in the sync report.
- Google exports Docs up to 10 MB.
- OCR expects English. Other languages need their Tesseract data and a small change in `processing/extract.py`.
- Each question stands alone. There is no chat history.
