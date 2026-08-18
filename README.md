# Multi-Source RAG Q&A

Retrieval-augmented question answering over mixed document formats, with citations that
point at a page or a row rather than just a filename.

Python 3.12 · LangChain · ChromaDB · FastAPI · ONNX embeddings · Docker

---

## What it does

Ask a question in English; get an answer built only from your documents, with every claim
traceable to the file, page or row it came from.

| | |
|---|---|
| **Formats** | PDF (per page), DOCX (paragraphs + tables), CSV (per row), TXT, Markdown |
| **Citations** | `report.pdf (page 42)`, `revenue.csv (row 118)` — specific enough to verify |
| **Idempotent ingestion** | Re-running over an unchanged corpus writes nothing |
| **Tunable retrieval** | `top_k` and a cosine-distance ceiling, per request |
| **Metadata filters** | Restrict a query to one format or one file, filtered in the index |
| **Works without an API key** | No key returns the retrieved passages and citations instead of a synthesised answer |
| **Two storage modes** | Embedded Chroma for dev and tests, Chroma server for deployment |

## Measured

`python bench/benchmark.py --documents 12000 --queries 300`

| | |
|---|---|
| Documents indexed | **12,000** |
| Retrieval p50 | **4.3 ms** |
| p95 / p99 | **5.2 ms** / **7.6 ms** |
| Max | **8.0 ms** |
| Ingestion throughput | **115 chunks/s** |

One machine, embedded Chroma, `BAAI/bge-small-en-v1.5` on onnxruntime (CPU), one query in
flight at a time. Latency covers query embedding plus vector search — it excludes LLM
generation, which is a network call to a third party and would dominate the measurement.

Measured with one query in flight deliberately: firing hundreds concurrently and reporting
percentiles would measure queueing behind the load generator's own backlog rather than the
time the system takes to answer.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

ragqa ingest data/sample          # read, chunk, embed, index
ragqa query "why did the checkout API fail in April?"
ragqa search "p99 latency budget" -k 3    # see scores, for tuning
```

Serve it:

```bash
uvicorn ragqa.api:app --reload --port 8080   # docs at /docs
```

Or the full stack, API against a standalone Chroma server:

```bash
docker compose up --build
```

## How it works

```
  files                  ingestion                        query
  ─────                  ─────────                        ─────
  .pdf  ─┐          ┌─ loaders ─────────┐            question
  .docx ─┤          │  page / row       │               │
  .csv  ─┼─ discover┤  provenance kept  │               ▼
  .txt  ─┤          │                   │         embed query
  .md   ─┘          ▼                   │               │
                 chunking               │               ▼
              800 chars / 120 overlap   │      ChromaDB (cosine)
              deterministic chunk_id    │       top-k + distance
                    │                   │        ceiling + filter
                    ▼                   │               │
              ONNX embeddings ──────────┘               ▼
              bge-small-en-v1.5                  cited passages
                    │                                   │
                    ▼                          ┌────────┴────────┐
               ChromaDB upsert                 │                 │
             (skip ids already present)   with API key      without
                                               │                 │
                                          LLM answer      extractive
                                          + citations     + citations
```

**Ingestion** discovers supported files, reads each one while keeping provenance (PDF page,
CSV row), splits on structural boundaries, embeds in batches, and upserts under a
deterministic id derived from content and location. Re-running skips ids already present, so
ingestion is safe to repeat — which matters because it is the operation people re-run.

**Query** embeds the question with the same model, searches by cosine distance, drops
anything past the distance ceiling, and returns passages with citations. If a key is
configured, those passages — and nothing else — are given to an LLM under a prompt that
requires it to decline when the context does not contain the answer.

## Decisions worth explaining

Full rationale in [docs/DECISIONS.md](docs/DECISIONS.md). The short version:

- **Hand-written loaders, not the stock ones.** A citation is only useful if a person can go
  and check it. The stock loaders generally flatten a document and drop the page number and
  the CSV row index, and once that is gone at load time nothing downstream can recover it.
- **CSV split per row.** Embedding a whole spreadsheet produces one vector representing the
  average of everything in it, which matches nothing specifically. A row is the natural unit
  of meaning in tabular data.
- **Deterministic chunk ids.** Re-ingestion would otherwise multiply the index, and duplicate
  chunks crowd genuinely different sources out of the top *k*.
- **A distance ceiling, not just top-k.** A fixed *k* always returns *k* passages, including
  for questions the corpus cannot answer — and a generator handed irrelevant context will use
  it. Returning nothing is a valid answer.
- **ONNX embeddings, not sentence-transformers.** The same models, without a 2.5GB PyTorch
  dependency that would take the image from 400MB to 3GB.
- **Generation is optional.** The system is useful and fully testable with no API key, which
  is why CI runs the whole pipeline with no secrets.

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness, plus whether anything is actually indexed |
| `GET` | `/stats` | Index size and the retrieval parameters in force |
| `POST` | `/query` | Answer a question; returns sources and `took_ms` |
| `GET` | `/search` | Retrieval only, as a GET so curl and a browser work |
| `POST` | `/ingest` | Ingest a file or directory; returns a full report |

```bash
curl -s localhost:8080/query -H 'content-type: application/json' -d '{
  "question": "what is the p99 latency budget for checkout?",
  "top_k": 3,
  "max_distance": 0.8
}' | jq
```

```jsonc
{
  "question": "what is the p99 latency budget for checkout?",
  "answer": "...",
  "generated": false,
  "sources": [
    {
      "citation": "engineering-handbook.md (chunk 2)",
      "score": 0.7331,
      "filetype": "md",
      "chunk_id": "0f3c…"
    }
  ],
  "source_count": 1,
  "took_ms": 6.41
}
```

## Configuration

Every setting is an environment variable prefixed `RAGQA_`, or a line in `.env`. See
[.env.example](.env.example). The two worth tuning first:

- `RAGQA_MAX_DISTANCE` (default `0.85`) — cosine distance ceiling. Lower is stricter. Too
  strict and a well-phrased question returns nothing, which users read as broken rather than
  as an honest "no match".
- `RAGQA_CHUNK_SIZE` (default `800`) — the single most consequential parameter. Larger chunks
  carry more context per result and match less precisely, because one vector is then being
  asked to represent several ideas.

## Tests

```bash
pytest                # 61 tests, under a second, no network
ruff check src tests bench
```

Most tests use a deterministic stand-in for the embedding model, so assertions about
distances and thresholds are exact and do not break on a model upgrade for reasons unrelated
to the code. `tests/test_real_embeddings.py` exercises the actual ONNX model, including a
case where the question and the target passage share no distinctive vocabulary — which a
keyword search would miss and an embedding model should not.

## Known limitations

Stated because they are real, not because they are unlikely to come up:

- **Editing a file leaves its old chunks behind.** New content is indexed under new ids, but
  nothing deletes the superseded ones. A delete-by-`file_hash` pass before re-ingesting a
  changed file is the fix.
- **No OCR.** A scanned PDF extracts no text. Ingestion reports it as "no extractable text"
  rather than silently indexing nothing.
- **No reranking.** A cross-encoder over the top 20 would measurably improve precision at
  *k*=5; embedding similarity alone is the floor, not the ceiling.
- **Single-tenant.** No per-user access control on documents. Every query can reach every
  indexed chunk.
- **No hybrid search.** Exact identifiers — an order number, an error code — are the known
  weak spot of pure vector search. BM25 alongside, with the results fused, is the standard
  remedy.
