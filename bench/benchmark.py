"""Measures ingestion throughput and retrieval latency on a corpus of 10,000+ documents.

    python bench/benchmark.py --documents 12000 --queries 300

Two things are measured separately, because they answer different questions.

*Ingestion throughput* is a batch property: how long does indexing a corpus take. It is
dominated by embedding, and it is fine for it to saturate the machine.

*Retrieval latency* is an interactive property: how long a user waits. It is measured with
one query in flight at a time, which is the honest way to report latency - firing hundreds
of concurrent queries and reporting the percentiles would measure queueing delay behind the
load generator's own backlog rather than the time the system takes to answer.

The synthetic corpus is deliberately varied rather than one sentence repeated. A corpus of
identical documents collapses to nearly identical vectors, and search over it is unrealistically
easy: every result is equally close, so the index does no discriminating work.
"""

from __future__ import annotations

import argparse
import random
import shutil
import statistics
import tempfile
import time
from pathlib import Path

from langchain_core.documents import Document

from ragqa.config import Settings
from ragqa.embeddings import get_embeddings
from ragqa.ingest import ingest_documents
from ragqa.retrieval import retrieve
from ragqa.store import build_store, collection_size

REGIONS = ["North", "South", "East", "West", "Central"]
PRODUCTS = ["Payments", "Subscriptions", "Lending", "Insurance", "Wallet", "Checkout"]
TEAMS = ["platform", "payments-core", "risk", "merchant-onboarding", "data-platform"]
SUBJECTS = [
    "connection pool exhaustion during a downstream slowdown",
    "a deployment freeze exception approved by the on-call lead",
    "p99 latency regression traced to an index change",
    "circuit breaker thresholds tuned after repeated timeouts",
    "error budget burn rate exceeding half the monthly allowance",
    "a rollback completed within the ten minute decision target",
    "cache invalidation lag causing stale merchant configuration",
    "retry storm amplified by a fixed backoff interval",
]


def synthetic_documents(count: int, seed: int = 7) -> list[Document]:
    """Build a corpus with enough lexical variety to make retrieval non-trivial."""
    rng = random.Random(seed)
    documents: list[Document] = []

    for index in range(count):
        region = rng.choice(REGIONS)
        product = rng.choice(PRODUCTS)
        team = rng.choice(TEAMS)
        subject = rng.choice(SUBJECTS)
        quarter = f"Q{rng.randint(1, 4)} FY{rng.randint(23, 26)}"
        revenue = round(rng.uniform(50, 900), 1)
        latency = rng.randint(80, 1200)

        text = (
            f"Report {index}: the {team} team reviewed {product} in the {region} region "
            f"for {quarter}. Revenue was {revenue} lakh and the observed p99 latency was "
            f"{latency} milliseconds. The review discussed {subject}. "
            f"Follow-up actions were assigned to the {team} team."
        )
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": f"/synthetic/report-{index}.txt",
                    "filename": f"report-{index}.txt",
                    "filetype": "txt",
                    "region": region,
                    "product": product,
                },
            )
        )
    return documents


def query_set(count: int, seed: int = 11) -> list[str]:
    """Queries phrased the way a person would ask, not copied from the corpus."""
    rng = random.Random(seed)
    templates = [
        "how did {product} perform in the {region} region",
        "which team handled {subject}",
        "what was the p99 latency for {product}",
        "revenue for {product} in {quarter}",
        "was there an incident involving {subject}",
        "who owns follow-up actions for {product}",
    ]
    queries = []
    for _ in range(count):
        template = rng.choice(templates)
        queries.append(
            template.format(
                product=rng.choice(PRODUCTS).lower(),
                region=rng.choice(REGIONS).lower(),
                subject=rng.choice(SUBJECTS),
                quarter=f"Q{rng.randint(1, 4)} FY{rng.randint(23, 26)}",
            )
        )
    return queries


def percentile(sorted_values: list[float], point: int) -> float:
    """Nearest-rank percentile. Simple and unambiguous, which matters more here than
    matching any particular vendor's interpolation."""
    if not sorted_values:
        return float("nan")
    index = max(0, min(len(sorted_values) - 1, int(len(sorted_values) * point / 100) - 1))
    return sorted_values[index]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=int, default=12_000)
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--keep", action="store_true", help="Keep the temporary index.")
    args = parser.parse_args()

    workdir = Path(tempfile.mkdtemp(prefix="ragqa-bench-"))
    settings = Settings(
        persist_dir=workdir / "chroma",
        collection="benchmark",
        top_k=args.top_k,
        # Permissive on purpose: this measures search speed, and a strict threshold that
        # discards most results would make the numbers look better by doing less work.
        max_distance=2.0,
    )

    print(f"Building a {args.documents:,} document corpus ...")
    documents = synthetic_documents(args.documents)

    store = build_store(settings=settings, embeddings=get_embeddings(settings))

    print("Embedding and indexing (this is the slow part) ...")
    started = time.perf_counter()
    report = ingest_documents(documents, settings=settings, store=store, batch_size=512)
    ingest_seconds = time.perf_counter() - started
    indexed = collection_size(store)

    print(f"Indexed {indexed:,} chunks in {ingest_seconds:.1f}s")

    queries = query_set(args.queries)

    # Warm up so the first measured query does not pay the model load and the first HNSW
    # page-in, which would land entirely in the tail and misrepresent it.
    for warmup in queries[:10]:
        retrieve(warmup, settings=settings, store=store)

    print(f"Running {len(queries):,} queries, one at a time ...")
    latencies: list[float] = []
    result_counts: list[int] = []
    for question in queries:
        started = time.perf_counter()
        chunks = retrieve(question, settings=settings, store=store)
        latencies.append((time.perf_counter() - started) * 1000)
        result_counts.append(len(chunks))

    latencies.sort()

    print(f"""
================================================================
 Multi-Source RAG benchmark
================================================================
 Corpus
   Documents indexed          : {indexed:,}
   Chunks written             : {report.chunks_written:,}
   Ingestion wall clock       : {ingest_seconds:.1f} s
   Ingestion throughput       : {indexed / ingest_seconds:,.0f} chunks/s
----------------------------------------------------------------
 Retrieval latency (query embedding + vector search, top-{args.top_k})
   Queries                    : {len(latencies):,}
   p50                        : {percentile(latencies, 50):.1f} ms
   p95                        : {percentile(latencies, 95):.1f} ms
   p99                        : {percentile(latencies, 99):.1f} ms
   max                        : {latencies[-1]:.1f} ms
   mean                       : {statistics.mean(latencies):.1f} ms
   Mean results per query     : {statistics.mean(result_counts):.1f}
----------------------------------------------------------------
 Measured one query at a time on a single machine, embedded Chroma,
 {settings.embedding_model} on onnxruntime (CPU). Latency excludes LLM
 generation, which is a network call to a third party and would
 dominate the measurement.
================================================================
""")

    if not args.keep:
        shutil.rmtree(workdir, ignore_errors=True)
    else:
        print(f"Index kept at {workdir}")


if __name__ == "__main__":
    main()
