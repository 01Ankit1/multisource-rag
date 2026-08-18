# Decision log

Each entry is a decision, the alternatives, and why they lost.

---

## ADR-1 — Hand-written loaders instead of LangChain's stock ones

**Decision.** Read each format with a purpose-built function that records where text
physically came from: PDF page number, CSV row number, DOCX paragraph and table counts.

**Alternative.** `PyPDFLoader`, `CSVLoader`, `UnstructuredWordDocumentLoader`. Less code, and
they work.

**Why it lost.** A citation is only worth having if a person can go and check it. "This came
from report.pdf" sends them to a 90-page file. The stock loaders generally flatten a document
to text and drop the page number and the row index, and once that information is gone at load
time no amount of care downstream recovers it. The cost is about a hundred lines of file
handling; the benefit is that an answer can be audited.

**Kept from LangChain.** The `Document` schema, the recursive splitter, and the chain
plumbing — the parts whose abstractions actually earn their place.

---

## ADR-2 — CSV rows are individual documents, rendered as labelled fields

**Decision.** One `Document` per row, with content rendered as `column: value` lines.

**Alternatives.**

- *Whole file as one document.* One vector then represents the average of everything in the
  spreadsheet and matches nothing specifically. It also makes the only possible citation
  "somewhere in revenue.csv".
- *Raw comma-separated text per row.* The embedding model reads text, and `revenue: 41000`
  carries meaning that `,41000,` does not.

**Cost accepted.** Repeating the header in every row costs tokens. It buys retrieval that
works on questions phrased in the column's own words, which is how people ask them.

---

## ADR-3 — Deterministic chunk ids derived from content and location

**Decision.** `chunk_id = sha256(source|page|row|chunk_index|text)[:32]`, used as the Chroma
id, so writes are upserts.

**Alternative.** Let Chroma assign a UUID per insert.

**Why it lost.** Ingestion is the operation people re-run — after adding a file, after a
crash, from a cron job. With random ids, every re-run duplicates the corpus, and duplicates
do active harm rather than just wasting space: three copies of one passage fill a top-5 result
set that should have held five distinct sources.

**Why location is in the hash and not just content.** The same sentence in two files is two
legitimately different citations. Hashing content alone would collapse them and silently hide
one source from every result.

**Ordering that matters.** The existence check runs *before* the write, batch by batch, so an
unchanged corpus costs one indexed lookup per batch rather than a full re-embed.

---

## ADR-4 — A cosine distance ceiling in addition to top-k

**Decision.** Retrieval takes both `top_k` and `max_distance`, and may return fewer results
than *k*, including zero.

**Alternative.** `top_k` alone, which is the default in most examples.

**Why it lost.** A fixed *k* with no threshold always returns *k* passages — including for a
question the corpus cannot answer. Those passages are then handed to a generator, which will
use them, because that is what it was asked to do. This is the single most common way a RAG
system produces a confident answer assembled from nothing relevant.

**Why a ceiling and not a similarity floor.** Chroma returns distance, where lower is closer.
Expressing the parameter in the units the store actually returns removes an inversion that is
easy to get backwards. Similarity is reported alongside for readability.

**Why cosine is set explicitly.** Chroma's default is squared L2. For normalised embeddings
the two rank identically, but only cosine distance has a stable interpretable range — which is
what lets one threshold value mean the same thing across corpora instead of needing retuning
per dataset.

---

## ADR-5 — Metadata filters applied in the store, not after retrieval

**Decision.** Format and filename filters are pushed into Chroma's `where` clause.

**Alternative.** Retrieve top-k, then filter the list in Python.

**Why it lost.** Post-filtering changes *how many* results you get rather than *which* ones.
Ask for 5, filter to PDFs, and you may be left with one — and the caller has no way to tell
that from "only one PDF was relevant". Filtering in the index means top-k is taken from the
matching subset, so `k` keeps meaning what it says.

---

## ADR-6 — ONNX embeddings via fastembed, not sentence-transformers

**Decision.** `fastembed` running `BAAI/bge-small-en-v1.5` through onnxruntime.

**Alternative.** `sentence-transformers`, which is the default choice and has a larger
ecosystem.

**Why it lost.** It depends on PyTorch: roughly 2.5GB of wheels, taking the container image
from about 400MB to about 3GB, for a 130MB model. Throughput on CPU is comparable. The image
size also has a second-order effect that matters more than it sounds — a slow CI build is a CI
build people start skipping.

**Why bge-small over all-MiniLM-L6-v2.** Same size class, same 384 dimensions, consistently
equal or better on retrieval benchmarks.

---

## ADR-7 — Answer generation is optional

**Decision.** With no API key the system returns the retrieved passages with citations,
labelled as extractive. It does not fail, and it does not degrade to a keyword search.

**Alternative.** Require a key and fail without one.

**Why it lost.** Three reasons, and the third is the one that mattered. It makes the project
runnable by anyone who clones it. It makes CI run the entire pipeline with no secrets. And the
retrieved passages plus citations are the part a user has to verify anyway — the generated
prose is a convenience layer over them, not the substance.

**What the fallback deliberately does not do.** Paraphrase, or stitch passages into something
that reads like a synthesised answer. Text assembled by concatenation but presented as
reasoning is worse than showing the source, because it looks authoritative without being
reasoned.

---

## ADR-8 — Nothing is sent to the model when nothing passes the threshold

**Decision.** Zero retrieved passages short-circuits to "no documents matched", without an
LLM call.

**Why.** An empty context is an invitation for the model to answer from its training data,
which is exactly the failure a retrieval system exists to prevent — and it would be
indistinguishable, in the response, from a grounded answer. It also saves a pointless API
call.

---

## ADR-9 — Embedded Chroma for development, a Chroma server for deployment

**Decision.** One configuration value switches modes, and no code above `store.py` knows
which is in use.

**Why both.** Embedded has no process to start and no port to wait on, so tests get a fresh
isolated store per test in a temporary directory. A server makes the API stateless, so
replicas share one index instead of each building a private copy.

**Cost accepted.** Two code paths in one module, and the embedded path is not safe for
concurrent writers from separate processes. Documented rather than papered over.

---

## ADR-10 — A deterministic stand-in embedding for most tests

**Decision.** Tests use a bag-of-words hash embedding. One separate file exercises the real
ONNX model.

**Alternative.** The real model everywhere.

**Why it lost.** A test asserting "a ceiling of 0.3 excludes this passage" needs predictable
distances. Hard-coding expectations against a real transformer's output means the test breaks
on a model upgrade for reasons that have nothing to do with the code under test. The suite runs
in under a second with no network as a direct consequence.

**Why the real model is still tested.** A suite built entirely on a fake embedding passes with
a completely broken model. `test_real_embeddings.py` checks vector width and one genuinely
semantic match — a question sharing no distinctive vocabulary with its target passage, which
keyword search would miss.

---

## ADR-11 — One unreadable file does not abort ingestion

**Decision.** Failures are collected per file and returned in a report; the run continues.

**Alternative.** Raise on the first failure.

**Why it lost.** A real corpus is a shared folder containing at least one password-protected
PDF or zero-byte placeholder. Aborting means nothing gets indexed at all, which is a worse
outcome than indexing 97 of 98 files and saying which one failed.

**A related case handled separately.** A file that reads cleanly but yields no text — a
scanned PDF — is not a failure, but it is reported anyway. Silently indexing nothing from a
document the user expected to be searchable is the most confusing outcome this pipeline can
produce.

---

## ADR-12 — Latency measured with one query in flight

**Decision.** The benchmark measures ingestion throughput under saturation and retrieval
latency with a single query at a time.

**Why.** They are different properties. Throughput is a batch property and should saturate the
machine. Latency is what a user waits, and firing hundreds of concurrent queries would measure
queueing delay behind the load generator's own backlog rather than the time the system takes to
answer — reporting a number that says more about the harness than the system.

**Corpus design.** The synthetic documents vary in vocabulary rather than repeating one
sentence. A corpus of near-identical documents collapses to near-identical vectors, and search
over it is unrealistically easy because the index does no discriminating work.
