"""Answering a question from retrieved passages.

Two modes, and the fallback is a design decision rather than a placeholder.

With an API key the retrieved passages are given to an LLM under a prompt that forbids
using anything else. Without one, the passages are returned as an extractive answer with
their citations. The second mode is genuinely useful - the citations are the part a user
has to verify anyway - and it means the entire pipeline runs, and is tested in CI, with
no secrets and no network.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import Settings, get_settings
from .retrieval import RetrievedChunk, retrieve

# Instructions ordered by how they actually fail in practice. Grounding first, because a
# model that ignores one rule ignores the last one; the explicit "say you don't know"
# escape hatch second, because without it a model asked an unanswerable question will
# invent rather than decline.
PROMPT_TEMPLATE = """Answer the question using only the numbered context below.

Rules:
1. Use only facts stated in the context. Do not add anything you know independently.
2. If the context does not contain the answer, reply exactly:
   "The provided documents do not answer this question."
3. Cite the sources you used by their numbers, like [1] or [2][3].
4. Be concise and specific. Quote figures and names exactly as they appear.

Context:
{context}

Question: {question}

Answer:"""


@dataclass
class Answer:
    """An answer, its sources, and how it was produced."""

    question: str
    answer: str
    sources: list[RetrievedChunk]
    generated: bool          # True if an LLM wrote it, False if extracted
    model: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "generated": self.generated,
            "model": self.model,
            "sources": [source.as_dict() for source in self.sources],
            "source_count": len(self.sources),
        }


def _format_context(chunks: list[RetrievedChunk]) -> str:
    """Number the passages so the model has something concrete to cite."""
    return "\n\n".join(
        f"[{index}] ({chunk.citation})\n{chunk.text}"
        for index, chunk in enumerate(chunks, start=1)
    )


def _extractive_answer(chunks: list[RetrievedChunk]) -> str:
    """The no-LLM answer: the best passages, labelled and attributed.

    Deliberately does not paraphrase or stitch the passages together. Anything that reads
    like a synthesised answer but was assembled by string concatenation is worse than
    showing the source text, because it looks authoritative without being reasoned.
    """
    lines = ["Answer generation is disabled, so here are the most relevant passages:", ""]
    for index, chunk in enumerate(chunks, start=1):
        lines.append(f"[{index}] {chunk.citation} — similarity {chunk.score:.2f}")
        lines.append(chunk.text.strip())
        lines.append("")
    return "\n".join(lines).strip()


def answer_question(
    question: str,
    top_k: int | None = None,
    max_distance: float | None = None,
    filetype: str | None = None,
    filename: str | None = None,
    settings: Settings | None = None,
    store=None,
) -> Answer:
    """Retrieve, then answer."""
    settings = settings or get_settings()

    chunks = retrieve(
        question,
        top_k=top_k,
        max_distance=max_distance,
        filetype=filetype,
        filename=filename,
        settings=settings,
        store=store,
    )

    if not chunks:
        # Answered without consulting a model at all. Nothing passed the relevance
        # threshold, so there is no context to reason over, and sending an empty context
        # to an LLM is an invitation for it to answer from its own training data - which
        # is exactly the failure a retrieval system exists to prevent.
        return Answer(
            question=question,
            answer="No documents matched this question closely enough to answer it.",
            sources=[],
            generated=False,
        )

    if not settings.generation_enabled:
        return Answer(
            question=question,
            answer=_extractive_answer(chunks),
            sources=chunks,
            generated=False,
        )

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        api_key=settings.openai_api_key,
    )
    prompt = PROMPT_TEMPLATE.format(
        context=_format_context(chunks),
        question=question,
    )
    response = llm.invoke(prompt)

    return Answer(
        question=question,
        answer=response.content.strip(),
        sources=chunks,
        generated=True,
        model=settings.llm_model,
    )
