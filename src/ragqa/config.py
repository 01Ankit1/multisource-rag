"""Configuration, resolved from environment variables with sensible defaults.

Every knob that changes retrieval behaviour lives here rather than being scattered
through call sites, because the two questions asked of a RAG system in practice are
"why did it return that?" and "what happens if I change k?" - and both are much easier
to answer when the answer is one file.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAGQA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---------------------------------------------------------------- storage
    data_dir: Path = Field(
        default=Path("./data/sample"),
        description="Directory scanned for documents during ingestion.",
    )
    persist_dir: Path = Field(
        default=Path("./.chroma"),
        description="Where the embedded Chroma store keeps its files.",
    )
    collection: str = Field(default="documents")

    # Set to run against a Chroma server instead of the embedded store. The embedded
    # client is right for development and tests - no process to start, no port to wait
    # on - while a server is right for Compose, where the API is stateless and several
    # replicas share one index.
    chroma_host: str | None = Field(default=None)
    chroma_port: int = Field(default=8000)

    # ---------------------------------------------------------------- chunking
    # 800 characters with 120 of overlap. Small enough that a retrieved chunk is mostly
    # signal rather than surrounding text, large enough to keep a paragraph's argument
    # intact. The overlap exists so a sentence spanning a boundary is still findable
    # from either side; without it, the single most relevant sentence in a document can
    # be the one that is split in half and therefore matches nothing well.
    chunk_size: int = Field(default=800, ge=100, le=8000)
    chunk_overlap: int = Field(default=120, ge=0, le=2000)

    # ---------------------------------------------------------------- embedding
    # BAAI/bge-small-en-v1.5 via ONNX: 384 dimensions, ~130MB, and consistently at or
    # above all-MiniLM-L6-v2 on retrieval benchmarks at a similar size.
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_batch_size: int = Field(default=64, ge=1, le=512)

    # ---------------------------------------------------------------- retrieval
    top_k: int = Field(default=5, ge=1, le=100)

    # Cosine distance ceiling, not a similarity floor. Chroma returns distance, where
    # lower is closer, so this is "discard anything further away than this". Tuned
    # loosely on purpose: too strict and a correctly-worded question returns nothing,
    # which users read as the system being broken rather than as an honest "no match".
    max_distance: float = Field(default=0.85, ge=0.0, le=2.0)

    # ---------------------------------------------------------------- generation
    openai_api_key: str | None = Field(default=None)
    llm_model: str = Field(default="gpt-4o-mini")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    @property
    def generation_enabled(self) -> bool:
        """True when an answer can be synthesised rather than extracted.

        The system is deliberately useful without this: with no key it returns the
        retrieved passages and their citations, which is the part a user has to trust
        anyway. That keeps the whole pipeline runnable and CI-testable with no secrets.
        """
        return bool(self.openai_api_key)


_settings: Settings | None = None


def get_settings() -> Settings:
    """Process-wide settings, loaded once."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Drop the cached settings. Used by tests that need a different configuration."""
    global _settings
    _settings = None
