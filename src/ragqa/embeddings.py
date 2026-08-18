"""Embeddings, via ONNX rather than PyTorch.

fastembed runs the same transformer models through onnxruntime. The reason to prefer it
here is not speed - the two are comparable on CPU for a model this size - but weight:
sentence-transformers depends on PyTorch, which is roughly 2.5GB of wheels and turns a
400MB container image into a 3GB one. For a 130MB embedding model that is a poor trade,
and it makes CI slow enough that people start skipping it.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from .config import Settings, get_settings


class FastEmbedEmbeddings(Embeddings):
    """LangChain Embeddings backed by fastembed.

    The model is loaded lazily on first use rather than in the constructor, because
    importing this module happens during API startup and during test collection, and
    neither should pay a model download it may not need. Once loaded it is reused for the
    process lifetime - reloading per call would dominate the runtime completely.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self._settings.embedding_model)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of chunks.

        Batched because per-item calls waste most of the available throughput: the ONNX
        session has fixed per-call overhead, and a batch amortises it across the whole
        group. This is the difference between an ingestion that takes seconds and one
        that takes minutes.
        """
        if not texts:
            return []
        vectors = self.model.embed(texts, batch_size=self._settings.embedding_batch_size)
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query.

        Uses the same model as documents, which is not optional: two different models
        produce vectors in unrelated spaces, and cosine distance between them is
        meaningless rather than merely inaccurate.
        """
        return next(iter(self.model.embed([text]))).tolist()


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    return FastEmbedEmbeddings(settings)
