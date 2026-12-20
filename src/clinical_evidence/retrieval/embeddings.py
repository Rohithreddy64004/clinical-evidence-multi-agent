"""ONNX-backed text embeddings for synthetic evidence retrieval."""

from collections.abc import Iterable, Sequence
from importlib.metadata import PackageNotFoundError, version
from typing import Protocol

import numpy as np

from clinical_evidence.exceptions import RetrievalError

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


class EmbeddingProvider(Protocol):
    """Interface for document/query embeddings and persisted-index identity."""

    provider_name: str
    model_name: str
    provider_version: str
    dimension: int

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return normalized document embeddings."""

    def encode_query(self, text: str) -> np.ndarray:
        """Return one normalized query embedding."""


class FastEmbedEmbeddingProvider:
    """FastEmbed text embeddings using the ONNX Runtime CPU provider."""

    provider_name = "fastembed"

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        if not model_name.strip():
            raise RetrievalError("FastEmbed model name cannot be empty")
        try:
            from fastembed import TextEmbedding
        except ModuleNotFoundError as error:
            if error.name != "fastembed":
                raise RetrievalError(
                    "FastEmbed runtime dependencies could not be imported "
                    f"({type(error).__name__})"
                ) from error
            raise RetrievalError(
                "FastEmbed is not installed; install the project dependencies"
            ) from error
        except ImportError as error:
            raise RetrievalError(
                "FastEmbed runtime dependencies could not be imported "
                f"({type(error).__name__})"
            ) from error

        self.model_name = model_name
        try:
            supported_models = TextEmbedding.list_supported_models()
            model_info = next(
                item for item in supported_models
                if item.get("model") == model_name
            )
            self.dimension = int(model_info["dim"])
            self.provider_version = version("fastembed")
        except (StopIteration, KeyError, TypeError, ValueError, PackageNotFoundError) as error:
            raise RetrievalError(
                f"FastEmbed model metadata is unavailable for {model_name}"
            ) from error
        if self.dimension < 1:
            raise RetrievalError(
                f"FastEmbed model {model_name} has an invalid vector dimension"
            )

        try:
            self.model = TextEmbedding(
                model_name=model_name,
                providers=["CPUExecutionProvider"],
            )
        except Exception as error:
            raise RetrievalError(
                f"FastEmbed could not initialize {model_name} "
                f"({type(error).__name__})"
            ) from error

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode documents with FastEmbed's passage preprocessing."""

        cleaned = self._clean_texts(texts)
        if not cleaned:
            return np.empty((0, self.dimension), dtype=np.float32)
        try:
            embeddings = self.model.passage_embed(cleaned)
            return self._normalize(embeddings, len(cleaned), "document")
        except RetrievalError:
            raise
        except Exception as error:
            raise RetrievalError(
                f"FastEmbed document inference failed ({type(error).__name__})"
            ) from error

    def encode_query(self, text: str) -> np.ndarray:
        """Encode one query with FastEmbed's query preprocessing."""

        cleaned = self._clean_texts([text])
        try:
            embedding = self.model.query_embed(cleaned[0])
            return self._normalize(embedding, 1, "query")[0]
        except RetrievalError:
            raise
        except Exception as error:
            raise RetrievalError(
                f"FastEmbed query inference failed ({type(error).__name__})"
            ) from error

    @staticmethod
    def _clean_texts(texts: Sequence[str]) -> list[str]:
        cleaned: list[str] = []
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise RetrievalError("Embedding inputs must be non-empty text")
            cleaned.append(text.strip())
        return cleaned

    def _normalize(
        self,
        embeddings: Iterable[np.ndarray],
        expected_count: int,
        kind: str,
    ) -> np.ndarray:
        try:
            vectors = np.asarray(list(embeddings), dtype=np.float32)
        except (TypeError, ValueError) as error:
            raise RetrievalError(
                f"FastEmbed returned invalid {kind} vectors"
            ) from error
        if vectors.shape != (expected_count, self.dimension):
            raise RetrievalError(
                f"FastEmbed returned {kind} vectors with shape {vectors.shape}; "
                f"expected ({expected_count}, {self.dimension})"
            )
        if not np.isfinite(vectors).all():
            raise RetrievalError(f"FastEmbed returned non-finite {kind} vectors")

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise RetrievalError(f"FastEmbed returned zero-norm {kind} vectors")
        normalized = vectors / norms
        if not np.isfinite(normalized).all():
            raise RetrievalError(f"FastEmbed returned invalid normalized {kind} vectors")
        return normalized.astype(np.float32, copy=False)
