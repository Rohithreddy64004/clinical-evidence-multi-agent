"""Persistent FAISS or NumPy vector store for synthetic evidence."""

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    import faiss
except (ImportError, OSError):
    faiss = None

from clinical_evidence.exceptions import RetrievalError
from clinical_evidence.models import EvidenceRecord
from clinical_evidence.retrieval.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingProvider,
    FastEmbedEmbeddingProvider,
)

_METADATA_FILENAME = "synthetic_index_metadata.json"
_INDEX_FORMAT_VERSION = 1


class SyntheticVectorStore:
    """A persistent vector index containing synthetic records only."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        similarity_threshold: float = 0.35,
    ) -> None:
        if not math.isfinite(similarity_threshold) or not -1 <= similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be between -1 and 1")
        self.embedding_provider = embedding_provider or FastEmbedEmbeddingProvider(
            DEFAULT_EMBEDDING_MODEL
        )
        self.similarity_threshold = similarity_threshold
        self._index = None
        self._fallback_embeddings: np.ndarray | None = None
        self._embedding_dimension: int | None = None
        self._backend: str | None = None
        self._records: list[EvidenceRecord] = []

    def build(self, records: list[EvidenceRecord]) -> None:
        if not records:
            raise RetrievalError("Cannot build a synthetic vector store without records")
        if any(record.source_type.value != "synthetic" for record in records):
            raise RetrievalError("SyntheticVectorStore accepts synthetic evidence only")

        try:
            embeddings = np.asarray(
                self.embedding_provider.encode(
                    [record.abstract or "" for record in records]
                ),
                dtype=np.float32,
            )
        except (TypeError, ValueError) as error:
            raise RetrievalError("Embedding provider returned invalid vectors") from error
        if (
            embeddings.ndim != 2
            or embeddings.shape[0] != len(records)
            or embeddings.shape[1] < 1
        ):
            raise RetrievalError("Embedding provider returned an invalid shape")
        if not np.isfinite(embeddings).all():
            raise RetrievalError("Embedding provider returned non-finite vectors")
        declared_dimension = getattr(self.embedding_provider, "dimension", None)
        if declared_dimension is not None and embeddings.shape[1] != declared_dimension:
            raise RetrievalError("Embedding vectors do not match the provider dimension")

        backend = "faiss" if faiss is not None else "numpy"
        index = None
        fallback_embeddings = None
        if backend == "faiss":
            index = faiss.IndexFlatIP(embeddings.shape[1])
            index.add(embeddings)
        else:
            fallback_embeddings = embeddings

        self._index = index
        self._fallback_embeddings = fallback_embeddings
        self._embedding_dimension = embeddings.shape[1]
        self._backend = backend
        self._records = list(records)

    def save(self, directory: str | Path) -> None:
        if self._backend is None or self._embedding_dimension is None:
            raise RetrievalError("Cannot save an empty vector store")

        output_dir = Path(directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        faiss_path = output_dir / "synthetic.index.faiss"
        numpy_path = output_dir / "synthetic_embeddings.npy"
        if self._backend == "faiss":
            if faiss is None:
                raise RetrievalError("FAISS is unavailable for this index")
            faiss.write_index(self._index, str(faiss_path))
            if numpy_path.exists():
                numpy_path.unlink()
        else:
            np.save(numpy_path, self._fallback_embeddings, allow_pickle=False)
            if faiss_path.exists():
                faiss_path.unlink()

        (output_dir / "synthetic_records.json").write_text(
            json.dumps([record.model_dump(mode="json") for record in self._records]),
            encoding="utf-8",
        )
        metadata = self._metadata()
        metadata["index_backend"] = self._backend
        metadata["records_sha256"] = self._records_fingerprint(self._records)
        (output_dir / _METADATA_FILENAME).write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        directory: str | Path,
        embedding_provider: EmbeddingProvider | None = None,
        similarity_threshold: float = 0.35,
    ) -> "SyntheticVectorStore":
        root = Path(directory)
        metadata_path = root / _METADATA_FILENAME
        records_path = root / "synthetic_records.json"
        if not metadata_path.is_file():
            raise RetrievalError(
                "Persisted synthetic index has no embedding metadata; "
                "rebuild explicitly from the original dataset"
            )
        if not records_path.is_file():
            raise RetrievalError(
                "Synthetic vector index or metadata is missing; rebuild explicitly"
            )

        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RetrievalError(
                "Persisted synthetic index metadata is invalid; rebuild explicitly"
            ) from error

        store = cls(
            embedding_provider=embedding_provider,
            similarity_threshold=similarity_threshold,
        )
        current_metadata = store._metadata()
        for field in (
            "index_format_version",
            "provider",
            "model_name",
            "dimensions",
            "provider_version",
        ):
            if metadata.get(field) != current_metadata[field]:
                raise RetrievalError(
                    "Persisted synthetic index is incompatible with the configured "
                    "embedding provider; rebuild explicitly from the original dataset"
                )

        try:
            raw_records = json.loads(records_path.read_text(encoding="utf-8"))
            records = [EvidenceRecord.model_validate(raw) for raw in raw_records]
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            raise RetrievalError(
                "Persisted synthetic records are invalid; rebuild explicitly"
            ) from error
        if any(record.source_type.value != "synthetic" for record in records):
            raise RetrievalError(
                "Persisted synthetic index contains non-synthetic evidence"
            )
        if metadata.get("records_sha256") != cls._records_fingerprint(records):
            raise RetrievalError(
                "Persisted index records do not match its embedding metadata; "
                "rebuild explicitly from the original dataset"
            )

        backend = metadata.get("index_backend")
        if backend == "faiss":
            if faiss is None:
                raise RetrievalError(
                    "This persisted index requires FAISS; install faiss-cpu or rebuild"
                )
            index_path = root / "synthetic.index.faiss"
            if not index_path.is_file():
                raise RetrievalError("Persisted FAISS index is missing; rebuild explicitly")
            try:
                index = faiss.read_index(str(index_path))
            except Exception as error:
                raise RetrievalError(
                    "Persisted FAISS index could not be loaded; rebuild explicitly"
                ) from error
            if index.d != metadata["dimensions"] or index.ntotal != len(records):
                raise RetrievalError(
                    "Persisted FAISS index dimensions or record count are incompatible; "
                    "rebuild explicitly"
                )
            store._index = index
        elif backend == "numpy":
            numpy_path = root / "synthetic_embeddings.npy"
            if not numpy_path.is_file():
                raise RetrievalError(
                    "Persisted NumPy index is missing; rebuild explicitly"
                )
            try:
                embeddings = np.load(numpy_path, allow_pickle=False)
            except (OSError, ValueError) as error:
                raise RetrievalError(
                    "Persisted NumPy index could not be loaded; rebuild explicitly"
                ) from error
            if (
                embeddings.shape != (len(records), metadata["dimensions"])
                or not np.isfinite(embeddings).all()
            ):
                raise RetrievalError(
                    "Persisted NumPy index dimensions or values are incompatible; "
                    "rebuild explicitly"
                )
            store._fallback_embeddings = embeddings.astype(np.float32, copy=False)
        else:
            raise RetrievalError(
                "Persisted index backend is unknown; rebuild explicitly"
            )

        store._embedding_dimension = metadata["dimensions"]
        store._backend = backend
        store._records = records
        return store

    def search(
        self,
        question: str,
        top_k: int = 5,
    ) -> list[EvidenceRecord]:
        if not question.strip():
            raise RetrievalError("A retrieval question cannot be empty")
        if top_k < 1:
            raise RetrievalError("top_k must be greater than zero")
        if self._backend is None or self._embedding_dimension is None:
            raise RetrievalError("Synthetic vector store has not been built or loaded")

        try:
            query_embedding = np.asarray(
                self.embedding_provider.encode_query(question),
                dtype=np.float32,
            )
        except (TypeError, ValueError) as error:
            raise RetrievalError("Embedding provider returned an invalid query vector") from error
        if query_embedding.shape != (self._embedding_dimension,):
            raise RetrievalError(
                "Query embedding dimension does not match the vector index"
            )
        if not np.isfinite(query_embedding).all():
            raise RetrievalError("Query embedding contains non-finite values")

        if self._backend == "faiss":
            scores, positions = self._index.search(
                query_embedding.reshape(1, -1),
                min(top_k, len(self._records)),
            )
        else:
            scores_matrix = self._fallback_embeddings @ query_embedding
            positions = np.argsort(-scores_matrix)[: min(top_k, len(self._records))]
            scores = scores_matrix[positions].reshape(1, -1)
            positions = positions.reshape(1, -1)

        results: list[EvidenceRecord] = []
        seen_ids: set[str] = set()
        for position, score in zip(positions[0], scores[0], strict=True):
            if position < 0 or float(score) < self.similarity_threshold:
                continue
            record = self._records[position]
            if record.record_id not in seen_ids:
                seen_ids.add(record.record_id)
                results.append(record)
        return results

    def _metadata(self) -> dict[str, Any]:
        provider = self.embedding_provider
        try:
            provider_name = provider.provider_name
            model_name = provider.model_name
            provider_version = provider.provider_version
            dimensions = int(provider.dimension)
        except (AttributeError, TypeError, ValueError) as error:
            raise RetrievalError(
                "Embedding provider must expose provider, model, version and dimension"
            ) from error
        return {
            "index_format_version": _INDEX_FORMAT_VERSION,
            "provider": provider_name,
            "model_name": model_name,
            "dimensions": dimensions,
            "provider_version": provider_version,
        }

    @staticmethod
    def _records_fingerprint(records: list[EvidenceRecord]) -> str:
        payload = [
            [record.record_id, record.source_type.value, record.abstract]
            for record in records
        ]
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
