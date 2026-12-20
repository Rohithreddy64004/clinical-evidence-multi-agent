import builtins
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from clinical_evidence.exceptions import RetrievalError
from clinical_evidence.retrieval.embeddings import FastEmbedEmbeddingProvider


class FakeTextEmbedding:
    instances = []
    passage_vectors = None
    query_vectors = None
    init_error = None

    @classmethod
    def list_supported_models(cls):
        return [{"model": "test/model", "dim": 3}]

    def __init__(self, *, model_name, providers):
        if type(self).init_error is not None:
            raise type(self).init_error
        self.model_name = model_name
        self.providers = providers
        type(self).instances.append(self)

    def passage_embed(self, texts):
        if type(self).passage_vectors is not None:
            return iter(type(self).passage_vectors)
        return iter([np.asarray([3.0, 4.0, 0.0]) for _ in texts])

    def query_embed(self, text):
        if type(self).query_vectors is not None:
            return iter(type(self).query_vectors)
        return iter([np.asarray([0.0, 2.0, 0.0])])


@pytest.fixture
def fake_fastembed(monkeypatch):
    FakeTextEmbedding.instances = []
    FakeTextEmbedding.passage_vectors = None
    FakeTextEmbedding.query_vectors = None
    FakeTextEmbedding.init_error = None
    monkeypatch.setitem(
        sys.modules,
        "fastembed",
        SimpleNamespace(TextEmbedding=FakeTextEmbedding),
    )
    return FakeTextEmbedding


def test_fastembed_initializes_cpu_model_and_normalizes_documents(fake_fastembed):
    provider = FastEmbedEmbeddingProvider("test/model")
    vectors = provider.encode([" first abstract ", "second abstract"])

    assert provider.dimension == 3
    assert provider.provider_name == "fastembed"
    assert fake_fastembed.instances[0].providers == ["CPUExecutionProvider"]
    assert vectors.shape == (2, 3)
    assert np.allclose(vectors[0], [0.6, 0.8, 0.0])
    assert np.allclose(np.linalg.norm(vectors, axis=1), [1.0, 1.0])


def test_fastembed_uses_query_embedding_and_validates_normalized_dimension(
    fake_fastembed,
):
    provider = FastEmbedEmbeddingProvider("test/model")
    vector = provider.encode_query("a synthetic query")

    assert vector.shape == (3,)
    assert np.allclose(vector, [0.0, 1.0, 0.0])
    assert np.isclose(np.linalg.norm(vector), 1.0)


def test_fastembed_empty_documents_return_empty_matrix(fake_fastembed):
    provider = FastEmbedEmbeddingProvider("test/model")

    assert provider.encode([]).shape == (0, 3)


@pytest.mark.parametrize(
    "vectors",
    [
        [np.asarray([1.0, 2.0])],
        [np.asarray([1.0, float("nan"), 2.0])],
        [np.asarray([0.0, 0.0, 0.0])],
    ],
)
def test_fastembed_rejects_invalid_document_vectors(fake_fastembed, vectors):
    fake_fastembed.passage_vectors = vectors
    provider = FastEmbedEmbeddingProvider("test/model")

    with pytest.raises(RetrievalError):
        provider.encode(["abstract"])


def test_fastembed_rejects_empty_text(fake_fastembed):
    provider = FastEmbedEmbeddingProvider("test/model")

    with pytest.raises(RetrievalError, match="non-empty text"):
        provider.encode(["  "])
    with pytest.raises(RetrievalError, match="non-empty text"):
        provider.encode_query("")


def test_fastembed_model_initialization_failure_is_clear(fake_fastembed):
    fake_fastembed.init_error = RuntimeError("private runtime detail")

    with pytest.raises(RetrievalError, match="RuntimeError") as error:
        FastEmbedEmbeddingProvider("test/model")

    assert "private runtime detail" not in str(error.value)


def test_runtime_dependency_import_error_is_not_misreported_as_missing_fastembed(
    monkeypatch,
):
    monkeypatch.delitem(sys.modules, "fastembed", raising=False)
    original_import = builtins.__import__

    def fail_onnx_import(name, *args, **kwargs):
        if name == "fastembed":
            raise ImportError("native runtime initialization failed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_onnx_import)

    with pytest.raises(RetrievalError, match="runtime dependencies") as error:
        FastEmbedEmbeddingProvider("test/model")

    assert "not installed" not in str(error.value)
    assert "native runtime initialization failed" not in str(error.value)


def test_fastembed_rejects_unknown_model(fake_fastembed):
    with pytest.raises(RetrievalError, match="metadata is unavailable"):
        FastEmbedEmbeddingProvider("unknown/model")
