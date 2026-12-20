import os
import sys

import numpy as np
import pytest

from clinical_evidence.retrieval.embeddings import FastEmbedEmbeddingProvider


pytestmark = pytest.mark.skipif(
    sys.platform != "win32" or os.getenv("RUN_LIVE_FASTEMBED") != "true",
    reason="set RUN_LIVE_FASTEMBED=true on Windows to run real FastEmbed inference",
)


def test_windows_fastembed_model_generates_normalized_document_and_query_vectors():
    from fastembed import TextEmbedding

    assert TextEmbedding is not None
    provider = FastEmbedEmbeddingProvider("BAAI/bge-small-en-v1.5")
    documents = provider.encode(["synthetic embedding runtime test"])
    query = provider.encode_query("synthetic embedding runtime test")

    assert provider.dimension == 384
    assert documents.shape == (1, 384)
    assert query.shape == (384,)
    assert np.isfinite(documents).all()
    assert np.isfinite(query).all()
    assert np.isclose(np.linalg.norm(documents[0]), 1.0, atol=1e-4)
    assert np.isclose(np.linalg.norm(query), 1.0, atol=1e-4)
