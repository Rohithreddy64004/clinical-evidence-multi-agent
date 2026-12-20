import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from clinical_evidence.exceptions import DatasetError, RetrievalError
from clinical_evidence.retrieval.dataset import load_synthetic_dataset
from clinical_evidence.retrieval.store import SyntheticVectorStore


class KeywordEmbeddingProvider:
    """Deterministic test embeddings with no external model download."""

    provider_name = "test"
    model_name = "keyword-test"
    provider_version = "1"
    dimension = 6

    def encode(self, texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append(
                [
                    1.0 if "metformin" in lowered else 0.0,
                    1.0 if "myocardial" in lowered or "cardiovascular" in lowered or "stroke" in lowered else 0.0,
                    1.0 if "mouse" in lowered or "mice" in lowered else 0.0,
                    1.0 if "observational" in lowered or "cohort" in lowered else 0.0,
                    1.0 if "randomized" in lowered or "randomised" in lowered else 0.0,
                    1.0 if "2022" in lowered or "320" in lowered else 0.0,
                ]
            )
        matrix = np.asarray(vectors, dtype="float32")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms != 0)

    def encode_query(self, text):
        return self.encode([text])[0]


def test_supplied_dataset_hash_is_not_modified():
    local = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "synthetic_clinical_abstracts.json"
    )
    local_hash = hashlib.sha256(local.read_bytes()).hexdigest()
    assert local_hash == "01d69e16bbb6fc0bd6ef25e5491c94739eacc55b1dc6cdca9ca8d6818b7310e5"


def test_dataset_loads_all_eight_records_and_preserves_abstracts():
    records = load_synthetic_dataset("data/synthetic_clinical_abstracts.json")
    assert len(records) == 8
    assert [record.record_id for record in records] == [
        f"SYN{number:03d}" for number in range(1, 9)
    ]
    assert all(record.source_type.value == "synthetic" for record in records)
    payload = json.loads(open("data/synthetic_clinical_abstracts.json", encoding="utf-8").read())
    for raw, record in zip(payload["records"], records, strict=True):
        assert record.abstract == raw["abstract"]
        assert record.source_text == raw["abstract"]
        assert record.title == raw["title"]
        assert record.publication_year == raw["publication_year"]


def test_missing_sample_size_record_is_retrievable():
    records = load_synthetic_dataset("data/synthetic_clinical_abstracts.json")
    store = SyntheticVectorStore(
        embedding_provider=KeywordEmbeddingProvider(),
        similarity_threshold=0.2,
    )
    store.build(records)
    results = store.search("randomized metformin myocardial infarction but missing sample size")
    assert "SYN003" in [record.record_id for record in results]


def test_mouse_study_is_retrieved_for_mouse_question():
    records = load_synthetic_dataset("data/synthetic_clinical_abstracts.json")
    store = SyntheticVectorStore(
        embedding_provider=KeywordEmbeddingProvider(),
        similarity_threshold=0.2,
    )
    store.build(records)
    results = store.search("mouse model metformin cardiovascular injury")
    assert results
    assert results[0].record_id == "SYN005"


def test_relevant_observational_record_is_retrieved():
    records = load_synthetic_dataset("data/synthetic_clinical_abstracts.json")
    store = SyntheticVectorStore(
        embedding_provider=KeywordEmbeddingProvider(),
        similarity_threshold=0.2,
    )
    store.build(records)
    results = store.search("observational cohort metformin myocardial infarction")
    assert "SYN007" in [record.record_id for record in results]


def test_persists_and_reloads_index(tmp_path):
    records = load_synthetic_dataset("data/synthetic_clinical_abstracts.json")
    provider = KeywordEmbeddingProvider()
    store = SyntheticVectorStore(provider, similarity_threshold=0.2)
    store.build(records)
    store.save(tmp_path)

    reloaded = SyntheticVectorStore.load(
        tmp_path,
        embedding_provider=provider,
        similarity_threshold=0.2,
    )
    results = reloaded.search("randomized metformin cardiovascular trial")
    assert results
    assert all(record.source_type.value == "synthetic" for record in results)


def test_persisted_index_requires_explicit_rebuild_when_model_changes(tmp_path):
    records = load_synthetic_dataset("data/synthetic_clinical_abstracts.json")
    original_provider = KeywordEmbeddingProvider()
    store = SyntheticVectorStore(original_provider, similarity_threshold=0.2)
    store.build(records)
    store.save(tmp_path)

    changed_provider = KeywordEmbeddingProvider()
    changed_provider.model_name = "keyword-test-v2"
    with pytest.raises(RetrievalError, match="rebuild explicitly"):
        SyntheticVectorStore.load(tmp_path, embedding_provider=changed_provider)

    rebuilt = SyntheticVectorStore(changed_provider, similarity_threshold=0.2)
    rebuilt.build(records)
    rebuilt.save(tmp_path)
    loaded = SyntheticVectorStore.load(
        tmp_path,
        embedding_provider=changed_provider,
        similarity_threshold=0.2,
    )
    assert loaded.search("randomized metformin cardiovascular trial")


def test_legacy_index_without_metadata_requires_rebuild(tmp_path):
    records = load_synthetic_dataset("data/synthetic_clinical_abstracts.json")
    store = SyntheticVectorStore(KeywordEmbeddingProvider(), similarity_threshold=0.2)
    store.build(records)
    store.save(tmp_path)
    (tmp_path / "synthetic_index_metadata.json").unlink()

    with pytest.raises(RetrievalError, match="rebuild explicitly"):
        SyntheticVectorStore.load(
            tmp_path,
            embedding_provider=KeywordEmbeddingProvider(),
            similarity_threshold=0.2,
        )


def test_empty_or_below_threshold_results_are_distinct():
    records = load_synthetic_dataset("data/synthetic_clinical_abstracts.json")
    provider = KeywordEmbeddingProvider()
    store = SyntheticVectorStore(provider, similarity_threshold=0.99)
    store.build(records)
    assert store.search("nothing about this fictional topic") == []
    with pytest.raises(RetrievalError):
        store.search("")


def test_duplicate_record_ids_are_rejected(tmp_path):
    records = load_synthetic_dataset("data/synthetic_clinical_abstracts.json")
    duplicate = records[0].model_copy(deep=True)
    payload = {
        "records": [duplicate.model_dump(mode="json"), duplicate.model_dump(mode="json")]
    }
    path = tmp_path / "duplicates.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DatasetError):
        load_synthetic_dataset(path)
