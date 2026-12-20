"""Synthetic evidence loading and vector retrieval."""

from clinical_evidence.retrieval.dataset import load_synthetic_dataset
from clinical_evidence.retrieval.store import SyntheticVectorStore
from clinical_evidence.retrieval.pubmed import PubMedClient

__all__ = ["SyntheticVectorStore", "load_synthetic_dataset", "PubMedClient"]
