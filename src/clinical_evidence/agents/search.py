"""Search and retrieval agent."""

from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

from pydantic import Field

from clinical_evidence.config import Settings
from clinical_evidence.models import EvidenceRecord, StrictModel
from clinical_evidence.observability.protocols import OperationObserver, SpanRecorder
from clinical_evidence.retrieval.dataset import load_synthetic_dataset
from clinical_evidence.retrieval.embeddings import FastEmbedEmbeddingProvider
from clinical_evidence.retrieval.pubmed import PubMedClient
from clinical_evidence.retrieval.store import SyntheticVectorStore


class SearchAgentOutput(StrictModel):
    research_question: str = Field(min_length=1)
    synthetic_records: list[EvidenceRecord] = Field(default_factory=list)
    pubmed_records: list[EvidenceRecord] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)


class SearchAgent:
    def __init__(
        self,
        settings: Settings,
        synthetic_store: SyntheticVectorStore | None = None,
        pubmed_client: PubMedClient | None = None,
        dataset_path: str | Path = "data/synthetic_clinical_abstracts.json",
        observer: OperationObserver | None = None,
    ) -> None:
        self.settings = settings
        self.synthetic_store = synthetic_store
        self.pubmed_client = pubmed_client
        self.dataset_path = Path(dataset_path)
        self.observer = observer

    def run(
        self,
        research_question: str,
        top_k: int = 8,
        *,
        date_range: str | None = None,
    ) -> SearchAgentOutput:
        if not research_question.strip():
            raise ValueError("research_question cannot be empty")

        synthetic_records: list[EvidenceRecord] = []
        pubmed_records: list[EvidenceRecord] = []
        failures: list[str] = []

        try:
            with self._span(
                "synthetic_rag_retrieval",
                {"workflow_id": None, "source_type": "synthetic"},
            ) as span:
                records = load_synthetic_dataset(self.dataset_path)
                if self.synthetic_store is None:
                    store = SyntheticVectorStore(
                        embedding_provider=FastEmbedEmbeddingProvider(
                            self.settings.embedding_model
                        )
                    )
                    store.build(records)
                    self.synthetic_store = store
                else:
                    store = self.synthetic_store
                synthetic_records = store.search(research_question, top_k=top_k)
                span.update(
                    {
                        "evidence_ids": [record.record_id for record in synthetic_records],
                        "record_count": len(synthetic_records),
                    }
                )
        except Exception as error:
            failures.append(f"synthetic retrieval failed: {type(error).__name__}: {error}")

        if not self.settings.synthetic_only:
            client = self.pubmed_client
            owns_client = client is None
            try:
                if client is None:
                    client = PubMedClient(self.settings)
                with self._span(
                    "pubmed_retrieval",
                    {"workflow_id": None, "source_type": "pubmed"},
                ) as span:
                    pubmed_records = client.search(
                        research_question,
                        date_range=date_range,
                    )
                    span.update(
                        {
                            "evidence_ids": [
                                record.record_id for record in pubmed_records
                            ],
                            "record_count": len(pubmed_records),
                            "retry_count": getattr(client, "last_retry_count", 0),
                        }
                    )
            except Exception as error:
                failures.append(f"PubMed retrieval failed: {type(error).__name__}: {error}")
            finally:
                if owns_client and client is not None:
                    client.close()

        return SearchAgentOutput(
            research_question=research_question,
            synthetic_records=synthetic_records,
            pubmed_records=pubmed_records,
            failures=failures,
        )

    def _span(
        self,
        name: str,
        metadata: dict[str, object],
    ) -> AbstractContextManager[SpanRecorder]:
        if self.observer is None:
            return nullcontext(_NoopSpan())
        return self.observer.span(name, metadata)


class _NoopSpan:
    def update(self, _metadata: dict[str, object]) -> None:
        _ = _metadata
        return
