from datetime import datetime

from clinical_evidence.config import Settings
from clinical_evidence.observability.opik_tracing import OpikObservability
from clinical_evidence.retrieval.dataset import load_synthetic_dataset


class FakeSpan:
    def __init__(self, trace_id, parent_span_id, name, metadata, input):
        self.id = f"span-{name}"
        self.trace_id = trace_id
        self.parent_span_id = parent_span_id
        self.name = name
        self.metadata = metadata
        self.input = input
        self.end_data = None

    def end(self, **kwargs):
        self.end_data = kwargs


class FakeTrace:
    id = "trace-id"


class FakeOpikClient:
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.traces = []
        self.spans = []
        self.updates = []
        self.flush_calls = []

    def trace(self, **kwargs):
        self.traces.append(kwargs)
        return FakeTrace()

    def span(self, **kwargs):
        span = FakeSpan(
            kwargs["trace_id"],
            kwargs["parent_span_id"],
            kwargs["name"],
            kwargs["metadata"],
            kwargs["input"],
        )
        self.spans.append(span)
        return span

    def update_trace(self, **kwargs):
        self.updates.append(kwargs)

    def flush(self, timeout=None):
        self.flush_calls.append(timeout)
        return True


def opik_settings(**overrides):
    return Settings(
        _env_file=None,
        opik_enabled=True,
        opik_api_key="opik-test-secret",
        opik_workspace="test-workspace",
        **overrides,
    )


def test_tracing_is_disabled_by_default():
    observer = OpikObservability(Settings(_env_file=None))
    assert observer.enabled is False
    assert observer.start_workflow("workflow-1", True) == (None, None)


def test_missing_credentials_disable_tracing_without_initializing_client():
    called = False

    def factory(**kwargs):
        nonlocal called
        called = True
        return FakeOpikClient(**kwargs)

    observer = OpikObservability(
        Settings(_env_file=None, opik_enabled=True),
        client_factory=factory,
    )
    assert observer.enabled is False
    assert called is False


def test_opik_initialization_failure_is_masked_from_workflow_and_logs(caplog):
    def failing_factory(**kwargs):
        raise RuntimeError("private initialization detail")

    observer = OpikObservability(
        opik_settings(),
        client_factory=failing_factory,
    )

    assert observer.enabled is False
    assert observer.start_workflow("workflow-init-failure", True) == (None, None)
    assert "private initialization detail" not in caplog.text
    assert caplog.records[0].error_category == "RuntimeError"


def test_trace_and_nested_spans_capture_safe_metadata_only():
    client = FakeOpikClient()
    observer = OpikObservability(
        opik_settings(),
        client_factory=lambda **kwargs: client,
    )
    trace_id, started_at = observer.start_workflow("workflow-2", True)
    assert trace_id == "trace-id"
    assert started_at is not None

    with observer.bind_trace(trace_id, "workflow-2"):
        with observer.span(
            "search_retrieval",
            {
                "evidence_ids": ["SYN001"],
                "research_question": "private question",
            },
        ) as parent:
            with observer.span(
                "synthetic_rag_retrieval",
                {"source_type": "synthetic"},
            ) as child:
                child.update({"record_count": 1})
            parent.update({"status": "completed", "record_count": 1})

    observer.finish_workflow(
        trace_id,
        "workflow-2",
        "awaiting_approval",
        {"approval_decision": "pending"},
        started_at,
    )

    assert client.spans[0].name == "search_retrieval"
    assert client.spans[1].parent_span_id == client.spans[0].id
    assert client.spans[0].metadata["workflow_id"] == "workflow-2"
    assert client.spans[0].end_data["metadata"]["evidence_ids"] == ["SYN001"]
    assert "research_question" not in client.spans[0].metadata
    assert "private question" not in repr(client.spans[0].end_data)
    assert "opik-test-secret" not in repr(client.traces + client.spans)
    assert client.updates[0]["output"] == {"status": "awaiting_approval"}
    assert client.updates[0]["end_time"] is None


def test_span_records_failure_category_without_exception_message():
    client = FakeOpikClient()
    observer = OpikObservability(
        opik_settings(),
        client_factory=lambda **kwargs: client,
    )
    trace_id, _ = observer.start_workflow("workflow-3", True)

    try:
        with observer.bind_trace(trace_id, "workflow-3"):
            with observer.span("critic_validation"):
                raise RuntimeError("sensitive exception details")
    except RuntimeError:
        pass

    output = client.spans[0].end_data
    assert output["metadata"]["status"] == "failed"
    assert output["metadata"]["error_category"] == "RuntimeError"
    assert "sensitive exception details" not in repr(output)


def test_search_records_separate_synthetic_and_pubmed_spans():
    from clinical_evidence.agents.search import SearchAgent
    from clinical_evidence.models import EvidenceRecord, EvidenceSource

    client = FakeOpikClient()
    observer = OpikObservability(
        opik_settings(),
        client_factory=lambda **kwargs: client,
    )
    trace_id, _ = observer.start_workflow("workflow-search", False)
    synthetic = load_synthetic_dataset("data/synthetic_clinical_abstracts.json")
    pubmed = EvidenceRecord(
        record_id="PMID:1",
        pmid="1",
        title="PubMed record",
        source_text="Abstract text",
        source_type=EvidenceSource.pubmed,
    )

    class Store:
        def search(self, question, top_k=8):
            return synthetic[:top_k]

    class PubMed:
        last_retry_count = 2

        def search(self, question, *, date_range=None):
            return [pubmed]

    agent = SearchAgent(
        Settings(_env_file=None, synthetic_only=False),
        synthetic_store=Store(),
        pubmed_client=PubMed(),
        observer=observer,
    )
    with observer.bind_trace(trace_id, "workflow-search"):
        output = agent.run("not recorded")

    by_name = {span.name: span for span in client.spans}
    assert [record.record_id for record in output.synthetic_records] == [
        record.record_id for record in synthetic
    ]
    assert output.pubmed_records == [pubmed]
    assert by_name["synthetic_rag_retrieval"].end_data["metadata"]["source_type"] == "synthetic"
    assert by_name["pubmed_retrieval"].end_data["metadata"]["source_type"] == "pubmed"
    assert by_name["pubmed_retrieval"].end_data["metadata"]["retry_count"] == 2
    assert "not recorded" not in repr(client.spans)


def test_trace_end_records_workflow_completion():
    client = FakeOpikClient()
    observer = OpikObservability(
        opik_settings(),
        client_factory=lambda **kwargs: client,
    )
    trace_id, started_at = observer.start_workflow("workflow-4", False)
    observer.finish_workflow(trace_id, "workflow-4", "completed", {}, started_at)
    observer.flush()

    assert isinstance(client.updates[0]["end_time"], datetime)
    assert client.updates[0]["metadata"]["status"] == "completed"
    assert "opik-test-secret" not in repr(client.updates)
    assert client.flush_calls == [10]


def test_opik_flush_failure_does_not_crash(caplog):
    class FailedFlushClient(FakeOpikClient):
        def flush(self, timeout=None):
            raise RuntimeError("private flush details")

    client = FailedFlushClient()
    observer = OpikObservability(
        opik_settings(),
        client_factory=lambda **kwargs: client,
    )

    observer.flush()

    assert "private flush details" not in caplog.text


def build_traced_workflow(tmp_path, monkeypatch, critic=None, summarizer=None):
    from clinical_evidence.agents.critic import CriticAgent
    from clinical_evidence.agents.eligibility import EligibilityAgent
    from clinical_evidence.agents.search import SearchAgent
    from clinical_evidence.agents.summarizer import SummarizerAgent
    from clinical_evidence.workflow import graph as graph_module
    from clinical_evidence.workflow.graph import ClinicalEvidenceWorkflow
    from test_workflow import FakeDelivery, FakeStore

    client = FakeOpikClient()
    monkeypatch.setattr(
        graph_module,
        "OpikObservability",
        lambda settings: OpikObservability(
            settings,
            client_factory=lambda **kwargs: client,
        ),
    )
    settings = opik_settings(
        synthetic_only=True,
        workflow_checkpoint_path=tmp_path / "checkpoints.sqlite",
        delivery_ledger_path=tmp_path / "delivery.sqlite",
    )
    records = load_synthetic_dataset("data/synthetic_clinical_abstracts.json")
    workflow = ClinicalEvidenceWorkflow(
        settings,
        search_agent=SearchAgent(
            settings,
            synthetic_store=FakeStore(records),
        ),
        eligibility_agent=EligibilityAgent(),
        summarizer_agent=summarizer or SummarizerAgent(),
        critic_agent=critic or CriticAgent(),
        gmail_delivery=FakeDelivery(),
    )
    return workflow, client


def test_workflow_trace_continues_across_approval_and_delivery(tmp_path, monkeypatch):
    workflow, client = build_traced_workflow(tmp_path, monkeypatch)
    paused = workflow.run(
        "PRIVATE_RESEARCH_QUESTION",
        recipient="private-recipient@example.test",
        thread_id="opaque-workflow-id",
    )
    assert paused.workflow_status == "awaiting_approval"
    assert paused.opik_trace_id == "trace-id"
    assert client.updates[-1]["metadata"]["status"] == "awaiting_approval"
    assert client.updates[-1]["end_time"] is None

    revised = workflow.resume(
        paused.thread_id,
        {
            "decision": "request_changes",
            "change_request": "Add the clarification.",
            "revised_recipient": "private-recipient@example.test",
            "revised_subject": paused.prepared_email.subject,
            "revised_body": paused.prepared_email.body + "\nClarification.",
        },
    )
    assert revised.workflow_status == "awaiting_approval"
    assert client.updates[-1]["metadata"]["approval_decision"] == "request_changes"

    completed = workflow.resume(
        revised.thread_id,
        {
            "decision": "approved",
            "content_hash": revised.prepared_email.content_hash,
        },
    )
    span_names = [span.name for span in client.spans]
    assert completed.workflow_status == "completed"
    assert completed.email_delivery.status.value == "sent"
    assert "search_retrieval" in span_names
    assert "synthetic_rag_retrieval" in span_names
    assert "eligibility_screening" in span_names
    assert "summarization" in span_names
    assert "critic_validation" in span_names
    assert "human_review" in span_names
    assert "gmail_delivery" in span_names
    assert client.updates[-1]["metadata"]["delivery_status"] == "sent"
    assert "PRIVATE_RESEARCH_QUESTION" not in repr(client.traces + client.spans + client.updates)
    assert "private-recipient@example.test" not in repr(
        client.traces + client.spans + client.updates
    )
    workflow.close()


def test_revision_attempt_is_traced(tmp_path, monkeypatch):
    from clinical_evidence.models import CriticResult
    from test_workflow import (
        FakeCriticAgent,
        RevisionAwareSummarizer,
        failed_critic,
    )

    workflow, client = build_traced_workflow(
        tmp_path,
        monkeypatch,
        critic=FakeCriticAgent([failed_critic(), CriticResult(approved=True)]),
        summarizer=RevisionAwareSummarizer(),
    )
    paused = workflow.run("metformin", recipient="person@example.test")
    assert paused.workflow_status == "awaiting_approval"
    revision_spans = [span for span in client.spans if span.name == "revision_attempt"]
    assert len(revision_spans) == 1
    assert revision_spans[0].end_data["metadata"]["revision_count"] == 1
    workflow.close()


def test_trace_resumes_after_checkpointed_workflow_restart(tmp_path, monkeypatch):
    workflow, _ = build_traced_workflow(tmp_path, monkeypatch)
    paused = workflow.run(
        "metformin",
        recipient="person@example.test",
        thread_id="restart-traced-workflow",
    )
    trace_id = paused.opik_trace_id
    workflow.close()

    resumed_workflow, resumed_client = build_traced_workflow(tmp_path, monkeypatch)
    restored = resumed_workflow.get_state(paused.thread_id)
    assert restored.opik_trace_id == trace_id
    completed = resumed_workflow.resume(
        paused.thread_id,
        {
            "decision": "approved",
            "content_hash": restored.prepared_email.content_hash,
        },
    )

    assert completed.workflow_status == "completed"
    assert any(span.name == "gmail_delivery" for span in resumed_client.spans)
    assert resumed_client.updates[-1]["trace_id"] == trace_id
    assert resumed_client.updates[-1]["metadata"]["status"] == "completed"
    resumed_workflow.close()


def test_enabled_without_opik_credentials_does_not_block_workflow(tmp_path):
    from clinical_evidence.agents.critic import CriticAgent
    from clinical_evidence.agents.eligibility import EligibilityAgent
    from clinical_evidence.agents.search import SearchAgent
    from clinical_evidence.agents.summarizer import SummarizerAgent
    from clinical_evidence.workflow.graph import ClinicalEvidenceWorkflow
    from test_workflow import FakeDelivery, FakeStore

    settings = Settings(
        _env_file=None,
        synthetic_only=True,
        opik_enabled=True,
        workflow_checkpoint_path=tmp_path / "checkpoints.sqlite",
        delivery_ledger_path=tmp_path / "delivery.sqlite",
    )
    records = load_synthetic_dataset("data/synthetic_clinical_abstracts.json")
    workflow = ClinicalEvidenceWorkflow(
        settings,
        search_agent=SearchAgent(settings, synthetic_store=FakeStore(records)),
        eligibility_agent=EligibilityAgent(),
        summarizer_agent=SummarizerAgent(),
        critic_agent=CriticAgent(),
        gmail_delivery=FakeDelivery(),
    )

    result = workflow.run("metformin", recipient="person@example.test")
    assert result.workflow_status == "awaiting_approval"
    assert result.opik_trace_id is None
    workflow.close()
