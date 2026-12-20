from datetime import date
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from clinical_evidence.agents.search import SearchAgentOutput
from clinical_evidence.config import Settings
from clinical_evidence.models import (
    ApprovalStatus,
    AgentExecutionMetadata,
    CriticResult,
    EmailDraft,
    EvidenceRecord,
    EvidenceSource,
    ResearchReport,
    ScreeningDecision,
    ScreeningReason,
    ScreeningStatus,
    WorkflowState,
)
from clinical_evidence.retrieval.dataset import load_synthetic_dataset
from clinical_evidence.workflow.graph import ClinicalEvidenceWorkflow
from frontend.workflow_service import WorkflowService

APP_PATH = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
STATE_KEY = "clinical_evidence_workflow_state"
SERVICE_KEY = "_clinical_evidence_workflow_service"


def _record() -> EvidenceRecord:
    return EvidenceRecord(
        record_id="SYN001",
        title="Synthetic study",
        abstract="Fictional source text.",
        source_text="Fictional source text.",
        source_type=EvidenceSource.synthetic,
        publication_year=2020,
        url="https://example.test/SYN001",
    )


def _pending_state() -> WorkflowState:
    record = _record()
    body = "Synthetic evidence review."
    report = ResearchReport(
        research_question="Synthetic question",
        search_date=date(2026, 1, 1),
        date_range="2020-01-01 to 2026-01-01",
        synthetic_records=[record],
        synthesis="Fictional synthesis for UI testing.",
        citations=["SYN001"],
    )
    return WorkflowState(
        research_question=report.research_question,
        search_results=[record],
        synthetic_retrieval_results=[record],
        eligibility_decisions=[
            ScreeningDecision(
                record_id="SYN001",
                decision=ScreeningStatus.include,
                reason=ScreeningReason(explanation="Meets fictional criteria."),
                supporting_source_text=record.source_text,
            )
        ],
        included_studies=[record],
        summary=report,
        critic_feedback={"approved": True},
        prepared_email=EmailDraft(
            recipient="review@example.test",
            subject="Synthetic review",
            body=body,
            content_hash=sha256(body.encode()).hexdigest(),
        ),
        thread_id="ui-test-workflow",
        workflow_status="awaiting_approval",
    )


class StubWorkflowService:
    def __init__(self, state: WorkflowState | None = None):
        self.state = state or _pending_state()
        self.run_calls = []
        self.resume_calls = []

    def run_workflow(self, **kwargs):
        self.run_calls.append(kwargs)
        self.state = self.state.model_copy(
            update={"thread_id": kwargs["thread_id"]}
        )
        return self.state

    def get_state(self, thread_id):
        return self.state.model_copy(update={"thread_id": thread_id})

    def resume(self, thread_id, decision):
        self.resume_calls.append((thread_id, decision))
        return self.state


def test_streamlit_dashboard_renders():
    app = AppTest.from_file(APP_PATH, default_timeout=20).run()

    assert not app.exception
    assert any("Clinical evidence intelligence" in title.value for title in app.title)
    assert {metric.label for metric in app.metric} >= {
        "Records retrieved",
        "Included",
        "Excluded",
        "Needs review",
    }


def test_dashboard_cta_opens_new_research():
    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    app.button(key="dashboard_new_research").click().run()

    assert not app.exception
    assert app.session_state["active_page"] == "New research"
    assert any("New research" in title.value for title in app.title)


def test_new_research_runs_once_and_keeps_workflow_state():
    service = StubWorkflowService()
    app = AppTest.from_file(APP_PATH, default_timeout=20)
    app.session_state[SERVICE_KEY] = service
    app.run()
    app.radio[0].set_value("New research").run()
    app.text_area[0].set_value("Synthetic clinical question")
    app.text_input[1].set_value("review@example.test")
    next(
        button
        for button in app.button
        if button.label == "Start evidence review"
    ).click().run()

    assert not app.exception
    assert len(service.run_calls) == 1
    assert app.session_state[STATE_KEY].workflow_status == "awaiting_approval"
    app.run()
    assert len(service.run_calls) == 1


def test_screening_and_summary_pages_render_workflow_results():
    app = AppTest.from_file(APP_PATH, default_timeout=60)
    app.session_state[STATE_KEY] = _pending_state()
    app.run()
    app.radio[0].set_value("Screening results").run()

    assert not app.exception
    assert len(app.dataframe) == 1
    assert "Synthetic study" in app.dataframe[0].value.to_string()

    app.radio[0].set_value("Evidence and summary").run()
    assert not app.exception
    assert any("Fictional synthesis for UI testing." in item.value for item in app.markdown)
    assert any("Synthetic fictional record" in item.label for item in app.expander)


@pytest.mark.parametrize("provider", ["groq", "gemini"])
def test_agent_execution_page_displays_provider_provenance(provider):
    state = _pending_state()
    metadata = AgentExecutionMetadata(
        provider=provider,
        model_name=f"{provider}-test-model",
        provider_status="success",
        provider_duration_ms=12,
        failure_category="RateLimitError",
        fallback_used=True,
    )
    state = state.model_copy(
        update={
            "summary": state.summary.model_copy(
                update={"execution_metadata": metadata}
            ),
            "critic_feedback": CriticResult(
                approved=True,
                execution_metadata=metadata,
            ),
        }
    )
    app = AppTest.from_file(APP_PATH, default_timeout=20)
    app.session_state[STATE_KEY] = state
    app.run()
    app.radio[0].set_value("Agent execution").run()

    assert not app.exception
    assert sum(provider in item.value.lower() for item in app.markdown) >= 2
    assert sum("RateLimitError" in item.value for item in app.caption) >= 2


def test_agent_execution_page_handles_legacy_metadata_without_backup_failure_field():
    state = _pending_state()
    legacy_metadata = SimpleNamespace(
        provider="deterministic",
        model_name=None,
        provider_status="fallback",
        provider_duration_ms=0,
        retry_count=2,
        failure_category="RateLimitError",
        fallback_used=True,
    )
    state = state.model_copy(
        update={
            "summary": state.summary.model_copy(
                update={"execution_metadata": legacy_metadata}
            ),
            "critic_feedback": CriticResult.model_copy(
                state.critic_feedback,
                update={"execution_metadata": legacy_metadata},
            ),
        }
    )
    app = AppTest.from_file(APP_PATH, default_timeout=20)
    app.session_state[STATE_KEY] = state
    app.run()
    app.radio[0].set_value("Agent execution").run()

    assert not app.exception
    assert sum("RateLimitError" in item.value for item in app.caption) >= 2


def test_legacy_workflow_checkpoint_metadata_without_backup_failure_loads():
    state = _pending_state()
    metadata = AgentExecutionMetadata(
        provider="deterministic",
        provider_status="fallback",
        provider_duration_ms=0,
        failure_category="RateLimitError",
        fallback_used=True,
    )
    saved_data = state.model_dump(mode="json")
    saved_data["summary"]["execution_metadata"] = metadata.model_dump(
        mode="json",
        exclude={"fallback_failure_category"},
    )

    restored_state = WorkflowState.model_validate(saved_data)

    assert restored_state.summary.execution_metadata.provider == "deterministic"
    assert restored_state.summary.execution_metadata.fallback_failure_category is None


def test_human_review_requires_confirmation_and_never_calls_real_delivery():
    service = StubWorkflowService()
    app = AppTest.from_file(APP_PATH, default_timeout=20)
    app.session_state[SERVICE_KEY] = service
    app.session_state[STATE_KEY] = service.state
    app.run()
    app.radio[0].set_value("Human review").run()
    next(button for button in app.button if button.label == "Approve and send").click().run()

    assert not app.exception
    assert not service.resume_calls
    assert any("explicit confirmation" in item.value for item in app.warning)

    app.checkbox[0].set_value(True)
    next(button for button in app.button if button.label == "Approve and send").click().run()
    assert len(service.resume_calls) == 1
    assert service.resume_calls[0][1].decision == ApprovalStatus.approved
    assert service.resume_calls[0][1].content_hash == service.state.prepared_email.content_hash


def test_request_changes_submits_revised_content_for_fresh_approval():
    service = StubWorkflowService()
    app = AppTest.from_file(APP_PATH, default_timeout=20)
    app.session_state[SERVICE_KEY] = service
    app.session_state[STATE_KEY] = service.state
    app.run()
    app.radio[0].set_value("Human review").run()
    app.text_input(key="review_change_request").set_value("Clarify the limitations")
    app.text_input(key="review_revised_recipient").set_value("new-review@example.test")
    app.text_input(key="review_revised_subject").set_value("Revised synthetic review")
    app.text_area(key="review_revised_body").set_value("Revised synthetic evidence review.")
    next(
        button
        for button in app.button
        if button.label == "Submit changes for fresh approval"
    ).click().run()

    assert not app.exception
    assert len(service.resume_calls) == 1
    decision = service.resume_calls[0][1]
    assert decision.decision == ApprovalStatus.request_changes
    assert decision.change_request == "Clarify the limitations"
    assert decision.revised_recipient == "new-review@example.test"
    assert decision.revised_subject == "Revised synthetic review"
    assert decision.revised_body == "Revised synthetic evidence review."


def test_rejection_uses_existing_resume_without_approval():
    service = StubWorkflowService()
    app = AppTest.from_file(APP_PATH, default_timeout=20)
    app.session_state[SERVICE_KEY] = service
    app.session_state[STATE_KEY] = service.state
    app.run()
    app.radio[0].set_value("Human review").run()
    app.checkbox[1].set_value(True)
    next(button for button in app.button if button.label == "Reject").click().run()

    assert not app.exception
    assert len(service.resume_calls) == 1
    assert service.resume_calls[0][1].decision == ApprovalStatus.rejected


@pytest.mark.parametrize(
    "question,start_date,end_date,evidence_mode,recipient,message",
    [
        ("Synthetic question", date(2026, 1, 2), date(2026, 1, 1), "synthetic", "review@example.test", "must not be after"),
        (" ", date(2026, 1, 1), date(2026, 1, 2), "synthetic", "review@example.test", "question is required"),
        ("Synthetic question", date(2026, 1, 1), date(2026, 1, 2), "pubmed", "review@example.test", "Unsupported evidence"),
        ("Synthetic question", date(2026, 1, 1), date(2026, 1, 2), "synthetic", "invalid", "valid review recipient"),
    ],
)
def test_workflow_service_rejects_invalid_inputs_before_starting(
    question,
    start_date,
    end_date,
    evidence_mode,
    recipient,
    message,
):
    class NeverStarted:
        def __init__(self, settings):
            pytest.fail("Workflow must not be constructed for invalid dates")

    service = WorkflowService(
        settings_factory=lambda: Settings(_env_file=None),
        workflow_factory=NeverStarted,
    )
    with pytest.raises(ValueError, match=message):
        service.run_workflow(
            research_question=question,
            start_date=start_date,
            end_date=end_date,
            evidence_mode=evidence_mode,
            recipient=recipient,
        )


def test_synthetic_workflow_integration_reaches_approval_without_delivery(tmp_path):
    records = load_synthetic_dataset("data/synthetic_clinical_abstracts.json")
    delivery_calls = []

    class StaticSearch:
        def run(self, question, *, date_range=None):
            return SearchAgentOutput(
                research_question=question,
                synthetic_records=records,
                pubmed_records=[],
            )

    class BlockDelivery:
        def deliver(self, *args, **kwargs):
            delivery_calls.append((args, kwargs))
            raise AssertionError("Synthetic frontend integration must not deliver")

    settings = Settings(
        _env_file=None,
        synthetic_only=True,
        groq_enabled=False,
        opik_enabled=False,
        workflow_checkpoint_path=tmp_path / "workflow.sqlite",
        delivery_ledger_path=tmp_path / "delivery.sqlite",
    )
    service = WorkflowService(
        settings_factory=lambda: settings,
        workflow_factory=lambda current: ClinicalEvidenceWorkflow(
            settings=current,
            search_agent=StaticSearch(),
            gmail_delivery=BlockDelivery(),
        ),
    )
    result = service.run_workflow(
        research_question="Metformin cardiovascular outcomes",
        start_date=date(2015, 1, 1),
        end_date=date(2026, 12, 20),
        evidence_mode="synthetic",
        recipient="review@example.test",
        thread_id="ui-synthetic-integration",
    )

    decisions = {item.record_id: item.decision for item in result.eligibility_decisions}
    assert len(result.search_results) == 8
    assert decisions == {
        "SYN001": ScreeningStatus.include,
        "SYN002": ScreeningStatus.include,
        "SYN003": ScreeningStatus.needs_review,
        "SYN004": ScreeningStatus.exclude,
        "SYN005": ScreeningStatus.exclude,
        "SYN006": ScreeningStatus.exclude,
        "SYN007": ScreeningStatus.exclude,
        "SYN008": ScreeningStatus.include,
    }
    assert result.summary is not None
    assert {row.record_id for row in result.summary.evidence_table.rows} == {
        "SYN001",
        "SYN002",
        "SYN008",
    }
    assert all(citation in {item.record_id for item in result.search_results} for citation in result.summary.citations)
    assert result.workflow_status == "awaiting_approval"
    assert result.email_delivery.status.value == "not_sent"
    assert not delivery_calls
