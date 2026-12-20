import pytest
from pydantic import ValidationError

from clinical_evidence.models import (
    ApprovalRecord,
    ApprovalStatus,
    CriticResult,
    DeliveryRecord,
    DeliveryStatus,
    EvidenceRecord,
    EvidenceSource,
    ResearchReport,
    ScreeningDecision,
    ScreeningReason,
    ScreeningStatus,
    StudySummary,
    WorkflowState,
)


def synthetic_record() -> EvidenceRecord:
    return EvidenceRecord(
        record_id="SYN001",
        title="Randomized trial",
        abstract="Adults with type 2 diabetes received metformin.",
        source_text="Adults with type 2 diabetes received metformin.",
        source_type=EvidenceSource.synthetic,
        publication_year=2020,
    )


def test_enum_values_are_strict_and_expected():
    assert {item.value for item in EvidenceSource} == {"synthetic", "pubmed"}
    assert {item.value for item in ScreeningStatus} == {"include", "exclude", "needs_review"}
    assert {item.value for item in ApprovalStatus} == {
        "pending", "approved", "rejected", "request_changes"
    }
    assert {item.value for item in DeliveryStatus} == {
        "not_sent", "sending", "sent", "failed", "uncertain"
    }


def test_synthetic_evidence_record():
    record = synthetic_record()
    assert record.source_type == EvidenceSource.synthetic
    assert record.record_id == "SYN001"


def test_pubmed_evidence_requires_pmid_and_rejects_bad_url():
    with pytest.raises(ValidationError):
        EvidenceRecord(
            record_id="PM001",
            title="PubMed title",
            abstract="Abstract",
            source_text="Abstract",
            source_type=EvidenceSource.pubmed,
        )
    with pytest.raises(ValidationError):
        EvidenceRecord(
            record_id="PM001",
            title="PubMed title",
            abstract="Abstract",
            source_text="Abstract",
            source_type=EvidenceSource.pubmed,
            pmid="123",
            url="not-a-url",
        )


def test_screening_decision_requires_failed_rule_or_missing_information():
    with pytest.raises(ValidationError):
        ScreeningDecision(
            record_id="SYN001",
            decision=ScreeningStatus.exclude,
            reason=ScreeningReason(explanation="Not eligible"),
            supporting_source_text="Animal study",
        )
    with pytest.raises(ValidationError):
        ScreeningDecision(
            record_id="SYN001",
            decision=ScreeningStatus.needs_review,
            reason=ScreeningReason(explanation="Details unclear"),
            supporting_source_text="Sample size unclear",
        )


def test_study_summary_accepts_missing_information():
    summary = StudySummary(record_id="SYN001", citation="SYN001")
    assert summary.population == "Not reported"
    assert summary.sample_size is None


def test_critic_requires_revision_for_failed_validation():
    with pytest.raises(ValidationError):
        CriticResult(approved=False)
    critic = CriticResult(
        approved=False,
        revision_required=True,
        unsupported_statements=["Claim lacks a citation"],
    )
    assert critic.revision_required is True


def test_research_report_keeps_source_categories_separate():
    report = ResearchReport(
        research_question="Metformin cardiovascular outcomes",
        search_date="2026-12-18",
        date_range="2021-12-18 to 2026-12-18",
        synthetic_records=[synthetic_record()],
        synthesis="No causal conclusion can be drawn.",
    )
    assert len(report.synthetic_records) == 1
    assert report.pubmed_records == []


def test_research_report_rejects_mixed_source_category():
    pubmed = EvidenceRecord(
        record_id="PM001",
        title="PubMed title",
        abstract="Abstract",
        source_text="Abstract",
        source_type=EvidenceSource.pubmed,
        pmid="12345",
    )
    with pytest.raises(ValidationError):
        ResearchReport(
            research_question="Question",
            search_date="2026-12-18",
            date_range="2026",
            synthetic_records=[pubmed],
            synthesis="Synthesis",
        )


def test_approval_record_requires_complete_approved_fields():
    with pytest.raises(ValidationError):
        ApprovalRecord(status=ApprovalStatus.approved)


def test_delivery_record_requires_message_id_when_sent():
    with pytest.raises(ValidationError):
        DeliveryRecord(status=DeliveryStatus.sent)


def test_workflow_state_defaults_to_synthetic_and_pending():
    state = WorkflowState(research_question="Metformin cardiovascular outcomes")
    assert state.synthetic_only is True
    assert state.revision_count == 0
    assert state.validation_status == "pending"
    assert state.human_approval.status == ApprovalStatus.pending
