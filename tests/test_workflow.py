import pytest

from clinical_evidence.delivery.gmail import create_email_draft
from clinical_evidence.agents.eligibility import EligibilityAgent, EligibilityOutput
from clinical_evidence.agents.search import SearchAgentOutput
from clinical_evidence.agents.summarizer import SummarizerAgent
from clinical_evidence.config import Settings
from clinical_evidence.models import (
    ApprovalStatus,
    CriticResult,
    DeliveryRecord,
    DeliveryStatus,
    EvidenceTable,
    EvidenceRecord,
    EvidenceSource,
    HumanApprovalInput,
)
from clinical_evidence.retrieval.dataset import load_synthetic_dataset
from clinical_evidence.workflow.graph import ClinicalEvidenceWorkflow


class FakeSearchAgent:
    def __init__(self, records=None, failures=None, error=None):
        self.records = records or []
        self.failures = failures or []
        self.error = error
        self.date_ranges = []

    def run(self, question, *, date_range=None):
        self.date_ranges.append(date_range)
        if self.error:
            raise self.error
        return SearchAgentOutput(
            research_question=question,
            synthetic_records=[r for r in self.records if r.source_type == EvidenceSource.synthetic],
            pubmed_records=[r for r in self.records if r.source_type == EvidenceSource.pubmed],
            failures=self.failures,
        )


class FakeEligibilityAgent:
    def __init__(self, output=None, error=None):
        self.output = output
        self.error = error

    def run(self, records):
        if self.error:
            raise self.error
        if self.output is not None:
            return self.output
        raise TypeError("fake eligibility output was not configured")


class FakeCriticAgent:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def run(self, report, decisions, records):
        self.calls += 1
        if len(self.results) > 1:
            return self.results.pop(0)
        return self.results[0]


class RevisionAwareSummarizer(SummarizerAgent):
    def __init__(self, *, remain_invalid=False, revision_mutation=None):
        super().__init__(Settings(_env_file=None, groq_enabled=False))
        self.remain_invalid = remain_invalid
        self.revision_mutation = revision_mutation
        self.revision_feedbacks = []
        self.previous_summaries = []

    def run(
        self,
        research_question,
        included,
        date_range="No PubMed date range specified",
        *,
        revision_feedback=None,
        previous_summary=None,
    ):
        self.revision_feedbacks.append(revision_feedback)
        self.previous_summaries.append(previous_summary)
        output = super().run(
            research_question,
            included,
            date_range,
            revision_feedback=revision_feedback,
            previous_summary=previous_summary,
        )
        if revision_feedback is None:
            output.report.synthesis = (
                "The treatment definitively causes a cardiovascular benefit."
            )
        elif self.remain_invalid:
            output.report.synthesis = (
                "The treatment definitively causes a cardiovascular harm."
            )
        elif self.revision_mutation == "missing_evidence":
            table = EvidenceTable(rows=output.report.evidence_table.rows[:-1])
            output.report.evidence_table = table
            output.evidence_table = table
        elif self.revision_mutation == "incorrect_included_id":
            rows = list(output.report.evidence_table.rows)
            rows[-1] = rows[-1].model_copy(
                update={"record_id": "SYN004", "citation": "SYN004"}
            )
            table = EvidenceTable(rows=rows)
            output.report.evidence_table = table
            output.evidence_table = table
        elif self.revision_mutation == "source_category":
            output.report.synthetic_records = []
            output.report.pubmed_records = [included[0]]
        elif self.revision_mutation == "citation_id":
            rows = list(output.report.evidence_table.rows)
            rows[0] = rows[0].model_copy(update={"citation": "SYN999"})
            table = EvidenceTable(rows=rows)
            output.report.evidence_table = table
            output.evidence_table = table
        elif self.revision_mutation == "study_details":
            rows = list(output.report.evidence_table.rows)
            rows[0] = rows[0].model_copy(update={"sample_size": 999})
            table = EvidenceTable(rows=rows)
            output.report.evidence_table = table
            output.evidence_table = table
        return output


class FakeDelivery:
    def __init__(self):
        self.calls = []

    def deliver(self, draft, approved_content_hash):
        self.calls.append((draft, approved_content_hash))
        assert draft.content_hash == approved_content_hash
        return DeliveryRecord(
            status=DeliveryStatus.sent,
            idempotency_key=draft.content_hash,
            gmail_message_id="fake-message-id",
        )


def synthetic_records():
    return load_synthetic_dataset("data/synthetic_clinical_abstracts.json")


def build_real_workflow(
    critic=None,
    search=None,
    eligibility=None,
    gmail_delivery=None,
    checkpoint_path=None,
    summarizer=None,
):
    from clinical_evidence.agents.critic import CriticAgent
    from clinical_evidence.agents.eligibility import EligibilityAgent
    from clinical_evidence.agents.search import SearchAgent
    from clinical_evidence.agents.summarizer import SummarizerAgent

    settings = Settings(_env_file=None, synthetic_only=True)
    if checkpoint_path is not None:
        settings.workflow_checkpoint_path = checkpoint_path
        settings.delivery_ledger_path = checkpoint_path.with_name("delivery.sqlite")
    records = synthetic_records()
    search = search or SearchAgent(
        settings,
        synthetic_store=FakeStore(records),
    )
    return ClinicalEvidenceWorkflow(
        settings=settings,
        search_agent=search,
        eligibility_agent=eligibility or EligibilityAgent(),
        summarizer_agent=summarizer or SummarizerAgent(),
        critic_agent=critic or CriticAgent(),
        gmail_delivery=gmail_delivery or FakeDelivery(),
    )


class FakeStore:
    def __init__(self, records):
        self.records = records

    def search(self, question, top_k=8):
        return self.records[:top_k]


def failed_critic(issue="unsupported claim"):
    return CriticResult(
        approved=False,
        revision_required=True,
        unresolved_issues=[issue],
        unsupported_statements=[issue],
    )


def test_successful_synthetic_end_to_end_workflow():
    delivery = FakeDelivery()
    result = build_real_workflow(gmail_delivery=delivery).run(
        "metformin cardiovascular outcomes",
        recipient="researcher@example.test",
    )

    assert result.workflow_status == "awaiting_approval"
    assert result.validation_status == "valid"
    assert result.revision_count == 0
    assert result.prepared_email is not None
    assert result.human_approval.status == ApprovalStatus.pending
    assert delivery.calls == []
    assert result.summary is not None
    assert {row.record_id for row in result.summary.evidence_table.rows} == {
        "SYN001", "SYN002", "SYN008"
    }
    assert {decision.record_id for decision in result.eligibility_decisions if decision.decision.value == "include"} == {
        "SYN001", "SYN002", "SYN008"
    }
    assert all(r.source_type == EvidenceSource.synthetic for r in result.search_results)
    assert all(row.citation.startswith("SYN") for row in result.summary.evidence_table.rows)


def test_workflow_preserves_requested_date_range_in_report():
    search = FakeSearchAgent(records=synthetic_records())
    requested_range = "2021-12-18 to 2026-12-18"

    result = build_real_workflow(search=search).run(
        "metformin cardiovascular outcomes",
        recipient="researcher@example.test",
        date_range=requested_range,
    )

    assert search.date_ranges == [requested_range]
    assert result.summary.date_range == requested_range


@pytest.mark.parametrize("missing_range", [None, "", "   "])
def test_missing_workflow_date_range_uses_unfiltered_default(missing_range):
    search = FakeSearchAgent(records=synthetic_records())

    result = build_real_workflow(search=search).run(
        "metformin cardiovascular outcomes",
        recipient="researcher@example.test",
        date_range=missing_range,
    )

    assert search.date_ranges == ["No PubMed date range specified"]
    assert result.summary.date_range == "No PubMed date range specified"


def test_critic_failure_then_one_successful_revision():
    summarizer = RevisionAwareSummarizer()
    result = build_real_workflow(summarizer=summarizer).run(
        "metformin cardiovascular outcomes",
        recipient="researcher@example.test",
    )

    assert result.revision_count == 1
    assert result.workflow_status == "awaiting_approval"
    assert result.validation_status == "valid"
    assert summarizer.revision_feedbacks[0] is None
    feedback = summarizer.revision_feedbacks[1]
    assert feedback is not None
    assert feedback.unresolved_issues
    assert summarizer.previous_summaries[1] is not None
    assert summarizer.previous_summaries[1].synthesis.startswith(
        "The treatment definitively causes"
    )
    assert "definitively causes" not in result.summary.synthesis


def test_critic_failure_after_revision_stops():
    summarizer = RevisionAwareSummarizer(remain_invalid=True)
    delivery = FakeDelivery()
    result = build_real_workflow(
        summarizer=summarizer,
        gmail_delivery=delivery,
    ).run(
        "metformin cardiovascular outcomes",
        recipient="researcher@example.test",
    )

    assert len(summarizer.revision_feedbacks) == 2
    assert result.revision_count == 1
    assert result.workflow_status == "failed"
    assert result.validation_status == "stopped"
    assert any("unsupported causal" in issue for issue in result.execution_errors)
    assert delivery.calls == []


@pytest.mark.parametrize(
    "revision_mutation",
    [
        "missing_evidence",
        "incorrect_included_id",
        "source_category",
        "citation_id",
        "study_details",
    ],
)
def test_revision_revalidates_report_against_included_sources(revision_mutation):
    delivery = FakeDelivery()
    summarizer = RevisionAwareSummarizer(revision_mutation=revision_mutation)
    result = build_real_workflow(
        summarizer=summarizer,
        gmail_delivery=delivery,
    ).run(
        "metformin cardiovascular outcomes",
        recipient="researcher@example.test",
    )

    assert result.workflow_status == "failed"
    assert result.validation_status == "stopped"
    assert result.revision_count == 1
    assert any("revision failed" in error for error in result.execution_errors)
    assert result.prepared_email is None
    assert delivery.calls == []


def test_search_failure_is_structured():
    search = FakeSearchAgent(error=RuntimeError("PubMed unavailable"))
    result = build_real_workflow(search=search).run(
        "metformin",
        recipient="researcher@example.test",
    )

    assert result.workflow_status == "failed"
    assert result.validation_status == "stopped"
    assert any("search node failed" in error for error in result.execution_errors)


def test_empty_retrieval_is_structured():
    result = build_real_workflow(
        search=FakeSearchAgent(records=[]),
    ).run("no evidence", recipient="researcher@example.test")

    assert result.workflow_status == "failed"
    assert result.validation_status == "stopped"
    assert "empty retrieval: no evidence was retrieved" in result.execution_errors


def test_partial_retrieval_failure_is_not_reported_as_success():
    search = FakeSearchAgent(
        records=synthetic_records(),
        failures=["PubMed retrieval failed: network unavailable"],
    )
    result = build_real_workflow(search=search).run(
        "metformin",
        recipient="researcher@example.test",
    )
    assert result.workflow_status == "failed"
    assert result.summary is None
    assert any("PubMed retrieval failed" in error for error in result.execution_errors)


def test_invalid_agent_output_is_structured():
    search = FakeSearchAgent(records=synthetic_records())
    result = build_real_workflow(
        search=search,
        eligibility=FakeEligibilityAgent(error=RuntimeError("invalid agent output")),
    ).run("metformin", recipient="researcher@example.test")

    assert result.workflow_status == "failed"
    assert result.validation_status == "stopped"
    assert any("eligibility node failed" in error for error in result.execution_errors)


def test_eligibility_cannot_route_excluded_study_into_summary():
    records = synthetic_records()
    correct = EligibilityAgent().run(records)
    invalid_output = EligibilityOutput(
        decisions=correct.decisions,
        included=records,
        excluded=correct.excluded,
        needs_review=correct.needs_review,
    )
    search = FakeSearchAgent(records=records)
    result = build_real_workflow(
        search=search,
        eligibility=FakeEligibilityAgent(output=invalid_output),
    ).run("metformin", recipient="researcher@example.test")
    assert result.workflow_status == "failed"
    assert result.summary is None
    assert any("Eligibility included list" in error for error in result.execution_errors)


def test_empty_research_question_is_rejected():
    result = build_real_workflow().run("   ", recipient="researcher@example.test")
    assert result.workflow_status == "failed"
    assert result.validation_status == "invalid"
    assert "research_question cannot be empty" in result.execution_errors


def test_synthetic_only_and_source_separation():
    result = build_real_workflow().run("metformin", recipient="researcher@example.test")
    assert result.synthetic_only is True
    assert result.pubmed_retrieval_results == []
    assert all(r.source_type == EvidenceSource.synthetic for r in result.search_results)


def test_missing_recipient_blocks_workflow():
    result = build_real_workflow().run("metformin")
    assert result.workflow_status == "failed"
    assert "recipient is required" in result.execution_errors[0]
