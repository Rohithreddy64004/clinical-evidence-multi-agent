import pytest
from pydantic import ValidationError

from clinical_evidence.agents.critic import CriticAgent
from clinical_evidence.agents.eligibility import EligibilityAgent
from clinical_evidence.agents.search import SearchAgent
from clinical_evidence.agents.summarizer import SummarizerAgent
from clinical_evidence.config import Settings
from clinical_evidence.models import (
    EvidenceRecord,
    EvidenceSource,
    ScreeningStatus,
    StudySummary,
)
from clinical_evidence.retrieval.dataset import load_synthetic_dataset


class FakeSyntheticStore:
    def __init__(self, records):
        self.records = records

    def search(self, question, top_k=8):
        return self.records[:top_k]


class FakePubMedClient:
    def __init__(self, records=None, error=None):
        self.records = records or []
        self.error = error

    def search(self, question, *, date_range=None):
        self.date_range = date_range
        if self.error:
            raise self.error
        return self.records


def synthetic_records():
    return load_synthetic_dataset("data/synthetic_clinical_abstracts.json")


def test_expected_synthetic_eligibility_decisions():
    records = synthetic_records()
    output = EligibilityAgent().run(records)

    decisions = {
        decision.record_id: decision.decision
        for decision in output.decisions
    }
    assert {
        record_id for record_id, decision in decisions.items()
        if decision == ScreeningStatus.include
    } == {"SYN001", "SYN002", "SYN008"}
    assert {
        record_id for record_id, decision in decisions.items()
        if decision == ScreeningStatus.exclude
    } == {"SYN004", "SYN005", "SYN006", "SYN007"}
    assert {
        record_id for record_id, decision in decisions.items()
        if decision == ScreeningStatus.needs_review
    } == {"SYN003"}


def test_every_decision_has_supported_status_details():
    records = synthetic_records()
    output = EligibilityAgent().run(records)
    for decision in output.decisions:
        assert decision.record_id
        assert decision.supporting_source_text
        assert decision.reason.criteria
        if decision.decision == ScreeningStatus.exclude:
            assert decision.reason.failed_rule
        if decision.decision == ScreeningStatus.needs_review:
            assert decision.reason.missing_information


def test_missing_sample_size_creates_needs_review():
    record = EvidenceRecord(
        record_id="SYN999",
        title="Randomized trial",
        abstract="This randomized trial included adults with type 2 diabetes receiving metformin. The cardiovascular outcome was stroke.",
        source_text="This randomized trial included adults with type 2 diabetes receiving metformin. The cardiovascular outcome was stroke.",
        source_type=EvidenceSource.synthetic,
        publication_year=2024,
    )
    decision = EligibilityAgent().screen(record)
    assert decision.decision == ScreeningStatus.needs_review
    assert "total sample size" in " ".join(decision.reason.missing_information).lower()


def test_randomized_study_without_control_comparator_needs_review():
    record = EvidenceRecord(
        record_id="SYN998",
        title="Randomized study of metformin",
        abstract=(
            "A randomized study included 120 adults with type 2 diabetes receiving "
            "metformin. Cardiovascular outcomes were recorded."
        ),
        source_text=(
            "A randomized study included 120 adults with type 2 diabetes receiving "
            "metformin. Cardiovascular outcomes were recorded."
        ),
        source_type=EvidenceSource.synthetic,
        publication_year=2024,
    )

    decision = EligibilityAgent().screen(record)

    assert decision.decision == ScreeningStatus.needs_review
    assert "controlled comparator" in " ".join(decision.reason.missing_information)


def test_explicitly_non_randomized_study_is_excluded():
    record = EvidenceRecord(
        record_id="SYN997",
        title="Non-randomized metformin study",
        abstract=(
            "This non-randomized controlled study included 120 adults with type 2 "
            "diabetes receiving metformin. Cardiovascular outcomes were recorded."
        ),
        source_text=(
            "This non-randomized controlled study included 120 adults with type 2 "
            "diabetes receiving metformin. Cardiovascular outcomes were recorded."
        ),
        source_type=EvidenceSource.synthetic,
        publication_year=2024,
    )

    decision = EligibilityAgent().screen(record)

    assert decision.decision == ScreeningStatus.exclude
    assert "not randomized" in decision.reason.failed_rule


def test_search_agent_separates_synthetic_and_pubmed():
    synthetic = synthetic_records()
    pubmed = EvidenceRecord(
        record_id="PMID:12345",
        pmid="12345",
        title="PubMed title",
        abstract="Randomized adults.",
        source_text="Randomized adults.",
        source_type=EvidenceSource.pubmed,
        publication_year=2024,
    )
    agent = SearchAgent(
        settings=Settings(_env_file=None, synthetic_only=False),
        synthetic_store=FakeSyntheticStore(synthetic),
        pubmed_client=FakePubMedClient([pubmed]),
    )
    output = agent.run("metformin cardiovascular")
    assert all(r.source_type == EvidenceSource.synthetic for r in output.synthetic_records)
    assert all(r.source_type == EvidenceSource.pubmed for r in output.pubmed_records)
    assert agent.pubmed_client.date_range is None


def test_search_agent_passes_publication_date_range_to_pubmed():
    pubmed_client = FakePubMedClient()
    agent = SearchAgent(
        settings=Settings(_env_file=None, synthetic_only=False),
        synthetic_store=FakeSyntheticStore(synthetic_records()),
        pubmed_client=pubmed_client,
    )

    agent.run("metformin cardiovascular", date_range="2021 to 2024")

    assert pubmed_client.date_range == "2021 to 2024"


def test_search_agent_empty_results_and_retrieval_failure():
    agent = SearchAgent(
        settings=Settings(_env_file=None, synthetic_only=False),
        synthetic_store=FakeSyntheticStore([]),
        pubmed_client=FakePubMedClient(error=RuntimeError("temporary failure")),
    )
    output = agent.run("no matching evidence")
    assert output.synthetic_records == []
    assert output.pubmed_records == []
    assert len(output.failures) == 1


def test_search_agent_synthetic_only_never_calls_pubmed():
    pubmed = FakePubMedClient([EvidenceRecord(
        record_id="PMID:1",
        pmid="1",
        title="Should not appear",
        abstract="Abstract",
        source_text="Abstract",
        source_type=EvidenceSource.pubmed,
    )])
    agent = SearchAgent(
        settings=Settings(_env_file=None, synthetic_only=True),
        synthetic_store=FakeSyntheticStore(synthetic_records()),
        pubmed_client=pubmed,
    )
    output = agent.run("metformin")
    assert output.pubmed_records == []
    assert output.failures == []


def test_summarizer_only_summarizes_included_records():
    records = synthetic_records()
    eligibility = EligibilityAgent().run(records)
    output = SummarizerAgent().run(
        "metformin cardiovascular outcomes",
        eligibility.included,
    )
    assert output.report is not None
    assert len(output.evidence_table.rows) == 3
    assert {row.record_id for row in output.evidence_table.rows} == {
        "SYN001", "SYN002", "SYN008"
    }
    assert all(row.citation.startswith("SYN") for row in output.evidence_table.rows)
    assert all(row.sample_size is not None for row in output.evidence_table.rows)


def test_summarizer_duration_ignores_age_range_and_uses_reported_follow_up():
    records = synthetic_records()
    summarized = {
        row.record_id: row.duration
        for row in (
            SummarizerAgent._summarize(record)
            for record in records
            if record.record_id in {"SYN001", "SYN002", "SYN008"}
        )
    }

    assert summarized == {
        "SYN001": "18 months",
        "SYN002": "18 months",
        "SYN008": "12 months",
    }


def test_critic_passes_supported_summary():
    records = synthetic_records()
    eligibility = EligibilityAgent().run(records)
    summary = SummarizerAgent().run("metformin", eligibility.included)
    critic = CriticAgent().run(
        summary.report,
        eligibility.decisions,
        records,
    )
    assert critic.approved is True
    assert critic.revision_required is False


def test_critic_rejects_report_without_limitations():
    records = synthetic_records()
    eligibility = EligibilityAgent().run(records)
    report = SummarizerAgent(
        Settings(_env_file=None, groq_enabled=False),
    ).run("metformin", eligibility.included).report
    report.limitations = []
    report.synthesis = "Three included studies reported cardiovascular outcomes."

    critic = CriticAgent(
        Settings(_env_file=None, groq_enabled=False),
    ).run(report, eligibility.decisions, records)

    assert critic.approved is False
    assert critic.revision_required is True
    assert critic.missing_limitations == [
        "The report does not disclose evidence limitations."
    ]


def test_critic_detects_incorrect_citation_and_excluded_study():
    records = synthetic_records()
    eligibility = EligibilityAgent().run(records)
    summary = SummarizerAgent().run("metformin", eligibility.included)
    report = summary.report
    report.evidence_table.rows.append(
        StudySummary(record_id="SYN004", citation="wrong", sample_size=180)
    )
    critic = CriticAgent().run(report, eligibility.decisions, records)
    assert critic.approved is False
    assert critic.revision_required is True
    assert critic.incorrect_eligibility_decisions
    assert critic.missing_citations


def test_critic_detects_unsupported_sample_size():
    records = synthetic_records()
    eligibility = EligibilityAgent().run(records)
    summary = SummarizerAgent().run("metformin", eligibility.included)
    report = summary.report
    report.evidence_table.rows[0].sample_size = 999
    critic = CriticAgent().run(report, eligibility.decisions, records)
    assert critic.approved is False
    assert critic.incorrect_sample_sizes


def test_invalid_study_summary_is_rejected():
    with pytest.raises(ValidationError):
        StudySummary(record_id="SYN001", citation="SYN001", sample_size=0)
