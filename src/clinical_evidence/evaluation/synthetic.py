"""Explainable metrics for the versioned fictional evaluation dataset."""

import json
from pathlib import Path
from typing import Literal

from pydantic import Field

from clinical_evidence.agents.critic import CriticAgent
from clinical_evidence.agents.eligibility import EligibilityAgent
from clinical_evidence.agents.summarizer import SummarizerAgent
from clinical_evidence.config import Settings
from clinical_evidence.models import StrictModel
from clinical_evidence.retrieval.dataset import load_synthetic_dataset

DEFAULT_LABELS_PATH = Path("data/evaluation/eligibility_labels_v1.json")


class SyntheticEvaluation(StrictModel):
    dataset_version: str
    evaluated_record_count: int = Field(ge=0)
    eligibility_accuracy: float = Field(ge=0, le=1)
    include_precision: float = Field(ge=0, le=1)
    include_recall: float = Field(ge=0, le=1)
    citation_validation_rate: float = Field(ge=0, le=1)
    valid_citation_count: int = Field(ge=0)
    citation_count: int = Field(ge=0)
    source_separation_valid: bool
    critic_approved_supported_summary: bool
    critic_detected_unsupported_claim: bool
    evaluation_scope: Literal["fictional_synthetic_records_only"] = (
        "fictional_synthetic_records_only"
    )


def evaluate_synthetic_dataset(
    dataset_path: str | Path = "data/synthetic_clinical_abstracts.json",
    labels_path: str | Path = DEFAULT_LABELS_PATH,
) -> SyntheticEvaluation:
    settings = Settings(
        _env_file=None,
        synthetic_only=True,
        groq_enabled=False,
        opik_enabled=False,
    )
    labels_payload = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    expected: dict[str, str] = labels_payload["expected_eligibility"]
    records = load_synthetic_dataset(dataset_path)
    if {record.record_id for record in records} != set(expected):
        raise ValueError("Evaluation labels must cover exactly the supplied records")

    eligibility = EligibilityAgent().run(records)
    actual = {
        decision.record_id: decision.decision.value
        for decision in eligibility.decisions
    }
    if set(actual) != set(expected):
        raise ValueError("Eligibility output must cover exactly the supplied records")

    accuracy = sum(actual[key] == expected[key] for key in expected) / len(expected)
    true_positive = sum(
        actual[key] == "include" and expected[key] == "include"
        for key in expected
    )
    predicted_positive = sum(value == "include" for value in actual.values())
    actual_positive = sum(value == "include" for value in expected.values())
    precision = true_positive / predicted_positive if predicted_positive else 0.0
    recall = true_positive / actual_positive if actual_positive else 0.0

    summary = SummarizerAgent(settings).run(
        "Metformin and cardiovascular outcomes",
        eligibility.included,
    ).report
    if summary is None:
        raise ValueError("Summarizer did not return a report for included studies")

    source_by_id = {record.record_id: record for record in records}
    citations = [row.citation for row in summary.evidence_table.rows]
    valid_citations = sum(
        citation == row.record_id
        or (
            source_by_id.get(row.record_id) is not None
            and source_by_id[row.record_id].pmid is not None
            and citation == f"PMID:{source_by_id[row.record_id].pmid}"
        )
        for row, citation in zip(summary.evidence_table.rows, citations, strict=True)
    )

    critic = CriticAgent(settings)
    supported_result = critic.run(summary, eligibility.decisions, records)
    unsupported_report = summary.model_copy(deep=True)
    unsupported_report.synthesis += " The treatment causes a definitive benefit."
    unsupported_result = critic.run(
        unsupported_report,
        eligibility.decisions,
        records,
    )

    report_synthetic_ids = {record.record_id for record in summary.synthetic_records}
    report_pubmed_ids = {record.record_id for record in summary.pubmed_records}
    expected_included = {
        record.record_id for record in eligibility.included
    }
    source_separation_valid = (
        report_synthetic_ids == expected_included
        and not report_pubmed_ids
        and all(
            record.source_type.value == "synthetic"
            for record in summary.synthetic_records
        )
        and not (report_synthetic_ids & report_pubmed_ids)
        and {row.record_id for row in summary.evidence_table.rows}
        == expected_included
    )

    return SyntheticEvaluation(
        dataset_version=labels_payload["version"],
        evaluated_record_count=len(records),
        eligibility_accuracy=accuracy,
        include_precision=precision,
        include_recall=recall,
        citation_validation_rate=(
            valid_citations / len(citations) if citations else 1.0
        ),
        valid_citation_count=valid_citations,
        citation_count=len(citations),
        source_separation_valid=source_separation_valid,
        critic_approved_supported_summary=supported_result.approved,
        critic_detected_unsupported_claim=(
            not unsupported_result.approved
            and bool(unsupported_result.contradictions)
        ),
    )


def main() -> None:
    print(evaluate_synthetic_dataset().model_dump_json(indent=2))


if __name__ == "__main__":
    main()
