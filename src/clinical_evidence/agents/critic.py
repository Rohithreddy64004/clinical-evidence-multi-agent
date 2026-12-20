"""Deterministic and optional semantic validation of study summaries."""

import re
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import Field, model_validator

from clinical_evidence.config import Settings
from clinical_evidence.exceptions import GroqStructuredOutputError
from clinical_evidence.llm.gemini_client import GeminiStructuredClient
from clinical_evidence.llm.groq_client import GroqStructuredClient
from clinical_evidence.llm.provider_chain import generate_with_fallback
from clinical_evidence.models import (
    AgentExecutionMetadata,
    CriticResult,
    EvidenceRecord,
    ResearchReport,
    ScreeningDecision,
    StrictModel,
)


class GroqCriticFinding(StrictModel):
    category: Literal[
        "unsupported_claim",
        "incorrect_citation",
        "contradiction",
        "missing_limitation",
        "overstated_conclusion",
        "source_mixing",
    ]
    description: str = Field(min_length=1)
    evidence_ids: list[str]


class GroqCriticResponse(StrictModel):
    approved: bool
    findings: list[GroqCriticFinding]

    @model_validator(mode="after")
    def validate_decision(self) -> "GroqCriticResponse":
        if self.approved and self.findings:
            raise ValueError("an approved critique cannot contain findings")
        if not self.approved and not self.findings:
            raise ValueError("a failed critique must identify findings")
        return self


class CriticAgent:
    def __init__(
        self,
        settings: Settings | None = None,
        groq_client: GroqStructuredClient | None = None,
        gemini_client: GeminiStructuredClient | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.groq_client = groq_client or GroqStructuredClient(self.settings)
        self.gemini_client = gemini_client or GeminiStructuredClient(self.settings)

    def run(
        self,
        report: ResearchReport,
        eligibility_decisions: list[ScreeningDecision],
        source_records: list[EvidenceRecord],
    ) -> CriticResult:
        started = perf_counter()
        self.groq_client.retry_count = 0
        result = self._run_deterministic(
            report,
            eligibility_decisions,
            source_records,
        )
        if not source_records:
            return self._with_execution_metadata(
                result,
                started,
                provider="deterministic_fallback",
                provider_status="not_needed",
                failure_category=None,
                fallback_used=False,
            )
        if not self.settings.groq_enabled:
            result = self._require_semantic_review_for_ai_summary(result, report)
            return self._with_execution_metadata(
                result,
                started,
                provider="deterministic_fallback",
                provider_status="disabled",
                failure_category=None,
                fallback_used=False,
            )
        included_ids = {
            decision.record_id
            for decision in eligibility_decisions
            if decision.decision.value == "include"
        }
        included_source_records = [
            record for record in source_records if record.record_id in included_ids
        ]
        attempt = generate_with_fallback(
            settings=self.settings,
            groq_client=self.groq_client,
            gemini_client=self.gemini_client,
            system_prompt=self._prompt(),
            user_payload={
                "research_question": report.research_question,
                "report": {
                    "synthesis": report.synthesis,
                    "evidence_table": report.evidence_table.model_dump(mode="json"),
                    "conflicting_findings": report.conflicting_findings,
                    "limitations": report.limitations,
                },
                "eligibility_decisions": [
                    {
                        "record_id": decision.record_id,
                        "decision": decision.decision.value,
                    }
                    for decision in eligibility_decisions
                ],
                "source_records": [
                    {
                        "record_id": record.record_id,
                        "source_type": record.source_type.value,
                        "abstract": record.source_text or record.abstract or "",
                    }
                    for record in included_source_records
                ],
            },
            response_model=GroqCriticResponse,
        )
        if attempt.response is None:
            result = self._require_semantic_review_for_ai_summary(result, report)
            return self._with_execution_metadata(
                result,
                started,
                provider=attempt.provider,
                provider_status=attempt.provider_status,
                failure_category=attempt.failure_category,
                fallback_failure_category=attempt.fallback_failure_category,
                fallback_used=attempt.fallback_used,
                model_name=attempt.model_name,
                retry_count=attempt.retry_count,
            )
        try:
            semantic_issues = self._validate_evidence_ids(
                attempt.response,
                included_source_records,
            )
            result = self._merge_semantic_findings(
                result,
                attempt.response,
                semantic_issues,
            )
        except GroqStructuredOutputError as error:
            result = self._require_semantic_review_for_ai_summary(result, report)
            return self._with_execution_metadata(
                result,
                started,
                provider="deterministic_fallback",
                provider_status="fallback",
                failure_category=attempt.failure_category or error.failure_category,
                fallback_failure_category=(
                    error.failure_category
                    if attempt.provider == "gemini"
                    else attempt.fallback_failure_category
                ),
                fallback_used=True,
                retry_count=attempt.retry_count,
            )
        return self._with_execution_metadata(
            result,
            started,
            provider=attempt.provider,
            provider_status=attempt.provider_status,
            failure_category=attempt.failure_category,
            fallback_failure_category=attempt.fallback_failure_category,
            fallback_used=attempt.fallback_used,
            model_name=attempt.model_name,
            retry_count=attempt.retry_count,
        )

    @staticmethod
    def _require_semantic_review_for_ai_summary(
        result: CriticResult,
        report: ResearchReport,
    ) -> CriticResult:
        metadata = report.execution_metadata
        if metadata is None or metadata.provider not in {"groq", "gemini"}:
            return result

        updates = result.model_dump()
        updates["approved"] = False
        updates["revision_required"] = True
        updates["unresolved_issues"] = list(dict.fromkeys(
            [
                *result.unresolved_issues,
                "Semantic review was unavailable for a Groq-generated summary.",
            ]
        ))
        return CriticResult.model_validate(updates)

    def _run_deterministic(
        self,
        report: ResearchReport,
        eligibility_decisions: list[ScreeningDecision],
        source_records: list[EvidenceRecord],
    ) -> CriticResult:
        issues: list[str] = []
        unsupported: list[str] = []
        missing_citations: list[str] = []
        contradictions: list[str] = []
        incorrect_sizes: list[str] = []
        mixing = False
        incorrect_eligibility: list[str] = []

        source_by_id = {record.record_id: record for record in source_records}
        allowed_ids = {
            decision.record_id
            for decision in eligibility_decisions
            if decision.decision.value == "include"
        }

        rows = report.evidence_table.rows
        row_ids = {row.record_id for row in rows}
        for row in rows:
            if row.record_id not in allowed_ids:
                incorrect_eligibility.append(
                    f"{row.record_id} was summarized but was not eligible"
                )
            if not row.citation:
                missing_citations.append(f"{row.record_id} has no citation")
            elif row.record_id in source_by_id:
                source = source_by_id[row.record_id]
                valid_citations = {row.record_id}
                if source.pmid:
                    valid_citations.add(f"PMID:{source.pmid}")
                if row.citation not in valid_citations:
                    missing_citations.append(
                        f"{row.record_id} uses a citation that does not match the source"
                    )

            source = source_by_id.get(row.record_id)
            if source is None:
                unsupported.append(f"No source record exists for {row.record_id}")
                continue

            source_text = source.source_text or source.abstract or ""
            if row.sample_size is not None:
                match = re.search(
                    r"(?:enrolled|randomized|randomised)\s+(?:exactly\s+)?(\d+)\b",
                    source_text,
                    re.IGNORECASE,
                )
                if not match:
                    match = re.search(
                        r"\b(\d+)\s+adults?\b",
                        source_text,
                        re.IGNORECASE,
                    )
                source_size = int(match.group(1)) if match else None
                if source_size is None or row.sample_size != source_size:
                    incorrect_sizes.append(
                        f"{row.record_id} sample size is not supported by the source abstract"
                    )

        synthetic_rows = [
            row for row in rows
            if row.record_id in source_by_id
            and source_by_id[row.record_id].source_type.value == "synthetic"
        ]
        pubmed_rows = [
            row for row in rows
            if row.record_id in source_by_id
            and source_by_id[row.record_id].source_type.value == "pubmed"
        ]
        if report.synthetic_records and report.pubmed_records:
            synthetic_ids = {record.record_id for record in report.synthetic_records}
            pubmed_ids = {record.record_id for record in report.pubmed_records}
            if synthetic_ids & pubmed_ids:
                mixing = True

        all_source_ids = set(source_by_id)
        extra_ids = row_ids - all_source_ids
        if extra_ids:
            unsupported.extend(f"No source for cited record {record_id}" for record_id in extra_ids)

        if synthetic_rows and pubmed_rows:
            for row in synthetic_rows:
                if row.record_id not in {r.record_id for r in report.synthetic_records}:
                    mixing = True
            for row in pubmed_rows:
                if row.record_id not in {r.record_id for r in report.pubmed_records}:
                    mixing = True

        for statement in (
            "causes",
            "proves",
            "significantly",
            "definitively",
        ):
            if statement in report.synthesis.lower():
                contradictions.append(
                    f"Synthesis uses unsupported causal or certainty language: {statement}"
                )

        missing_limitations = (
            []
            if report.limitations
            else ["The report does not disclose evidence limitations."]
        )
        issues.extend(unsupported)
        issues.extend(missing_citations)
        issues.extend(contradictions)
        issues.extend(incorrect_sizes)
        issues.extend(incorrect_eligibility)
        issues.extend(missing_limitations)
        if mixing:
            issues.append("Synthetic and PubMed evidence were mixed within one source category")

        passed = not issues
        return CriticResult(
            approved=passed,
            unsupported_statements=unsupported,
            incorrect_event_counts=[],
            incorrect_sample_sizes=incorrect_sizes,
            missing_citations=missing_citations,
            contradictions=contradictions,
            evidence_mixing_detected=mixing,
            incorrect_eligibility_decisions=incorrect_eligibility,
            missing_limitations=missing_limitations,
            overstated_conclusions=contradictions,
            unresolved_issues=[] if passed else issues,
            revision_required=not passed,
        )

    def _with_execution_metadata(
        self,
        result: CriticResult,
        started: float,
        *,
        provider: str,
        provider_status: str,
        failure_category: str | None,
        fallback_failure_category: str | None = None,
        fallback_used: bool,
        model_name: str | None = None,
        retry_count: int | None = None,
    ) -> CriticResult:
        return CriticResult.model_validate(
            {
                **result.model_dump(),
                "execution_metadata": AgentExecutionMetadata(
                    provider=provider,
                    model_name=model_name,
                    provider_status=provider_status,
                    provider_duration_ms=max(0.0, (perf_counter() - started) * 1000),
                    retry_count=(
                        self.groq_client.retry_count
                        if retry_count is None
                        else retry_count
                    ),
                    failure_category=failure_category,
                    fallback_failure_category=fallback_failure_category,
                    fallback_used=fallback_used,
                ).model_dump(),
            }
        )

    @staticmethod
    def _prompt() -> str:
        return Path(__file__).with_name("prompts").joinpath("critic.txt").read_text(
            encoding="utf-8"
        )

    @staticmethod
    def _validate_evidence_ids(
        response: GroqCriticResponse,
        source_records: list[EvidenceRecord],
    ) -> list[str]:
        source_ids = {record.record_id for record in source_records}
        invalid_ids = {
            evidence_id
            for finding in response.findings
            for evidence_id in finding.evidence_ids
            if evidence_id not in source_ids
        }
        if invalid_ids:
            raise GroqStructuredOutputError(
                "Groq critic referred to evidence outside the source set",
                "InvalidEvidenceIds",
            )
        return [
            f"{finding.category}: {finding.description}"
            + (
                f" [{', '.join(finding.evidence_ids)}]"
                if finding.evidence_ids
                else ""
            )
            for finding in response.findings
        ]

    @staticmethod
    def _merge_semantic_findings(
        result: CriticResult,
        response: GroqCriticResponse,
        semantic_issues: list[str],
    ) -> CriticResult:
        updates = result.model_dump()
        updates["approved"] = result.approved and response.approved
        updates["revision_required"] = not updates["approved"]
        updates["unresolved_issues"] = list(result.unresolved_issues) + semantic_issues
        updates["unsupported_statements"] = list(result.unsupported_statements)
        updates["missing_citations"] = list(result.missing_citations)
        updates["contradictions"] = list(result.contradictions)
        updates["missing_limitations"] = list(result.missing_limitations)
        updates["overstated_conclusions"] = list(result.overstated_conclusions)
        for finding in response.findings:
            text = f"{finding.description}"
            if finding.evidence_ids:
                text += f" [{', '.join(finding.evidence_ids)}]"
            if finding.category == "unsupported_claim":
                updates["unsupported_statements"].append(text)
            elif finding.category == "incorrect_citation":
                updates["missing_citations"].append(text)
            elif finding.category == "contradiction":
                updates["contradictions"].append(text)
            elif finding.category == "missing_limitation":
                updates["missing_limitations"].append(text)
            elif finding.category == "overstated_conclusion":
                updates["overstated_conclusions"].append(text)
            elif finding.category == "source_mixing":
                updates["evidence_mixing_detected"] = True
        return CriticResult.model_validate(updates)
