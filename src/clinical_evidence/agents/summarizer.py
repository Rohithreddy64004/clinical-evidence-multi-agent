"""Summarization of included evidence with validated Groq and Gemini providers."""

import re
from datetime import date
from pathlib import Path
from time import perf_counter

from pydantic import Field

from clinical_evidence.config import Settings
from clinical_evidence.exceptions import GroqStructuredOutputError
from clinical_evidence.llm.gemini_client import GeminiStructuredClient
from clinical_evidence.llm.groq_client import GroqStructuredClient
from clinical_evidence.llm.provider_chain import generate_with_fallback
from clinical_evidence.models import (
    AgentExecutionMetadata,
    CriticResult,
    EvidenceRecord,
    EvidenceTable,
    ResearchReport,
    StrictModel,
    StudySummary,
)


class SummarizerOutput(StrictModel):
    evidence_table: EvidenceTable = Field(default_factory=EvidenceTable)
    report: ResearchReport | None = None


class GroqCitation(StrictModel):
    passage_id: str = Field(min_length=1)


class GroqSummaryClaim(StrictModel):
    statement: str = Field(min_length=1)
    citations: list[GroqCitation]


class GroqSummaryResponse(StrictModel):
    synthesis: list[GroqSummaryClaim] = Field(min_length=1)
    conflicting_findings: list[GroqSummaryClaim]
    limitations: list[GroqSummaryClaim] = Field(min_length=1)


class SummarizerAgent:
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
        research_question: str,
        included: list[EvidenceRecord],
        date_range: str = "No PubMed date range specified",
        *,
        revision_feedback: CriticResult | None = None,
        previous_summary: ResearchReport | None = None,
    ) -> SummarizerOutput:
        if revision_feedback is not None and previous_summary is None:
            raise ValueError("Revision feedback requires the previous summary")

        started = perf_counter()
        self.groq_client.retry_count = 0
        rows = [self._summarize(record) for record in included]
        evidence_table = EvidenceTable(rows=rows)
        if rows:
            deterministic_synthesis = (
                f"The evidence table contains {len(rows)} included study"
                f"{'s' if len(rows) != 1 else ''}. "
                f"Included study citations: {', '.join(row.citation for row in rows)}. "
                "The findings are reported only at the study level; unlike outcomes "
                "and studies are not pooled."
            )
            deterministic_limitations = [
                "The summary is limited to information explicitly present in the abstracts.",
                "Missing confidence intervals and p values are not estimated or invented.",
            ]
        else:
            deterministic_synthesis = "No studies met the objective inclusion criteria."
            deterministic_limitations = [
                "No eligible study-level evidence was available for synthesis."
            ]

        synthesis = deterministic_synthesis
        conflicting_findings: list[str] = []
        limitations = deterministic_limitations
        if not rows:
            execution = self._execution_metadata(
                started,
                provider="deterministic_fallback",
                provider_status="not_needed",
                failure_category=None,
                fallback_used=False,
            )
        elif not self.settings.groq_enabled:
            execution = self._execution_metadata(
                started,
                provider="deterministic_fallback",
                provider_status="disabled",
                failure_category=None,
                fallback_used=False,
            )
        else:
            included_studies, passages_by_id = self._source_passages(included)
            user_payload: dict[str, object] = {
                "research_question": research_question,
                "included_studies": included_studies,
            }
            if revision_feedback is not None:
                user_payload["critic_feedback"] = revision_feedback.model_dump(
                    mode="json",
                    exclude={"execution_metadata"},
                )
                user_payload["previous_summary"] = {
                    "synthesis": previous_summary.synthesis,
                    "conflicting_findings": previous_summary.conflicting_findings,
                    "limitations": previous_summary.limitations,
                }
            attempt = generate_with_fallback(
                settings=self.settings,
                groq_client=self.groq_client,
                gemini_client=self.gemini_client,
                system_prompt=self._prompt(),
                user_payload=user_payload,
                response_model=GroqSummaryResponse,
            )
            if attempt.response is None:
                execution = self._execution_metadata(
                    started,
                    provider=attempt.provider,
                    provider_status=attempt.provider_status,
                    failure_category=attempt.failure_category,
                    fallback_failure_category=attempt.fallback_failure_category,
                    fallback_used=attempt.fallback_used,
                    model_name=attempt.model_name,
                    retry_count=attempt.retry_count,
                )
            else:
                try:
                    synthesis, conflicting_findings, limitations = (
                        self._validated_content(attempt.response, passages_by_id)
                    )
                except GroqStructuredOutputError as error:
                    execution = self._execution_metadata(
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
                else:
                    execution = self._execution_metadata(
                        started,
                        provider=attempt.provider,
                        provider_status=attempt.provider_status,
                        failure_category=attempt.failure_category,
                        fallback_failure_category=attempt.fallback_failure_category,
                        fallback_used=attempt.fallback_used,
                        model_name=attempt.model_name,
                        retry_count=attempt.retry_count,
                    )

        citations = [row.citation for row in rows]
        report = ResearchReport(
            research_question=research_question,
            search_date=date.today(),
            date_range=date_range,
            synthetic_records=[r for r in included if r.source_type.value == "synthetic"],
            pubmed_records=[r for r in included if r.source_type.value == "pubmed"],
            evidence_table=evidence_table,
            synthesis=synthesis,
            conflicting_findings=conflicting_findings,
            limitations=limitations,
            citations=citations,
            execution_metadata=execution,
        )
        return SummarizerOutput(evidence_table=evidence_table, report=report)

    @staticmethod
    def validate_output(
        output: SummarizerOutput,
        included: list[EvidenceRecord],
    ) -> ResearchReport:
        if not isinstance(output, SummarizerOutput) or output.report is None:
            raise ValueError("Summarizer did not produce a valid research report")

        report = output.report
        expected_rows = [
            SummarizerAgent._summarize(record)
            for record in included
        ]
        expected_by_id = {row.record_id: row for row in expected_rows}
        actual_ids = [row.record_id for row in report.evidence_table.rows]
        if (
            len(actual_ids) != len(set(actual_ids))
            or set(actual_ids) != set(expected_by_id)
        ):
            raise ValueError(
                "Summary evidence table must contain exactly the included studies"
            )
        if output.evidence_table != report.evidence_table:
            raise ValueError("Summarizer output table differs from its report table")
        if any(
            row != expected_by_id[row.record_id]
            for row in report.evidence_table.rows
        ):
            raise ValueError(
                "Summary study details or citation do not match the source records"
            )

        expected_synthetic = [
            record
            for record in included
            if record.source_type.value == "synthetic"
        ]
        expected_pubmed = [
            record
            for record in included
            if record.source_type.value == "pubmed"
        ]
        if (
            report.synthetic_records != expected_synthetic
            or report.pubmed_records != expected_pubmed
        ):
            raise ValueError(
                "Summary report changed included evidence source categories"
            )

        expected_citations = [row.citation for row in expected_rows]
        if report.citations != expected_citations:
            raise ValueError(
                "Summary citation list does not match its source-derived table"
            )
        return report

    def _execution_metadata(
        self,
        started: float,
        *,
        provider: str,
        provider_status: str,
        failure_category: str | None,
        fallback_failure_category: str | None = None,
        fallback_used: bool,
        model_name: str | None = None,
        retry_count: int | None = None,
    ) -> AgentExecutionMetadata:
        return AgentExecutionMetadata(
            provider=provider,
            model_name=model_name,
            provider_status=provider_status,
            provider_duration_ms=max(0.0, (perf_counter() - started) * 1000),
            retry_count=(
                self.groq_client.retry_count if retry_count is None else retry_count
            ),
            failure_category=failure_category,
            fallback_failure_category=fallback_failure_category,
            fallback_used=fallback_used,
        )

    @staticmethod
    def _prompt() -> str:
        return Path(__file__).with_name("prompts").joinpath("summarizer.txt").read_text(
            encoding="utf-8"
        )

    @staticmethod
    def _validated_content(
        response: GroqSummaryResponse,
        passages_by_id: dict[str, tuple[EvidenceRecord, str]],
    ) -> tuple[str, list[str], list[str]]:
        synthesis = SummarizerAgent._render_claims(
            response.synthesis,
            passages_by_id,
        )
        conflicting_findings = SummarizerAgent._render_claims(
            response.conflicting_findings,
            passages_by_id,
        )
        limitations = SummarizerAgent._render_claims(
            response.limitations,
            passages_by_id,
        )
        return "\n".join(synthesis), conflicting_findings, limitations

    @staticmethod
    def _source_passages(
        included: list[EvidenceRecord],
    ) -> tuple[list[dict[str, object]], dict[str, tuple[EvidenceRecord, str]]]:
        studies: list[dict[str, object]] = []
        passages_by_id: dict[str, tuple[EvidenceRecord, str]] = {}
        for index, record in enumerate(included, start=1):
            source_text = record.source_text or record.abstract or ""
            passage_id = f"passage-{index:04d}"
            passages: list[dict[str, str]] = []
            if source_text.strip():
                passages_by_id[passage_id] = (record, source_text)
                passages.append(
                    {
                        "passage_id": passage_id,
                        "text": source_text,
                    }
                )
            studies.append(
                {
                    "record_id": record.record_id,
                    "source_type": record.source_type.value,
                    "passages": passages,
                }
            )
        return studies, passages_by_id

    @staticmethod
    def _render_claims(
        claims: list[GroqSummaryClaim],
        passages_by_id: dict[str, tuple[EvidenceRecord, str]],
    ) -> list[str]:
        rendered: list[str] = []
        for claim in claims:
            if not claim.citations:
                raise GroqStructuredOutputError(
                    "Groq returned a factual statement without a citation",
                    "MissingClaimCitations",
                )
            citations: list[str] = []
            seen_ids: set[str] = set()
            for citation in claim.citations:
                source = passages_by_id.get(citation.passage_id)
                if source is None:
                    raise GroqStructuredOutputError(
                        "Groq cited a passage outside the included source set",
                        "InvalidEvidenceIds",
                    )
                record, excerpt = source
                source_text = record.source_text or record.abstract or ""
                if not excerpt or excerpt not in source_text:
                    raise GroqStructuredOutputError(
                        "Application citation passage is not present in the source text",
                        "CitationExcerptNotInSource",
                    )
                if record.record_id in seen_ids:
                    continue
                seen_ids.add(record.record_id)
                citation_id = (
                    f"PMID:{record.pmid}"
                    if record.source_type.value == "pubmed" and record.pmid
                    else record.record_id
                )
                citations.append(citation_id)
            rendered.append(f"{claim.statement} [{'; '.join(citations)}]")
        return rendered

    @staticmethod
    def _summarize(record: EvidenceRecord) -> StudySummary:
        text = record.source_text or record.abstract or ""
        lower = text.lower()

        sample_size = SummarizerAgent._extract_sample_size(text)
        duration = SummarizerAgent._extract_duration(text)
        outcomes = SummarizerAgent._extract_outcomes(text)
        reported_findings = SummarizerAgent._extract_findings(text)
        citation = record.record_id if record.source_type.value == "synthetic" else (
            f"PMID:{record.pmid}" if record.pmid else record.record_id
        )

        population = "Adults with type 2 diabetes" if (
            "adult" in lower and "type 2 diabetes" in lower
        ) else "Not reported"
        intervention = "Metformin" if "metformin" in lower else "Not reported"

        comparator = "Not reported"
        if "placebo" in lower:
            comparator = "Placebo"
        elif "usual care" in lower:
            comparator = "Usual care"

        study_design = "Randomized controlled trial" if (
            re.search(r"randomi[zs]ed", lower)
        ) else "Not reported"

        return StudySummary(
            record_id=record.record_id,
            citation=citation,
            population=population,
            intervention=intervention,
            comparator=comparator,
            study_design=study_design,
            sample_size=sample_size,
            duration=duration,
            outcomes=outcomes,
            reported_findings=reported_findings,
        )

    @staticmethod
    def _extract_sample_size(text: str) -> int | None:
        match = re.search(
            r"(?:enrolled|randomized|randomised)\s+(?:exactly\s+)?(\d+)\b",
            text,
            flags=re.IGNORECASE,
        )
        if not match:
            match = re.search(
                r"\b(\d+)\s+adults?\b",
                text,
                flags=re.IGNORECASE,
            )
        return int(match.group(1)) if match else None

    @staticmethod
    def _extract_duration(text: str) -> str:
        duration = r"(\d+\s+(?:day|week|month|year)s?)"
        patterns = (
            rf"\b(?:followed|follow[- ]?up|followup|follow up)\s+"
            rf"(?:for|of|lasted|was)?\s*{duration}\b",
            rf"\b{duration}\s+(?:of\s+)?(?:follow[- ]?up|followup|follow up)\b",
            rf"\b(?:at|during|over|for)\s+{duration}\b",
        )
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        return "Not reported"

    @staticmethod
    def _extract_outcomes(text: str) -> list[str]:
        outcomes: list[str] = []
        for name, pattern in (
            ("cardiovascular death", r"cardiovascular death"),
            ("myocardial infarction", r"myocardial infarction"),
            ("stroke", r"\bstroke\b"),
        ):
            if re.search(pattern, text, re.IGNORECASE):
                outcomes.append(name)
        return outcomes

    @staticmethod
    def _extract_findings(text: str) -> str:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        findings: list[str] = []
        for sentence in sentences:
            if re.search(r"\b(?:occurred|events|reported|fewer|more)\b", sentence, re.IGNORECASE):
                findings.append(sentence)
        if not findings:
            return "No quantitative findings reported in the abstract."
        return " ".join(findings)
