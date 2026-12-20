"""Deterministic eligibility screening."""

import re

from pydantic import Field

from clinical_evidence.models import (
    CriterionAssessment,
    CriterionStatus,
    EvidenceRecord,
    EvidenceSource,
    ScreeningDecision,
    ScreeningReason,
    ScreeningStatus,
    StrictModel,
)


class EligibilityOutput(StrictModel):
    decisions: list[ScreeningDecision] = Field(default_factory=list)
    included: list[EvidenceRecord] = Field(default_factory=list)
    excluded: list[EvidenceRecord] = Field(default_factory=list)
    needs_review: list[EvidenceRecord] = Field(default_factory=list)


class EligibilityAgent:
    def run(self, records: list[EvidenceRecord]) -> EligibilityOutput:
        decisions: list[ScreeningDecision] = []
        included: list[EvidenceRecord] = []
        excluded: list[EvidenceRecord] = []
        needs_review: list[EvidenceRecord] = []

        for record in records:
            decision = self.screen(record)
            decisions.append(decision)
            if decision.decision == ScreeningStatus.include:
                included.append(record)
            elif decision.decision == ScreeningStatus.exclude:
                excluded.append(record)
            else:
                needs_review.append(record)

        return EligibilityOutput(
            decisions=decisions,
            included=included,
            excluded=excluded,
            needs_review=needs_review,
        )

    def screen(self, record: EvidenceRecord) -> ScreeningDecision:
        text = " ".join(
            part for part in (record.title, record.abstract, record.source_text) if part
        ).lower()

        assessments: list[CriterionAssessment] = []
        failed_rules: list[str] = []
        missing: list[str] = []

        if "mouse" in text or "mice" in text or "animal" in text:
            assessments.append(CriterionAssessment(
                criterion="Population: human adults",
                status=CriterionStatus.failed,
                evidence="The text identifies a mouse or animal study.",
            ))
            failed_rules.append("population is not human")
        elif "adult" in text or "adults" in text:
            assessments.append(CriterionAssessment(
                criterion="Population: human adults",
                status=CriterionStatus.satisfied,
                evidence="Adults are identified in the evidence text.",
            ))
        else:
            assessments.append(CriterionAssessment(
                criterion="Population: human adults",
                status=CriterionStatus.unclear,
            ))
            missing.append("human adult population")

        if "type 2 diabetes" in text or "type ii diabetes" in text:
            assessments.append(CriterionAssessment(
                criterion="Population: type 2 diabetes",
                status=CriterionStatus.satisfied,
                evidence="Type 2 diabetes is identified.",
            ))
        elif "diabetes" in text:
            assessments.append(CriterionAssessment(
                criterion="Population: type 2 diabetes",
                status=CriterionStatus.unclear,
            ))
            missing.append("confirmation of type 2 diabetes")
        else:
            assessments.append(CriterionAssessment(
                criterion="Population: type 2 diabetes",
                status=CriterionStatus.unclear,
            ))
            missing.append("diabetes population")

        if re.search(r"\bmetformin\b", text):
            assessments.append(CriterionAssessment(
                criterion="Intervention: metformin",
                status=CriterionStatus.satisfied,
                evidence="Metformin is identified in the evidence text.",
            ))
        else:
            assessments.append(CriterionAssessment(
                criterion="Intervention: metformin",
                status=CriterionStatus.unclear,
            ))
            missing.append("metformin intervention")

        randomized = re.search(r"randomi[zs](?:ed|ation)", text)
        if randomized:
            if (
                "observational" in text
                or "cohort" in text
                or re.search(r"\b(?:not|non[- ]?)\s*randomi[zs]ed\b", text)
            ):
                assessments.append(CriterionAssessment(
                    criterion="Study design: human randomized controlled trial",
                    status=CriterionStatus.failed,
                    evidence="The text identifies an observational or non-randomized design.",
                ))
                failed_rules.append("study is not randomized")
            elif re.search(
                r"\b(?:placebo|control(?:led)?|usual care|standard care|comparator|"
                r"versus|vs\.?|compared\s+(?:with|to))\b",
                text,
            ):
                assessments.append(CriterionAssessment(
                    criterion="Study design: human randomized controlled trial",
                    status=CriterionStatus.satisfied,
                    evidence="Randomization and a control or comparator are identified.",
                ))
            else:
                assessments.append(CriterionAssessment(
                    criterion="Study design: human randomized controlled trial",
                    status=CriterionStatus.unclear,
                ))
                missing.append("confirmation of a controlled comparator")
        else:
            assessments.append(CriterionAssessment(
                criterion="Study design: human randomized controlled trial",
                status=CriterionStatus.unclear,
            ))
            missing.append("randomized controlled trial design")

        if record.publication_year is not None:
            if record.publication_year < 2015:
                assessments.append(CriterionAssessment(
                    criterion="Publication year: 2015 or later",
                    status=CriterionStatus.failed,
                    evidence=f"Publication year is {record.publication_year}.",
                ))
                failed_rules.append("publication year is before 2015")
            else:
                assessments.append(CriterionAssessment(
                    criterion="Publication year: 2015 or later",
                    status=CriterionStatus.satisfied,
                    evidence=f"Publication year is {record.publication_year}.",
                ))
        else:
            assessments.append(CriterionAssessment(
                criterion="Publication year: 2015 or later",
                status=CriterionStatus.unclear,
            ))
            missing.append("publication year")

        sample_match = re.search(
            r"(?:enrolled|randomized|randomised)\s+(?:exactly\s+)?(\d+)\b",
            text,
        )
        if not sample_match:
            sample_match = re.search(
                r"\b(\d+)\s+adults?\b",
                text,
            )
        if sample_match:
            sample_size = int(sample_match.group(1))
            status = (
                CriterionStatus.satisfied
                if sample_size > 50
                else CriterionStatus.failed
            )
            assessments.append(CriterionAssessment(
                criterion="Total sample size: greater than 50",
                status=status,
                evidence=f"Abstract reports a total sample size of {sample_size}.",
            ))
            if sample_size <= 50:
                failed_rules.append("total sample size is 50 or fewer")
        else:
            assessments.append(CriterionAssessment(
                criterion="Total sample size: greater than 50",
                status=CriterionStatus.unclear,
            ))
            missing.append("total sample size")

        if re.search(r"cardiovascular|myocardial infarction|stroke|cardiac", text):
            assessments.append(CriterionAssessment(
                criterion="Outcome: cardiovascular outcome",
                status=CriterionStatus.satisfied,
                evidence="A cardiovascular outcome is identified.",
            ))
        else:
            assessments.append(CriterionAssessment(
                criterion="Outcome: cardiovascular outcome",
                status=CriterionStatus.unclear,
            ))
            missing.append("cardiovascular outcome")

        if record.source_type == EvidenceSource.pubmed and not record.abstract:
            missing.append("PubMed abstract text")

        if failed_rules:
            status = ScreeningStatus.exclude
            reason = ScreeningReason(
                explanation="At least one objective exclusion criterion definitively failed.",
                failed_rule="; ".join(failed_rules),
                missing_information=missing,
                criteria=assessments,
            )
        elif missing:
            status = ScreeningStatus.needs_review
            reason = ScreeningReason(
                explanation="Required information is missing or unclear and no criterion definitively fails.",
                missing_information=missing,
                criteria=assessments,
            )
        else:
            status = ScreeningStatus.include
            reason = ScreeningReason(
                explanation="All objective inclusion criteria are satisfied by the evidence text.",
                criteria=assessments,
            )

        return ScreeningDecision(
            record_id=record.record_id,
            decision=status,
            reason=reason,
            supporting_source_text=record.source_text or record.abstract or "Source abstract unavailable",
        )
