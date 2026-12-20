"""Typed domain models for evidence, workflow state and delivery."""

from datetime import date, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    """Base model that rejects unknown fields and validates all inputs."""

    model_config = ConfigDict(extra="forbid", validate_default=True)


class EvidenceSource(str, Enum):
    synthetic = "synthetic"
    pubmed = "pubmed"


class ScreeningStatus(str, Enum):
    include = "include"
    exclude = "exclude"
    needs_review = "needs_review"


class ApprovalStatus(str, Enum):
    pending = "pending"
    approved = "approved"
    rejected = "rejected"
    request_changes = "request_changes"


class DeliveryStatus(str, Enum):
    not_sent = "not_sent"
    sending = "sending"
    sent = "sent"
    failed = "failed"
    uncertain = "uncertain"


class EvidenceRecord(StrictModel):
    record_id: str = Field(min_length=1)
    title: str | None = None
    abstract: str | None = None
    source_text: str | None = None
    source_type: EvidenceSource
    publication_year: int | None = Field(default=None, ge=1000, le=3000)
    pmid: str | None = None
    url: str | None = None
    authors: list[str] = Field(default_factory=list)
    journal: str | None = None

    @model_validator(mode="after")
    def validate_source_identity(self) -> "EvidenceRecord":
        if self.source_type == EvidenceSource.synthetic:
            if not self.record_id.upper().startswith("SYN"):
                raise ValueError("synthetic evidence record_id must start with SYN")
        elif not self.pmid:
            raise ValueError("PubMed evidence requires a PMID")
        if self.url is not None and not (self.url.startswith("http://") or self.url.startswith("https://")):
            raise ValueError("url must be an absolute HTTP or HTTPS URL")
        return self


class CriterionStatus(str, Enum):
    satisfied = "satisfied"
    failed = "failed"
    unclear = "unclear"


class CriterionAssessment(StrictModel):
    criterion: str = Field(min_length=1)
    status: CriterionStatus
    evidence: str | None = None


class ScreeningReason(StrictModel):
    explanation: str = Field(min_length=1)
    failed_rule: str | None = None
    missing_information: list[str] = Field(default_factory=list)
    criteria: list[CriterionAssessment] = Field(default_factory=list)


class ScreeningDecision(StrictModel):
    record_id: str = Field(min_length=1)
    decision: ScreeningStatus
    reason: ScreeningReason
    supporting_source_text: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_status_details(self) -> "ScreeningDecision":
        if self.decision == ScreeningStatus.exclude and not self.reason.failed_rule:
            raise ValueError("excluded records must identify a failed rule")
        if self.decision == ScreeningStatus.needs_review and not self.reason.missing_information:
            raise ValueError("records requiring review must identify missing information")
        return self


class StudySummary(StrictModel):
    record_id: str = Field(min_length=1)
    citation: str = Field(min_length=1)
    population: str = "Not reported"
    intervention: str = "Not reported"
    comparator: str = "Not reported"
    study_design: str = "Not reported"
    sample_size: int | None = Field(default=None, ge=1)
    duration: str = "Not reported"
    outcomes: list[str] = Field(default_factory=list)
    reported_findings: str = "Not reported"


class EvidenceTable(StrictModel):
    rows: list[StudySummary] = Field(default_factory=list)


class AgentExecutionMetadata(StrictModel):
    provider: Literal[
        "groq",
        "gemini",
        "deterministic_fallback",
        "deterministic",
    ]
    model_name: str | None = None
    provider_status: Literal["success", "disabled", "fallback", "not_needed"]
    provider_duration_ms: float = Field(ge=0)
    retry_count: int = Field(default=0, ge=0)
    failure_category: str | None = None
    fallback_failure_category: str | None = None
    fallback_used: bool = False


class CriticResult(StrictModel):
    approved: bool
    unsupported_statements: list[str] = Field(default_factory=list)
    incorrect_event_counts: list[str] = Field(default_factory=list)
    incorrect_sample_sizes: list[str] = Field(default_factory=list)
    missing_citations: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    evidence_mixing_detected: bool = False
    incorrect_eligibility_decisions: list[str] = Field(default_factory=list)
    missing_limitations: list[str] = Field(default_factory=list)
    overstated_conclusions: list[str] = Field(default_factory=list)
    unresolved_issues: list[str] = Field(default_factory=list)
    revision_required: bool = False
    execution_metadata: AgentExecutionMetadata | None = None

    @model_validator(mode="after")
    def derive_unresolved_issues(self) -> "CriticResult":
        if self.approved:
            if self.unresolved_issues:
                raise ValueError("an approved critique cannot contain unresolved issues")
            self.revision_required = False
        elif not self.revision_required:
            raise ValueError("a failed critique must require revision unless the revision limit is reached")
        return self


class ResearchReport(StrictModel):
    research_question: str = Field(min_length=1)
    search_date: date
    date_range: str = Field(min_length=1)
    synthetic_records: list[EvidenceRecord] = Field(default_factory=list)
    pubmed_records: list[EvidenceRecord] = Field(default_factory=list)
    evidence_table: EvidenceTable = Field(default_factory=EvidenceTable)
    synthesis: str = Field(min_length=1)
    conflicting_findings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    critic_result: CriticResult | None = None
    execution_metadata: AgentExecutionMetadata | None = None

    @model_validator(mode="after")
    def keep_source_categories_separate(self) -> "ResearchReport":
        if any(r.source_type != EvidenceSource.synthetic for r in self.synthetic_records):
            raise ValueError("synthetic_records cannot contain non-synthetic evidence")
        if any(r.source_type != EvidenceSource.pubmed for r in self.pubmed_records):
            raise ValueError("pubmed_records cannot contain non-PubMed evidence")
        return self


class ApprovalRecord(StrictModel):
    status: ApprovalStatus = ApprovalStatus.pending
    timestamp: datetime | None = None
    approved_content_hash: str | None = None
    reviewed_content_hash: str | None = None
    recipient: str | None = None
    subject: str | None = None
    change_request: str | None = None

    @model_validator(mode="after")
    def validate_approval_fields(self) -> "ApprovalRecord":
        if self.status == ApprovalStatus.approved:
            if (
                not self.approved_content_hash
                or not self.recipient
                or not self.subject
                or not self.timestamp
            ):
                raise ValueError(
                    "approved records require hash, recipient, subject and timestamp"
                )
            if self.reviewed_content_hash != self.approved_content_hash:
                raise ValueError("approved content hash must match reviewed content hash")
        elif self.status in {ApprovalStatus.rejected, ApprovalStatus.request_changes}:
            if not self.reviewed_content_hash or not self.recipient or not self.timestamp:
                raise ValueError(
                    "review decisions require reviewed hash, recipient and timestamp"
                )
        return self


class EmailDraft(StrictModel):
    recipient: str = Field(min_length=3)
    subject: str = Field(min_length=1)
    body: str = Field(min_length=1)
    content_hash: str = Field(pattern=r"^[a-f0-9]{64}$")

    @field_validator("recipient")
    @classmethod
    def validate_recipient_header(cls, value: str) -> str:
        if "\r" in value or "\n" in value or "@" not in value:
            raise ValueError("recipient must be a single valid email address")
        return value

    @field_validator("subject")
    @classmethod
    def validate_subject_header(cls, value: str) -> str:
        if "\r" in value or "\n" in value:
            raise ValueError("subject cannot contain line breaks")
        return value


class HumanApprovalInput(StrictModel):
    decision: ApprovalStatus
    content_hash: str | None = None
    change_request: str | None = None
    revised_recipient: str | None = None
    revised_subject: str | None = None
    revised_body: str | None = None

    @model_validator(mode="after")
    def validate_decision_payload(self) -> "HumanApprovalInput":
        if self.decision == ApprovalStatus.pending:
            raise ValueError("pending is not a valid human decision")
        if self.decision == ApprovalStatus.approved and not self.content_hash:
            raise ValueError("approval must include the reviewed content hash")
        if self.decision == ApprovalStatus.request_changes:
            if not all(
                (self.revised_recipient, self.revised_subject, self.revised_body)
            ):
                raise ValueError(
                    "request_changes must provide revised recipient, subject and body"
                )
        return self


class DeliveryRecord(StrictModel):
    status: DeliveryStatus = DeliveryStatus.not_sent
    idempotency_key: str | None = None
    gmail_message_id: str | None = None
    attempted_at: datetime | None = None
    reconciled_at: datetime | None = None
    error: str | None = None

    @model_validator(mode="after")
    def validate_delivery_details(self) -> "DeliveryRecord":
        if self.status == DeliveryStatus.sent and not self.gmail_message_id:
            raise ValueError("sent deliveries require a Gmail message ID")
        if self.status in {DeliveryStatus.failed, DeliveryStatus.uncertain} and not self.error:
            raise ValueError("failed or uncertain deliveries require an error description")
        return self


class WorkflowState(StrictModel):
    research_question: str = Field(min_length=1)
    synthetic_only: bool = True
    search_results: list[EvidenceRecord] = Field(default_factory=list)
    synthetic_retrieval_results: list[EvidenceRecord] = Field(default_factory=list)
    pubmed_retrieval_results: list[EvidenceRecord] = Field(default_factory=list)
    eligibility_decisions: list[ScreeningDecision] = Field(default_factory=list)
    included_studies: list[EvidenceRecord] = Field(default_factory=list)
    excluded_studies: list[EvidenceRecord] = Field(default_factory=list)
    studies_requiring_review: list[EvidenceRecord] = Field(default_factory=list)
    summary: ResearchReport | None = None
    critic_feedback: CriticResult | None = None
    revision_count: int = Field(default=0, ge=0, le=2)
    validation_status: Literal["pending", "valid", "invalid", "stopped"] = "pending"
    human_approval: ApprovalRecord = Field(default_factory=ApprovalRecord)
    approval_history: list[ApprovalRecord] = Field(default_factory=list)
    prepared_email: EmailDraft | None = None
    email_delivery: DeliveryRecord = Field(default_factory=DeliveryRecord)
    thread_id: str | None = None
    workflow_status: Literal[
        "pending",
        "running",
        "awaiting_approval",
        "completed",
        "rejected",
        "failed",
    ] = "pending"
    execution_errors: list[str] = Field(default_factory=list)
    opik_trace_id: str | None = None
