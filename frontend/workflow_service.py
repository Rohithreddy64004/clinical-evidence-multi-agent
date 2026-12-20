"""Thin adapter over the existing LangGraph workflow service."""

from datetime import date
from typing import Callable, Literal
from uuid import uuid4

from clinical_evidence.config import Settings
from clinical_evidence.models import HumanApprovalInput, WorkflowState
from clinical_evidence.workflow.graph import ClinicalEvidenceWorkflow

EvidenceMode = Literal["synthetic", "synthetic_and_pubmed"]


class WorkflowService:
    """Open and close workflow instances around each persisted operation."""

    def __init__(
        self,
        settings_factory: Callable[[], Settings] = Settings,
        workflow_factory: Callable[
            [Settings], ClinicalEvidenceWorkflow
        ] = ClinicalEvidenceWorkflow,
    ) -> None:
        self._settings_factory = settings_factory
        self._workflow_factory = workflow_factory

    def run_workflow(
        self,
        *,
        research_question: str,
        start_date: date,
        end_date: date,
        evidence_mode: EvidenceMode,
        recipient: str,
        thread_id: str | None = None,
    ) -> WorkflowState:
        self._validate_run_inputs(
            research_question,
            start_date,
            end_date,
            evidence_mode,
            recipient,
        )
        workflow_id = thread_id or f"ui-{uuid4().hex}"
        settings = self._settings_factory().model_copy(
            update={"synthetic_only": evidence_mode == "synthetic"}
        )
        workflow = self._workflow_factory(settings)
        try:
            return workflow.run(
                research_question,
                recipient=recipient,
                date_range=f"{start_date.isoformat()} to {end_date.isoformat()}",
                thread_id=workflow_id,
            )
        finally:
            workflow.close()

    def get_state(self, thread_id: str) -> WorkflowState:
        if not thread_id.strip():
            raise ValueError("Workflow ID is required.")
        workflow = self._workflow_factory(self._settings_factory())
        try:
            return workflow.get_state(thread_id)
        finally:
            workflow.close()

    def resume(
        self,
        thread_id: str,
        decision: HumanApprovalInput,
    ) -> WorkflowState:
        if not thread_id.strip():
            raise ValueError("Workflow ID is required.")
        workflow = self._workflow_factory(self._settings_factory())
        try:
            return workflow.resume(thread_id, decision)
        finally:
            workflow.close()

    @staticmethod
    def _validate_run_inputs(
        research_question: str,
        start_date: date,
        end_date: date,
        evidence_mode: EvidenceMode,
        recipient: str,
    ) -> None:
        if not research_question.strip():
            raise ValueError("Research question is required.")
        if start_date > end_date:
            raise ValueError("Start publication date must not be after end date.")
        if evidence_mode not in {"synthetic", "synthetic_and_pubmed"}:
            raise ValueError("Unsupported evidence source selection.")
        if not recipient.strip() or "@" not in recipient:
            raise ValueError("A valid review recipient is required.")
