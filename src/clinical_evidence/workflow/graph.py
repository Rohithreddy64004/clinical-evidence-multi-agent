"""LangGraph orchestration for the four clinical evidence agents."""

import re
import sqlite3
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command, interrupt

from clinical_evidence.agents.critic import CriticAgent
from clinical_evidence.agents.eligibility import EligibilityAgent, EligibilityOutput
from clinical_evidence.agents.search import SearchAgent, SearchAgentOutput
from clinical_evidence.agents.summarizer import SummarizerAgent
from clinical_evidence.config import Settings
from clinical_evidence.delivery.gmail import (
    GmailDeliveryService,
    create_email_draft,
)
from clinical_evidence.exceptions import ApprovalError
from clinical_evidence.models import (
    ApprovalRecord,
    ApprovalStatus,
    CriticResult,
    DeliveryRecord,
    DeliveryStatus,
    EmailDraft,
    EvidenceRecord,
    HumanApprovalInput,
    ResearchReport,
    ScreeningDecision,
    WorkflowState,
)
from clinical_evidence.observability.opik_tracing import OpikObservability


class WorkflowGraphState(TypedDict, total=False):
    research_question: str
    synthetic_only: bool
    search_results: list[EvidenceRecord]
    synthetic_retrieval_results: list[EvidenceRecord]
    pubmed_retrieval_results: list[EvidenceRecord]
    eligibility_decisions: list[ScreeningDecision]
    included_studies: list[EvidenceRecord]
    excluded_studies: list[EvidenceRecord]
    studies_requiring_review: list[EvidenceRecord]
    summary: ResearchReport | None
    critic_feedback: CriticResult | None
    revision_count: int
    validation_status: str
    workflow_status: str
    execution_errors: list[str]
    date_range: str
    recipient: str
    subject: str
    thread_id: str
    prepared_email: EmailDraft | None
    human_approval: ApprovalRecord
    approval_history: list[ApprovalRecord]
    email_delivery: DeliveryRecord
    opik_trace_id: str | None
    opik_started_at: datetime | None


class ClinicalEvidenceWorkflow:
    """Typed LangGraph wrapper around the existing agents."""

    def __init__(
        self,
        settings: Settings | None = None,
        search_agent: SearchAgent | None = None,
        eligibility_agent: EligibilityAgent | None = None,
        summarizer_agent: SummarizerAgent | None = None,
        critic_agent: CriticAgent | None = None,
        gmail_delivery: GmailDeliveryService | None = None,
        checkpointer: SqliteSaver | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.observability = OpikObservability(self.settings)
        self.search_agent = search_agent or SearchAgent(
            self.settings,
            observer=self.observability,
        )
        if isinstance(self.search_agent, SearchAgent):
            self.search_agent.observer = self.observability
        self.eligibility_agent = eligibility_agent or EligibilityAgent()
        self.summarizer_agent = summarizer_agent or SummarizerAgent(self.settings)
        self.critic_agent = critic_agent or CriticAgent(self.settings)
        self.gmail_delivery = gmail_delivery or GmailDeliveryService(self.settings)
        if checkpointer is None:
            checkpoint_path = self.settings.workflow_checkpoint_path
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            self._checkpoint_connection = sqlite3.connect(
                checkpoint_path,
                check_same_thread=False,
            )
            checkpointer = SqliteSaver(self._checkpoint_connection)
            checkpointer.setup()
        else:
            self._checkpoint_connection = None
        self._checkpointer = checkpointer
        self.graph = self._build_graph()

    def close(self) -> None:
        """Close the local checkpoint connection when this workflow instance is done."""

        self.observability.flush()
        if self._checkpoint_connection is not None:
            self._checkpoint_connection.close()
            self._checkpoint_connection = None

    def run(
        self,
        research_question: str,
        recipient: str | None = None,
        date_range: str | None = "No PubMed date range specified",
        thread_id: str | None = None,
        subject: str | None = None,
    ) -> WorkflowState:
        run_thread_id = thread_id or str(uuid4())
        question = research_question.strip()
        if not question or not recipient or not recipient.strip():
            return WorkflowState(
                research_question=question or "[invalid: empty research question]",
                synthetic_only=self.settings.synthetic_only,
                workflow_status="failed",
                validation_status="invalid",
                thread_id=run_thread_id,
                execution_errors=[
                    "research_question cannot be empty"
                    if not question
                    else "recipient is required for approval and delivery"
                ],
            )
        report_date_range = (
            date_range
            if date_range is not None and date_range.strip()
            else "No PubMed date range specified"
        )

        config = {"configurable": {"thread_id": run_thread_id}}
        existing = self.graph.get_state(config)
        if existing.values:
            raise ApprovalError(
                "This thread_id already has workflow state; use resume() instead of run()"
            )

        trace_id, started_at = self.observability.start_workflow(
            run_thread_id,
            self.settings.synthetic_only,
        )
        initial: WorkflowGraphState = {
            "research_question": question,
            "synthetic_only": self.settings.synthetic_only,
            "search_results": [],
            "synthetic_retrieval_results": [],
            "pubmed_retrieval_results": [],
            "eligibility_decisions": [],
            "included_studies": [],
            "excluded_studies": [],
            "studies_requiring_review": [],
            "summary": None,
            "critic_feedback": None,
            "revision_count": 0,
            "validation_status": "pending",
            "workflow_status": "running",
            "execution_errors": [],
            "date_range": report_date_range,
            "recipient": recipient.strip(),
            "thread_id": run_thread_id,
            "prepared_email": None,
            "human_approval": ApprovalRecord(),
            "approval_history": [],
            "email_delivery": DeliveryRecord(),
            "opik_trace_id": trace_id,
            "opik_started_at": started_at,
        }
        if subject:
            initial["subject"] = subject
        with self.observability.bind_trace(trace_id, run_thread_id):
            final = self.graph.invoke(initial, config)
        self._record_trace_state(final, run_thread_id)
        return self._to_public_state(final, run_thread_id)

    def resume(
        self,
        thread_id: str,
        decision: HumanApprovalInput | dict,
    ) -> WorkflowState:
        if not thread_id.strip():
            raise ApprovalError("thread_id is required to resume a workflow")
        try:
            approval_input = (
                decision
                if isinstance(decision, HumanApprovalInput)
                else HumanApprovalInput.model_validate(decision)
            )
        except Exception as error:
            raise ApprovalError(f"Invalid approval input: {error}") from error

        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot.values:
            raise ApprovalError(f"No persisted workflow exists for thread_id {thread_id}")
        if snapshot.values.get("workflow_status") in {
            "completed",
            "failed",
            "rejected",
        }:
            return self._to_public_state(snapshot.values, thread_id)
        if not snapshot.tasks or not any(task.interrupts for task in snapshot.tasks):
            raise ApprovalError("Workflow is not currently waiting for human approval")

        trace_id = snapshot.values.get("opik_trace_id")
        with self.observability.bind_trace(trace_id, thread_id):
            final = self.graph.invoke(
                Command(resume=approval_input.model_dump(mode="json")),
                config,
            )
        self._record_trace_state(final, thread_id)
        return self._to_public_state(final, thread_id)

    def get_state(self, thread_id: str) -> WorkflowState:
        """Load a persisted workflow, including an approval pause, by stable thread ID."""

        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot.values:
            raise ApprovalError(f"No persisted workflow exists for thread_id {thread_id}")
        state = self._to_public_state(snapshot.values, thread_id)
        if snapshot.tasks and any(task.interrupts for task in snapshot.tasks):
            return state.model_copy(update={"workflow_status": "awaiting_approval"})
        return state

    def reconcile_delivery(
        self,
        thread_id: str,
        *,
        delivered: bool,
        explanation: str,
        gmail_message_id: str | None = None,
    ) -> WorkflowState:
        """Record a human-verified outcome for a possibly uncertain Gmail send."""

        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot.values:
            raise ApprovalError(f"No persisted workflow exists for thread_id {thread_id}")
        delivery = snapshot.values.get("email_delivery")
        if delivery is None or delivery.status not in {
            DeliveryStatus.sending,
            DeliveryStatus.uncertain,
        }:
            raise ApprovalError("This workflow has no delivery awaiting reconciliation")
        if not delivery.idempotency_key:
            raise ApprovalError("Uncertain delivery has no idempotency key to reconcile")

        reconciled = self.gmail_delivery.reconcile(
            delivery.idempotency_key,
            delivered=delivered,
            gmail_message_id=gmail_message_id,
            explanation=explanation,
        )
        workflow_status = (
            "completed" if reconciled.status == DeliveryStatus.sent else "failed"
        )
        self.graph.update_state(
            config,
            {
                "email_delivery": reconciled,
                "workflow_status": workflow_status,
                "validation_status": "valid" if delivered else "stopped",
            },
        )
        self._record_trace_state(
            {
                **snapshot.values,
                "email_delivery": reconciled,
                "workflow_status": workflow_status,
            },
            thread_id,
        )
        return self.get_state(thread_id)

    @staticmethod
    def _to_public_state(final: dict, thread_id: str) -> WorkflowState:
        public_keys = set(WorkflowState.model_fields)
        public_state = {key: value for key, value in final.items() if key in public_keys}
        public_state["thread_id"] = thread_id
        if final.get("__interrupt__"):
            public_state["workflow_status"] = "awaiting_approval"
        return WorkflowState.model_validate(public_state)

    def _build_graph(self):
        graph = StateGraph(WorkflowGraphState)
        graph.add_node("search", self._observed_node("search_retrieval", self._search_node))
        graph.add_node(
            "eligibility",
            self._observed_node("eligibility_screening", self._eligibility_node),
        )
        graph.add_node("summarize", self._observed_node("summarization", self._summarize_node))
        graph.add_node("critic", self._observed_node("critic_validation", self._critic_node))
        graph.add_node("revise", self._observed_node("revision_attempt", self._revision_node))
        graph.add_node(
            "prepare_email",
            self._observed_node("email_preparation", self._prepare_email_node),
        )
        graph.add_node(
            "human_review",
            self._observed_node("human_review", self._human_review_node),
        )
        graph.add_node("deliver", self._observed_node("gmail_delivery", self._deliver_node))
        graph.add_node("rejected", self._rejected_node)
        graph.add_node("completed", self._completed_node)
        graph.add_node("failed", self._failed_node)

        graph.add_edge(START, "search")
        graph.add_conditional_edges(
            "search",
            self._route_after_search,
            {
                "eligibility": "eligibility",
                "failed": "failed",
            },
        )
        graph.add_conditional_edges(
            "eligibility",
            self._route_after_eligibility,
            {
                "summarize": "summarize",
                "failed": "failed",
            },
        )
        graph.add_edge("summarize", "critic")
        graph.add_conditional_edges(
            "critic",
            self._route_after_critic,
            {
                "prepare_email": "prepare_email",
                "revise": "revise",
                "failed": "failed",
            },
        )
        graph.add_conditional_edges(
            "revise",
            self._route_after_revision,
            {
                "critic": "critic",
                "failed": "failed",
            },
        )
        graph.add_edge("prepare_email", "human_review")
        graph.add_conditional_edges(
            "human_review",
            self._route_after_human_review,
            {
                "human_review": "human_review",
                "deliver": "deliver",
                "rejected": "rejected",
                "failed": "failed",
            },
        )
        graph.add_conditional_edges(
            "deliver",
            self._route_after_delivery,
            {
                "completed": "completed",
                "failed": "failed",
            },
        )
        graph.add_edge("rejected", END)
        graph.add_edge("completed", END)
        graph.add_edge("failed", END)
        return graph.compile(checkpointer=self._checkpointer)

    def _observed_node(
        self,
        name: str,
        node: Callable[[WorkflowGraphState], WorkflowGraphState],
    ) -> Callable[[WorkflowGraphState], WorkflowGraphState]:
        def run_node(state: WorkflowGraphState) -> WorkflowGraphState:
            metadata = self._node_metadata(name, state)
            with self.observability.span(name, metadata) as span:
                result = node(state)
                span.update({**metadata, **self._node_result_metadata(name, result)})
                return result

        return run_node

    @staticmethod
    def _node_metadata(
        name: str,
        state: WorkflowGraphState,
    ) -> dict[str, Any]:
        metadata = {"workflow_id": state.get("thread_id")}
        if name == "search_retrieval":
            records = state.get("search_results", [])
            metadata.update(
                {
                    "evidence_ids": [record.record_id for record in records],
                    "source_counts": {
                        "synthetic": len(state.get("synthetic_retrieval_results", [])),
                        "pubmed": len(state.get("pubmed_retrieval_results", [])),
                    },
                }
            )
        elif name == "eligibility_screening":
            decisions = state.get("eligibility_decisions", [])
            metadata["evidence_ids"] = [decision.record_id for decision in decisions]
            metadata["included_count"] = len(state.get("included_studies", []))
            metadata["excluded_count"] = len(state.get("excluded_studies", []))
            metadata["needs_review_count"] = len(
                state.get("studies_requiring_review", [])
            )
        elif name in {"summarization", "critic_validation", "revision_attempt"}:
            metadata["evidence_ids"] = [
                record.record_id for record in state.get("included_studies", [])
            ]
            metadata["revision_count"] = state.get("revision_count", 0)
        elif name in {"human_review", "gmail_delivery", "email_preparation"}:
            metadata["revision_count"] = state.get("revision_count", 0)
        return metadata

    @staticmethod
    def _node_result_metadata(
        name: str,
        result: WorkflowGraphState,
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "status": result.get("workflow_status", "running")
        }
        errors = result.get("execution_errors", [])
        if errors and result.get("workflow_status") == "failed":
            match = re.search(r"\bfailed:\s*([A-Za-z][A-Za-z0-9_.]*)", errors[-1])
            if match:
                metadata["error_category"] = match.group(1)
        if name == "search_retrieval":
            synthetic = result.get("synthetic_retrieval_results", [])
            pubmed = result.get("pubmed_retrieval_results", [])
            metadata.update(
                {
                    "evidence_ids": [
                        record.record_id for record in synthetic + pubmed
                    ],
                    "record_count": len(synthetic) + len(pubmed),
                    "source_counts": {
                        "synthetic": len(synthetic),
                        "pubmed": len(pubmed),
                    },
                    "failure_count": len(result.get("execution_errors", [])),
                }
            )
        elif name == "eligibility_screening":
            metadata.update(
                {
                    "included_count": len(result.get("included_studies", [])),
                    "excluded_count": len(result.get("excluded_studies", [])),
                    "needs_review_count": len(
                        result.get("studies_requiring_review", [])
                    ),
                }
            )
        elif name == "summarization":
            report = result.get("summary")
            metadata["record_count"] = (
                len(report.evidence_table.rows) if report is not None else 0
            )
            if report is not None and report.execution_metadata is not None:
                metadata.update(
                    ClinicalEvidenceWorkflow._agent_execution_metadata(
                        report.execution_metadata
                    )
                )
        elif name == "critic_validation":
            feedback = result.get("critic_feedback")
            if feedback is not None:
                metadata["critic_approved"] = feedback.approved
                if feedback.execution_metadata is not None:
                    metadata.update(
                        ClinicalEvidenceWorkflow._agent_execution_metadata(
                            feedback.execution_metadata
                        )
                    )
        elif name == "revision_attempt":
            metadata["revision_count"] = result.get("revision_count", 0)
            report = result.get("summary")
            if report is not None and report.execution_metadata is not None:
                metadata.update(
                    ClinicalEvidenceWorkflow._agent_execution_metadata(
                        report.execution_metadata
                    )
                )
        elif name == "human_review":
            approval = result.get("human_approval")
            if approval is not None:
                history = result.get("approval_history", [])
                decision = (
                    history[-1].status
                    if approval.status == ApprovalStatus.pending and history
                    else approval.status
                )
                metadata["approval_decision"] = decision.value
        elif name == "gmail_delivery":
            delivery = result.get("email_delivery")
            if delivery is not None:
                metadata["delivery_status"] = delivery.status.value
        return metadata

    @staticmethod
    def _agent_execution_metadata(execution: Any) -> dict[str, Any]:
        return {
            "provider": execution.provider,
            "model_name": execution.model_name,
            "provider_status": execution.provider_status,
            "provider_duration_ms": round(execution.provider_duration_ms, 2),
            "retry_count": execution.retry_count,
            "error_category": execution.failure_category,
            "fallback_failure_category": execution.fallback_failure_category,
            "fallback_used": execution.fallback_used,
        }

    def _record_trace_state(
        self,
        state: dict[str, Any],
        workflow_id: str,
    ) -> None:
        delivery = state.get("email_delivery")
        decisions = state.get("eligibility_decisions", [])
        records = state.get("search_results", [])
        metadata = {
            "evidence_ids": [record.record_id for record in records],
            "source_counts": {
                "synthetic": len(state.get("synthetic_retrieval_results", [])),
                "pubmed": len(state.get("pubmed_retrieval_results", [])),
            },
            "included_count": sum(
                decision.decision.value == "include" for decision in decisions
            ),
            "excluded_count": sum(
                decision.decision.value == "exclude" for decision in decisions
            ),
            "needs_review_count": sum(
                decision.decision.value == "needs_review" for decision in decisions
            ),
            "revision_count": state.get("revision_count", 0),
            "critic_approved": (
                state["critic_feedback"].approved
                if state.get("critic_feedback") is not None
                else None
            ),
            "approval_decision": self._last_approval_decision(state),
            "delivery_status": delivery.status.value if delivery else None,
        }
        workflow_status = (
            "awaiting_approval"
            if state.get("__interrupt__")
            else state.get("workflow_status", "failed")
        )
        self.observability.finish_workflow(
            state.get("opik_trace_id"),
            workflow_id,
            workflow_status,
            metadata,
            state.get("opik_started_at"),
        )

    @staticmethod
    def _last_approval_decision(state: dict[str, Any]) -> str | None:
        approval = state.get("human_approval")
        if approval is None:
            return None
        history = state.get("approval_history", [])
        if approval.status == ApprovalStatus.pending and history:
            return history[-1].status.value
        return approval.status.value

    def _search_node(self, state: WorkflowGraphState) -> WorkflowGraphState:
        try:
            output = self.search_agent.run(
                state["research_question"],
                date_range=state["date_range"],
            )
            if not isinstance(output, SearchAgentOutput):
                raise TypeError("Search agent returned invalid output")
            synthetic = list(output.synthetic_records)
            pubmed = list(output.pubmed_records)
            search_results = synthetic + pubmed
            if any(record.source_type.value == "pubmed" for record in synthetic):
                raise TypeError("Synthetic retrieval returned PubMed evidence")
            if any(record.source_type.value == "synthetic" for record in pubmed):
                raise TypeError("PubMed retrieval returned synthetic evidence")
            execution_errors = list(output.failures)
            if not search_results:
                execution_errors.append("empty retrieval: no evidence was retrieved")
            return {
                "search_results": search_results,
                "synthetic_retrieval_results": synthetic,
                "pubmed_retrieval_results": pubmed,
                "workflow_status": "running",
                "execution_errors": execution_errors,
            }
        except Exception as error:
            return {
                "search_results": [],
                "synthetic_retrieval_results": [],
                "pubmed_retrieval_results": [],
                "workflow_status": "failed",
                "validation_status": "invalid",
                "execution_errors": [
                    f"search node failed: {type(error).__name__}: {error}"
                ],
            }

    def _route_after_search(self, state: WorkflowGraphState) -> str:
        if state["workflow_status"] == "failed":
            return "failed"
        if state["execution_errors"]:
            state["workflow_status"] = "failed"
            state["validation_status"] = "invalid"
            return "failed"
        return "eligibility"

    def _eligibility_node(self, state: WorkflowGraphState) -> WorkflowGraphState:
        try:
            output = self.eligibility_agent.run(state["search_results"])
            if not isinstance(output, EligibilityOutput):
                raise TypeError("Eligibility agent returned invalid output")
            source_by_id = {record.record_id: record for record in state["search_results"]}
            decision_by_id = {
                decision.record_id: decision for decision in output.decisions
            }
            if len(decision_by_id) != len(output.decisions):
                raise ValueError("Eligibility output contains duplicate decisions")
            if set(decision_by_id) != set(source_by_id):
                raise ValueError("Eligibility output does not cover exactly the retrieved evidence")

            expected = {
                "included": {
                    record_id for record_id, decision in decision_by_id.items()
                    if decision.decision.value == "include"
                },
                "excluded": {
                    record_id for record_id, decision in decision_by_id.items()
                    if decision.decision.value == "exclude"
                },
                "needs_review": {
                    record_id for record_id, decision in decision_by_id.items()
                    if decision.decision.value == "needs_review"
                },
            }
            actual = {
                "included": [record.record_id for record in output.included],
                "excluded": [record.record_id for record in output.excluded],
                "needs_review": [record.record_id for record in output.needs_review],
            }
            for category, ids in actual.items():
                if len(ids) != len(set(ids)) or set(ids) != expected[category]:
                    raise ValueError(
                        f"Eligibility {category} list does not match its decisions"
                    )
                if any(source_by_id[record_id] != record
                       for record_id, record in zip(ids, getattr(output, category), strict=True)):
                    raise ValueError(
                        f"Eligibility {category} list altered retrieved source records"
                    )
            return {
                "eligibility_decisions": list(output.decisions),
                "included_studies": list(output.included),
                "excluded_studies": list(output.excluded),
                "studies_requiring_review": list(output.needs_review),
                "workflow_status": "running",
            }
        except Exception as error:
            return {
                "workflow_status": "failed",
                "validation_status": "invalid",
                "execution_errors": list(state["execution_errors"]) + [
                    f"eligibility node failed: {type(error).__name__}: {error}"
                ],
            }

    def _route_after_eligibility(self, state: WorkflowGraphState) -> str:
        if state["workflow_status"] == "failed":
            return "failed"
        if not state["eligibility_decisions"]:
            state["workflow_status"] = "failed"
            state["validation_status"] = "invalid"
            state["execution_errors"] = list(state["execution_errors"]) + [
                "eligibility produced no decisions"
            ]
            return "failed"
        return "summarize"

    def _summarize_node(self, state: WorkflowGraphState) -> WorkflowGraphState:
        try:
            output = self.summarizer_agent.run(
                state["research_question"],
                state["included_studies"],
                state["date_range"],
            )
            report = SummarizerAgent.validate_output(
                output,
                state["included_studies"],
            )
            return {
                "summary": report,
                "workflow_status": "running",
            }
        except Exception as error:
            return {
                "workflow_status": "failed",
                "validation_status": "invalid",
                "execution_errors": list(state["execution_errors"]) + [
                    f"summarizer node failed: {type(error).__name__}: {error}"
                ],
            }

    def _critic_node(self, state: WorkflowGraphState) -> WorkflowGraphState:
        try:
            feedback = self.critic_agent.run(
                state["summary"],
                state["eligibility_decisions"],
                state["search_results"],
            )
            if not isinstance(feedback, CriticResult):
                raise TypeError("Critic agent returned invalid output")
            return {
                "critic_feedback": feedback,
                "workflow_status": "running",
            }
        except Exception as error:
            return {
                "workflow_status": "failed",
                "validation_status": "invalid",
                "execution_errors": list(state["execution_errors"]) + [
                    f"critic node failed: {type(error).__name__}: {error}"
                ],
            }

    def _revision_node(self, state: WorkflowGraphState) -> WorkflowGraphState:
        if state["revision_count"] >= 1:
            return {
                "workflow_status": "failed",
                "validation_status": "invalid",
                "execution_errors": list(state["execution_errors"]) + [
                    "revision failed: maximum revision count reached"
                ],
            }
        try:
            feedback = state.get("critic_feedback")
            previous_report = state.get("summary")
            if feedback is None or feedback.approved:
                raise ValueError("Revision requires unresolved Critic findings")
            if previous_report is None:
                raise ValueError("Revision requires the previously rejected report")

            output = self.summarizer_agent.run(
                state["research_question"],
                state["included_studies"],
                state["date_range"],
                revision_feedback=feedback,
                previous_summary=previous_report,
            )
            report = SummarizerAgent.validate_output(
                output,
                state["included_studies"],
            )
            previous_claims = (
                previous_report.synthesis,
                previous_report.conflicting_findings,
                previous_report.limitations,
            )
            revised_claims = (
                report.synthesis,
                report.conflicting_findings,
                report.limitations,
            )
            if revised_claims == previous_claims:
                raise ValueError(
                    "Revision did not change claim text to address Critic findings"
                )
            return {
                "summary": report,
                "revision_count": state["revision_count"] + 1,
                "workflow_status": "running",
            }
        except Exception as error:
            return {
                "revision_count": state["revision_count"] + 1,
                "workflow_status": "failed",
                "validation_status": "invalid",
                "execution_errors": list(state["execution_errors"]) + [
                    f"revision failed: {type(error).__name__}: {error}"
                ],
            }

    @staticmethod
    def _route_after_revision(state: WorkflowGraphState) -> str:
        return "failed" if state["workflow_status"] == "failed" else "critic"

    def _route_after_critic(self, state: WorkflowGraphState) -> str:
        if state["workflow_status"] == "failed":
            return "failed"
        feedback = state["critic_feedback"]
        if feedback is None:
            return "failed"
        if feedback.approved:
            return "prepare_email"
        if state["revision_count"] == 0:
            return "revise"
        return "failed"

    def _prepare_email_node(self, state: WorkflowGraphState) -> WorkflowGraphState:
        report = state["summary"]
        if report is None:
            return self._node_failure(state, "email preparation requires a report")
        rows = report.evidence_table.rows
        body_lines = [
            "Clinical Evidence Intelligence - evidence screening report",
            "",
            f"Research question: {report.research_question}",
            f"Search date: {report.search_date.isoformat()}",
            f"Date range: {report.date_range}",
            "",
            "Synthesis:",
            report.synthesis,
            "",
            "Conflicting findings:",
        ]
        if report.conflicting_findings:
            body_lines.extend(f"- {finding}" for finding in report.conflicting_findings)
        else:
            body_lines.append("No conflicting findings were identified.")
        body_lines.extend([
            "",
            "Evidence table:",
        ])
        if not rows:
            body_lines.append("No eligible studies were identified.")
        for row in rows:
            body_lines.extend(
                [
                    f"- {row.record_id} [{row.citation}]",
                    f"  Design: {row.study_design}",
                    f"  Population: {row.population}",
                    f"  Sample size: {row.sample_size if row.sample_size is not None else 'Not reported'}",
                    f"  Intervention: {row.intervention}; comparator: {row.comparator}",
                    f"  Outcomes: {', '.join(row.outcomes) if row.outcomes else 'Not reported'}",
                    f"  Duration: {row.duration}",
                    f"  Findings: {row.reported_findings}",
                ]
            )
        body_lines.extend(["", "Citations:"])
        for record in report.synthetic_records:
            body_lines.append(f"- {record.record_id} (synthetic fictional evidence)")
        for record in report.pubmed_records:
            citation = f"PMID:{record.pmid}" if record.pmid else record.record_id
            body_lines.append(
                f"- {citation}: {record.title or 'Title not reported'}"
                + (f" — {record.url}" if record.url else "")
            )
        body_lines.extend(["", "Limitations:"])
        body_lines.extend(f"- {limitation}" for limitation in report.limitations)
        draft = create_email_draft(
            state["recipient"],
            state.get("subject") or f"Clinical evidence review: {report.research_question}",
            "\n".join(body_lines),
        )
        return {
            "prepared_email": draft,
            "human_approval": ApprovalRecord(),
            "validation_status": "valid",
            "workflow_status": "running",
        }

    def _human_review_node(self, state: WorkflowGraphState) -> WorkflowGraphState:
        draft = state["prepared_email"]
        if draft is None:
            return self._node_failure(state, "approval cannot proceed without an email draft")

        response = interrupt(
            {
                "kind": "human_approval_required",
                "thread_id": state["thread_id"],
                "email": draft.model_dump(mode="json"),
            }
        )
        try:
            approval_input = HumanApprovalInput.model_validate(response)
        except Exception as error:
            return self._node_failure(
                state,
                f"invalid approval response: {type(error).__name__}: {error}",
            )

        now = datetime.now(timezone.utc)
        history = list(state.get("approval_history", []))
        if approval_input.decision == ApprovalStatus.approved:
            if approval_input.content_hash != draft.content_hash:
                return self._node_failure(
                    state,
                    "approval hash does not match the reviewed recipient, subject and body",
                )
            record = ApprovalRecord(
                status=ApprovalStatus.approved,
                timestamp=now,
                approved_content_hash=draft.content_hash,
                reviewed_content_hash=draft.content_hash,
                recipient=draft.recipient,
                subject=draft.subject,
            )
            history.append(record)
            return {
                "human_approval": record,
                "approval_history": history,
                "workflow_status": "running",
            }

        if approval_input.decision == ApprovalStatus.rejected:
            record = ApprovalRecord(
                status=ApprovalStatus.rejected,
                timestamp=now,
                reviewed_content_hash=draft.content_hash,
                recipient=draft.recipient,
                subject=draft.subject,
            )
            history.append(record)
            return {
                "human_approval": record,
                "approval_history": history,
                "workflow_status": "rejected",
            }

        try:
            revised = create_email_draft(
                approval_input.revised_recipient or "",
                approval_input.revised_subject or "",
                approval_input.revised_body or "",
            )
        except Exception as error:
            return self._node_failure(
                state,
                f"revised email is invalid: {type(error).__name__}: {error}",
            )
        if revised.content_hash == draft.content_hash:
            return self._node_failure(
                state,
                "request_changes must alter recipient, subject, or body",
            )
        record = ApprovalRecord(
            status=ApprovalStatus.request_changes,
            timestamp=now,
            reviewed_content_hash=draft.content_hash,
            recipient=draft.recipient,
            subject=draft.subject,
            change_request=approval_input.change_request,
        )
        history.append(record)
        return {
            "prepared_email": revised,
            "recipient": revised.recipient,
            "subject": revised.subject,
            "human_approval": ApprovalRecord(),
            "approval_history": history,
            "workflow_status": "running",
        }

    def _route_after_human_review(self, state: WorkflowGraphState) -> str:
        if state["workflow_status"] == "failed":
            return "failed"
        approval = state["human_approval"]
        if approval.status == ApprovalStatus.approved:
            return "deliver"
        if approval.status == ApprovalStatus.rejected:
            return "rejected"
        if approval.status == ApprovalStatus.pending:
            return "human_review"
        return "failed"

    def _deliver_node(self, state: WorkflowGraphState) -> WorkflowGraphState:
        draft = state["prepared_email"]
        approval = state["human_approval"]
        if draft is None or approval.status != ApprovalStatus.approved:
            return self._node_failure(
                state,
                "delivery requires an email draft and explicit approval",
            )
        try:
            delivery = self.gmail_delivery.deliver(
                draft,
                approval.approved_content_hash or "",
            )
            return {
                "email_delivery": delivery,
                "workflow_status": "running",
            }
        except Exception as error:
            failure = DeliveryRecord(
                status=DeliveryStatus.failed,
                attempted_at=datetime.now(timezone.utc),
                error=f"{type(error).__name__}: {error}",
            )
            return {
                "email_delivery": failure,
                "workflow_status": "failed",
                "execution_errors": list(state["execution_errors"]) + [
                    f"delivery failed: {type(error).__name__}: {error}"
                ],
            }

    def _route_after_delivery(self, state: WorkflowGraphState) -> str:
        return (
            "completed"
            if state["email_delivery"].status == DeliveryStatus.sent
            else "failed"
        )

    def _rejected_node(self, state: WorkflowGraphState) -> WorkflowGraphState:
        return {
            "workflow_status": "rejected",
            "validation_status": "valid",
            "email_delivery": DeliveryRecord(status=DeliveryStatus.not_sent),
        }

    @staticmethod
    def _node_failure(state: WorkflowGraphState, message: str) -> WorkflowGraphState:
        return {
            "workflow_status": "failed",
            "validation_status": "invalid",
            "execution_errors": list(state["execution_errors"]) + [message],
        }

    def _completed_node(self, state: WorkflowGraphState) -> WorkflowGraphState:
        return {
            "workflow_status": "completed",
            "validation_status": "valid",
        }

    def _failed_node(self, state: WorkflowGraphState) -> WorkflowGraphState:
        errors = list(state["execution_errors"])
        feedback = state["critic_feedback"]
        if feedback is not None and not feedback.approved:
            errors.extend(feedback.unresolved_issues)
        return {
            "workflow_status": "failed",
            "validation_status": "stopped",
            "execution_errors": errors,
        }
