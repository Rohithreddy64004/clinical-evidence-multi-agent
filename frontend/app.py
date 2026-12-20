"""Clinical Evidence Intelligence Streamlit application."""

from datetime import date
from uuid import uuid4

import streamlit as st

from clinical_evidence.models import (
    ApprovalStatus,
    EvidenceRecord,
    HumanApprovalInput,
    ScreeningStatus,
    WorkflowState,
)
from frontend.workflow_service import WorkflowService

_SERVICE_KEY = "_clinical_evidence_workflow_service"
_STATE_KEY = "clinical_evidence_workflow_state"
_PAGES = (
    "Dashboard",
    "New research",
    "Screening results",
    "Evidence and summary",
    "Agent execution",
    "Human review",
)


def _service() -> WorkflowService:
    if _SERVICE_KEY not in st.session_state:
        st.session_state[_SERVICE_KEY] = WorkflowService()
    return st.session_state[_SERVICE_KEY]


def _state() -> WorkflowState | None:
    return st.session_state.get(_STATE_KEY)


def _set_state(state: WorkflowState) -> None:
    st.session_state[_STATE_KEY] = state
    st.session_state["active_workflow_id"] = state.thread_id
    st.session_state.pop("frontend_error_type", None)


def _go_to_new_research() -> None:
    st.session_state["active_page"] = "New research"


def _show_safe_error(error: Exception) -> None:
    st.session_state["frontend_error_type"] = type(error).__name__
    st.error(
        f"Operation failed ({type(error).__name__}). "
        "Details are hidden to protect evidence and configuration."
    )


def _source_records(state: WorkflowState) -> dict[str, EvidenceRecord]:
    return {record.record_id: record for record in state.search_results}


def _render_metrics(state: WorkflowState | None) -> None:
    values = (
        len(state.search_results) if state else 0,
        len(state.included_studies) if state else 0,
        len(state.excluded_studies) if state else 0,
        len(state.studies_requiring_review) if state else 0,
    )
    labels = ("Records retrieved", "Included", "Excluded", "Needs review")
    with st.grid(4, min_column_width=170, gap="small"):
        for label, value in zip(labels, values, strict=True):
            st.metric(label, value, border=True, height="stretch")


def _progress_rows(state: WorkflowState | None) -> list[tuple[str, str, str]]:
    if state is None:
        return [
            (name, "Not started", "")
            for name in (
                "Search and Retrieval",
                "Eligibility Screening",
                "Summarization",
                "Critic Validation",
                "Human Review",
            )
        ]

    def status_for_data(present: bool) -> str:
        if present:
            return "Complete"
        return "Failed" if state.workflow_status == "failed" else "Pending"

    summary_metadata = (
        state.summary.execution_metadata if state.summary is not None else None
    )
    critic_metadata = (
        state.critic_feedback.execution_metadata
        if state.critic_feedback is not None
        else None
    )
    summary_status = status_for_data(state.summary is not None)
    if summary_metadata and summary_metadata.fallback_used:
        summary_status = "Fallback"

    critic_status = status_for_data(state.critic_feedback is not None)
    if state.critic_feedback is not None:
        critic_status = "Approved" if state.critic_feedback.approved else "Needs revision"
    if critic_metadata and critic_metadata.fallback_used:
        critic_status += " (provider fallback)"

    if state.workflow_status == "awaiting_approval":
        review_status = "Awaiting approval"
    elif state.human_approval.status != ApprovalStatus.pending:
        review_status = state.human_approval.status.value.replace("_", " ").title()
    else:
        review_status = "Not reached"

    search_detail = (
        f"{len(state.search_results)} records"
        if state.search_results
        else ""
    )
    eligibility_detail = (
        f"{len(state.eligibility_decisions)} decisions"
        if state.eligibility_decisions
        else ""
    )
    summary_detail = ""
    if summary_metadata is not None:
        summary_detail = (
            f"{summary_metadata.provider} · {summary_metadata.provider_status}"
        )
    critic_detail = ""
    if critic_metadata is not None:
        critic_detail = (
            f"{critic_metadata.provider} · {critic_metadata.provider_status}"
        )
    return [
        ("Search and Retrieval", status_for_data(bool(state.search_results)), search_detail),
        (
            "Eligibility Screening",
            status_for_data(bool(state.eligibility_decisions)),
            eligibility_detail,
        ),
        ("Summarization", summary_status, summary_detail),
        ("Critic Validation", critic_status, critic_detail),
        ("Human Review", review_status, ""),
    ]


def _render_dashboard(state: WorkflowState | None) -> None:
    st.title(
        "Clinical evidence intelligence",
        icon=":material/clinical_notes:",
    )
    st.caption("A transparent workspace for literature screening and evidence review.")
    _render_metrics(state)

    if state is None:
        with st.container(border=True):
            st.subheader("Start with a research question")
            st.write(
                "Search synthetic evidence first, inspect screening decisions, then "
                "review a source-backed summary. Nothing is emailed automatically."
            )
            st.caption(
                "Synthetic records are fictional. PubMed is optional and can be "
                "combined with synthetic evidence."
            )
            st.caption("Use the sidebar to navigate or load an existing workflow.")
            with st.container(horizontal=True):
                st.button(
                    "Start new research",
                    type="primary",
                    icon=":material/search:",
                    key="dashboard_new_research",
                    on_click=_go_to_new_research,
                )
                st.caption("Or load a saved workflow using its ID in the sidebar.")
        return

    latest_date = (
        state.summary.search_date.isoformat()
        if state.summary is not None
        else "Not available"
    )
    with st.container(border=True):
        header, badge = st.columns([4, 1], vertical_alignment="center")
        header.subheader("Latest workflow")
        badge.badge(
            state.workflow_status.replace("_", " ").title(),
            color=(
                "green" if state.workflow_status == "completed"
                else "orange" if state.workflow_status == "awaiting_approval"
                else "red" if state.workflow_status in {"failed", "rejected"}
                else "blue"
            ),
        )
        st.caption(
            f"Workflow ID: `{state.thread_id or 'Unavailable'}` · "
            f"Search date: {latest_date}"
        )
        if state.summary is not None:
            st.caption(f"Publication range: {state.summary.date_range}")
        source_counts = (
            f"{len(state.synthetic_retrieval_results)} synthetic · "
            f"{len(state.pubmed_retrieval_results)} PubMed"
        )
        st.write(f"**Sources:** {source_counts}")

    st.subheader("Workflow progress")
    _render_progress(state)
    if state.execution_errors:
        st.warning(
            f"{len(state.execution_errors)} workflow error(s) recorded. "
            "Details are withheld to protect evidence and configuration.",
            icon=":material/warning:",
        )


def _render_new_research() -> None:
    st.title("New research", icon=":material/manage_search:")
    st.caption("Define a question and publication window for the evidence review.")
    with st.form("new_research_form", border=True):
        research_question = st.text_area(
            "Research question",
            placeholder="Metformin and cardiovascular outcomes in adults with type 2 diabetes",
            height=90,
        )
        date_columns = st.columns(2)
        start_date = date_columns[0].date_input(
            "Publication date from",
            value=date(2015, 1, 1),
            key="research_start_date",
        )
        end_date = date_columns[1].date_input(
            "Publication date through",
            value=date.today(),
            key="research_end_date",
        )
        source_label = st.segmented_control(
            "Evidence sources",
            ("Synthetic only", "Synthetic + PubMed"),
            default="Synthetic only",
            key="research_source_mode",
        )
        recipient = st.text_input(
            "Review recipient",
            placeholder="researcher@example.org",
            help="Required by the existing workflow to prepare a reviewable draft.",
        )
        submitted = st.form_submit_button(
            "Start evidence review",
            type="primary",
            icon=":material/arrow_forward:",
            width="stretch",
        )

    st.caption(
        "Synthetic-only runs work without provider credentials. PubMed mode adds "
        "live E-utilities retrieval; it does not support PubMed-only runs."
    )
    if not submitted:
        return

    source_mode = "synthetic" if source_label == "Synthetic only" else "synthetic_and_pubmed"
    workflow_id = f"ui-{uuid4().hex}"
    st.session_state["active_workflow_id"] = workflow_id
    try:
        with st.spinner("Retrieving and reviewing evidence…"):
            result = _service().run_workflow(
                research_question=research_question,
                start_date=start_date,
                end_date=end_date,
                evidence_mode=source_mode,
                recipient=recipient,
                thread_id=workflow_id,
            )
        _set_state(result)
        st.success(f"Workflow finished with status: {result.workflow_status}.")
    except Exception as error:
        _show_safe_error(error)
        st.caption(f"Workflow ID: `{workflow_id}`")


def _render_screening_results(state: WorkflowState | None) -> None:
    st.title("Screening results", icon=":material/fact_check:")
    if state is None:
        st.info("Run or load a workflow to view screening results.")
        return
    records = _source_records(state)
    decisions = {item.record_id: item for item in state.eligibility_decisions}
    statuses = st.pills(
        "Eligibility decision",
        [item.value for item in ScreeningStatus],
        default=[item.value for item in ScreeningStatus],
        selection_mode="multi",
        key="screening_status_filter",
    )
    sources = st.pills(
        "Source category",
        ["synthetic", "pubmed"],
        default=["synthetic", "pubmed"],
        selection_mode="multi",
        key="screening_source_filter",
    )
    rows = []
    for record_id, record in records.items():
        decision = decisions.get(record_id)
        status = decision.decision.value if decision else "not_screened"
        if status not in statuses or record.source_type.value not in sources:
            continue
        reason = decision.reason.explanation if decision else "Decision unavailable"
        if decision and decision.reason.failed_rule:
            reason += f" Failed rule: {decision.reason.failed_rule}."
        if decision and decision.reason.missing_information:
            reason += " Missing: " + ", ".join(decision.reason.missing_information)
        rows.append(
            {
                "Record ID / PMID": record.pmid or record.record_id,
                "Record ID": record.record_id,
                "Title": record.title or "Not reported",
                "Publication year": record.publication_year or "Not reported",
                "Source": record.source_type.value,
                "Decision": status.replace("_", " ").title(),
                "Screening reason": reason,
                "Source URL": record.url or "Not available",
            }
        )
    st.dataframe(
        rows,
        hide_index=True,
        alt="Retrieved evidence with eligibility decisions and source links",
    )
    st.caption(f"Showing {len(rows)} of {len(records)} retrieved records.")


def _render_evidence_summary(state: WorkflowState | None) -> None:
    st.title("Evidence and summary", icon=":material/article:")
    if state is None or state.summary is None:
        st.info("A validated summary will appear here after workflow execution.")
        return
    report = state.summary
    st.subheader("Plain-language synthesis")
    st.write(report.synthesis)
    st.caption(
        f"Search date: {report.search_date.isoformat()} · "
        f"Publication range: {report.date_range}"
    )

    if report.synthetic_records:
        st.warning(
            f"Fictional synthetic evidence ({len(report.synthetic_records)} record(s)); "
            "not PubMed findings."
        )
    if report.pubmed_records:
        st.info(f"Real PubMed evidence: {len(report.pubmed_records)} included record(s).")

    st.subheader("Study evidence table")
    st.dataframe(
        [row.model_dump(mode="json") for row in report.evidence_table.rows],
        hide_index=True,
        alt="Included study characteristics and source-backed findings",
    )
    report_records = {
        record.record_id: record
        for record in [*report.synthetic_records, *report.pubmed_records]
    }
    st.subheader("Citations and source text")
    for citation in report.citations:
        record = report_records.get(citation)
        if record is None:
            st.error(f"Citation does not resolve to an included source: {citation}")
            continue
        label = "Synthetic fictional record" if record.source_type.value == "synthetic" else "PubMed record"
        with st.expander(f"{label}: {citation} — {record.title or 'Title not reported'}"):
            st.write(record.source_text or record.abstract or "Source text not available.")
            if record.url:
                st.link_button("Open source record", record.url)

    st.subheader("Limitations")
    for item in report.limitations:
        st.write(f"- {item}")
    st.subheader("Conflicting findings")
    if report.conflicting_findings:
        for item in report.conflicting_findings:
            st.write(f"- {item}")
    else:
        st.write("No conflicting findings were identified in the included evidence.")
    if report.execution_metadata is not None:
        metadata = report.execution_metadata
        st.caption(
            f"Summarizer: {metadata.provider} · {metadata.provider_status} · "
            f"retries {metadata.retry_count}"
        )


def _render_progress(state: WorkflowState | None) -> None:
    colors = {
        "Complete": "green",
        "Approved": "green",
        "Awaiting approval": "orange",
        "Failed": "red",
        "Fallback": "orange",
        "Needs revision": "orange",
        "Pending": "gray",
        "Not started": "gray",
        "Not reached": "gray",
    }
    with st.grid(5, min_column_width=175, gap="small"):
        for name, status, detail in _progress_rows(state):
            with st.container(border=True, height="stretch"):
                st.markdown(f"**{name}**")
                color = next(
                    (value for label, value in colors.items() if status.startswith(label)),
                    "blue",
                )
                st.badge(status, color=color)
                if detail:
                    st.caption(detail)


def _render_agent_execution(state: WorkflowState | None) -> None:
    st.title("Agent execution", icon=":material/account_tree:")
    if state is None:
        st.info("Run or load a workflow to see agent execution status.")
        return
    _render_progress(state)
    if state.execution_errors:
        st.warning(
            f"{len(state.execution_errors)} error(s) were recorded. "
            "Raw details are withheld; use the workflow ID when checking local logs."
        )
    if state.summary and state.summary.execution_metadata:
        st.subheader("Summarizer execution")
        metadata = state.summary.execution_metadata
        st.markdown(f"Accepted response provider: **{metadata.provider}**")
        st.caption(
            f"Status: {metadata.provider_status} · Model: "
            f"{metadata.model_name or 'not applicable'} · Retries: {metadata.retry_count}"
        )
        if metadata.failure_category:
            st.caption(f"Original provider failure: {metadata.failure_category}")
        fallback_failure_category = getattr(
            metadata, "fallback_failure_category", None
        )
        if fallback_failure_category:
            st.caption(f"Backup failure: {fallback_failure_category}")
        st.caption(f"Fallback used: {'yes' if metadata.fallback_used else 'no'}")
    if state.critic_feedback and state.critic_feedback.execution_metadata:
        st.subheader("Critic execution")
        metadata = state.critic_feedback.execution_metadata
        st.markdown(f"Accepted response provider: **{metadata.provider}**")
        st.caption(
            f"Status: {metadata.provider_status} · Model: "
            f"{metadata.model_name or 'not applicable'} · Retries: {metadata.retry_count}"
        )
        if metadata.failure_category:
            st.caption(f"Original provider failure: {metadata.failure_category}")
        fallback_failure_category = getattr(
            metadata, "fallback_failure_category", None
        )
        if fallback_failure_category:
            st.caption(f"Backup failure: {fallback_failure_category}")
        st.caption(f"Fallback used: {'yes' if metadata.fallback_used else 'no'}")


def _resume_with(
    state: WorkflowState,
    decision: HumanApprovalInput,
) -> None:
    try:
        updated = _service().resume(state.thread_id or "", decision)
        _set_state(updated)
        st.success(f"Workflow status: {updated.workflow_status}.")
    except Exception as error:
        _show_safe_error(error)


def _render_human_review(state: WorkflowState | None) -> None:
    st.title("Human review", icon=":material/verified_user:")
    if state is None:
        st.info("Run or load a workflow to review its prepared email.")
        return
    st.caption(f"Workflow ID: `{state.thread_id}`")
    st.write(f"Workflow status: **{state.workflow_status}**")
    st.write(f"Approval status: **{state.human_approval.status.value}**")
    if state.workflow_status != "awaiting_approval" or state.prepared_email is None:
        st.info("This workflow is not waiting for human approval.")
        return

    draft = state.prepared_email
    st.warning(
        "Approving calls the configured Gmail delivery service. Review the exact "
        "recipient, subject, body, citations, and hash before confirming.",
        icon=":material/priority_high:",
    )
    with st.container(border=True):
        st.subheader("Prepared email")
        st.text_input("Recipient", value=draft.recipient, disabled=True)
        st.text_input("Subject", value=draft.subject, disabled=True)
        st.text_area("Exact email body", value=draft.body, height=300, disabled=True)
        st.caption("Content hash")
        st.code(draft.content_hash, language=None)
    if state.summary is not None:
        st.subheader("Evidence summary for review")
        st.write(state.summary.synthesis)
        st.write("Citations: " + ", ".join(state.summary.citations))

    st.subheader("Review decision")
    with st.form("approve_review_form", border=True):
        confirm_approval = st.checkbox(
            "I reviewed this exact email and explicitly authorize its delivery."
        )
        approve = st.form_submit_button(
            "Approve and send",
            type="primary",
            icon=":material/send:",
        )
    if approve:
        if not confirm_approval:
            st.warning("Check the explicit confirmation before approving.")
        else:
            _resume_with(
                state,
                HumanApprovalInput(
                    decision=ApprovalStatus.approved,
                    content_hash=draft.content_hash,
                ),
            )

    with st.form("reject_review_form", border=True):
        confirm_rejection = st.checkbox("Confirm rejection of this workflow.")
        reject = st.form_submit_button("Reject", icon=":material/block:")
    if reject:
        if not confirm_rejection:
            st.warning("Check the confirmation before rejecting.")
        else:
            _resume_with(
                state,
                HumanApprovalInput(decision=ApprovalStatus.rejected),
            )

    with st.form("request_changes_form", border=True):
        st.markdown("**Request changes**")
        change_request = st.text_input(
            "Requested changes",
            key="review_change_request",
        )
        revised_recipient = st.text_input(
            "Revised recipient",
            value=draft.recipient,
            key="review_revised_recipient",
        )
        revised_subject = st.text_input(
            "Revised subject",
            value=draft.subject,
            key="review_revised_subject",
        )
        revised_body = st.text_area(
            "Revised email body",
            value=draft.body,
            height=200,
            key="review_revised_body",
        )
        request_changes = st.form_submit_button("Submit changes for fresh approval")
    if request_changes:
        if not change_request.strip():
            st.warning("Describe the requested changes.")
        else:
            _resume_with(
                state,
                HumanApprovalInput(
                    decision=ApprovalStatus.request_changes,
                    change_request=change_request,
                    revised_recipient=revised_recipient,
                    revised_subject=revised_subject,
                    revised_body=revised_body,
                ),
            )


def main() -> None:
    st.set_page_config(
        page_title="Clinical Evidence Intelligence",
        page_icon=":material/clinical_notes:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.sidebar.title("Clinical evidence")
    st.sidebar.caption("Evidence review workspace")
    page = st.sidebar.radio(
        "Navigate",
        _PAGES,
        key="active_page",
        label_visibility="visible",
    )
    st.sidebar.subheader("Saved workflow")
    lookup_id = st.sidebar.text_input(
        "Workflow ID",
        value=st.session_state.get("active_workflow_id", ""),
        key="workflow_lookup_id",
    )
    if st.sidebar.button(
        "Load workflow",
        icon=":material/folder_open:",
        width="stretch",
    ):
        try:
            _set_state(_service().get_state(lookup_id))
            st.sidebar.success("Workflow loaded.")
        except Exception as error:
            _show_safe_error(error)

    state = _state()

    if page == "Dashboard":
        _render_dashboard(state)
    elif page == "New research":
        _render_new_research()
    elif page == "Screening results":
        _render_screening_results(state)
    elif page == "Evidence and summary":
        _render_evidence_summary(state)
    elif page == "Agent execution":
        _render_agent_execution(state)
    elif page == "Human review":
        _render_human_review(state)


if __name__ == "__main__":
    main()
