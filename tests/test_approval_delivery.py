import base64
import json
from email import message_from_bytes
from email.policy import default

import httplib2
import pytest
from googleapiclient.errors import HttpError

from clinical_evidence.config import Settings
from clinical_evidence.delivery.gmail import (
    GmailDeliveryService,
    create_email_draft,
)
from clinical_evidence.exceptions import GmailAuthenticationError, GmailDeliveryError
from clinical_evidence.models import (
    ApprovalStatus,
    DeliveryStatus,
)
from clinical_evidence.workflow.graph import ClinicalEvidenceWorkflow
from test_workflow import FakeDelivery, build_real_workflow


class FakeRequest:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.body = None

    def execute(self):
        if self.error:
            raise self.error
        return self.response


class FakeMessages:
    def __init__(self, request):
        self.request = request

    def send(self, userId, body):
        self.request.body = body
        return self.request


class FakeUsers:
    def __init__(self, request):
        self.messages_resource = FakeMessages(request)

    def messages(self):
        return self.messages_resource


class FakeGmailService:
    def __init__(self, request):
        self.users_resource = FakeUsers(request)

    def users(self):
        return self.users_resource


def create_service(tmp_path, service_factory):
    settings = Settings(
        _env_file=None,
        delivery_ledger_path=tmp_path / "ledger.sqlite",
    )
    return GmailDeliveryService(settings, service_factory=service_factory)


def test_gmail_sends_exact_approved_content(tmp_path):
    request = FakeRequest(response={"id": "gmail-123"})
    service = create_service(tmp_path, lambda: FakeGmailService(request))
    draft = create_email_draft("test-recipient-1@example.test", "Approved subject", "Exact approved body.")

    result = service.deliver(draft, draft.content_hash)

    raw = base64.urlsafe_b64decode(request.body["raw"].encode("ascii"))
    message = message_from_bytes(raw, policy=default)
    assert message["to"] == "test-recipient-1@example.test"
    assert message["subject"] == "Approved subject"
    assert message.get_content().strip() == "Exact approved body."
    assert result.status == DeliveryStatus.sent
    assert result.gmail_message_id == "gmail-123"


def test_modified_email_is_rejected_before_service_creation(tmp_path):
    called = False

    def factory():
        nonlocal called
        called = True
        return FakeGmailService(FakeRequest(response={"id": "id"}))

    service = create_service(tmp_path, factory)
    draft = create_email_draft("test-recipient-1@example.test", "Subject", "Body changed")
    with pytest.raises(GmailDeliveryError):
        service.deliver(draft, "0" * 64)
    assert called is False


@pytest.mark.parametrize(
    "recipient,subject,body",
    [
        ("test-recipient-2@example.test", "Subject", "Body"),
        ("test-recipient-1@example.test", "Different subject", "Body"),
        ("test-recipient-1@example.test", "Subject", "Different body"),
    ],
)
def test_each_email_component_change_invalidates_hash(recipient, subject, body):
    original = create_email_draft("test-recipient-1@example.test", "Subject", "Body")
    changed = create_email_draft(recipient, subject, body)
    assert changed.content_hash != original.content_hash


def test_duplicate_delivery_does_not_send_twice(tmp_path):
    calls = 0

    def factory():
        nonlocal calls
        calls += 1
        return FakeGmailService(FakeRequest(response={"id": "once"}))

    service = create_service(tmp_path, factory)
    draft = create_email_draft("test-recipient-1@example.test", "Subject", "Body")
    first = service.deliver(draft, draft.content_hash)
    second = service.deliver(draft, draft.content_hash)
    assert first.status == DeliveryStatus.sent
    assert second.status == DeliveryStatus.sent
    assert second.gmail_message_id == "once"
    assert calls == 1


def test_network_failure_marks_uncertain_and_prevents_resend(tmp_path):
    execute_count = 0

    def factory():
        nonlocal execute_count
        execute_count += 1
        error = TimeoutError("request timed out")
        return FakeGmailService(FakeRequest(error=error))

    service = create_service(tmp_path, factory)
    draft = create_email_draft("test-recipient-1@example.test", "Subject", "Body")
    first = service.deliver(draft, draft.content_hash)
    second = service.deliver(draft, draft.content_hash)
    assert first.status == DeliveryStatus.uncertain
    assert second.status == DeliveryStatus.uncertain
    assert execute_count == 1
    reconciled = service.reconcile(
        draft.content_hash,
        delivered=True,
        gmail_message_id="verified-in-sent-mail",
        explanation="Confirmed in Gmail Sent folder.",
    )
    assert reconciled.status == DeliveryStatus.sent
    assert service.deliver(draft, draft.content_hash).gmail_message_id == "verified-in-sent-mail"
    assert execute_count == 1


def test_gmail_client_error_is_marked_failed(tmp_path):
    request = FakeRequest(
        error=HttpError(httplib2.Response({"status": "400"}), b"Bad request")
    )
    service = create_service(tmp_path, lambda: FakeGmailService(request))
    draft = create_email_draft("test-recipient-1@example.test", "Subject", "Body")
    result = service.deliver(draft, draft.content_hash)
    assert result.status == DeliveryStatus.failed
    assert "HTTP 400" in result.error


def test_missing_oauth_configuration_fails_safely(tmp_path):
    settings = Settings(
        _env_file=None,
        delivery_ledger_path=tmp_path / "ledger.sqlite",
    )
    service = GmailDeliveryService(settings)
    draft = create_email_draft("test-recipient-1@example.test", "Subject", "Body")
    with pytest.raises(GmailAuthenticationError):
        service.deliver(draft, draft.content_hash)


def test_oauth_token_with_broader_scopes_is_rejected(tmp_path):
    credentials = tmp_path / "credentials.json"
    credentials.write_text("{}", encoding="utf-8")
    token = tmp_path / "token.json"
    token.write_text(
        json.dumps(
            {
                "scopes": [
                    "https://www.googleapis.com/auth/gmail.send",
                    "https://mail.google.com/",
                ]
            }
        ),
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None,
        gmail_credentials_path=credentials,
        gmail_token_path=token,
        delivery_ledger_path=tmp_path / "ledger.sqlite",
    )
    service = GmailDeliveryService(settings)
    draft = create_email_draft("test-recipient-1@example.test", "Subject", "Body")
    with pytest.raises(GmailAuthenticationError):
        service.deliver(draft, draft.content_hash)


def test_approval_pauses_graph_and_only_approval_delivers(tmp_path):
    delivery = FakeDelivery()
    workflow = build_real_workflow(
        gmail_delivery=delivery,
        checkpoint_path=tmp_path / "checkpoints.sqlite",
    )
    paused = workflow.run(
        "metformin cardiovascular outcomes",
        recipient="test-recipient-1@example.test",
        thread_id="approval-test",
    )
    assert paused.workflow_status == "awaiting_approval"
    assert paused.prepared_email is not None
    assert paused.human_approval.status == ApprovalStatus.pending
    assert delivery.calls == []

    completed = workflow.resume(
        paused.thread_id,
        {
            "decision": "approved",
            "content_hash": paused.prepared_email.content_hash,
        },
    )
    assert completed.workflow_status == "completed"
    assert completed.human_approval.status == ApprovalStatus.approved
    assert completed.email_delivery.status == DeliveryStatus.sent
    assert len(delivery.calls) == 1
    assert delivery.calls[0][0] == paused.prepared_email


def test_rejection_prevents_delivery(tmp_path):
    delivery = FakeDelivery()
    workflow = build_real_workflow(
        gmail_delivery=delivery,
        checkpoint_path=tmp_path / "checkpoints.sqlite",
    )
    paused = workflow.run("metformin", recipient="test-recipient-1@example.test")
    result = workflow.resume(paused.thread_id, {"decision": "rejected"})
    assert result.workflow_status == "rejected"
    assert result.human_approval.status == ApprovalStatus.rejected
    assert result.email_delivery.status == DeliveryStatus.not_sent
    assert delivery.calls == []


def test_request_changes_creates_new_draft_and_requires_fresh_approval(tmp_path):
    delivery = FakeDelivery()
    workflow = build_real_workflow(
        gmail_delivery=delivery,
        checkpoint_path=tmp_path / "checkpoints.sqlite",
    )
    initial = workflow.run("metformin", recipient="test-recipient-1@example.test")
    revised = workflow.resume(
        initial.thread_id,
        {
            "decision": "request_changes",
            "change_request": "Use a revised subject and recipient",
            "revised_recipient": "test-recipient-3@example.test",
            "revised_subject": "Updated subject",
            "revised_body": initial.prepared_email.body + "\nAdditional limitation.",
        },
    )
    assert revised.workflow_status == "awaiting_approval"
    assert revised.human_approval.status == ApprovalStatus.pending
    assert revised.prepared_email.recipient == "test-recipient-3@example.test"
    assert revised.prepared_email.content_hash != initial.prepared_email.content_hash
    assert revised.approval_history[0].status == ApprovalStatus.request_changes
    assert delivery.calls == []

    final = workflow.resume(
        revised.thread_id,
        {
            "decision": "approved",
            "content_hash": revised.prepared_email.content_hash,
        },
    )
    assert final.workflow_status == "completed"
    assert delivery.calls[0][0].recipient == "test-recipient-3@example.test"


def test_approval_hash_mismatch_fails_without_sending(tmp_path):
    delivery = FakeDelivery()
    workflow = build_real_workflow(
        gmail_delivery=delivery,
        checkpoint_path=tmp_path / "checkpoints.sqlite",
    )
    paused = workflow.run("metformin", recipient="test-recipient-1@example.test")
    result = workflow.resume(
        paused.thread_id,
        {"decision": "approved", "content_hash": "0" * 64},
    )
    assert result.workflow_status == "failed"
    assert delivery.calls == []


def test_duplicate_approval_resume_does_not_redeliver(tmp_path):
    delivery = FakeDelivery()
    workflow = build_real_workflow(
        gmail_delivery=delivery,
        checkpoint_path=tmp_path / "checkpoints.sqlite",
    )
    paused = workflow.run("metformin", recipient="test-recipient-1@example.test")
    approved = workflow.resume(
        paused.thread_id,
        {
            "decision": "approved",
            "content_hash": paused.prepared_email.content_hash,
        },
    )
    duplicate = workflow.resume(
        paused.thread_id,
        {
            "decision": "approved",
            "content_hash": paused.prepared_email.content_hash,
        },
    )
    assert approved.workflow_status == "completed"
    assert duplicate.workflow_status == "completed"
    assert len(delivery.calls) == 1


def test_checkpoint_resume_after_workflow_instance_restart(tmp_path):
    database = tmp_path / "checkpoints.sqlite"
    delivery = FakeDelivery()
    first_workflow = build_real_workflow(
        gmail_delivery=delivery,
        checkpoint_path=database,
    )
    paused = first_workflow.run(
        "metformin",
        recipient="test-recipient-1@example.test",
        thread_id="restart-stable-id",
    )
    first_workflow.close()

    resumed_workflow = build_real_workflow(
        gmail_delivery=delivery,
        checkpoint_path=database,
    )
    restored = resumed_workflow.get_state("restart-stable-id")
    assert restored.workflow_status == "awaiting_approval"
    assert restored.prepared_email == paused.prepared_email
    result = resumed_workflow.resume(
        "restart-stable-id",
        {
            "decision": "approved",
            "content_hash": paused.prepared_email.content_hash,
        },
    )
    assert result.workflow_status == "completed"
    assert len(delivery.calls) == 1
    resumed_workflow.close()


def test_workflow_without_gmail_credentials_fails_after_approval(tmp_path):
    from clinical_evidence.agents.critic import CriticAgent
    from clinical_evidence.agents.eligibility import EligibilityAgent
    from clinical_evidence.agents.search import SearchAgent
    from clinical_evidence.agents.summarizer import SummarizerAgent
    from clinical_evidence.retrieval.dataset import load_synthetic_dataset
    from test_workflow import FakeStore

    settings = Settings(
        _env_file=None,
        synthetic_only=True,
        workflow_checkpoint_path=tmp_path / "checkpoints.sqlite",
        delivery_ledger_path=tmp_path / "ledger.sqlite",
    )
    workflow = ClinicalEvidenceWorkflow(
        settings,
        search_agent=SearchAgent(settings, synthetic_store=FakeStore(
            load_synthetic_dataset("data/synthetic_clinical_abstracts.json")
        )),
        eligibility_agent=EligibilityAgent(),
        summarizer_agent=SummarizerAgent(),
        critic_agent=CriticAgent(),
    )
    paused = workflow.run("metformin", recipient="test-recipient-1@example.test")
    result = workflow.resume(
        paused.thread_id,
        {
            "decision": "approved",
            "content_hash": paused.prepared_email.content_hash,
        },
    )
    assert result.workflow_status == "failed"
    assert result.email_delivery.status == DeliveryStatus.failed
    assert any("GMAIL_CREDENTIALS_PATH" in error for error in result.execution_errors)
