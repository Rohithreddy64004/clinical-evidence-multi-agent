import json
from types import SimpleNamespace

from clinical_evidence.agents.critic import CriticAgent
from clinical_evidence.agents.eligibility import EligibilityAgent
from clinical_evidence.agents.search import SearchAgentOutput
from clinical_evidence.agents.summarizer import (
    GroqSummaryResponse,
    SummarizerAgent,
)
from clinical_evidence.config import Settings
from clinical_evidence.llm.gemini_client import GeminiStructuredClient
from clinical_evidence.llm.groq_client import GroqStructuredClient
from clinical_evidence.models import (
    AgentExecutionMetadata,
    ApprovalStatus,
    DeliveryStatus,
)
from clinical_evidence.retrieval.dataset import load_synthetic_dataset
from clinical_evidence.workflow.graph import ClinicalEvidenceWorkflow


class FakeGroqError(Exception):
    def __init__(self, status_code):
        super().__init__("private provider error")
        self.status_code = status_code
        self.response = SimpleNamespace(
            headers={"x-should-retry": "false"},
        )


class APITimeoutError(Exception):
    pass


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(response),
                    )
                )
            ]
        )


class FakeGeminiInteractions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        text = response if isinstance(response, str) else json.dumps(response)
        return SimpleNamespace(output_text=text)


def _settings(**overrides):
    return Settings(
        _env_file=None,
        groq_enabled=True,
        groq_api_key="test-groq-secret",
        groq_max_retries=0,
        gemini_api_key="test-gemini-secret",
        gemini_model="test-gemini-model",
        **overrides,
    )


def _records():
    return load_synthetic_dataset("data/synthetic_clinical_abstracts.json")


def _no_sleep(delay):
    assert delay >= 0


def _no_jitter(lower, upper):
    assert lower <= upper
    return 0.0


def _included():
    return EligibilityAgent().run(_records()).included


def _summary_payload(records):
    studies, _ = SummarizerAgent._source_passages(records)
    passage_id = studies[0]["passages"][0]["passage_id"]
    return {
        "synthesis": [
            {
                "statement": "The included study reports cardiovascular outcomes.",
                "citations": [{"passage_id": passage_id}],
            }
        ],
        "conflicting_findings": [],
        "limitations": [
            {
                "statement": "The abstract limits the available study details.",
                "citations": [{"passage_id": passage_id}],
            }
        ],
    }


def _agents(settings, groq_responses, gemini_responses):
    groq_completions = FakeCompletions(groq_responses)
    groq_client = GroqStructuredClient(
        settings,
        sdk_client=SimpleNamespace(
            chat=SimpleNamespace(completions=groq_completions),
        ),
        sleeper=_no_sleep,
        random_jitter=_no_jitter,
    )
    gemini_interactions = FakeGeminiInteractions(gemini_responses)
    gemini_client = GeminiStructuredClient(
        settings,
        sdk_client=SimpleNamespace(interactions=gemini_interactions),
    )
    return groq_client, groq_completions, gemini_client, gemini_interactions


def _summarize(settings, groq_responses, gemini_responses):
    clients = _agents(settings, groq_responses, gemini_responses)
    output = SummarizerAgent(
        settings,
        groq_client=clients[0],
        gemini_client=clients[2],
    ).run("Metformin and cardiovascular outcomes", _included())
    return output, clients


def test_groq_success_does_not_call_gemini():
    records = _included()
    settings = _settings()
    output, (_, groq, _, gemini) = _summarize(
        settings,
        [_summary_payload(records)],
        [],
    )

    assert output.report.execution_metadata.provider == "groq"
    assert output.report.execution_metadata.fallback_used is False
    assert len(groq.calls) == 1
    assert gemini.calls == []


def test_groq_rate_limit_uses_gemini_and_preserves_original_failure():
    settings = _settings()
    output, (groq_client, groq, _, gemini) = _summarize(
        settings,
        [FakeGroqError(429)],
        [_summary_payload(_included())],
    )
    metadata = output.report.execution_metadata

    assert metadata.provider == "gemini"
    assert metadata.model_name == "test-gemini-model"
    assert metadata.provider_status == "success"
    assert metadata.fallback_used is True
    assert metadata.failure_category == "RateLimitError"
    assert metadata.fallback_failure_category is None
    assert "[SYN001]" in output.report.synthesis
    assert groq_client.retry_count == 0
    assert len(groq.calls) == 1
    assert len(gemini.calls) == 1
    assert gemini.calls[0]["store"] is False
    assert gemini.calls[0]["model"] == "test-gemini-model"
    assert gemini.calls[0]["response_format"]["mime_type"] == "application/json"
    assert gemini.calls[0]["response_format"]["schema"]["type"] == "object"
    assert "test-gemini-secret" not in repr(gemini.calls[0])


def test_groq_timeout_uses_gemini():
    output, (_, groq, _, gemini) = _summarize(
        _settings(),
        [APITimeoutError()],
        [_summary_payload(_included())],
    )

    assert output.report.execution_metadata.provider == "gemini"
    assert output.report.execution_metadata.failure_category == "APITimeoutError"
    assert len(groq.calls) == 1
    assert len(gemini.calls) == 1


def test_groq_and_gemini_fail_use_deterministic_fallback():
    output, (_, groq, _, gemini) = _summarize(
        _settings(),
        [FakeGroqError(429)],
        [FakeGroqError(503)],
    )
    metadata = output.report.execution_metadata

    assert metadata.provider == "deterministic_fallback"
    assert metadata.provider_status == "fallback"
    assert metadata.failure_category == "RateLimitError"
    assert metadata.fallback_failure_category == "ServerError"
    assert metadata.fallback_used is True
    assert output.report.synthesis.startswith("The evidence table contains")
    assert len(groq.calls) == 1
    assert len(gemini.calls) == 1


def test_malformed_gemini_structured_output_is_rejected():
    output, _ = _summarize(
        _settings(),
        [FakeGroqError(429)],
        ['{"synthesis": []}'],
    )

    metadata = output.report.execution_metadata
    assert metadata.provider == "deterministic_fallback"
    assert metadata.failure_category == "RateLimitError"
    assert metadata.fallback_failure_category == "InvalidStructuredOutput"
    assert output.report.synthesis.startswith("The evidence table contains")


def test_invalid_gemini_passage_id_is_rejected_without_using_its_claim():
    payload = _summary_payload(_included())
    payload["synthesis"][0]["citations"][0]["passage_id"] = "unknown-passage"
    output, _ = _summarize(
        _settings(),
        [FakeGroqError(429)],
        [payload],
    )

    metadata = output.report.execution_metadata
    assert metadata.provider == "deterministic_fallback"
    assert metadata.failure_category == "RateLimitError"
    assert metadata.fallback_failure_category == "InvalidEvidenceIds"
    assert output.report.synthesis.startswith("The evidence table contains")
    assert "included study reports cardiovascular outcomes" not in output.report.synthesis


def test_critic_uses_gemini_and_rejects_invalid_evidence_references():
    records = _records()
    eligibility = EligibilityAgent().run(records)
    settings = _settings()
    summary = SummarizerAgent(
        Settings(_env_file=None, groq_enabled=False),
    ).run("Metformin", eligibility.included).report
    summary.execution_metadata = AgentExecutionMetadata(
        provider="gemini",
        model_name="test-gemini-model",
        provider_status="success",
        provider_duration_ms=1,
    )
    groq_client, groq, gemini_client, gemini = _agents(
        settings,
        [FakeGroqError(429)],
        [
            {
                "approved": False,
                "findings": [
                    {
                        "category": "unsupported_claim",
                        "description": "Untrusted finding with an invalid record reference.",
                        "evidence_ids": ["SYN999"],
                    }
                ],
            }
        ],
    )

    result = CriticAgent(
        settings,
        groq_client=groq_client,
        gemini_client=gemini_client,
    ).run(summary, eligibility.decisions, records)

    assert result.approved is False
    assert result.revision_required is True
    assert result.execution_metadata.provider == "deterministic_fallback"
    assert result.execution_metadata.failure_category == "RateLimitError"
    assert result.execution_metadata.fallback_failure_category == "InvalidEvidenceIds"
    assert len(groq.calls) == 1
    assert len(gemini.calls) == 1
    assert any("semantic review was unavailable" in issue.lower() for issue in result.unresolved_issues)


def test_critic_reports_gemini_as_provider_for_a_valid_review():
    records = _records()
    eligibility = EligibilityAgent().run(records)
    report = SummarizerAgent(
        Settings(_env_file=None, groq_enabled=False),
    ).run("Metformin", eligibility.included).report
    settings = _settings()
    groq_client, _, gemini_client, _ = _agents(
        settings,
        [FakeGroqError(429)],
        [{"approved": True, "findings": []}],
    )

    result = CriticAgent(
        settings,
        groq_client=groq_client,
        gemini_client=gemini_client,
    ).run(report, eligibility.decisions, records)

    assert result.approved is True
    assert result.execution_metadata.provider == "gemini"
    assert result.execution_metadata.failure_category == "RateLimitError"
    assert result.execution_metadata.fallback_used is True


def test_critic_does_not_use_gemini_for_nonrecoverable_groq_413():
    records = _records()
    eligibility = EligibilityAgent().run(records)
    summary = SummarizerAgent(
        Settings(_env_file=None, groq_enabled=False),
    ).run("Metformin", eligibility.included).report
    settings = _settings()
    groq_client, _, gemini_client, gemini = _agents(
        settings,
        [FakeGroqError(413)],
        [{"approved": True, "findings": []}],
    )

    result = CriticAgent(
        settings,
        groq_client=groq_client,
        gemini_client=gemini_client,
    ).run(summary, eligibility.decisions, records)

    assert result.execution_metadata.provider == "deterministic_fallback"
    assert result.execution_metadata.failure_category == "ClientHTTPError413"
    assert result.execution_metadata.fallback_failure_category is None
    assert len(gemini.calls) == 0


def test_gemini_schema_parse_uses_the_same_pydantic_response_model():
    settings = _settings()
    client = GeminiStructuredClient(
        settings,
        sdk_client=SimpleNamespace(
            interactions=FakeGeminiInteractions([_summary_payload(_included())]),
        ),
    )

    response = client.generate(
        system_prompt="test",
        user_payload={},
        response_model=GroqSummaryResponse,
    )

    assert isinstance(response, GroqSummaryResponse)


def test_gemini_workflow_stops_for_human_approval_without_delivery(tmp_path):
    records = _records()
    settings = _settings(
        synthetic_only=True,
        opik_enabled=False,
        workflow_checkpoint_path=tmp_path / "workflow.sqlite",
        delivery_ledger_path=tmp_path / "delivery.sqlite",
    )

    class StaticSearch:
        def run(self, question, *, date_range=None):
            _ = date_range
            return SearchAgentOutput(
                research_question=question,
                synthetic_records=records,
                pubmed_records=[],
            )

    class BlockDelivery:
        def __init__(self):
            self.calls = []

        def deliver(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            raise AssertionError("Workflow must stop before delivery")

    def provider_clients(groq_responses, gemini_responses):
        groq_client = GroqStructuredClient(
            settings,
            sdk_client=SimpleNamespace(
                chat=SimpleNamespace(
                    completions=FakeCompletions(groq_responses),
                ),
            ),
            sleeper=_no_sleep,
            random_jitter=_no_jitter,
        )
        gemini_client = GeminiStructuredClient(
            settings,
            sdk_client=SimpleNamespace(
                interactions=FakeGeminiInteractions(gemini_responses),
            ),
        )
        return groq_client, gemini_client

    summary_clients = provider_clients(
        [FakeGroqError(429)],
        [_summary_payload(_included())],
    )
    critic_clients = provider_clients(
        [FakeGroqError(429)],
        [{"approved": True, "findings": []}],
    )
    delivery = BlockDelivery()
    workflow = ClinicalEvidenceWorkflow(
        settings=settings,
        search_agent=StaticSearch(),
        summarizer_agent=SummarizerAgent(
            settings,
            groq_client=summary_clients[0],
            gemini_client=summary_clients[1],
        ),
        critic_agent=CriticAgent(
            settings,
            groq_client=critic_clients[0],
            gemini_client=critic_clients[1],
        ),
        gmail_delivery=delivery,
    )
    try:
        state = workflow.run(
            "Metformin and cardiovascular outcomes",
            recipient="review@example.test",
            thread_id="mocked-gemini-awaiting-approval",
        )
    finally:
        workflow.close()

    assert state.summary.execution_metadata.provider == "gemini"
    assert state.critic_feedback.execution_metadata.provider == "gemini"
    assert state.workflow_status == "awaiting_approval"
    assert state.human_approval.status == ApprovalStatus.pending
    assert state.email_delivery.status == DeliveryStatus.not_sent
    assert delivery.calls == []
