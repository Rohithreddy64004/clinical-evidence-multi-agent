import json
from types import SimpleNamespace

import pytest

from clinical_evidence.agents.critic import (
    CriticAgent,
    GroqCriticResponse,
)
from clinical_evidence.agents.eligibility import EligibilityAgent
from clinical_evidence.agents.summarizer import (
    GroqCitation,
    GroqSummaryClaim,
    GroqSummaryResponse,
    SummarizerAgent,
)
from clinical_evidence.config import Settings
from clinical_evidence.exceptions import GroqIntegrationError
from clinical_evidence.llm.groq_client import GroqStructuredClient
from clinical_evidence.models import (
    AgentExecutionMetadata,
    CriticResult,
    EvidenceRecord,
    EvidenceSource,
)
from clinical_evidence.observability.opik_tracing import _filter_metadata
from clinical_evidence.retrieval.dataset import load_synthetic_dataset


class FakeGroqError(Exception):
    def __init__(self, status_code=None, headers=None):
        super().__init__("private provider error")
        self.status_code = status_code
        if headers is not None:
            self.response = SimpleNamespace(headers=headers)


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
        if hasattr(response, "choices"):
            return response
        if isinstance(response, str):
            content = response
        else:
            content = json.dumps(response)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content),
                )
            ]
        )


def fake_sdk(responses):
    completions = FakeCompletions(responses)
    return SimpleNamespace(
        chat=SimpleNamespace(completions=completions),
    ), completions


def groq_settings(**overrides):
    return Settings(
        _env_file=None,
        groq_enabled=True,
        groq_api_key="test-groq-secret",
        **overrides,
    )


def source_records():
    return load_synthetic_dataset("data/synthetic_clinical_abstracts.json")


def included_records():
    return EligibilityAgent().run(source_records()).included


def deterministic_summary(records=None):
    return SummarizerAgent(
        Settings(_env_file=None, groq_enabled=False),
    ).run(
        "Metformin and cardiovascular outcomes",
        records if records is not None else included_records(),
    )


def source_passage_id(record, records=None):
    included = records if records is not None else included_records()
    index = next(i for i, item in enumerate(included, start=1) if item == record)
    return f"passage-{index:04d}"


def valid_summary_payload(records=None):
    included = records if records is not None else included_records()

    def claim(record: EvidenceRecord, statement: str):
        return {
            "statement": statement,
            "citations": [
                {
                    "passage_id": source_passage_id(record, included),
                }
            ],
        }

    return {
        "synthesis": [
            claim(included[0], "The study reports cardiovascular outcomes.")
        ],
        "conflicting_findings": [],
        "limitations": [
            claim(
                included[0],
                "The abstract provides the reported study-level information.",
            )
        ],
    }


def test_groq_summarizer_accepts_validated_structured_output():
    payload = valid_summary_payload()
    sdk, completions = fake_sdk([payload])
    client = GroqStructuredClient(groq_settings(), sdk_client=sdk)

    output = SummarizerAgent(groq_settings(), groq_client=client).run(
        "Metformin and cardiovascular outcomes",
        included_records(),
    )

    metadata = output.report.execution_metadata
    assert metadata.provider == "groq"
    assert metadata.provider_status == "success"
    assert metadata.model_name == "openai/gpt-oss-120b"
    assert metadata.fallback_used is False
    assert "SYN001" in output.report.synthesis
    assert output.report.evidence_table.rows == deterministic_summary().evidence_table.rows
    assert all(
        row.citation == row.record_id
        for row in output.report.evidence_table.rows
    )
    response_schema = GroqSummaryResponse.model_json_schema()
    assert "evidence_table" not in response_schema["properties"]
    citation_schema = response_schema["$defs"]["GroqCitation"]
    assert set(citation_schema["properties"]) == {"passage_id"}
    assert completions.calls[0]["model"] == "openai/gpt-oss-120b"
    response_format = completions.calls[0]["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["name"] == "groqsummaryresponse"
    assert completions.calls[0]["temperature"] == 0
    user_payload = json.loads(completions.calls[0]["messages"][1]["content"])
    assert set(user_payload["included_studies"][0]) == {
        "record_id",
        "source_type",
        "passages",
    }
    assert user_payload["included_studies"][0]["passages"] == [
        {
            "passage_id": "passage-0001",
            "text": included_records()[0].source_text,
        }
    ]


def test_summarizer_sends_actual_critic_findings_with_revision_request():
    feedback = CriticResult(
        approved=False,
        revision_required=True,
        unresolved_issues=["Remove unsupported causal language."],
        contradictions=["Synthesis overstates the reported association."],
        missing_limitations=["Clarify the limits of abstract-only evidence."],
    )
    sdk, completions = fake_sdk([valid_summary_payload()])
    settings = groq_settings()

    output = SummarizerAgent(
        settings,
        groq_client=GroqStructuredClient(settings, sdk_client=sdk),
    ).run(
        "Metformin and cardiovascular outcomes",
        included_records(),
        revision_feedback=feedback,
        previous_summary=deterministic_summary().report,
    )

    assert output.report.execution_metadata.provider_status == "success"
    user_payload = json.loads(completions.calls[0]["messages"][1]["content"])
    assert user_payload["critic_feedback"] == feedback.model_dump(
        mode="json",
        exclude={"execution_metadata"},
    )
    assert user_payload["previous_summary"] == {
        "synthesis": deterministic_summary().report.synthesis,
        "conflicting_findings": deterministic_summary().report.conflicting_findings,
        "limitations": deterministic_summary().report.limitations,
    }


def test_revision_rejects_unknown_application_passage_ids():
    feedback = CriticResult(
        approved=False,
        revision_required=True,
        unresolved_issues=["Correct the unsupported statement."],
    )
    payload = valid_summary_payload()
    payload["synthesis"][0]["citations"][0]["passage_id"] = "unknown-passage"
    sdk, _ = fake_sdk([payload])
    settings = groq_settings()

    output = SummarizerAgent(
        settings,
        groq_client=GroqStructuredClient(settings, sdk_client=sdk),
    ).run(
        "Metformin",
        included_records(),
        revision_feedback=feedback,
        previous_summary=deterministic_summary().report,
    )

    assert output.report.execution_metadata.provider_status == "fallback"
    assert (
        output.report.execution_metadata.failure_category == "InvalidEvidenceIds"
    )


def test_application_resolves_passages_to_exact_source_with_whitespace_and_punctuation():
    source_text = " \tA result: 3.2% (p<0.05).\nA  second sentence.\t "
    record = EvidenceRecord(
        record_id="PMID:12345678",
        source_type=EvidenceSource.pubmed,
        pmid="12345678",
        abstract=source_text,
        source_text=source_text,
    )

    studies, passages_by_id = SummarizerAgent._source_passages([record])
    passage = studies[0]["passages"][0]
    citation = GroqCitation(passage_id=passage["passage_id"])
    claim = GroqSummaryClaim(statement="A cautious statement.", citations=[citation])

    assert passage["text"] == source_text
    assert passages_by_id["passage-0001"] == (record, source_text)
    assert SummarizerAgent._render_claims([claim], passages_by_id) == [
        "A cautious statement. [PMID:12345678]"
    ]


@pytest.mark.parametrize(
    "altered_excerpt",
    [
        "A result: 3.2% (p<0,05).",
        "A second sentence.",
    ],
)
def test_citation_resolver_rejects_punctuation_or_whitespace_changes(altered_excerpt):
    source_text = "A result: 3.2% (p<0.05). A  second sentence."
    record = EvidenceRecord(
        record_id="PMID:12345678",
        source_type=EvidenceSource.pubmed,
        pmid="12345678",
        abstract=source_text,
        source_text=source_text,
    )
    claim = GroqSummaryClaim(
        statement="A claim.",
        citations=[GroqCitation(passage_id="passage-0001")],
    )

    with pytest.raises(GroqIntegrationError) as error:
        SummarizerAgent._render_claims(
            [claim],
            {"passage-0001": (record, altered_excerpt)},
        )

    assert error.value.failure_category == "CitationExcerptNotInSource"


def test_groq_cannot_override_application_generated_study_details():
    payload = valid_summary_payload()
    payload["evidence_table"] = {
        "rows": [{"record_id": "SYN001", "sample_size": 999}]
    }
    sdk, _ = fake_sdk([payload])
    settings = groq_settings()

    output = SummarizerAgent(
        settings,
        groq_client=GroqStructuredClient(settings, sdk_client=sdk),
    ).run("Metformin", included_records())

    assert output.report.execution_metadata.provider_status == "fallback"
    assert output.report.execution_metadata.failure_category == "InvalidStructuredOutput"
    assert output.report.evidence_table == deterministic_summary().report.evidence_table


def test_groq_summarizer_preserves_cited_conflicting_findings():
    payload = valid_summary_payload()
    source = included_records()[0]
    payload["conflicting_findings"] = [
        {
            "statement": "The studies report different cardiovascular findings.",
            "citations": [
                {"passage_id": source_passage_id(source)}
            ],
        }
    ]
    sdk, _ = fake_sdk([payload])
    settings = groq_settings()
    output = SummarizerAgent(
        settings,
        groq_client=GroqStructuredClient(settings, sdk_client=sdk),
    ).run("Metformin", included_records())

    assert output.report.execution_metadata.provider_status == "success"
    assert "different cardiovascular findings" in output.report.conflicting_findings[0]
    assert "[SYN001]" in output.report.conflicting_findings[0]


def test_groq_summarizer_deduplicates_valid_duplicate_claim_citations():
    payload = valid_summary_payload()
    claim = payload["synthesis"][0]
    claim["citations"].append(dict(claim["citations"][0]))
    sdk, _ = fake_sdk([payload])
    settings = groq_settings()

    output = SummarizerAgent(
        settings,
        groq_client=GroqStructuredClient(settings, sdk_client=sdk),
    ).run("Metformin", included_records())

    assert output.report.execution_metadata.provider_status == "success"
    assert output.report.synthesis.count("[SYN001]") == 1


def test_groq_summarizer_constructs_pubmed_citation_and_preserves_source_metadata():
    record = EvidenceRecord(
        record_id="PMID:12345678",
        source_type=EvidenceSource.pubmed,
        pmid="12345678",
        title="Synthetic public study title",
        publication_year=2022,
        url="https://pubmed.ncbi.nlm.nih.gov/12345678/",
        abstract=(
            "A randomized study enrolled 48 adults with type 2 diabetes. "
            "Cardiovascular outcomes were reported."
        ),
        source_text=(
            "A randomized study enrolled 48 adults with type 2 diabetes. "
            "Cardiovascular outcomes were reported."
        ),
        authors=["Example Author"],
        journal="Example Journal",
    )
    payload = valid_summary_payload([record])
    sdk, _ = fake_sdk([payload])
    settings = groq_settings()

    output = SummarizerAgent(
        settings,
        groq_client=GroqStructuredClient(settings, sdk_client=sdk),
    ).run("Metformin and cardiovascular outcomes", [record])

    row = output.report.evidence_table.rows[0]
    assert output.report.execution_metadata.provider_status == "success"
    assert row.record_id == "PMID:12345678"
    assert row.citation == "PMID:12345678"
    assert output.report.synthetic_records == []
    assert output.report.pubmed_records == [record]
    preserved = output.report.pubmed_records[0]
    assert preserved.title == record.title
    assert preserved.publication_year == record.publication_year
    assert preserved.url == record.url
    assert preserved.source_text == record.source_text
    assert preserved.pmid == record.pmid


@pytest.mark.parametrize(
    ("response_mutation", "failure_category"),
    [
        (lambda payload: payload.update(synthesis=[]), "InvalidStructuredOutput"),
        (
            lambda payload: payload["synthesis"][0].update({"citations": []}),
            "MissingClaimCitations",
        ),
        (
            lambda payload: payload["synthesis"][0]["citations"][0].update(
                {"passage_id": "passage-9999"}
            ),
            "InvalidEvidenceIds",
        ),
        (
            lambda payload: payload["synthesis"][0]["citations"][0].update(
                {"passage_id": "invented-passage"}
            ),
            "InvalidEvidenceIds",
        ),
        (
            lambda payload: payload["synthesis"][0]["citations"].append(
                {"passage_id": "unknown-duplicate"}
            ),
            "InvalidEvidenceIds",
        ),
    ],
)
def test_invalid_groq_summary_falls_back_with_explicit_provenance(
    response_mutation,
    failure_category,
):
    payload = valid_summary_payload()
    response_mutation(payload)
    sdk, _ = fake_sdk([payload])
    client = GroqStructuredClient(groq_settings(), sdk_client=sdk)
    output = SummarizerAgent(groq_settings(), groq_client=client).run(
        "Metformin and cardiovascular outcomes",
        included_records(),
    )

    metadata = output.report.execution_metadata
    assert metadata.provider == "deterministic_fallback"
    assert metadata.provider_status == "fallback"
    assert metadata.fallback_used is True
    assert metadata.failure_category == failure_category
    assert output.report.synthesis == deterministic_summary().report.synthesis


def test_invalid_json_and_empty_groq_response_use_deterministic_fallback():
    for response, category in (("{", "InvalidStructuredOutput"), ("", "EmptyResponse")):
        sdk, _ = fake_sdk([response])
        client = GroqStructuredClient(groq_settings(), sdk_client=sdk)
        output = SummarizerAgent(groq_settings(), groq_client=client).run(
            "Metformin",
            included_records(),
        )
        assert output.report.execution_metadata.failure_category == category
        assert output.report.execution_metadata.fallback_used is True


def test_malformed_groq_completion_uses_deterministic_fallback():
    sdk, _ = fake_sdk([SimpleNamespace(choices=[])])
    client = GroqStructuredClient(groq_settings(), sdk_client=sdk)
    output = SummarizerAgent(groq_settings(), groq_client=client).run(
        "Metformin",
        included_records(),
    )

    assert output.report.execution_metadata.failure_category == "MalformedResponse"
    assert output.report.execution_metadata.fallback_used is True


def test_groq_critic_adds_semantic_review_to_deterministic_checks():
    records = source_records()
    decisions = EligibilityAgent().run(records)
    report = deterministic_summary(decisions.included).report
    sdk, completions = fake_sdk([{"approved": True, "findings": []}])
    settings = groq_settings()
    critic = CriticAgent(
        settings,
        groq_client=GroqStructuredClient(settings, sdk_client=sdk),
    )

    result = critic.run(report, decisions.decisions, records)

    assert result.approved is True
    assert result.execution_metadata.provider == "groq"
    assert result.execution_metadata.provider_status == "success"
    response_format = completions.calls[0]["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["name"] == "groqcriticresponse"


def test_groq_critic_sends_only_included_sources_with_exact_text_and_full_decisions():
    records = source_records()
    decisions = EligibilityAgent().run(records)
    report = deterministic_summary(decisions.included).report
    sdk, completions = fake_sdk([{"approved": True, "findings": []}])
    settings = groq_settings()
    critic = CriticAgent(
        settings,
        groq_client=GroqStructuredClient(settings, sdk_client=sdk),
    )

    result = critic.run(report, decisions.decisions, records)

    payload = json.loads(completions.calls[0]["messages"][1]["content"])
    expected_source_text = {
        record.record_id: record.source_text or record.abstract or ""
        for record in decisions.included
    }
    assert result.approved is True
    assert {
        item["record_id"]: item["abstract"]
        for item in payload["source_records"]
    } == expected_source_text
    assert {
        item["record_id"]: item["decision"]
        for item in payload["eligibility_decisions"]
    } == {
        decision.record_id: decision.decision.value
        for decision in decisions.decisions
    }
    assert payload["report"]["synthesis"] == report.synthesis
    assert payload["report"]["evidence_table"] == (
        report.evidence_table.model_dump(mode="json")
    )
    assert len(payload["source_records"]) < len(records)


def test_groq_critic_semantic_failure_requires_revision():
    records = source_records()
    decisions = EligibilityAgent().run(records)
    report = deterministic_summary(decisions.included).report
    sdk, _ = fake_sdk(
        [
            {
                "approved": False,
                "findings": [
                    {
                        "category": "unsupported_claim",
                        "description": "A claim needs further source support.",
                        "evidence_ids": ["SYN001"],
                    }
                ],
            }
        ]
    )
    settings = groq_settings()
    result = CriticAgent(
        settings,
        groq_client=GroqStructuredClient(settings, sdk_client=sdk),
    ).run(report, decisions.decisions, records)

    assert result.approved is False
    assert result.revision_required is True
    assert result.unsupported_statements
    assert result.execution_metadata.provider_status == "success"


def test_critic_rejects_unsupported_model_claim_despite_valid_passage_reference():
    records = source_records()
    decisions = EligibilityAgent().run(records)
    report = deterministic_summary(decisions.included).report
    report.synthesis = "Metformin prevents cardiovascular events. [SYN001]"
    report.execution_metadata = AgentExecutionMetadata(
        provider="groq",
        model_name="openai/gpt-oss-120b",
        provider_status="success",
        provider_duration_ms=1,
    )
    sdk, _ = fake_sdk(
        [
            {
                "approved": False,
                "findings": [
                    {
                        "category": "unsupported_claim",
                        "description": "The source does not establish prevention.",
                        "evidence_ids": ["SYN001"],
                    }
                ],
            }
        ]
    )
    settings = groq_settings()

    result = CriticAgent(
        settings,
        groq_client=GroqStructuredClient(settings, sdk_client=sdk),
    ).run(report, decisions.decisions, records)

    assert result.approved is False
    assert result.revision_required is True
    assert result.unsupported_statements == [
        "The source does not establish prevention. [SYN001]"
    ]


def test_critic_fails_closed_when_groq_summary_has_no_semantic_review():
    records = source_records()
    decisions = EligibilityAgent().run(records)
    report = deterministic_summary(decisions.included).report
    report.execution_metadata = AgentExecutionMetadata(
        provider="groq",
        model_name="openai/gpt-oss-120b",
        provider_status="success",
        provider_duration_ms=1,
    )

    result = CriticAgent(
        Settings(_env_file=None, groq_enabled=False),
    ).run(report, decisions.decisions, records)

    assert result.approved is False
    assert result.revision_required is True
    assert any(
        "semantic review was unavailable" in issue.lower()
        for issue in result.unresolved_issues
    )


def test_critic_provider_failure_fails_closed_for_groq_generated_summary():
    records = source_records()
    decisions = EligibilityAgent().run(records)
    report = deterministic_summary(decisions.included).report
    report.execution_metadata = AgentExecutionMetadata(
        provider="groq",
        model_name="openai/gpt-oss-120b",
        provider_status="success",
        provider_duration_ms=1,
    )
    sdk, _ = fake_sdk([FakeGroqError(status_code=404)])
    settings = groq_settings()

    result = CriticAgent(
        settings,
        groq_client=GroqStructuredClient(settings, sdk_client=sdk),
    ).run(report, decisions.decisions, records)

    assert result.approved is False
    assert result.revision_required is True
    assert result.execution_metadata.failure_category == "ModelUnavailableError"
    assert any("semantic review was unavailable" in issue.lower() for issue in result.unresolved_issues)


def test_invalid_critic_ids_fall_back_and_preserve_deterministic_result():
    records = source_records()
    decisions = EligibilityAgent().run(records)
    report = deterministic_summary(decisions.included).report
    sdk, _ = fake_sdk(
        [
            {
                "approved": False,
                "findings": [
                    {
                        "category": "unsupported_claim",
                        "description": "Invalid evidence reference.",
                        "evidence_ids": ["SYN999"],
                    }
                ],
            }
        ]
    )
    settings = groq_settings()
    result = CriticAgent(
        settings,
        groq_client=GroqStructuredClient(settings, sdk_client=sdk),
    ).run(report, decisions.decisions, records)

    assert result.execution_metadata.provider_status == "fallback"
    assert result.execution_metadata.failure_category == "InvalidEvidenceIds"
    assert result.execution_metadata.fallback_used is True
    assert result.approved is True


def test_groq_disabled_and_missing_key_do_not_make_requests():
    sdk, completions = fake_sdk([])
    disabled_settings = Settings(_env_file=None, groq_enabled=False)
    disabled = SummarizerAgent(
        disabled_settings,
        groq_client=GroqStructuredClient(disabled_settings, sdk_client=sdk),
    ).run("Metformin", included_records())
    assert disabled.report.execution_metadata.provider_status == "disabled"

    no_key_settings = Settings(_env_file=None, groq_enabled=True)
    missing_key = SummarizerAgent(
        no_key_settings,
        groq_client=GroqStructuredClient(no_key_settings, sdk_client=sdk),
    ).run("Metformin", included_records())
    assert missing_key.report.execution_metadata.failure_category == "MissingApiKey"
    assert missing_key.report.execution_metadata.fallback_used is True
    assert completions.calls == []


def test_groq_timeout_retries_are_bounded_with_exponential_backoff():
    sdk, completions = fake_sdk(
        [APITimeoutError(), APITimeoutError(), APITimeoutError()]
    )
    sleeps = []
    client = GroqStructuredClient(
        groq_settings(groq_max_retries=2),
        sdk_client=sdk,
        sleeper=sleeps.append,
        random_jitter=lambda _lower, _upper: 0.0,
    )

    with pytest.raises(GroqIntegrationError) as error:
        client.generate(
            system_prompt="test",
            user_payload={},
            response_model=GroqCriticResponse,
        )

    assert error.value.failure_category == "APITimeoutError"
    assert len(completions.calls) == 3
    assert sleeps == [0.5, 1.0]
    assert client.retry_count == 2


def test_groq_authentication_failure_is_not_retried():
    sdk, completions = fake_sdk([FakeGroqError(status_code=401)])
    sleeps = []
    client = GroqStructuredClient(
        groq_settings(groq_max_retries=2),
        sdk_client=sdk,
        sleeper=sleeps.append,
    )

    with pytest.raises(GroqIntegrationError) as error:
        client.generate(
            system_prompt="test",
            user_payload={},
            response_model=GroqCriticResponse,
        )

    assert error.value.failure_category == "AuthenticationError"
    assert len(completions.calls) == 1
    assert sleeps == []
    assert "private provider error" not in str(error.value)


def test_groq_invalid_request_is_not_retried():
    sdk, completions = fake_sdk([FakeGroqError(status_code=400)])
    sleeps = []
    client = GroqStructuredClient(
        groq_settings(groq_max_retries=2),
        sdk_client=sdk,
        sleeper=sleeps.append,
    )

    with pytest.raises(GroqIntegrationError) as error:
        client.generate(
            system_prompt="test",
            user_payload={},
            response_model=GroqCriticResponse,
        )

    assert error.value.failure_category == "InvalidRequestError"
    assert len(completions.calls) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("status_code", "failure_category"),
    [
        (403, "PermissionDeniedError"),
        (404, "ModelUnavailableError"),
        (418, "ClientHTTPError418"),
    ],
)
def test_groq_classifies_nonretryable_client_failures_without_provider_text(
    status_code,
    failure_category,
):
    sdk, completions = fake_sdk([FakeGroqError(status_code=status_code)])
    sleeps = []
    client = GroqStructuredClient(
        groq_settings(groq_max_retries=2),
        sdk_client=sdk,
        sleeper=sleeps.append,
    )

    with pytest.raises(GroqIntegrationError) as error:
        client.generate(
            system_prompt="test",
            user_payload={},
            response_model=GroqCriticResponse,
        )

    assert error.value.failure_category == failure_category
    assert len(completions.calls) == 1
    assert sleeps == []
    assert "private provider error" not in str(error.value)


def test_groq_rate_limit_retries_until_success():
    sdk, completions = fake_sdk(
        [
            FakeGroqError(status_code=429, headers={"retry-after-ms": "500"}),
            FakeGroqError(status_code=429, headers={"retry-after": "1"}),
            {"approved": True, "findings": []},
        ]
    )
    sleeps = []
    client = GroqStructuredClient(
        groq_settings(),
        sdk_client=sdk,
        sleeper=sleeps.append,
        random_jitter=lambda _lower, _upper: 0.0,
    )

    result = client.generate(
        system_prompt="test",
        user_payload={},
        response_model=GroqCriticResponse,
    )

    assert result.approved is True
    assert len(completions.calls) == 3
    assert sleeps == [0.5, 1.0]
    assert client.retry_count == 2


def test_groq_rate_limit_without_retry_guidance_fails_without_retrying():
    sdk, completions = fake_sdk([FakeGroqError(status_code=429)])
    sleeps = []
    client = GroqStructuredClient(
        groq_settings(groq_max_retries=2),
        sdk_client=sdk,
        sleeper=sleeps.append,
    )

    with pytest.raises(GroqIntegrationError) as error:
        client.generate(
            system_prompt="test",
            user_payload={},
            response_model=GroqCriticResponse,
        )

    assert error.value.failure_category == "RateLimitError"
    assert len(completions.calls) == 1
    assert sleeps == []
    assert client.retry_count == 0
    assert "private provider error" not in str(error.value)


def test_groq_rate_limit_respects_explicit_no_retry_header():
    sdk, completions = fake_sdk(
        [
            FakeGroqError(
                status_code=429,
                headers={
                    "retry-after": "1",
                    "x-should-retry": "false",
                },
            )
        ]
    )
    sleeps = []
    client = GroqStructuredClient(
        groq_settings(groq_max_retries=2),
        sdk_client=sdk,
        sleeper=sleeps.append,
    )

    with pytest.raises(GroqIntegrationError) as error:
        client.generate(
            system_prompt="test",
            user_payload={},
            response_model=GroqCriticResponse,
        )

    assert error.value.failure_category == "RateLimitError"
    assert len(completions.calls) == 1
    assert sleeps == []
    assert client.retry_count == 0


def test_groq_rate_limit_uses_backoff_when_provider_explicitly_requests_retry():
    sdk, completions = fake_sdk(
        [
            FakeGroqError(
                status_code=429,
                headers={"x-should-retry": "true"},
            ),
            {"approved": True, "findings": []},
        ]
    )
    sleeps = []
    client = GroqStructuredClient(
        groq_settings(groq_max_retries=1),
        sdk_client=sdk,
        sleeper=sleeps.append,
        random_jitter=lambda _lower, _upper: 0.0,
    )

    result = client.generate(
        system_prompt="test",
        user_payload={},
        response_model=GroqCriticResponse,
    )

    assert result.approved is True
    assert len(completions.calls) == 2
    assert sleeps == [0.5]
    assert client.retry_count == 1


def test_groq_rate_limit_does_not_wait_beyond_safe_header_limit():
    sdk, completions = fake_sdk(
        [
            FakeGroqError(
                status_code=429,
                headers={"retry-after": "61"},
            )
        ]
    )
    sleeps = []
    client = GroqStructuredClient(
        groq_settings(groq_max_retries=2),
        sdk_client=sdk,
        sleeper=sleeps.append,
    )

    with pytest.raises(GroqIntegrationError) as error:
        client.generate(
            system_prompt="test",
            user_payload={},
            response_model=GroqCriticResponse,
        )

    assert error.value.failure_category == "RateLimitError"
    assert len(completions.calls) == 1
    assert sleeps == []
    assert client.retry_count == 0


def test_groq_rate_limit_ignores_non_finite_retry_delay():
    sdk, completions = fake_sdk(
        [
            FakeGroqError(
                status_code=429,
                headers={"retry-after": "nan"},
            )
        ]
    )
    sleeps = []
    client = GroqStructuredClient(
        groq_settings(groq_max_retries=2),
        sdk_client=sdk,
        sleeper=sleeps.append,
    )

    with pytest.raises(GroqIntegrationError) as error:
        client.generate(
            system_prompt="test",
            user_payload={},
            response_model=GroqCriticResponse,
        )

    assert error.value.failure_category == "RateLimitError"
    assert len(completions.calls) == 1
    assert sleeps == []
    assert client.retry_count == 0


def test_groq_network_failures_retry_within_configured_bound():
    class APIConnectionError(Exception):
        pass

    sdk, completions = fake_sdk(
        [APIConnectionError(), {"approved": True, "findings": []}]
    )
    sleeps = []
    client = GroqStructuredClient(
        groq_settings(groq_max_retries=1),
        sdk_client=sdk,
        sleeper=sleeps.append,
        random_jitter=lambda _lower, _upper: 0.0,
    )

    result = client.generate(
        system_prompt="test",
        user_payload={},
        response_model=GroqCriticResponse,
    )

    assert result.approved is True
    assert len(completions.calls) == 2
    assert sleeps == [0.5]
    assert client.retry_count == 1


def test_groq_unknown_provider_error_is_not_mislabeled_permanent():
    sdk, completions = fake_sdk([RuntimeError("private provider details")])
    client = GroqStructuredClient(groq_settings(), sdk_client=sdk)

    with pytest.raises(GroqIntegrationError) as error:
        client.generate(
            system_prompt="test",
            user_payload={},
            response_model=GroqCriticResponse,
        )

    assert error.value.failure_category == "UnknownProviderError"
    assert len(completions.calls) == 1
    assert "private provider details" not in str(error.value)


def test_groq_uses_json_schema_for_a_supported_model():
    sdk, completions = fake_sdk([{"approved": True, "findings": []}])
    settings = groq_settings(groq_model="openai/gpt-oss-120b")
    client = GroqStructuredClient(settings, sdk_client=sdk)

    client.generate(
        system_prompt="test",
        user_payload={},
        response_model=GroqCriticResponse,
    )

    response_format = completions.calls[0]["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["name"] == "groqcriticresponse"


def test_groq_summary_uses_strict_schema_when_compatible():
    sdk, completions = fake_sdk([valid_summary_payload()])
    settings = groq_settings()
    GroqStructuredClient(settings, sdk_client=sdk).generate(
        system_prompt="test",
        user_payload={},
        response_model=GroqSummaryResponse,
    )

    response_format = completions.calls[0]["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True


def test_eligibility_decisions_remain_deterministic_with_groq_enabled():
    records = source_records()
    result = EligibilityAgent().run(records)
    assert {
        decision.record_id: decision.decision.value
        for decision in result.decisions
    } == {
        "SYN001": "include",
        "SYN002": "include",
        "SYN003": "needs_review",
        "SYN004": "exclude",
        "SYN005": "exclude",
        "SYN006": "exclude",
        "SYN007": "exclude",
        "SYN008": "include",
    }


def test_opik_provider_metadata_allowlist_excludes_sensitive_content():
    safe = _filter_metadata(
        {
            "provider": "groq",
            "model_name": "openai/gpt-oss-120b",
            "provider_status": "fallback",
            "provider_duration_ms": 120,
            "retry_count": 2,
            "error_category": "RateLimitError",
            "fallback_used": True,
            "api_key": "test-groq-secret",
            "abstract": "private abstract",
            "email_body": "private email",
        }
    )

    assert safe == {
        "provider": "groq",
        "model_name": "openai/gpt-oss-120b",
        "provider_status": "fallback",
        "provider_duration_ms": 120,
        "retry_count": 2,
        "error_category": "RateLimitError",
        "fallback_used": True,
    }
    assert "test-groq-secret" not in repr(safe)


def test_graph_maps_agent_provenance_to_safe_opik_metadata():
    from clinical_evidence.models import (
        AgentExecutionMetadata,
        EvidenceTable,
        ResearchReport,
    )
    from clinical_evidence.workflow.graph import ClinicalEvidenceWorkflow

    report = ResearchReport(
        research_question="private question",
        search_date="2026-12-19",
        date_range="2020 onward",
        synthesis="private summary",
        evidence_table=EvidenceTable(),
        execution_metadata=AgentExecutionMetadata(
            provider="deterministic",
            model_name="openai/gpt-oss-120b",
            provider_status="fallback",
            provider_duration_ms=12.3,
            retry_count=2,
            failure_category="RateLimitError",
            fallback_used=True,
        ),
    )
    node_metadata = ClinicalEvidenceWorkflow._node_result_metadata(
        "summarization",
        {"summary": report},
    )
    safe = _filter_metadata(node_metadata)

    assert safe["provider"] == "deterministic"
    assert safe["model_name"] == "openai/gpt-oss-120b"
    assert safe["provider_status"] == "fallback"
    assert safe["provider_duration_ms"] == 12.3
    assert safe["retry_count"] == 2
    assert safe["error_category"] == "RateLimitError"
    assert safe["fallback_used"] is True
    assert "private question" not in repr(safe)
    assert "private summary" not in repr(safe)
