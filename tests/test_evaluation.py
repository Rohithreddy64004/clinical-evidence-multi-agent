from unittest.mock import Mock

from clinical_evidence.evaluation import evaluate_synthetic_dataset


def test_synthetic_evaluation_is_offline_and_reports_expected_metrics(monkeypatch):
    from clinical_evidence.llm.groq_client import GroqStructuredClient

    monkeypatch.setenv("GROQ_ENABLED", "true")
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-used")
    monkeypatch.setenv("OPIK_ENABLED", "true")
    monkeypatch.setenv("OPIK_API_KEY", "test-key-not-used")
    monkeypatch.setattr(
        GroqStructuredClient,
        "generate",
        Mock(side_effect=AssertionError("synthetic evaluation must not call Groq")),
    )

    result = evaluate_synthetic_dataset()

    assert result.dataset_version == "v1"
    assert result.evaluated_record_count == 8
    assert result.eligibility_accuracy == 1.0
    assert result.include_precision == 1.0
    assert result.include_recall == 1.0
    assert result.citation_validation_rate == 1.0
    assert result.valid_citation_count == result.citation_count == 3
    assert result.source_separation_valid is True
    assert result.critic_approved_supported_summary is True
    assert result.critic_detected_unsupported_claim is True
    assert result.evaluation_scope == "fictional_synthetic_records_only"
