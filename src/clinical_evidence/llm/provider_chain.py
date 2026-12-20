"""Ordered structured-provider fallback for summarization and Critic calls."""

from dataclasses import dataclass
from typing import Generic, Literal, Protocol, TypeVar

from pydantic import BaseModel

from clinical_evidence.config import Settings
from clinical_evidence.exceptions import (
    GeminiIntegrationError,
    GeminiStructuredOutputError,
    GroqIntegrationError,
    GroqStructuredOutputError,
)

ResponseModel = TypeVar("ResponseModel", bound=BaseModel)
ProviderName = Literal["groq", "gemini", "deterministic_fallback"]
ProviderStatus = Literal["success", "disabled", "fallback", "not_needed"]


@dataclass(frozen=True)
class ProviderCallResult(Generic[ResponseModel]):
    response: ResponseModel | None
    provider: ProviderName
    provider_status: ProviderStatus
    model_name: str | None
    retry_count: int
    failure_category: str | None
    fallback_failure_category: str | None
    fallback_used: bool


class _StructuredClient(Protocol):
    retry_count: int
    ready: bool
    unavailable_failure_category: str | None

    def generate(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, object],
        response_model: type[ResponseModel],
    ) -> ResponseModel: ...


def generate_with_fallback(
    *,
    settings: Settings,
    groq_client: _StructuredClient,
    gemini_client: _StructuredClient,
    system_prompt: str,
    user_payload: dict[str, object],
    response_model: type[ResponseModel],
) -> ProviderCallResult[ResponseModel]:
    """Try Groq first; use Gemini only after a recoverable provider failure."""

    if not settings.groq_enabled:
        return _deterministic_result(
            status="disabled",
            retry_count=groq_client.retry_count,
        )

    groq_client.retry_count = 0
    primary_failure: str | None = None
    if groq_client.ready:
        try:
            response = groq_client.generate(
                system_prompt=system_prompt,
                user_payload=user_payload,
                response_model=response_model,
            )
            return ProviderCallResult(
                response=response,
                provider="groq",
                provider_status="success",
                model_name=settings.groq_model,
                retry_count=groq_client.retry_count,
                failure_category=None,
                fallback_failure_category=None,
                fallback_used=False,
            )
        except GroqStructuredOutputError as error:
            return _deterministic_result(
                status="fallback",
                retry_count=groq_client.retry_count,
                failure_category=error.failure_category,
                fallback_used=True,
            )
        except GroqIntegrationError as error:
            primary_failure = error.failure_category
            if not error.recoverable:
                return _deterministic_result(
                    status="fallback",
                    retry_count=groq_client.retry_count,
                    failure_category=primary_failure,
                    fallback_used=True,
                )
    else:
        primary_failure = groq_client.unavailable_failure_category
        if primary_failure not in {"MissingApiKey", "ClientInitializationError"}:
            return _deterministic_result(
                status="fallback",
                retry_count=groq_client.retry_count,
                failure_category=primary_failure,
                fallback_used=primary_failure is not None,
            )

    if not gemini_client.ready:
        return _deterministic_result(
            status="fallback",
            retry_count=groq_client.retry_count,
            failure_category=primary_failure or gemini_client.unavailable_failure_category,
            fallback_failure_category=(
                gemini_client.unavailable_failure_category
                if primary_failure is not None
                else None
            ),
            fallback_used=primary_failure is not None,
        )

    try:
        response = gemini_client.generate(
            system_prompt=system_prompt,
            user_payload=user_payload,
            response_model=response_model,
        )
    except GeminiStructuredOutputError as error:
        return _deterministic_result(
            status="fallback",
            retry_count=groq_client.retry_count,
            failure_category=primary_failure or error.failure_category,
            fallback_failure_category=(
                error.failure_category if primary_failure is not None else None
            ),
            fallback_used=True,
        )
    except GeminiIntegrationError as error:
        return _deterministic_result(
            status="fallback",
            retry_count=groq_client.retry_count,
            failure_category=primary_failure or error.failure_category,
            fallback_failure_category=(
                error.failure_category if primary_failure is not None else None
            ),
            fallback_used=True,
        )
    return ProviderCallResult(
        response=response,
        provider="gemini",
        provider_status="success",
        model_name=settings.gemini_model,
        retry_count=groq_client.retry_count,
        failure_category=primary_failure,
        fallback_failure_category=None,
        fallback_used=True,
    )


def _deterministic_result(
    *,
    status: ProviderStatus,
    retry_count: int,
    failure_category: str | None = None,
    fallback_failure_category: str | None = None,
    fallback_used: bool = False,
) -> ProviderCallResult[ResponseModel]:
    return ProviderCallResult(
        response=None,
        provider="deterministic_fallback",
        provider_status=status,
        model_name=None,
        retry_count=retry_count,
        failure_category=failure_category,
        fallback_failure_category=fallback_failure_category,
        fallback_used=fallback_used,
    )
