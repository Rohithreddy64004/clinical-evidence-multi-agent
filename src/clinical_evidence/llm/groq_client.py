"""Small, validated client for Groq's chat-completions API."""

import json
import math
import random
import time
from collections.abc import Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from clinical_evidence.config import Settings
from clinical_evidence.exceptions import GroqIntegrationError, GroqStructuredOutputError

ResponseModel = TypeVar("ResponseModel", bound=BaseModel)

_STRUCTURED_OUTPUT_MODELS = {
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-safeguard-20b",
    "qwen/qwen3.8-27b",
    "meta-models/muse-spark-open",
}
_MAX_RATE_LIMIT_RETRY_DELAY_SECONDS = 60.0


class GroqStructuredClient:
    """Call Groq in JSON mode and validate every response with Pydantic."""

    def __init__(
        self,
        settings: Settings,
        sdk_client: object | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        random_jitter: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self.settings = settings
        self._sleeper = sleeper
        self._random_jitter = random_jitter
        self._client = sdk_client
        self.retry_count = 0
        self.initialization_failure_category: str | None = None

        if not settings.groq_enabled or not self._api_key():
            return
        if self._client is not None:
            return

        try:
            from groq import Groq

            self._client = Groq(
                api_key=self._api_key(),
                timeout=settings.groq_timeout_seconds,
                max_retries=0,
            )
        except Exception:
            self.initialization_failure_category = "ClientInitializationError"

    @property
    def ready(self) -> bool:
        return (
            self.settings.groq_enabled
            and bool(self._api_key())
            and self._client is not None
        )

    @property
    def unavailable_failure_category(self) -> str | None:
        if not self.settings.groq_enabled:
            return None
        if not self._api_key():
            return "MissingApiKey"
        return self.initialization_failure_category or "ClientInitializationError"

    def generate(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, object],
        response_model: type[ResponseModel],
    ) -> ResponseModel:
        """Return a parsed model, retrying only transient API failures."""

        if not self.ready:
            raise GroqIntegrationError(
                "Groq is not configured for requests",
                self.unavailable_failure_category or "ProviderDisabled",
            )

        schema = json.dumps(response_model.model_json_schema(), ensure_ascii=True)
        messages = [
            {
                "role": "system",
                "content": (
                    f"{system_prompt}\n\n"
                    "Return one JSON object matching this schema exactly:\n"
                    f"{schema}"
                ),
            },
            {
                "role": "user",
                "content": json.dumps(user_payload, ensure_ascii=False),
            },
        ]
        self.retry_count = 0
        response = None
        for attempt in range(self.settings.groq_max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self.settings.groq_model,
                    messages=messages,
                    response_format=self._response_format(response_model),
                    temperature=0,
                    max_completion_tokens=4096,
                )
                break
            except Exception as error:
                category, retryable = self._classify_error(error)
                recoverable = retryable
                delay = None
                if category == "RateLimitError":
                    delay = self._rate_limit_retry_delay(error, attempt)
                    retryable = delay is not None
                elif retryable:
                    delay = min(0.5 * (2**attempt), 8.0)
                    delay += self._random_jitter(0.0, min(0.25, delay * 0.2))

                if (
                    retryable
                    and delay is not None
                    and attempt < self.settings.groq_max_retries
                ):
                    self.retry_count += 1
                    self._sleeper(delay)
                    continue
                raise GroqIntegrationError(
                    "Groq request failed",
                    category,
                    recoverable=recoverable,
                ) from None

        content = self._response_content(response)
        try:
            return response_model.model_validate_json(content)
        except ValidationError:
            raise GroqStructuredOutputError(
                "Groq returned JSON that did not match the required response model",
                "InvalidStructuredOutput",
            ) from None

    def _api_key(self) -> str | None:
        if self.settings.groq_api_key is None:
            return None
        value = self.settings.groq_api_key.get_secret_value()
        return value or None

    @staticmethod
    def _response_content(response: object) -> str:
        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError):
            raise GroqStructuredOutputError(
                "Groq returned an invalid completion response",
                "MalformedResponse",
            ) from None
        if not isinstance(content, str) or not content.strip():
            raise GroqStructuredOutputError(
                "Groq returned an empty response",
                "EmptyResponse",
            )
        return content

    def _response_format(self, response_model: type[BaseModel]) -> dict[str, object]:
        if self.settings.groq_model not in _STRUCTURED_OUTPUT_MODELS:
            return {"type": "json_object"}
        schema = response_model.model_json_schema()
        strict_schema = (
            self._strict_schema(schema)
            if self.settings.groq_model == "openai/gpt-oss-120b"
            else None
        )
        return {
            "type": "json_schema",
            "json_schema": {
                "name": response_model.__name__.lower(),
                "strict": strict_schema is not None,
                "schema": strict_schema if strict_schema is not None else schema,
            },
        }

    def _rate_limit_retry_delay(
        self,
        error: Exception,
        attempt: int,
    ) -> float | None:
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", None)
        if headers is None or not callable(getattr(headers, "get", None)):
            return None
        should_retry = headers.get("x-should-retry")
        if isinstance(should_retry, str) and should_retry.lower() == "false":
            return None

        delay = GroqStructuredClient._parse_retry_after(headers)
        if (
            delay is None
            and isinstance(should_retry, str)
            and should_retry.lower() == "true"
        ):
            delay = min(0.5 * (2**attempt), 8.0)
            delay += self._random_jitter(0.0, min(0.25, delay * 0.2))

        if delay is None or not math.isfinite(delay) or delay < 0:
            return None
        if delay > _MAX_RATE_LIMIT_RETRY_DELAY_SECONDS:
            return None
        return delay

    @staticmethod
    def _parse_retry_after(headers: object) -> float | None:
        header_get = getattr(headers, "get", None)
        if not callable(header_get):
            return None
        retry_after_ms = header_get("retry-after-ms")
        try:
            return float(retry_after_ms) / 1000
        except (TypeError, ValueError):
            pass

        retry_after = header_get("retry-after")
        try:
            return float(retry_after)
        except (TypeError, ValueError):
            pass

        try:
            retry_at = parsedate_to_datetime(retry_after)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return (retry_at - datetime.now(timezone.utc)).total_seconds()

    @staticmethod
    def _strict_schema(schema: dict[str, object]) -> dict[str, object] | None:
        """Return Groq's strict-compatible structural subset, or None if optional fields exist."""

        definitions = schema.get("$defs", {})
        if not isinstance(definitions, dict):
            return None
        validated_refs: set[str] = set()

        def convert(node: object) -> dict[str, object] | None:
            if not isinstance(node, dict):
                return None
            reference = node.get("$ref")
            if isinstance(reference, str):
                prefix = "#/$defs/"
                if not reference.startswith(prefix):
                    return None
                name = reference[len(prefix):]
                target = definitions.get(name)
                if not isinstance(target, dict):
                    return None
                if reference not in validated_refs:
                    validated_refs.add(reference)
                    if convert(target) is None:
                        return None
                return {"$ref": reference}

            if "anyOf" in node:
                branches = node["anyOf"]
                if not isinstance(branches, list):
                    return None
                converted = [convert(branch) for branch in branches]
                if any(branch is None for branch in converted):
                    return None
                return {"anyOf": converted}

            node_type = node.get("type")
            if node_type == "object":
                properties = node.get("properties")
                required = node.get("required")
                if not isinstance(properties, dict) or not isinstance(required, list):
                    return None
                if set(required) != set(properties) or node.get("additionalProperties") is not False:
                    return None
                converted_properties = {
                    key: convert(value) for key, value in properties.items()
                }
                if any(value is None for value in converted_properties.values()):
                    return None
                return {
                    "type": "object",
                    "properties": converted_properties,
                    "required": required,
                    "additionalProperties": False,
                }
            if node_type == "array":
                items = convert(node.get("items"))
                if items is None:
                    return None
                return {"type": "array", "items": items}
            if node_type in {"string", "integer", "number", "boolean", "null"}:
                converted = {"type": node_type}
                if "enum" in node:
                    converted["enum"] = node["enum"]
                return converted
            return None

        converted_definitions: dict[str, object] = {}
        for name, definition in definitions.items():
            converted = convert(definition)
            if converted is None:
                return None
            converted_definitions[name] = converted
        converted_root = convert(schema)
        if converted_root is None:
            return None
        if converted_definitions:
            converted_root["$defs"] = converted_definitions
        return converted_root

    @staticmethod
    def _classify_error(error: Exception) -> tuple[str, bool]:
        status_code = getattr(error, "status_code", None)
        error_name = type(error).__name__
        if status_code == 401 or error_name == "AuthenticationError":
            return "AuthenticationError", False
        if status_code == 403 or error_name == "PermissionDeniedError":
            return "PermissionDeniedError", False
        if status_code == 404 or error_name == "NotFoundError":
            return "ModelUnavailableError", False
        if status_code == 429 or error_name == "RateLimitError":
            return "RateLimitError", True
        if status_code in (408, 409, 425):
            return "TransientAPIError", True
        if status_code in (400, 422) or error_name in {
            "BadRequestError",
            "UnprocessableEntityError",
        }:
            return "InvalidRequestError", False
        if isinstance(status_code, int) and 400 <= status_code < 500:
            return f"ClientHTTPError{status_code}", False
        if isinstance(status_code, int) and status_code >= 500:
            return "ServerError", True

        if error_name == "APIResponseValidationError":
            return "MalformedResponse", False
        if error_name in {"APITimeoutError", "TimeoutException", "TimeoutError"}:
            return "APITimeoutError", True
        if error_name in {"APIConnectionError", "NetworkError", "ConnectionError"}:
            return "APIConnectionError", True
        if error_name == "InternalServerError":
            return "ServerError", True
        return "UnknownProviderError", False
