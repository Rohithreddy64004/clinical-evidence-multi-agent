"""Structured Gemini client using Google's official Gen AI SDK."""

import json
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from clinical_evidence.config import Settings
from clinical_evidence.exceptions import (
    GeminiIntegrationError,
    GeminiStructuredOutputError,
)

ResponseModel = TypeVar("ResponseModel", bound=BaseModel)
_REQUEST_TIMEOUT_MS = 60_000


class GeminiStructuredClient:
    """Call Gemini's Interactions API and validate every response with Pydantic."""

    def __init__(
        self,
        settings: Settings,
        sdk_client: object | None = None,
    ) -> None:
        self.settings = settings
        self._client = sdk_client
        self.retry_count = 0
        self.initialization_failure_category: str | None = None

        if not self._api_key() or self._client is not None:
            return

        try:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self._api_key(),
                http_options=types.HttpOptions(
                    timeout=_REQUEST_TIMEOUT_MS,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        except Exception as error:
            category, _ = self._classify_error(error)
            self.initialization_failure_category = category

    @property
    def ready(self) -> bool:
        return bool(self._api_key()) and self._client is not None

    @property
    def unavailable_failure_category(self) -> str | None:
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
        """Request schema-constrained output without retaining the interaction."""

        if not self.ready:
            raise GeminiIntegrationError(
                "Gemini is not configured for requests",
                self.unavailable_failure_category or "ProviderUnavailable",
            )

        try:
            response = self._client.interactions.create(
                model=self.settings.gemini_model,
                system_instruction=system_prompt,
                input=json.dumps(user_payload, ensure_ascii=False),
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": self._google_schema(response_model.model_json_schema()),
                },
                store=False,
            )
        except Exception as error:
            category, recoverable = self._classify_error(error)
            raise GeminiIntegrationError(
                "Gemini request failed",
                category,
                recoverable=recoverable,
            ) from None

        try:
            content = response.output_text
        except (AttributeError, TypeError):
            raise GeminiStructuredOutputError(
                "Gemini returned an invalid interaction response",
                "MalformedResponse",
            ) from None
        if not isinstance(content, str) or not content.strip():
            raise GeminiStructuredOutputError(
                "Gemini returned an empty response",
                "EmptyResponse",
            )
        try:
            return response_model.model_validate_json(content)
        except ValidationError:
            raise GeminiStructuredOutputError(
                "Gemini returned JSON that did not match the required response model",
                "InvalidStructuredOutput",
            ) from None

    def _api_key(self) -> str | None:
        if self.settings.gemini_api_key is None:
            return None
        value = self.settings.gemini_api_key.get_secret_value()
        return value or None

    @staticmethod
    def _google_schema(schema: dict[str, object]) -> dict[str, object]:
        """Inline local definitions and keep to Gemini's supported schema subset."""

        definitions = schema.get("$defs", {})
        if not isinstance(definitions, dict):
            definitions = {}

        def convert(node: object, seen: frozenset[str] = frozenset()) -> dict[str, object]:
            if not isinstance(node, dict):
                raise ValueError("Unsupported response schema")
            reference = node.get("$ref")
            if isinstance(reference, str):
                prefix = "#/$defs/"
                name = reference[len(prefix):] if reference.startswith(prefix) else ""
                target = definitions.get(name)
                if not name or not isinstance(target, dict) or name in seen:
                    raise ValueError("Unsupported response schema reference")
                return convert(target, seen | {name})

            node_type = node.get("type")
            if node_type == "object":
                properties = node.get("properties")
                required = node.get("required")
                if not isinstance(properties, dict) or not isinstance(required, list):
                    raise ValueError("Unsupported response object schema")
                return {
                    "type": "object",
                    "properties": {
                        key: convert(value, seen)
                        for key, value in properties.items()
                    },
                    "required": required,
                }
            if node_type == "array":
                return {
                    "type": "array",
                    "items": convert(node.get("items"), seen),
                }
            if node_type in {"string", "integer", "number", "boolean"}:
                converted: dict[str, object] = {
                    "type": node_type
                }
                if "enum" in node:
                    converted["enum"] = node["enum"]
                return converted
            raise ValueError("Unsupported response schema type")

        return convert(schema)

    @staticmethod
    def _classify_error(error: Exception) -> tuple[str, bool]:
        status_code = getattr(error, "status_code", None)
        if not isinstance(status_code, int):
            response = getattr(error, "response", None)
            status_code = getattr(response, "status_code", None)
        error_name = type(error).__name__

        if status_code == 401 or error_name == "Unauthenticated":
            return "AuthenticationError", False
        if status_code == 403 or error_name == "PermissionDenied":
            return "PermissionDeniedError", False
        if status_code == 404 or error_name == "NotFound":
            return "ModelUnavailableError", False
        if status_code == 429 or error_name == "ResourceExhausted":
            return "RateLimitError", True
        if status_code in (408, 409, 425):
            return "TransientAPIError", True
        if isinstance(status_code, int) and 400 <= status_code < 500:
            return f"ClientHTTPError{status_code}", False
        if isinstance(status_code, int) and status_code >= 500:
            return "ServerError", True
        if "Timeout" in error_name or error_name == "DeadlineExceeded":
            return "APITimeoutError", True
        if error_name in {"APIConnectionError", "ConnectionError", "NetworkError"}:
            return "APIConnectionError", True
        if error_name == "APIResponseValidationError":
            return "MalformedResponse", False
        return "UnknownProviderError", False
