"""Custom exceptions used by the application."""


class ClinicalEvidenceError(Exception):
    """Base exception for application errors."""


class ConfigurationError(ClinicalEvidenceError):
    """Raised when application configuration is invalid."""


class InputValidationError(ClinicalEvidenceError):
    """Raised when user or workflow input is invalid."""


class StructuredOutputError(ClinicalEvidenceError):
    """Raised when an agent returns invalid structured output."""


class ExternalServiceError(ClinicalEvidenceError):
    """Raised when an external service cannot provide a reliable result."""


class GroqIntegrationError(ExternalServiceError):
    """Raised when Groq cannot provide a validated response."""

    def __init__(
        self,
        message: str,
        failure_category: str,
        *,
        recoverable: bool = False,
    ) -> None:
        super().__init__(message)
        self.failure_category = failure_category
        self.recoverable = recoverable


class GroqStructuredOutputError(GroqIntegrationError):
    """Raised when a Groq response is empty or fails Pydantic validation."""


class GeminiIntegrationError(ExternalServiceError):
    """Raised when Gemini cannot provide a validated response."""

    def __init__(
        self,
        message: str,
        failure_category: str,
        *,
        recoverable: bool = False,
    ) -> None:
        super().__init__(message)
        self.failure_category = failure_category
        self.recoverable = recoverable


class GeminiStructuredOutputError(GeminiIntegrationError):
    """Raised when a Gemini response fails local structured validation."""


class AuthenticationError(ExternalServiceError):
    """Raised when external service authentication fails."""


class DeliveryError(ClinicalEvidenceError):
    """Raised when an email delivery attempt fails safely."""


class DatasetError(ClinicalEvidenceError):
    """Raised when the supplied synthetic dataset is invalid or unavailable."""


class RetrievalError(ClinicalEvidenceError):
    """Raised when vector retrieval cannot produce a reliable result."""


class PubMedDisabledError(ExternalServiceError):
    """Raised when a PubMed request is attempted in synthetic-only mode."""


class PubMedPermanentError(ExternalServiceError):
    """Raised for permanent PubMed HTTP or malformed-request failures."""


class PubMedTransientError(ExternalServiceError):
    """Raised after transient PubMed failures exhaust retries."""


class GmailAuthenticationError(AuthenticationError):
    """Raised when Gmail OAuth credentials are unavailable or invalid."""


class GmailDeliveryError(DeliveryError):
    """Raised when Gmail reports a definite delivery failure."""


class GmailUncertainDeliveryError(DeliveryError):
    """Raised when Gmail may have accepted the send but no response was received."""


class ApprovalError(ClinicalEvidenceError):
    """Raised when approval input is invalid or does not match the reviewed draft."""
