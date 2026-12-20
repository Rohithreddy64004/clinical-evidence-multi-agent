"""Privacy-filtered tracing through the official Opik Python SDK."""

import logging
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from time import perf_counter
from typing import Any, Generator

from clinical_evidence.config import Settings

logger = logging.getLogger(__name__)

_ALLOWED_METADATA = {
    "workflow_id",
    "evidence_ids",
    "evidence_id",
    "source_type",
    "source_counts",
    "synthetic_only",
    "status",
    "duration_ms",
    "record_count",
    "included_count",
    "excluded_count",
    "needs_review_count",
    "failure_count",
    "error_category",
    "retry_count",
    "revision_count",
    "critic_approved",
    "approval_decision",
    "delivery_status",
    "citation_validation_rate",
    "source_separation_valid",
    "unsupported_claim_detected",
    "provider",
    "model_name",
    "provider_status",
    "provider_duration_ms",
    "fallback_failure_category",
    "fallback_used",
}


class SpanHandle:
    """Collect safe span metadata and finalize an Opik span."""

    def __init__(
        self,
        span: Any,
        started: float,
        metadata: dict[str, Any],
    ) -> None:
        self._span = span
        self._started = started
        self._metadata = _filter_metadata(metadata)
        self._ended = False

    def update(self, metadata: dict[str, Any]) -> None:
        self._metadata.update(_filter_metadata(metadata))

    def finish(
        self,
        *,
        status: str = "completed",
        error_category: str | None = None,
    ) -> None:
        if self._ended:
            return
        self._ended = True
        metadata = {
            **self._metadata,
            "status": status,
            "duration_ms": round((perf_counter() - self._started) * 1000, 2),
        }
        if error_category:
            metadata["error_category"] = error_category
        try:
            self._span.end(
                end_time=datetime.now(timezone.utc),
                metadata=metadata,
                output={"status": status},
            )
        except Exception as error:
            _log_write_failure(error)


class _NullSpan:
    def update(self, _metadata: dict[str, Any]) -> None:
        _ = _metadata
        return

    def finish(
        self,
        *,
        status: str = "completed",
        error_category: str | None = None,
    ) -> None:
        _ = status, error_category
        return


class OpikObservability:
    """Create workflow traces only when explicitly enabled and configured."""

    def __init__(
        self,
        settings: Settings,
        client_factory: Any | None = None,
    ) -> None:
        self._client: Any | None = None
        self._project_name = settings.opik_project_name
        self._active_trace: ContextVar[str | None] = ContextVar(
            f"opik_trace_{id(self)}",
            default=None,
        )
        self._active_parent_span: ContextVar[str | None] = ContextVar(
            f"opik_parent_{id(self)}",
            default=None,
        )
        self._active_workflow_id: ContextVar[str | None] = ContextVar(
            f"opik_workflow_{id(self)}",
            default=None,
        )
        self._trace_starts: dict[str, datetime] = {}

        if not settings.opik_enabled:
            return
        if settings.opik_api_key is None or not settings.opik_workspace:
            logger.info("Opik tracing enabled but API key or workspace is unavailable")
            return

        try:
            if client_factory is None:
                import opik

                client_factory = opik.Opik
            self._client = client_factory(
                api_key=settings.opik_api_key.get_secret_value(),
                workspace=settings.opik_workspace,
                project_name=settings.opik_project_name,
                batching=False,
                _show_misconfiguration_message=False,
            )
        except Exception as error:
            _log_initialization_failure(error)

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def start_workflow(
        self,
        workflow_id: str,
        synthetic_only: bool,
    ) -> tuple[str | None, datetime | None]:
        if self._client is None:
            return None, None
        started_at = datetime.now(timezone.utc)
        try:
            trace = self._client.trace(
                name="clinical-evidence-workflow",
                start_time=started_at,
                input={"workflow_id": workflow_id},
                metadata={
                    "workflow_id": workflow_id,
                    "synthetic_only": synthetic_only,
                    "status": "running",
                },
                thread_id=workflow_id,
            )
            trace_id = trace.id
            self._trace_starts[trace_id] = started_at
            return trace_id, started_at
        except Exception as error:
            _log_write_failure(error)
            return None, None

    @contextmanager
    def bind_trace(
        self,
        trace_id: str | None,
        workflow_id: str | None = None,
    ) -> Generator[None, None, None]:
        token = self._active_trace.set(trace_id)
        workflow_token = self._active_workflow_id.set(workflow_id)
        try:
            yield
        finally:
            self._active_workflow_id.reset(workflow_token)
            self._active_trace.reset(token)

    @contextmanager
    def span(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
    ) -> Generator[SpanHandle | _NullSpan, None, None]:
        trace_id = self._active_trace.get()
        if self._client is None or trace_id is None:
            yield _NullSpan()
            return

        started = perf_counter()
        parent_id = self._active_parent_span.get()
        safe_metadata = {
            **(metadata or {}),
            "workflow_id": self._active_workflow_id.get(),
        }
        try:
            span = self._client.span(
                trace_id=trace_id,
                parent_span_id=parent_id,
                name=name,
                start_time=datetime.now(timezone.utc),
                metadata=_filter_metadata(safe_metadata),
                input={"workflow_id": self._active_workflow_id.get()},
            )
        except Exception as error:
            _log_write_failure(error)
            yield _NullSpan()
            return

        parent_token: Token[str | None] = self._active_parent_span.set(span.id)
        handle = SpanHandle(span, started, safe_metadata)
        try:
            yield handle
            handle.finish()
        except BaseException as error:
            handle.finish(
                status="interrupted" if name == "human_review" else "failed",
                error_category=type(error).__name__,
            )
            raise
        finally:
            self._active_parent_span.reset(parent_token)

    def finish_workflow(
        self,
        trace_id: str | None,
        workflow_id: str,
        status: str,
        metadata: dict[str, Any],
        started_at: datetime | None = None,
    ) -> None:
        if self._client is None or trace_id is None:
            return
        safe_metadata = {
            "workflow_id": workflow_id,
            **_filter_metadata(metadata),
        }
        started_at = started_at or self._trace_starts.get(trace_id)
        if started_at is not None:
            safe_metadata["duration_ms"] = round(
                (datetime.now(timezone.utc) - started_at).total_seconds() * 1000,
                2,
            )
        safe_metadata["status"] = status
        terminal = status in {"completed", "failed", "rejected"}
        try:
            self._client.update_trace(
                trace_id=trace_id,
                project_name=self._project_name,
                end_time=datetime.now(timezone.utc) if terminal else None,
                metadata=safe_metadata,
                output={"status": status},
                thread_id=workflow_id,
            )
        except Exception as error:
            _log_write_failure(error)

    def flush(self) -> None:
        """Wait for queued trace writes when the SDK exposes a flush operation."""

        if self._client is None:
            return
        flush = getattr(self._client, "flush", None)
        if not callable(flush):
            logger.warning(
                "Opik client does not expose a flush operation",
                extra={"error_category": "FlushUnavailable"},
            )
            return
        try:
            if not flush(timeout=10):
                logger.warning(
                    "Opik trace flush did not complete before timeout",
                    extra={"error_category": "FlushTimeout"},
                )
        except Exception as error:
            _log_write_failure(error)


def _filter_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Pass only explicitly approved scalar/count/identifier fields to Opik."""

    return {
        key: value
        for key, value in metadata.items()
        if key in _ALLOWED_METADATA
        and (
            value is None
            or isinstance(value, (str, bool, int, float))
            or (
                isinstance(value, list)
                and all(isinstance(item, (str, int)) for item in value)
            )
            or (
                isinstance(value, dict)
                and all(
                    isinstance(item, (str, int, float, bool))
                    for item in value.values()
                )
            )
        )
    }


def _log_initialization_failure(error: Exception) -> None:
    logger.warning(
        "Opik initialization failed; tracing is disabled",
        extra={"error_category": type(error).__name__},
    )


def _log_write_failure(error: Exception) -> None:
    logger.warning(
        "Opik trace write failed",
        extra={"error_category": type(error).__name__},
    )
