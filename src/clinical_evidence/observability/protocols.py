"""Small interfaces for optional operation-level tracing."""

from contextlib import AbstractContextManager
from typing import Any, Protocol


class SpanRecorder(Protocol):
    def update(self, metadata: dict[str, Any]) -> None: ...


class OperationObserver(Protocol):
    def span(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
    ) -> AbstractContextManager[SpanRecorder]: ...
