"""Gmail OAuth delivery with persistent idempotency and reconciliation."""

import base64
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable, Iterator

from google.auth.exceptions import GoogleAuthError, RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.errors import HttpError
from google_auth_oauthlib.flow import InstalledAppFlow

from clinical_evidence.config import Settings
from clinical_evidence.exceptions import (
    GmailAuthenticationError,
    GmailDeliveryError,
    GmailUncertainDeliveryError,
)
from clinical_evidence.models import DeliveryRecord, DeliveryStatus, EmailDraft


GMAIL_SEND_SCOPE = "https://www.googleapis.com/auth/gmail.send"


def email_content_hash(recipient: str, subject: str, body: str) -> str:
    """Hash the exact recipient, subject and body bytes used for delivery."""

    canonical = json.dumps(
        [recipient, subject, body],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def create_email_draft(recipient: str, subject: str, body: str) -> EmailDraft:
    return EmailDraft(
        recipient=recipient,
        subject=subject,
        body=body,
        content_hash=email_content_hash(recipient, subject, body),
    )


class GmailDeliveryService:
    """Sends only explicitly approved email drafts, with SQLite idempotency."""

    def __init__(
        self,
        settings: Settings,
        service_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.settings = settings
        self.service_factory = service_factory or self._build_gmail_service
        self.ledger_path = settings.delivery_ledger_path
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_ledger()

    def deliver(
        self,
        draft: EmailDraft,
        approved_content_hash: str,
    ) -> DeliveryRecord:
        actual_hash = email_content_hash(draft.recipient, draft.subject, draft.body)
        if actual_hash != draft.content_hash or actual_hash != approved_content_hash:
            raise GmailDeliveryError(
                "Email content does not match the exact approved content hash"
            )

        idempotency_key = actual_hash
        existing = self._reserve_delivery(idempotency_key)
        if existing is not None:
            return existing
        try:
            service = self.service_factory()
        except Exception as error:
            self._finish(
                idempotency_key,
                DeliveryStatus.failed,
                error=f"Authorization or service setup failed: {type(error).__name__}",
            )
            raise

        message = EmailMessage()
        message["to"] = draft.recipient
        message["subject"] = draft.subject
        message.set_content(draft.body)
        raw_message = base64.urlsafe_b64encode(message.as_bytes()).decode("ascii")

        try:
            response = (
                service.users()
                .messages()
                .send(userId="me", body={"raw": raw_message})
                .execute()
            )
        except HttpError as error:
            status_code = getattr(error.resp, "status", None)
            if status_code is not None and 400 <= status_code < 500:
                return self._finish(
                    idempotency_key,
                    DeliveryStatus.failed,
                    error=f"Gmail rejected the request with HTTP {status_code}",
                )
            return self._finish(
                idempotency_key,
                DeliveryStatus.uncertain,
                error="Gmail returned a server error; delivery outcome is uncertain",
            )
        except (TimeoutError, ConnectionError, OSError) as error:
            return self._finish(
                idempotency_key,
                DeliveryStatus.uncertain,
                error=f"Network outcome is uncertain: {type(error).__name__}",
            )
        except Exception as error:
            return self._finish(
                idempotency_key,
                DeliveryStatus.uncertain,
                error=f"Unexpected send outcome is uncertain: {type(error).__name__}",
            )

        message_id = response.get("id") if isinstance(response, dict) else None
        if not message_id:
            return self._finish(
                idempotency_key,
                DeliveryStatus.uncertain,
                error="Gmail returned no message ID; delivery outcome is uncertain",
            )
        return self._finish(
            idempotency_key,
            DeliveryStatus.sent,
            gmail_message_id=message_id,
        )

    def reconcile(
        self,
        idempotency_key: str,
        *,
        delivered: bool,
        gmail_message_id: str | None = None,
        explanation: str,
    ) -> DeliveryRecord:
        if delivered and not gmail_message_id:
            raise ValueError("A confirmed delivery requires a Gmail message ID")
        if not explanation.strip():
            raise ValueError("Reconciliation requires an explanation")
        status = DeliveryStatus.sent if delivered else DeliveryStatus.failed
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE deliveries
                SET status = ?, message_id = ?, error = ?, reconciled_at = ?
                WHERE idempotency_key = ? AND status IN (?, ?)
                """,
                (
                    status.value,
                    gmail_message_id,
                    None if delivered else explanation,
                    self._now(),
                    idempotency_key,
                    DeliveryStatus.sending.value,
                    DeliveryStatus.uncertain.value,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError(
                    "Delivery is not awaiting reconciliation or key is unknown"
                )
            row = connection.execute(
                "SELECT * FROM deliveries WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
        return self._record_from_row(row)

    def _build_gmail_service(self):
        credentials_path = self.settings.gmail_credentials_path
        token_path = self.settings.gmail_token_path
        if credentials_path is None or token_path is None:
            raise GmailAuthenticationError(
                "Set GMAIL_CREDENTIALS_PATH and GMAIL_TOKEN_PATH before approving delivery"
            )
        if not credentials_path.is_file():
            raise GmailAuthenticationError(
                f"Gmail OAuth client file not found: {credentials_path}"
            )

        token_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if token_path.is_file():
                token_data = json.loads(token_path.read_text(encoding="utf-8"))
                stored_scopes = token_data.get("scopes")
                if not isinstance(stored_scopes, list) or set(stored_scopes) != {
                    GMAIL_SEND_SCOPE
                }:
                    raise GmailAuthenticationError(
                        "Saved OAuth token must contain only the Gmail send scope; "
                        "remove it and authorize again"
                    )
                credentials = Credentials.from_authorized_user_file(
                    str(token_path),
                    [GMAIL_SEND_SCOPE],
                )
                if credentials.scopes and set(credentials.scopes) != {GMAIL_SEND_SCOPE}:
                    raise GmailAuthenticationError(
                        "Saved OAuth token has scopes beyond Gmail send"
                    )
                if credentials.expired and credentials.refresh_token:
                    credentials.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(
                    str(credentials_path),
                    [GMAIL_SEND_SCOPE],
                )
                credentials = flow.run_local_server(port=0)
            if not credentials.valid:
                raise GmailAuthenticationError(
                    "Gmail OAuth credentials are invalid or revoked"
                )
        except GmailAuthenticationError:
            raise
        except (GoogleAuthError, RefreshError, OSError, ValueError) as error:
            raise GmailAuthenticationError(
                f"Gmail OAuth authorization failed: {type(error).__name__}"
            ) from error

        token_path.write_text(credentials.to_json(), encoding="utf-8")
        return self._service_from_credentials(credentials)

    @staticmethod
    def _service_from_credentials(credentials):
        from googleapiclient.discovery import build

        return build("gmail", "v1", credentials=credentials, cache_discovery=False)

    def _initialize_ledger(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS deliveries (
                    idempotency_key TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    message_id TEXT,
                    error TEXT,
                    attempted_at TEXT NOT NULL,
                    reconciled_at TEXT
                )
                """
            )

    def _reserve_delivery(self, idempotency_key: str) -> DeliveryRecord | None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM deliveries WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if row:
                existing_status = DeliveryStatus(row["status"])
                if existing_status == DeliveryStatus.sending:
                    connection.execute(
                        """
                        UPDATE deliveries SET status = ?, error = ?
                        WHERE idempotency_key = ?
                        """,
                        (
                            DeliveryStatus.uncertain.value,
                            "Previous process stopped while sending; reconcile before retry",
                            idempotency_key,
                        ),
                    )
                    row = connection.execute(
                        "SELECT * FROM deliveries WHERE idempotency_key = ?",
                        (idempotency_key,),
                    ).fetchone()
                return self._record_from_row(row)

            connection.execute(
                """
                INSERT INTO deliveries (
                    idempotency_key, status, attempted_at
                ) VALUES (?, ?, ?)
                """,
                (
                    idempotency_key,
                    DeliveryStatus.sending.value,
                    self._now(),
                ),
            )
        return None

    def _finish(
        self,
        idempotency_key: str,
        status: DeliveryStatus,
        *,
        gmail_message_id: str | None = None,
        error: str | None = None,
    ) -> DeliveryRecord:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE deliveries
                SET status = ?, message_id = ?, error = ?
                WHERE idempotency_key = ?
                """,
                (status.value, gmail_message_id, error, idempotency_key),
            )
            row = connection.execute(
                "SELECT * FROM deliveries WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
        return self._record_from_row(row)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.ledger_path, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _record_from_row(row: sqlite3.Row) -> DeliveryRecord:
        status = DeliveryStatus(row["status"])
        return DeliveryRecord(
            status=status,
            idempotency_key=row["idempotency_key"],
            gmail_message_id=row["message_id"],
            attempted_at=datetime.fromisoformat(row["attempted_at"]),
            reconciled_at=(
                datetime.fromisoformat(row["reconciled_at"])
                if row["reconciled_at"]
                else None
            ),
            error=row["error"],
        )
