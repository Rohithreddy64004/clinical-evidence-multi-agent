"""Validation and loading for the supplied synthetic dataset."""

import json
from pathlib import Path

from pydantic import ValidationError

from clinical_evidence.exceptions import DatasetError
from clinical_evidence.models import EvidenceRecord, EvidenceSource


def load_synthetic_dataset(path: str | Path) -> list[EvidenceRecord]:
    """Load and validate all records while preserving original abstract text."""

    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise DatasetError(f"Synthetic dataset not found: {dataset_path}")

    try:
        payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise DatasetError(f"Synthetic dataset is not valid JSON: {error}") from error

    raw_records = payload.get("records")
    if not isinstance(raw_records, list):
        raise DatasetError("Synthetic dataset must contain a records array")

    records: list[EvidenceRecord] = []
    for raw in raw_records:
        if not isinstance(raw, dict):
            raise DatasetError("Every synthetic dataset record must be an object")
        record_id = raw.get("record_id")
        try:
            record = EvidenceRecord(
                record_id=record_id,
                pmid=raw.get("pmid"),
                source_type=raw.get("source_type"),
                title=raw["title"],
                publication_year=raw.get("publication_year"),
                abstract=raw["abstract"],
                source_text=raw["abstract"],
            )
        except KeyError as error:
            raise DatasetError(
                f"Record {record_id or 'unknown'} is missing field {error.args[0]}"
            ) from error
        except ValidationError as error:
            raise DatasetError(f"Invalid synthetic record {record_id or 'unknown'}: {error}") from error
        records.append(record)

    if len(records) != 8:
        raise DatasetError(f"Expected 8 synthetic records, found {len(records)}")

    ids = [record.record_id for record in records]
    if len(ids) != len(set(ids)):
        raise DatasetError("Synthetic dataset record IDs must be unique")
    if set(ids) != {f"SYN{number:03d}" for number in range(1, 9)}:
        raise DatasetError("Synthetic dataset must contain SYN001 through SYN008")
    if any(record.source_type != EvidenceSource.synthetic for record in records):
        raise DatasetError("Every loaded record must use source_type=synthetic")

    return records
