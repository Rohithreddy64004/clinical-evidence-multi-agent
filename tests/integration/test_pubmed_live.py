import os
from datetime import date

import pytest

from clinical_evidence.config import Settings
from clinical_evidence.models import EvidenceSource
from clinical_evidence.retrieval.pubmed import PubMedClient


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_PUBMED") != "true",
    reason="set RUN_LIVE_PUBMED=true to perform the public E-utilities check",
)


def test_live_pubmed_search_and_fetch():
    settings = Settings(
        _env_file=None,
        synthetic_only=False,
        pubmed_email=None,
        pubmed_api_key=None,
        pubmed_timeout_seconds=20,
        pubmed_max_retries=2,
    )
    client = PubMedClient(settings)
    query = (
        '"metformin"[Title/Abstract] AND '
        '"randomized controlled trial"[Publication Type]'
    )
    date_range = "2020 onward"
    search_date = date.today().isoformat()
    try:
        records = client.search(
            query,
            max_results=3,
            date_range=date_range,
        )
        matching_count = client.last_result_count
    finally:
        client.close()

    assert records
    assert matching_count is not None
    assert matching_count >= len(records)
    for record in records:
        assert record.source_type == EvidenceSource.pubmed
        assert record.pmid and record.pmid.isdigit()
        assert record.record_id == f"PMID:{record.pmid}"
        assert record.url == f"https://pubmed.ncbi.nlm.nih.gov/{record.pmid}/"
        assert record.source_text == record.abstract
        assert record.title is None or isinstance(record.title, str)
        assert (
            record.publication_year is None
            or 1000 <= record.publication_year <= 3000
        )
        assert all(isinstance(author, str) and author for author in record.authors)
        assert record.journal is None or isinstance(record.journal, str)

    print(f"query={query}")
    print(f"search_date={search_date}")
    print(f"date_range={date_range}")
    print(f"matching_results={matching_count}")
    print(f"fetched_results={len(records)}")
    print("metadata_validation=passed")
