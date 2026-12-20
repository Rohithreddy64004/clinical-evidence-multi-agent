import httpx
import pytest

from clinical_evidence.config import Settings
from clinical_evidence.exceptions import (
    AuthenticationError,
    PubMedDisabledError,
    PubMedPermanentError,
    PubMedTransientError,
)
from clinical_evidence.models import EvidenceSource
from clinical_evidence.retrieval.pubmed import PubMedClient
from clinical_evidence.retrieval.dataset import load_synthetic_dataset


SEARCH_XML = """
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>12345</PMID>
      <Article>
        <ArticleTitle>Metformin and cardiovascular outcomes</ArticleTitle>
        <AuthorList>
          <Author><LastName>Smith</LastName><Initials>AB</Initials></Author>
          <Author><CollectiveName>Diabetes Study Group</CollectiveName></Author>
        </AuthorList>
        <Journal>
          <Title>Clinical Trial Journal</Title>
          <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
        </Journal>
        <Abstract>
          <AbstractText Label="BACKGROUND">Adults with type 2 diabetes.</AbstractText>
          <AbstractText Label="RESULTS">Fewer myocardial infarctions occurred.</AbstractText>
        </Abstract>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""

SECOND_ARTICLE_XML = """
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>67890</PMID>
      <Article>
        <ArticleTitle>Second PubMed study</ArticleTitle>
        <Journal><Title>Example Journal</Title></Journal>
        <Abstract />
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""


def make_client(handler, *, synthetic_only=False, retries=3, timeout=1.0):
    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport, timeout=timeout)
    settings = Settings(
        _env_file=None,
        synthetic_only=synthetic_only,
        pubmed_timeout_seconds=timeout,
        pubmed_max_retries=retries,
    )
    return PubMedClient(
        settings,
        http_client=http_client,
        sleeper=lambda _: None,
        random_jitter=lambda _a, _b: 0.0,
    )


def test_successful_search_and_article_retrieval():
    def handler(request):
        if "esearch" in str(request.url):
            return httpx.Response(
                200,
                json={"esearchresult": {"count": "1", "idlist": ["12345"]}},
            )
        return httpx.Response(200, text=SEARCH_XML)

    records = make_client(handler).search("metformin cardiovascular")
    assert len(records) == 1
    record = records[0]
    assert record.source_type == EvidenceSource.pubmed
    assert record.pmid == "12345"
    assert record.record_id == "PMID:12345"
    assert record.url == "https://pubmed.ncbi.nlm.nih.gov/12345/"
    assert record.publication_year == 2024
    assert record.authors == ["Smith AB", "Diabetes Study Group"]
    assert record.journal == "Clinical Trial Journal"
    assert "BACKGROUND:" in record.abstract
    assert record.source_text == record.abstract


@pytest.mark.parametrize(
    ("date_range", "mindate", "maxdate"),
    [
        ("2021-12-18 to 2026-12-18", "2021/12/18", "2026/12/18"),
        ("2021", "2021/01/01", "2021/12/31"),
        ("2021 to 2023", "2021/01/01", "2023/12/31"),
    ],
)
def test_publication_date_range_is_applied_to_esearch(
    date_range,
    mindate,
    maxdate,
):
    requests = []

    def handler(request):
        requests.append(request)
        if "esearch" in str(request.url):
            return httpx.Response(
                200,
                json={"esearchresult": {"count": "1", "idlist": ["12345"]}},
            )
        return httpx.Response(200, text=SEARCH_XML)

    records = make_client(handler).search(
        "metformin",
        date_range=date_range,
    )

    assert len(records) == 1
    assert requests[0].url.params["datetype"] == "pdat"
    assert requests[0].url.params["mindate"] == mindate
    assert requests[0].url.params["maxdate"] == maxdate


@pytest.mark.parametrize(
    "date_range",
    [None, "", "   ", "No PubMed date range specified"],
)
def test_missing_date_range_does_not_add_date_filters(date_range):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={"esearchresult": {"count": "0", "idlist": []}},
        )

    client = make_client(handler)
    assert client.search("metformin", date_range=date_range) == []
    assert client.last_result_count == 0
    assert len(requests) == 1
    assert "datetype" not in requests[0].url.params
    assert "mindate" not in requests[0].url.params
    assert "maxdate" not in requests[0].url.params


@pytest.mark.parametrize(
    "date_range",
    [
        "not a date range",
        "2024-12-31 to 2024-01-01",
        "2024-02-30 to 2024-03-01",
        "2020 until today",
    ],
)
def test_invalid_date_range_fails_before_network_request(date_range):
    attempted = False

    def handler(request):
        nonlocal attempted
        attempted = True
        return httpx.Response(
            200,
            json={"esearchresult": {"count": "0", "idlist": []}},
        )

    client = make_client(handler)
    with pytest.raises(PubMedPermanentError, match="date range"):
        client.search("metformin", date_range=date_range)
    assert attempted is False


def test_multiple_articles_and_deduplication():
    combined = """
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation><PMID>12345</PMID><Article>
      <ArticleTitle>First PubMed study</ArticleTitle>
      <Journal><Title>First Journal</Title></Journal>
    </Article></MedlineCitation>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation><PMID>67890</PMID><Article>
      <ArticleTitle>Second PubMed study</ArticleTitle>
      <Journal><Title>Second Journal</Title></Journal>
    </Article></MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""

    def handler(request):
        if "esearch" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "esearchresult": {
                        "count": "2",
                        "idlist": ["12345", "67890"],
                    }
                },
            )
        return httpx.Response(200, text=combined)

    records = make_client(handler).search("metformin")
    assert len(records) == 2
    assert [record.pmid for record in records] == ["12345", "67890"]


def test_missing_abstract_and_metadata_are_not_fabricated():
    record = make_client(lambda request: httpx.Response(200, text=SECOND_ARTICLE_XML)).parse_articles(
        SECOND_ARTICLE_XML
    )[0]
    assert record.pmid == "67890"
    assert record.abstract is None
    assert record.source_text is None
    assert record.publication_year is None
    assert record.authors == []
    assert record.title == "Second PubMed study"
    assert record.journal == "Example Journal"


def test_pubmed_record_with_only_pmid_keeps_other_metadata_missing():
    xml = """
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation><PMID>98765</PMID><Article /></MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""

    record = make_client(lambda _: httpx.Response(200, text=xml)).parse_articles(
        xml
    )[0]

    assert record.pmid == "98765"
    assert record.record_id == "PMID:98765"
    assert record.url == "https://pubmed.ncbi.nlm.nih.gov/98765/"
    assert record.title is None
    assert record.publication_year is None
    assert record.abstract is None
    assert record.source_text is None
    assert record.authors == []
    assert record.journal is None


def test_empty_search_results():
    def handler(request):
        return httpx.Response(
            200,
            json={"esearchresult": {"count": "0", "idlist": []}},
        )

    client = make_client(handler)
    records = client.search("unlikely nonsense term")
    assert records == []
    assert client.last_result_count == 0


def test_search_reports_total_matching_count_separately_from_fetched_ids():
    def handler(request):
        if "esearch" in str(request.url):
            return httpx.Response(
                200,
                json={"esearchresult": {"count": "28", "idlist": ["12345"]}},
            )
        return httpx.Response(200, text=SEARCH_XML)

    client = make_client(handler)
    assert len(client.search("metformin")) == 1
    assert client.last_result_count == 28


@pytest.mark.parametrize(
    "payload",
    [
        {"wrong": "shape"},
        {"esearchresult": {}},
        {"esearchresult": {"idlist": [123]}},
        {"esearchresult": {"count": "invalid", "idlist": []}},
        {"esearchresult": {"count": "0", "idlist": ["12345"]}},
        {"esearchresult": {"count": "1", "idlist": []}},
        {"esearchresult": {"count": "2", "idlist": ["12345", "12345"]}},
    ],
)
def test_invalid_esearch_responses(payload):
    def handler(request):
        return httpx.Response(200, json=payload)

    client = make_client(handler)
    with pytest.raises(PubMedPermanentError):
        client.search("metformin")


def test_malformed_efetch_xml():
    def handler(request):
        if "esearch" in str(request.url):
            return httpx.Response(
                200,
                json={"esearchresult": {"count": "1", "idlist": ["12345"]}},
            )
        return httpx.Response(200, text="<PubmedArticleSet>")

    with pytest.raises(PubMedPermanentError):
        make_client(handler).search("metformin")


def test_timeout_is_retried_then_reports_transient_error():
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("timed out")

    client = make_client(handler, retries=2)
    with pytest.raises(PubMedTransientError):
        client.search("metformin")
    assert attempts == 3
    assert client.last_retry_count == 2


@pytest.mark.parametrize("status_code", [408, 429, 503])
def test_transient_http_error_is_retried_then_reports_failure(status_code):
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(status_code)

    client = make_client(handler, retries=2)
    with pytest.raises(PubMedTransientError):
        client.search("metformin")
    assert attempts == 3
    assert client.last_retry_count == 2


@pytest.mark.parametrize("status_code", [400, 404, 422])
def test_permanent_http_error_is_not_retried(status_code):
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(status_code)

    client = make_client(handler, retries=3)
    with pytest.raises(PubMedPermanentError):
        client.search("metformin")
    assert attempts == 1


def test_authentication_error_is_not_retried():
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(401)

    client = make_client(handler, retries=3)
    with pytest.raises(AuthenticationError):
        client.search("metformin")
    assert attempts == 1


def test_synthetic_only_prevents_http_requests():
    attempted = False

    def handler(request):
        nonlocal attempted
        attempted = True
        return httpx.Response(200)

    client = make_client(handler, synthetic_only=True)
    with pytest.raises(PubMedDisabledError):
        client.search("metformin")
    assert attempted is False


def test_synthetic_and_pubmed_records_remain_separate():
    synthetic = load_synthetic_dataset("data/synthetic_clinical_abstracts.json")
    pubmed = PubMedClient(
        Settings(_env_file=None, synthetic_only=False),
        http_client=httpx.Client(timeout=1),
    ).parse_articles(SECOND_ARTICLE_XML)

    assert all(record.source_type == EvidenceSource.synthetic for record in synthetic)
    assert all(record.source_type == EvidenceSource.pubmed for record in pubmed)
    assert not any(record.record_id.startswith("SYN") for record in pubmed)


def test_empty_query_is_rejected_before_request():
    attempted = False

    def handler(request):
        nonlocal attempted
        attempted = True
        return httpx.Response(200)

    with pytest.raises(PubMedPermanentError):
        make_client(handler).search(" ")
    assert attempted is False


def test_article_with_invalid_pmid_is_rejected():
    malformed = """
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation><PMID>not-a-pmid</PMID><Article /></MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""

    with pytest.raises(PubMedPermanentError, match="valid PMID"):
        make_client(lambda _: httpx.Response(200, text=malformed)).parse_articles(
            malformed
        )


def test_empty_efetch_response_after_search_is_a_failure():
    def handler(request):
        if "esearch" in str(request.url):
            return httpx.Response(
                200,
                json={"esearchresult": {"count": "1", "idlist": ["12345"]}},
            )
        return httpx.Response(200, text="<PubmedArticleSet />")

    with pytest.raises(PubMedPermanentError, match="no articles"):
        make_client(handler).search("metformin")


def test_efetch_pmid_set_must_match_esearch_results():
    def handler(request):
        if "esearch" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "esearchresult": {
                        "count": "2",
                        "idlist": ["12345", "67890"],
                    }
                },
            )
        return httpx.Response(200, text=SEARCH_XML)

    with pytest.raises(PubMedPermanentError, match="requested PMID set"):
        make_client(handler).search("metformin")
