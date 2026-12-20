"""PubMed E-utilities retrieval adapter."""

import random
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import date
from typing import Any

import httpx

from clinical_evidence.config import Settings
from clinical_evidence.exceptions import (
    AuthenticationError,
    PubMedDisabledError,
    PubMedPermanentError,
    PubMedTransientError,
)
from clinical_evidence.models import EvidenceRecord, EvidenceSource


EUTILS_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
NO_DATE_RANGE = "no pubmed date range specified"


class PubMedClient:
    """Search and retrieve PubMed records through the public E-utilities API."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.Client | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        random_jitter: Callable[[float], float] | None = None,
    ) -> None:
        self.settings = settings
        self.http_client = http_client or httpx.Client(
            timeout=settings.pubmed_timeout_seconds
        )
        self.sleeper = sleeper
        self.random_jitter = random_jitter or random.uniform
        self.last_retry_count = 0
        self.last_result_count: int | None = None

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""

        self.http_client.close()

    def search(
        self,
        query: str,
        max_results: int = 20,
        *,
        date_range: str | None = None,
    ) -> list[EvidenceRecord]:
        if self.settings.synthetic_only:
            raise PubMedDisabledError(
                "PubMed requests are disabled because synthetic-only mode is enabled"
            )
        if not query.strip():
            raise PubMedPermanentError("PubMed search query cannot be empty")
        if max_results < 1:
            raise PubMedPermanentError("max_results must be greater than zero")

        self.last_retry_count = 0
        self.last_result_count = None
        pmids = self._esearch(query.strip(), max_results, date_range)
        if not pmids:
            return []
        return self._efetch(pmids)

    def _common_parameters(self) -> dict[str, str]:
        parameters: dict[str, str] = {}
        if self.settings.pubmed_email:
            parameters["email"] = self.settings.pubmed_email
        if self.settings.pubmed_api_key is not None:
            parameters["api_key"] = self.settings.pubmed_api_key.get_secret_value()
        return parameters

    def _esearch(
        self,
        query: str,
        max_results: int,
        date_range: str | None,
    ) -> list[str]:
        date_parameters = self._date_filter_parameters(date_range)
        parameters = self._common_parameters()
        parameters.update(
            {
                "db": "pubmed",
                "term": query,
                "retmax": str(max_results),
                "retmode": "json",
            }
        )
        parameters.update(date_parameters)
        response = self._request(
            "get",
            f"{EUTILS_BASE_URL}/esearch.fcgi",
            params=parameters,
        )
        try:
            payload = response.json()
            result = payload["esearchresult"]
            ids = result["idlist"]
            count = result["count"]
        except (ValueError, KeyError, TypeError) as error:
            raise PubMedPermanentError(
                "PubMed returned a malformed ESearch response"
            ) from error
        if (
            not isinstance(ids, list)
            or not all(
                isinstance(pmid, str) and pmid.isdigit() for pmid in ids
            )
            or len(ids) != len(set(ids))
        ):
            raise PubMedPermanentError(
                "PubMed returned an invalid PMID list"
            )
        if not isinstance(count, str) or not count.isdigit():
            raise PubMedPermanentError(
                "PubMed returned an invalid ESearch result count"
            )
        self.last_result_count = int(count)
        if self.last_result_count < len(ids) or (
            self.last_result_count and not ids
        ):
            raise PubMedPermanentError(
                "PubMed ESearch count does not match its PMID list"
            )
        return ids

    @staticmethod
    def _date_filter_parameters(date_range: str | None) -> dict[str, str]:
        if date_range is None:
            return {}
        if not isinstance(date_range, str):
            raise PubMedPermanentError("PubMed date range must be text")
        value = date_range.strip()
        if not value or value.casefold() == NO_DATE_RANGE:
            return {}

        start: date
        end: date
        year_range = re.fullmatch(r"(\d{4})\s+to\s+(\d{4})", value, re.IGNORECASE)
        date_range_match = re.fullmatch(
            r"(\d{4}-\d{2}-\d{2})\s+to\s+(\d{4}-\d{2}-\d{2})",
            value,
            re.IGNORECASE,
        )
        year_match = re.fullmatch(r"\d{4}", value)
        year_onward = re.fullmatch(r"(\d{4})\s+onwards?", value, re.IGNORECASE)
        date_onward = re.fullmatch(
            r"(\d{4}-\d{2}-\d{2})\s+onwards?",
            value,
            re.IGNORECASE,
        )

        try:
            if year_range:
                first_year, last_year = map(int, year_range.groups())
                start = date(first_year, 1, 1)
                end = date(last_year, 12, 31)
            elif date_range_match:
                start, end = map(date.fromisoformat, date_range_match.groups())
            elif year_match:
                year = int(value)
                start, end = date(year, 1, 1), date(year, 12, 31)
            elif year_onward:
                start = date(int(year_onward.group(1)), 1, 1)
                end = date.today()
            elif date_onward:
                start = date.fromisoformat(date_onward.group(1))
                end = date.today()
            else:
                raise ValueError
        except ValueError as error:
            raise PubMedPermanentError(
                "Invalid PubMed date range; use YYYY, YYYY to YYYY, "
                "YYYY-MM-DD to YYYY-MM-DD, YYYY onward, or YYYY-MM-DD onward"
            ) from error

        if start > end:
            raise PubMedPermanentError(
                "PubMed date range start must not be after its end"
            )
        return {
            "datetype": "pdat",
            "mindate": start.strftime("%Y/%m/%d"),
            "maxdate": end.strftime("%Y/%m/%d"),
        }

    def _efetch(self, pmids: list[str]) -> list[EvidenceRecord]:
        parameters = self._common_parameters()
        parameters.update(
            {
                "db": "pubmed",
                "id": ",".join(pmids),
                "retmode": "xml",
                "rettype": "abstract",
            }
        )
        response = self._request(
            "get",
            f"{EUTILS_BASE_URL}/efetch.fcgi",
            params=parameters,
        )
        records = self.parse_articles(response.text)
        if not records:
            raise PubMedPermanentError(
                "PubMed returned no articles for the requested PMIDs"
            )
        requested_pmids = set(pmids)
        returned_pmids = {record.pmid for record in records}
        if returned_pmids != requested_pmids:
            raise PubMedPermanentError(
                "PubMed EFetch records do not match the requested PMID set"
            )
        return records

    def _request(
        self,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(self.settings.pubmed_max_retries + 1):
            try:
                response = self.http_client.request(method, url, **kwargs)
            except (httpx.TimeoutException, httpx.NetworkError) as error:
                last_error = error
                if attempt >= self.settings.pubmed_max_retries:
                    break
                self.last_retry_count += 1
                self._backoff(attempt)
                continue

            if response.status_code in {401, 403}:
                raise AuthenticationError(
                    "PubMed authentication failed"
                )
            if response.status_code in {400, 404, 422}:
                raise PubMedPermanentError(
                    f"PubMed rejected the request with HTTP {response.status_code}"
                )
            if (
                response.status_code in {408, 429}
                or 500 <= response.status_code < 600
            ):
                last_error = RuntimeError(
                    f"PubMed transient HTTP error {response.status_code}"
                )
                if attempt >= self.settings.pubmed_max_retries:
                    break
                self.last_retry_count += 1
                self._backoff(attempt)
                continue
            if response.is_error:
                raise PubMedPermanentError(
                    f"PubMed request failed with HTTP {response.status_code}"
                )
            return response

        raise PubMedTransientError(
            "PubMed request failed after bounded retries"
        ) from last_error

    def _backoff(self, attempt: int) -> None:
        delay = (2**attempt) * 0.25
        jitter = self.random_jitter(0.0, 0.1)
        self.sleeper(delay + jitter)

    def parse_articles(self, xml_text: str) -> list[EvidenceRecord]:
        if not xml_text.strip():
            raise PubMedPermanentError("PubMed returned an empty EFetch response")
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as error:
            raise PubMedPermanentError(
                "PubMed returned malformed XML"
            ) from error

        records: list[EvidenceRecord] = []
        seen_pmids: set[str] = set()
        for article in root.findall(".//PubmedArticle"):
            pmid_element = article.find("./MedlineCitation/PMID")
            pmid = (
                pmid_element.text.strip()
                if pmid_element is not None and pmid_element.text
                else None
            )
            if not pmid or not pmid.isdigit():
                raise PubMedPermanentError(
                    "PubMed returned an article without a valid PMID"
                )
            if pmid in seen_pmids:
                continue

            citation = article.find("./MedlineCitation")
            article_element = (
                citation.find("./Article") if citation is not None else None
            )
            title = self._text(article_element, "./ArticleTitle")
            abstract = self._abstract_text(article_element)
            publication_year = self._publication_year(article_element)
            journal = self._text(article_element, "./Journal/Title")
            authors = self._authors(article_element)

            record = EvidenceRecord(
                record_id=f"PMID:{pmid}",
                pmid=pmid,
                title=title,
                abstract=abstract,
                source_text=abstract,
                publication_year=publication_year,
                source_type=EvidenceSource.pubmed,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                authors=authors,
                journal=journal,
            )
            seen_pmids.add(pmid)
            records.append(record)
        return records

    @staticmethod
    def _text(parent: ET.Element | None, path: str) -> str | None:
        if parent is None:
            return None
        element = parent.find(path)
        if element is None:
            return None
        text = "".join(element.itertext()).strip()
        return text or None

    @classmethod
    def _abstract_text(cls, article: ET.Element | None) -> str | None:
        if article is None:
            return None
        abstract = article.find("./Abstract")
        if abstract is None:
            return None
        parts: list[str] = []
        for abstract_text in abstract.findall("./AbstractText"):
            label = abstract_text.get("Label")
            text = "".join(abstract_text.itertext()).strip()
            if not text:
                continue
            parts.append(f"{label}: {text}" if label else text)
        return "\n".join(parts) if parts else None

    @classmethod
    def _publication_year(cls, article: ET.Element | None) -> int | None:
        if article is None:
            return None
        year_text = cls._text(article, "./Journal/JournalIssue/PubDate/Year")
        if year_text is None:
            year_text = cls._text(article, "./ArticleDate/Year")
        if year_text is None:
            return None
        try:
            year = int(year_text)
        except ValueError:
            return None
        return year if 1000 <= year <= 3000 else None

    @staticmethod
    def _authors(article: ET.Element | None) -> list[str]:
        if article is None:
            return []
        authors: list[str] = []
        for author in article.findall("./AuthorList/Author"):
            collective_name = (author.findtext("CollectiveName") or "").strip()
            if collective_name:
                authors.append(collective_name.strip())
                continue

            last_name = (author.findtext("LastName") or "").strip()
            given_name = (
                (author.findtext("Initials") or "").strip()
                or (author.findtext("ForeName") or "").strip()
            )
            name = " ".join(part for part in (last_name, given_name) if part)
            if name:
                authors.append(name)
        return authors
