"""Workday adapter: list JSON API + JSON-LD detail extraction.

Feasibility recon (docs/research/job-sources-feasibility.md) established
two endpoints per Workday careers site:

- List: ``POST {origin}/wday/cxs/{tenant}/{site}/jobs`` with body
  ``{"appliedFacets": {}, "limit": N, "offset": O, "searchText": s}``
  returning ``{"total": T, "jobPostings": [...]}`` where each posting has
  ``title``, ``externalPath``, ``locationsText``, ``postedOn`` and
  ``bulletFields`` (the requisition ID, e.g. ``JR10459530``).
- Detail: the posting's detail HTML page contains a JSON-LD ``JobPosting``
  block with the full description, exact location, and datePosted.

Workday blocks crawler user agents (the recon's crawler got a 406), so
every request sends a browser User-Agent. Fail-early: any transport,
parsing, or integrity failure raises WorkdayError; per-source isolation
is the pipeline's job (phase 8e).

The list stage returns postings without descriptions; descriptions come
from per-posting detail fetches, which the pipeline runs only for
postings that are new or changed (phase 8e).
"""

from __future__ import annotations

import json
import logging
import re
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field, ValidationError

from matomeru.jobs.adapters.html_text import html_to_text, unescape_html
from matomeru.jobs.config import JobsSource, source_label
from matomeru.jobs.detect import LOCALE_SEGMENTS, parse_workday_url
from matomeru.jobs.models import JobPosting

logger = logging.getLogger(__name__)

# Workday serves crawler-blocked 406s to non-browser user agents.
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_PAGE_SIZE = 20
# Guard against a misbehaving server reporting an unbounded total.
DEFAULT_MAX_PAGES = 100

# Fallback requisition-ID extraction from an externalPath when the list
# response carries no bulletFields.
_REQ_ID_RE = re.compile(r"JR\w+")


class WorkdayError(Exception):
    """Raised when a Workday request fails or returns an unexpected payload."""


class WorkdayListPosting(BaseModel):
    """One posting in a Workday list API response."""

    title: str = ""
    externalPath: str = ""
    locationsText: str = ""
    postedOn: str = ""
    bulletFields: list[str] = Field(default_factory=list)


class WorkdayListResponse(BaseModel):
    """The Workday /jobs list API response.

    ``total`` and ``jobPostings`` are required: a response missing either
    is a response integrity failure, not an empty catalog.
    """

    total: int
    jobPostings: list[WorkdayListPosting]


async def fetch_workday_listings(
    source: JobsSource,
    client: httpx.AsyncClient | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> list[JobPosting]:
    """Fetch the full current catalog (or one search per keyword) as postings.

    Without keywords, one unfiltered search returns the whole catalog;
    with keywords, one server-side search runs per keyword and results are
    merged, deduplicating by posting ID.

    Raises:
        WorkdayError: On non-Workday URLs, transport errors, malformed
            responses, or pagination that fails to terminate.
    """
    try:
        tenant, site = parse_workday_url(source.url)
    except ValueError as e:
        raise WorkdayError(str(e)) from e
    parsed = urlparse(source.url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    # Detail pages live at /{locale}/{site}/details/{slug}; the raw
    # externalPath (/job/{location}/{slug}) 404s (verified live 2026-12-03).
    segments = [s for s in parsed.path.split("/") if s]
    locale = segments[0] if segments and segments[0].lower() in LOCALE_SEGMENTS else ""
    api_url = f"{origin}/wday/cxs/{tenant}/{site}/jobs"

    searches = list(source.keywords) if source.keywords else [""]
    by_id: dict[str, JobPosting] = {}
    for search_text in searches:
        postings = await _fetch_search(
            api_url,
            origin,
            locale,
            site,
            source,
            search_text,
            client=client,
            timeout=timeout,
            page_size=page_size,
            max_pages=max_pages,
        )
        for posting in postings:
            by_id.setdefault(posting.id, posting)
    return list(by_id.values())


async def _fetch_search(
    api_url: str,
    origin: str,
    locale: str,
    site: str,
    source: JobsSource,
    search_text: str,
    *,
    client: httpx.AsyncClient | None,
    timeout: float,
    page_size: int,
    max_pages: int,
) -> list[JobPosting]:
    """Run one paginated server-side search and normalize its results."""
    label = source_label(source)
    postings: list[JobPosting] = []
    offset = 0
    for _page in range(max_pages):
        body = {"appliedFacets": {}, "limit": page_size, "offset": offset, "searchText": search_text}
        data = await _post_json(api_url, body, client=client, timeout=timeout)
        try:
            response = WorkdayListResponse.model_validate(data)
        except ValidationError as e:
            raise WorkdayError(f"Workday list response missing 'total'/'jobPostings': {e}") from e
        for item in response.jobPostings:
            posting = _posting_from_list_item(origin, locale, site, label, item)
            if posting is not None:
                postings.append(posting)
        offset += page_size
        if offset >= response.total or not response.jobPostings:
            return postings
    raise WorkdayError(f"Workday listing pagination did not terminate within max_pages={max_pages} for {label}")


async def _post_json(url: str, body: dict, *, client: httpx.AsyncClient | None, timeout: float) -> dict:
    """POST a JSON request, owned or injected client, and return parsed JSON."""
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": BROWSER_USER_AGENT,
    }
    try:
        if client is None:
            async with httpx.AsyncClient(timeout=timeout) as owned:
                response = await owned.post(url, json=body, headers=headers)
        else:
            response = await client.post(url, json=body, headers=headers, timeout=timeout)
    except httpx.HTTPError as e:
        raise WorkdayError(f"Workday list request to {url} failed: {e}") from e
    if response.status_code != 200:
        raise WorkdayError(f"Workday list request to {url} returned HTTP {response.status_code}")
    try:
        return response.json()
    except (json.JSONDecodeError, ValueError) as e:
        raise WorkdayError(f"Workday list response from {url} is not JSON: {e}") from e


def _posting_from_list_item(
    origin: str, locale: str, site: str, label: str, item: WorkdayListPosting
) -> JobPosting | None:
    """Normalize one list-API posting into a JobPosting (without description)."""
    if not item.externalPath:
        logger.warning("Workday posting without externalPath skipped for %s", label)
        return None
    job_id = item.bulletFields[0] if item.bulletFields else _id_from_path(item.externalPath)
    if not job_id:
        logger.warning("Workday posting without a derivable ID skipped for %s: %s", label, item.title)
        return None
    return JobPosting(
        id=job_id,
        title=item.title,
        location=item.locationsText,
        url=_detail_url(origin, locale, site, item.externalPath),
        source=label,
    )


def _detail_url(origin: str, locale: str, site: str, external_path: str) -> str:
    """Build the canonical user-facing detail URL for an externalPath.

    Workday serves detail pages at /{locale}/{site}/details/{slug}; the
    raw externalPath 404s (live-verified against Airbus 2026-12-03).
    """
    slug = external_path.rstrip("/").split("/")[-1]
    if locale and site:
        return f"{origin}/{locale}/{site}/details/{slug}"
    return f"{origin}/details/{slug}"


def _id_from_path(external_path: str) -> str:
    """Derive a requisition ID from the externalPath tail."""
    match = _REQ_ID_RE.search(external_path)
    return match.group(0) if match else external_path


async def fetch_workday_detail(
    source: JobsSource,
    posting: JobPosting,
    client: httpx.AsyncClient | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> JobPosting:
    """Fetch one posting's detail page and fill description/location/title.

    The detail HTML carries a JSON-LD ``JobPosting`` block; its title,
    identifier value, location, and description (HTML stripped to text)
    replace the list-stage approximations.

    Raises:
        WorkdayError: On transport errors, non-200 responses, or a page
            without a JobPosting JSON-LD block.
    """
    headers = {"Accept": "text/html", "User-Agent": BROWSER_USER_AGENT}
    try:
        if client is None:
            async with httpx.AsyncClient(timeout=timeout) as owned:
                response = await owned.get(posting.url, headers=headers)
        else:
            response = await client.get(posting.url, headers=headers, timeout=timeout)
    except httpx.HTTPError as e:
        raise WorkdayError(f"Workday detail request to {posting.url} failed: {e}") from e
    if response.status_code != 200:
        raise WorkdayError(f"Workday detail request to {posting.url} returned HTTP {response.status_code}")

    jsonld = _extract_job_posting_jsonld(response.text)
    description = html_to_text(str(jsonld.get("description", "")))
    location = _location_from_jsonld(jsonld)
    title = str(jsonld.get("title", posting.title))
    # jsonld strings may carry HTML entities (e.g. &amp; in titles).
    title = unescape_html(title)
    job_id = jsonld.get("identifier", {})
    if isinstance(job_id, dict) and job_id.get("value"):
        posting = posting.model_copy(update={"id": str(job_id["value"])})
    return posting.model_copy(
        update={
            "title": title,
            "description": description,
            "location": location or posting.location,
        }
    )


async def enrich_workday_postings(
    source: JobsSource,
    postings: list[JobPosting],
    client: httpx.AsyncClient | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> list[JobPosting]:
    """Fetch details for a batch of postings sequentially, preserving order.

    A detail failure raises WorkdayError and aborts the batch; per-item
    isolation is the pipeline's responsibility (phase 8e), because a
    posting without its description cannot be scored or hashed reliably.
    """
    enriched: list[JobPosting] = []
    for posting in postings:
        enriched.append(await fetch_workday_detail(source, posting, client=client, timeout=timeout))
    return enriched


def _extract_job_posting_jsonld(html: str) -> dict:
    """Find and parse the JSON-LD JobPosting block in a detail page."""
    for match in re.finditer(r'<script type="application/ld\+json">(.*?)</script>', html, re.DOTALL):
        try:
            data = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and data.get("@type") == "JobPosting":
            return data
    raise WorkdayError("Workday detail page contains no JobPosting JSON-LD block")


def _location_from_jsonld(jsonld: dict) -> str:
    """Build 'Locality, Country' from the JSON-LD jobLocation block."""
    job_location = jsonld.get("jobLocation")
    if not isinstance(job_location, dict):
        return ""
    address = job_location.get("address")
    if not isinstance(address, dict):
        return ""
    parts = [
        unescape_html(str(address.get(field)))
        for field in ("addressLocality", "addressCountry")
        if isinstance(address.get(field), str) and address.get(field).strip()
    ]
    return ", ".join(parts)
