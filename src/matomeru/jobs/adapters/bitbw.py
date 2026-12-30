"""BITBW (b-ite JobsApi v5) adapter: search API + per-posting raw pages.

The careers page embeds a client-side listing that loads
``https://cs-assets.b-ite.com/{customer}/jobs-api/{target}.min.js``;
that file carries the public API key used by
``POST https://jobs.b-ite.com/api/v1/postings/search``. The target is
the last path segment of the source URL (e.g. ``fachkraefte``); the
customer slug is site-specific and fixed here.

Search results carry metadata only; descriptions come from a
per-posting ``{job url}/raw`` fetch (detail-based platform), so the
pipeline enriches new postings only. Fail-early: transport, HTTP, and
payload failures raise BitBWError.
"""

from __future__ import annotations

import logging
import re
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field, ValidationError

from matomeru.jobs.adapters.html_text import html_to_text
from matomeru.jobs.config import JobsSource, source_label
from matomeru.jobs.models import JobPosting

logger = logging.getLogger(__name__)

CUSTOMER_SLUG = "landesoberbehoerde-it-baden-wuerttemberg"
SEARCH_URL = "https://jobs.b-ite.com/api/v1/postings/search"
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_PAGE_SIZE = 50
DEFAULT_MAX_PAGES = 20

_API_KEY_RE = re.compile(r'createClient\(\{key:"([^"]+)"')
_MAIN_BLOCK_RE = re.compile(r"<main[^>]*>(.*?)</main>", re.DOTALL | re.IGNORECASE)


class BitBWError(Exception):
    """Raised when a BITBW request fails or returns bad payloads."""


class BitBWAddress(BaseModel):
    """The subset of a posting's address the pipeline uses."""

    city: str = ""
    country: str = ""


class BitBWPosting(BaseModel):
    """The subset of a search result the pipeline uses."""

    id: str
    title: str
    url: str
    address: BitBWAddress = Field(default_factory=BitBWAddress)


class BitBWSearchResponse(BaseModel):
    """Top-level shape of a search response."""

    job_postings: list[BitBWPosting] = Field(default_factory=list, alias="jobPostings")

    model_config = {"populate_by_name": True}


def bitbw_target_from_url(url: str) -> str:
    """Extract the listing target (last path segment) from the source URL.

    Raises:
        BitBWError: If the URL has no path segment.
    """
    segments = [segment for segment in urlparse(url).path.split("/") if segment]
    if not segments:
        raise BitBWError(f"BITBW source URL has no listing target: {url!r}")
    return segments[-1]


async def fetch_bitbw_listings(
    source: JobsSource,
    client: httpx.AsyncClient | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> list[JobPosting]:
    """Fetch the current catalog from the b-ite search API.

    Raises:
        BitBWError: On transport/HTTP failures or unexpected payloads.
    """
    target = bitbw_target_from_url(source.url)
    api_key = await _fetch_api_key(target, client=client, timeout=timeout)
    label = source_label(source)
    postings: list[JobPosting] = []
    seen_ids: set[str] = set()
    for page in range(1, max_pages + 1):
        results = await _search_page(target, api_key, page, source.locale or "de", client=client, timeout=timeout)
        new_results = [result for result in results if result.id not in seen_ids]
        for result in new_results:
            seen_ids.add(result.id)
            postings.append(
                JobPosting(
                    id=result.id,
                    title=result.title,
                    location=result.address.city,
                    url=result.url,
                    description="",
                    source=label,
                )
            )
        if len(results) < DEFAULT_PAGE_SIZE:
            break
    else:
        logger.warning("BITBW pagination for %s stopped at max_pages=%d", label, max_pages)
    return postings


async def enrich_bitbw_postings(
    source: JobsSource,
    postings: list[JobPosting],
    client: httpx.AsyncClient | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> list[JobPosting]:
    """Fill descriptions from each posting's raw detail page."""
    enriched: list[JobPosting] = []
    for posting in postings:
        enriched.append(await enrich_bitbw_posting(posting, client=client, timeout=timeout))
    return enriched


async def enrich_bitbw_posting(
    posting: JobPosting,
    client: httpx.AsyncClient | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> JobPosting:
    """Fetch one posting's raw page and fill its description.

    Raises:
        BitBWError: On transport/HTTP failures or an empty description.
    """
    raw_url = f"{posting.url.rstrip('/')}/raw"
    html = await _get_html(raw_url, client=client, timeout=timeout)
    main_match = _MAIN_BLOCK_RE.search(html)
    description = html_to_text(main_match.group(1) if main_match else html)
    if not description:
        raise BitBWError(f"BITBW raw page has no description content: {raw_url}")
    return posting.model_copy(update={"description": description})


async def _fetch_api_key(target: str, *, client: httpx.AsyncClient | None, timeout: float) -> str:
    """Extract the public API key from the listing's client-side config."""
    listing_url = f"https://cs-assets.b-ite.com/{CUSTOMER_SLUG}/jobs-api/{target}.min.js"
    text = await _get_html(listing_url, client=client, timeout=timeout)
    match = _API_KEY_RE.search(text)
    if match is None:
        raise BitBWError(f"BITBW listing config has no API key: {listing_url}")
    return match.group(1)


async def _search_page(
    target: str,
    api_key: str,
    page: int,
    locale: str,
    *,
    client: httpx.AsyncClient | None,
    timeout: float,
) -> list[BitBWPosting]:
    """Fetch one page of search results."""
    body = {
        "key": api_key,
        "customer": CUSTOMER_SLUG,
        "target": target,
        "page": page,
        "pageSize": DEFAULT_PAGE_SIZE,
        "locale": locale,
        "filters": {"channel": 0},
        "sort": {"by": "title", "order": "asc"},
    }
    try:
        if client is None:
            async with httpx.AsyncClient(timeout=timeout) as owned:
                response = await owned.post(SEARCH_URL, json=body)
        else:
            response = await client.post(SEARCH_URL, json=body, timeout=timeout)
    except httpx.HTTPError as e:
        raise BitBWError(f"Request to {SEARCH_URL} failed: {e}") from e
    if response.status_code != 200:
        raise BitBWError(f"Request to {SEARCH_URL} returned HTTP {response.status_code}")
    try:
        payload = BitBWSearchResponse.model_validate(response.json())
    except (ValueError, ValidationError) as e:
        raise BitBWError(f"BITBW payload is not the expected shape: {e}") from e
    return payload.job_postings


async def _get_html(url: str, *, client: httpx.AsyncClient | None, timeout: float) -> str:
    """GET a page and return its text body."""
    try:
        if client is None:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as owned:
                response = await owned.get(url)
        else:
            response = await client.get(url, timeout=timeout, follow_redirects=True)
    except httpx.HTTPError as e:
        raise BitBWError(f"Request to {url} failed: {e}") from e
    if response.status_code != 200:
        raise BitBWError(f"Request to {url} returned HTTP {response.status_code}")
    return response.text
