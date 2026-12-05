"""SuccessFactors RSS adapter: per-keyword RSS feeds for job listings.

Feasibility recon (docs/research/job-sources-feasibility.md): every
SuccessFactors career site exposes a per-keyword RSS feed at
``{base}/services/rss/job/?locale={locale}&keywords=({term})`` whose
items carry the FULL posting text as HTML in ``description`` — so no
per-posting detail fetches are needed. Items embed base64 images in the
description (DLR feeds are megabytes because of this); the adapter strips
them before hashing.

Live-verified limitations (2026-12-03, against jobs.dlr.de): the feed
returns at most ~20 items per keyword and ignores page/startAt/pageSize
params — the funnel sees each keyword's top-20, not the full catalog.

Stable ID: the numeric posting ID is the last path segment of the job
link (e.g. ``/job/Koeln-Role/1435389633/``); the link's query string is
feed-tracking junk and is stripped. Fail-early: transport, HTTP, and XML
failures raise SuccessFactorsError; per-source isolation is the
pipeline's job (phase 8e).
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from urllib.parse import quote, urlparse

import httpx

from matomeru.jobs.adapters.html_text import html_to_text
from matomeru.jobs.config import JobsSource, source_label
from matomeru.jobs.models import JobPosting

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 60.0

# img tags carry the base64 data URIs; strip tags first, then any
# leftover data URIs that appear outside img attributes.
_IMG_TAG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_DATA_URI_RE = re.compile(r"data:image/[A-Za-z0-9+/=]+", re.IGNORECASE)

# Numeric SuccessFactors posting ID as the last path segment of a job link.
_NUMERIC_ID_RE = re.compile(r"(\d+)/?$")


class SuccessFactorsError(Exception):
    """Raised when an RSS feed request fails or returns unparseable XML."""


async def fetch_successfactors_listings(
    source: JobsSource,
    client: httpx.AsyncClient | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> list[JobPosting]:
    """Fetch one RSS feed per keyword and normalize items to postings.

    Without keywords the unfiltered feed (no keywords param) is fetched;
    with keywords, one feed per keyword is fetched and results merge,
    deduplicating by posting ID.

    Raises:
        SuccessFactorsError: On transport errors, non-200 responses, or
            XML that cannot be parsed.
    """
    base = f"{urlparse(source.url).scheme}://{urlparse(source.url).netloc}"
    searches = list(source.keywords) if source.keywords else [None]
    by_id: dict[str, JobPosting] = {}
    for keyword in searches:
        feed_url = _feed_url(base, source.locale, keyword)
        xml_text = await _get_text(feed_url, client=client, timeout=timeout)
        for posting in _parse_feed(xml_text, source, feed_url):
            by_id.setdefault(posting.id, posting)
    return list(by_id.values())


def _feed_url(base: str, locale: str, keyword: str | None) -> str:
    """Build the RSS feed URL, omitting empty locale/keyword params."""
    params: list[str] = []
    if locale:
        params.append(f"locale={quote(locale, safe='')}")
    if keyword:
        params.append(f"keywords={quote(f'({keyword})', safe='()')}")
    if not params:
        return f"{base}/services/rss/job/"
    return f"{base}/services/rss/job/?{'&'.join(params)}"


async def _get_text(url: str, *, client: httpx.AsyncClient | None, timeout: float) -> str:
    """GET a feed and return its text body."""
    headers = {"Accept": "application/rss+xml, application/xml, text/xml", "User-Agent": _user_agent()}
    try:
        if client is None:
            async with httpx.AsyncClient(timeout=timeout) as owned:
                response = await owned.get(url, headers=headers)
        else:
            response = await client.get(url, headers=headers, timeout=timeout)
    except httpx.HTTPError as e:
        raise SuccessFactorsError(f"SuccessFactors feed request to {url} failed: {e}") from e
    if response.status_code != 200:
        raise SuccessFactorsError(f"SuccessFactors feed request to {url} returned HTTP {response.status_code}")
    return response.text


def _user_agent() -> str:
    """Browser-like UA; SuccessFactors serves RSS without auth anyway."""
    from matomeru.jobs.adapters.workday import BROWSER_USER_AGENT

    return BROWSER_USER_AGENT


def _parse_feed(xml_text: str, source: JobsSource, feed_url: str) -> list[JobPosting]:
    """Parse one RSS document into postings."""
    label = source_label(source)
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        raise SuccessFactorsError(f"SuccessFactors feed {feed_url} is not valid XML: {e}") from e
    postings: list[JobPosting] = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        if not link:
            logger.warning("SuccessFactors item without link skipped for %s: %s", label, title)
            continue
        description_html = item.findtext("description") or ""
        postings.append(
            JobPosting(
                id=_posting_id(link),
                title=title,
                url=link.split("?")[0],
                description=_clean_description(description_html),
                source=label,
            )
        )
    return postings


def _posting_id(link: str) -> str:
    """Derive the stable posting ID from the job link.

    The numeric SuccessFactors posting ID is the last path segment
    (e.g. ``/job/Koeln-Role/1435389633/``); without one, the path itself
    is the ID.
    """
    path = urlparse(link).path
    match = _NUMERIC_ID_RE.search(path)
    if match:
        return match.group(1)
    return path or link


def _clean_description(description_html: str) -> str:
    """Strip embedded images (base64 blobs) and HTML from a description."""
    without_images = _DATA_URI_RE.sub("", _IMG_TAG_RE.sub("", description_html))
    return html_to_text(without_images)
