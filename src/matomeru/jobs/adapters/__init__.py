"""Platform dispatch for the jobs pipeline: fetch and enrich by platform."""

from __future__ import annotations

import httpx

from matomeru.jobs.adapters.ashby import fetch_ashby_listings
from matomeru.jobs.adapters.bitbw import enrich_bitbw_postings, fetch_bitbw_listings
from matomeru.jobs.adapters.eighty_thousand_hours import fetch_eighty_thousand_hours_listings
from matomeru.jobs.adapters.generic_html import enrich_generic_postings, fetch_generic_listings
from matomeru.jobs.adapters.successfactors import fetch_successfactors_listings
from matomeru.jobs.adapters.transnetbw import fetch_transnetbw_listings
from matomeru.jobs.adapters.workday import enrich_workday_postings, fetch_workday_listings
from matomeru.jobs.config import JobsSource
from matomeru.jobs.models import JobPosting

# Platforms whose descriptions need a per-posting detail fetch. Feed-based
# platforms carry full descriptions; for detail-based platforms the
# pipeline only enriches NEW postings and treats known IDs as unchanged
# (re-checking every stored posting daily would mean fetching each
# employer's full catalog every run).
DETAIL_BASED_PLATFORMS = ("workday", "generic-html:esa", "generic-html:bwi")
DETAIL_BASED_PARSERS = ("esa", "bwi", "cyber-valley", "euspa", "enbw")


async def fetch_listings(
    source: JobsSource,
    client: httpx.AsyncClient | None = None,
    *,
    timeout: float = 90.0,
    max_pages: int = 15,
) -> list[JobPosting]:
    """Fetch the current catalog for any supported platform.

    Raises:
        Exception: platform-specific errors (WorkdayError,
            SuccessFactorsError, GenericHtmlError) propagate for per-source
            isolation upstream.
    """
    if source.platform == "workday":
        return await fetch_workday_listings(source, client=client, timeout=timeout)
    if source.platform == "successfactors-rss":
        return await fetch_successfactors_listings(source, client=client, timeout=timeout)
    if source.platform == "generic-html":
        return await fetch_generic_listings(source, client=client, timeout=timeout, max_pages=max_pages)
    if source.platform == "ashby":
        return await fetch_ashby_listings(source, client=client, timeout=timeout)
    if source.platform == "eighty-thousand-hours":
        return await fetch_eighty_thousand_hours_listings(source, client=client, timeout=timeout)
    if source.platform == "transnetbw":
        return await fetch_transnetbw_listings(source, client=client, timeout=timeout)
    if source.platform == "bitbw":
        return await fetch_bitbw_listings(source, client=client, timeout=timeout)
    raise ValueError(f"Unsupported platform: {source.platform!r}")


async def enrich_postings(
    source: JobsSource,
    postings: list[JobPosting],
    client: httpx.AsyncClient | None = None,
    *,
    timeout: float = 90.0,
) -> list[JobPosting]:
    """Fill descriptions for postings of detail-based platforms.

    Feed-based platforms return postings unchanged (descriptions come from
    the feed). Raises platform-specific errors; per-item isolation is
    upstream's job.
    """
    if source.platform == "workday":
        return await enrich_workday_postings(source, postings, client=client, timeout=timeout)
    if source.platform == "generic-html":
        return await enrich_generic_postings(source, postings, client=client, timeout=timeout)
    if source.platform == "bitbw":
        return await enrich_bitbw_postings(source, postings, client=client, timeout=timeout)
    return postings


def needs_detail_fetch(source: JobsSource) -> bool:
    """Whether this platform's descriptions require per-posting fetches."""
    return source.platform in ("workday", "bitbw") or (
        source.platform == "generic-html" and source.parser in DETAIL_BASED_PARSERS
    )
