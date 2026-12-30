"""Ashby job-board adapter: public posting API, feed-based.

Every Ashby careers site exposes ``GET https://api.ashbyhq.com/posting-api/job-board/{slug}``
returning JSON jobs with full plain-text descriptions — no detail fetch
needed. The slug is the first path segment of the source URL
(``jobs.ashbyhq.com/{slug}``).

Optional ``keywords`` prefilter (case-insensitive substring over title,
department, and team) narrows the catalog adapter-side before the
pipeline sees it; prefiltered postings never advance state. Fail-early:
transport, HTTP, and payload failures raise AshbyError.
"""

from __future__ import annotations

import logging
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field, ValidationError

from matomeru.jobs.config import JobsSource, source_label
from matomeru.jobs.models import JobPosting

logger = logging.getLogger(__name__)

API_BASE_URL = "https://api.ashbyhq.com/posting-api/job-board"
DEFAULT_TIMEOUT_SECONDS = 60.0


class AshbyError(Exception):
    """Raised when an Ashby job-board request fails or returns bad JSON."""


class AshbyJob(BaseModel):
    """The subset of an Ashby posting-API job the pipeline uses."""

    id: str
    title: str
    department: str = ""
    team: str = ""
    location: str = ""
    job_url: str = Field(alias="jobUrl")
    description_plain: str = Field(default="", alias="descriptionPlain")
    is_listed: bool = Field(default=True, alias="isListed")

    model_config = {"populate_by_name": True}


class AshbyResponse(BaseModel):
    """Top-level shape of the posting-API response."""

    jobs: list[AshbyJob] = Field(default_factory=list)


def ashby_slug_from_url(url: str) -> str:
    """Extract the board slug (first path segment) from a careers URL.

    Raises:
        AshbyError: If the URL has no slug segment.
    """
    segments = [segment for segment in urlparse(url).path.split("/") if segment]
    if not segments:
        raise AshbyError(f"Ashby careers URL has no board slug: {url!r}")
    return segments[0]


async def fetch_ashby_listings(
    source: JobsSource,
    client: httpx.AsyncClient | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> list[JobPosting]:
    """Fetch the current catalog from an Ashby posting API.

    Raises:
        AshbyError: On transport/HTTP failures or unexpected payloads.
    """
    slug = ashby_slug_from_url(source.url)
    api_url = f"{API_BASE_URL}/{slug}"
    try:
        if client is None:
            async with httpx.AsyncClient(timeout=timeout) as owned:
                response = await owned.get(api_url)
        else:
            response = await client.get(api_url, timeout=timeout)
    except httpx.HTTPError as e:
        raise AshbyError(f"Request to {api_url} failed: {e}") from e
    if response.status_code != 200:
        raise AshbyError(f"Request to {api_url} returned HTTP {response.status_code}")
    try:
        payload = AshbyResponse.model_validate(response.json())
    except (ValueError, ValidationError) as e:
        raise AshbyError(f"Ashby payload for {api_url} is not the expected shape: {e}") from e

    label = source_label(source)
    postings: list[JobPosting] = []
    for job in payload.jobs:
        if not job.is_listed:
            continue
        if source.keywords and not _matches_keywords(job, source.keywords):
            continue
        postings.append(
            JobPosting(
                id=job.id,
                title=job.title,
                location=job.location,
                url=job.job_url,
                description=job.description_plain,
                source=label,
            )
        )
    return postings


def _matches_keywords(job: AshbyJob, keywords: list[str]) -> bool:
    """True when any keyword appears in the title, department, or team."""
    haystack = f"{job.title} {job.department} {job.team}".lower()
    return any(keyword.lower() in haystack for keyword in keywords)
