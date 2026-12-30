"""TransnetBW adapter: JSON portal endpoint, feed-based.

``GET https://webservices.transnetbw.de/jobs/json/`` returns the full
catalog as a JSON list. Descriptions are split across
``umantis_textblock1``..``umantis_textblock8`` (HTML fragments);
concatenating them gives the posting body. The source ``url`` points at
the JSON endpoint directly.

Fail-early: transport, HTTP, and payload failures raise
TransnetBWError.
"""

from __future__ import annotations

import logging

import httpx
from pydantic import BaseModel, ValidationError

from matomeru.jobs.adapters.html_text import html_to_text
from matomeru.jobs.config import JobsSource, source_label
from matomeru.jobs.models import JobPosting

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 60.0
APPLY_URL_TEMPLATE = "https://jobs.transnetbw.de/Vacancies/{stellen_id}/Application/New/1"


class TransnetBWError(Exception):
    """Raised when a TransnetBW request fails or returns bad JSON."""


class _TransnetBWRawJob(BaseModel):
    """One raw TransnetBW row; textblock fields live in model_extra."""

    model_config = {"extra": "allow"}

    dbjob_id: int
    dbjob_title: str
    umantis_stellen_id: str = ""
    umantis_place_of_work: str = ""

    def text_blocks(self) -> dict[str, str]:
        """Non-empty ``umantis_textblockN`` fragments, in field order."""
        extra = self.model_extra or {}
        return {
            key: value
            for key, value in sorted(extra.items())
            if key.startswith("umantis_textblock") and isinstance(value, str) and value.strip()
        }


async def fetch_transnetbw_listings(
    source: JobsSource,
    client: httpx.AsyncClient | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> list[JobPosting]:
    """Fetch the current catalog from the TransnetBW JSON endpoint.

    Raises:
        TransnetBWError: On transport/HTTP failures or unexpected payloads.
    """
    try:
        if client is None:
            async with httpx.AsyncClient(timeout=timeout) as owned:
                response = await owned.get(source.url)
        else:
            response = await client.get(source.url, timeout=timeout)
    except httpx.HTTPError as e:
        raise TransnetBWError(f"Request to {source.url} failed: {e}") from e
    if response.status_code != 200:
        raise TransnetBWError(f"Request to {source.url} returned HTTP {response.status_code}")
    try:
        raw_jobs = response.json()
        if not isinstance(raw_jobs, list):
            raise ValueError("expected a JSON list of jobs")
        jobs = [_TransnetBWRawJob.model_validate(row) for row in raw_jobs]
    except (ValueError, ValidationError) as e:
        raise TransnetBWError(f"TransnetBW payload is not the expected shape: {e}") from e

    label = source_label(source)
    return [_to_posting(job, label) for job in jobs if job.dbjob_title.strip()]


def _to_posting(job: _TransnetBWRawJob, label: str) -> JobPosting:
    """Convert one TransnetBW job row into a JobPosting."""
    stellen_id = job.umantis_stellen_id or str(job.dbjob_id)
    ordered_blocks = list(job.text_blocks().values())
    return JobPosting(
        id=str(job.dbjob_id),
        title=job.dbjob_title,
        location=job.umantis_place_of_work,
        url=APPLY_URL_TEMPLATE.format(stellen_id=stellen_id),
        description=html_to_text("\n".join(ordered_blocks)),
        source=label,
    )
