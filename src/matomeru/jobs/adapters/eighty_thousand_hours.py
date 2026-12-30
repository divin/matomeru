"""80,000 Hours job-board adapter: public Algolia keys in the Nuxt page.

The board is a Nuxt app whose HTML embeds public Algolia credentials
(``algoliaApplicationId`` / ``algoliaApiKey``); the ``jobs_prod`` index
answers POST queries. ``keywords`` become the query text; ``locale`` (if
set) filters ``tags_location_80k`` to that value. Descriptions are
HTML in the ``description`` field (falling back to ``description_short``).

Fail-early: transport, HTTP, missing keys, and payload failures raise
EightyThousandHoursError.
"""

from __future__ import annotations

import ast
import logging
import re
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field, ValidationError, field_validator

from matomeru.jobs.adapters.html_text import html_to_text
from matomeru.jobs.config import JobsSource, source_label
from matomeru.jobs.models import JobPosting

logger = logging.getLogger(__name__)

INDEX_NAME = "jobs_prod"
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_HITS_PER_PAGE = 50

_ALGOLIA_CREDENTIALS_RE = re.compile(r'algoliaApplicationId:"([^"]+)",algoliaApiKey:"([^"]+)"')


class EightyThousandHoursError(Exception):
    """Raised when an 80,000 Hours request fails or returns bad payloads."""


class EightyThousandHoursHit(BaseModel):
    """The subset of an Algolia hit the pipeline uses."""

    object_id: str = Field(alias="objectID")
    title: str
    url_external: str = Field(default="", alias="url_external")
    description: str = ""
    description_short: str = Field(default="", alias="description_short")
    card_locations: list[str] = Field(default_factory=list, alias="card_locations")

    model_config = {"populate_by_name": True}

    @field_validator("card_locations", mode="before")
    @classmethod
    def _coerce_card_locations(cls, value: object) -> object:
        """Accept a JSON list, or a Python-literal string of one."""
        if isinstance(value, str) and value.strip():
            try:
                parsed = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return [value]
            if isinstance(parsed, list):
                return parsed
        return value


class EightyThousandHoursResponse(BaseModel):
    """Top-level shape of an Algolia query response."""

    hits: list[EightyThousandHoursHit] = Field(default_factory=list)


async def fetch_eighty_thousand_hours_listings(
    source: JobsSource,
    client: httpx.AsyncClient | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> list[JobPosting]:
    """Fetch the current catalog via the board's public Algolia index.

    Raises:
        EightyThousandHoursError: On transport/HTTP failures, missing
            embedded credentials, or unexpected payloads.
    """
    page_html = await _get_html(source.url, client=client, timeout=timeout)
    credentials = _ALGOLIA_CREDENTIALS_RE.search(page_html)
    if credentials is None:
        raise EightyThousandHoursError(f"80,000 Hours page has no embedded Algolia credentials: {source.url}")
    app_id, api_key = credentials.groups()
    host = urlparse(source.url).netloc
    if host.startswith("jobs."):
        host = host[len("jobs.") :]
    query_url = f"https://{app_id}-dsn.algolia.net/1/indexes/{INDEX_NAME}/query"
    params: dict[str, str] = {"query": " ".join(source.keywords), "hitsPerPage": str(DEFAULT_HITS_PER_PAGE)}
    if source.locale.strip():
        params["filters"] = f"tags_location_80k:{source.locale.strip()}"
    try:
        if client is None:
            async with httpx.AsyncClient(timeout=timeout) as owned:
                response = await owned.post(
                    query_url,
                    json={"params": _encode_algolia_params(params)},
                    headers={
                        "Content-Type": "application/json",
                        "X-Algolia-Application-Id": app_id,
                        "X-Algolia-API-Key": api_key,
                    },
                )
        else:
            response = await client.post(
                query_url,
                json={"params": _encode_algolia_params(params)},
                headers={
                    "Content-Type": "application/json",
                    "X-Algolia-Application-Id": app_id,
                    "X-Algolia-API-Key": api_key,
                },
                timeout=timeout,
            )
    except httpx.HTTPError as e:
        raise EightyThousandHoursError(f"Request to {query_url} failed: {e}") from e
    if response.status_code != 200:
        raise EightyThousandHoursError(f"Request to {query_url} returned HTTP {response.status_code}")
    try:
        payload = EightyThousandHoursResponse.model_validate(response.json())
    except (ValueError, ValidationError) as e:
        raise EightyThousandHoursError(f"80,000 Hours payload is not the expected shape: {e}") from e

    label = source_label(source)
    return [
        JobPosting(
            id=hit.object_id,
            title=hit.title,
            location=hit.card_locations[0] if hit.card_locations else "",
            url=hit.url_external,
            description=html_to_text(hit.description or hit.description_short),
            source=label,
        )
        for hit in payload.hits
        if hit.title and hit.url_external
    ]


def _encode_algolia_params(params: dict[str, str]) -> str:
    """Encode query params the way the Algolia query API expects."""
    return "&".join(f"{key}={value}" for key, value in params.items())


async def _get_html(url: str, *, client: httpx.AsyncClient | None, timeout: float) -> str:
    """GET a page and return its text body."""
    try:
        if client is None:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as owned:
                response = await owned.get(url)
        else:
            response = await client.get(url, timeout=timeout, follow_redirects=True)
    except httpx.HTTPError as e:
        raise EightyThousandHoursError(f"Request to {url} failed: {e}") from e
    if response.status_code != 200:
        raise EightyThousandHoursError(f"Request to {url} returned HTTP {response.status_code}")
    return response.text
