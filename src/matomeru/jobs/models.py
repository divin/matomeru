"""Pydantic model for normalized job postings."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel


class JobPosting(BaseModel):
    """A single job posting normalized by a platform adapter.

    Everything downstream (dedup, blocklist, reranker, LLM, digest) only
    ever sees JobPosting objects; platform-specific quirks stop at the
    adapter boundary. ``id`` must be stable across runs for state dedup
    (e.g. a Workday requisition ID); ``source`` names the configured
    [[jobs.sources]] entry that produced the posting.
    """

    id: str
    title: str
    source: str
    location: str = ""
    url: str = ""
    description: str = ""
    closing_date: date | None = None
