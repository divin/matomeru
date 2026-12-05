"""SQLite state for the jobs source: the dedup index and its updates."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from dataclasses import dataclass

from matomeru.jobs.models import JobPosting

logger = logging.getLogger(__name__)


@dataclass
class JobsStateRow:
    """One stored posting: enough to classify new/changed/unchanged."""

    description_hash: str
    first_seen: str
    last_seen: str


def ensure_jobs_schema(conn: sqlite3.Connection) -> None:
    """Create the jobs dedup table if it does not exist."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            source TEXT NOT NULL,
            job_id TEXT NOT NULL,
            url TEXT NOT NULL,
            title TEXT NOT NULL,
            location TEXT NOT NULL,
            description_hash TEXT NOT NULL,
            first_seen TEXT NOT NULL,
            last_seen TEXT NOT NULL,
            closing_date TEXT,
            PRIMARY KEY (source, job_id)
        )
        """
    )
    conn.commit()


def description_hash(posting: JobPosting) -> str:
    """Stable hash over a posting's content for change detection."""
    payload = "\x00".join((posting.title, posting.location, posting.description, str(posting.closing_date or "")))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_jobs_index(state_db_path: str, source: str) -> dict[str, JobsStateRow]:
    """Load one source's postings index keyed by job ID."""
    conn = sqlite3.connect(state_db_path)
    try:
        ensure_jobs_schema(conn)
        rows = conn.execute(
            "SELECT job_id, description_hash, first_seen, last_seen FROM jobs WHERE source = ?",
            (source,),
        ).fetchall()
    finally:
        conn.close()
    return {row[0]: JobsStateRow(description_hash=row[1], first_seen=row[2], last_seen=row[3]) for row in rows}


def upsert_jobs(
    state_db_path: str,
    source: str,
    postings: list[JobPosting],
    run_date: str,
) -> None:
    """Advance the stored state for a batch of postings.

    New postings get ``first_seen`` = ``last_seen`` = run_date; existing
    postings keep ``first_seen`` and refresh ``last_seen``. Callers only
    pass postings whose processing finished (delivered, dropped, or
    unchanged) so a failed posting is retried on the next run.
    """
    conn = sqlite3.connect(state_db_path)
    try:
        ensure_jobs_schema(conn)
        for posting in postings:
            conn.execute(
                """
                INSERT INTO jobs (source, job_id, url, title, location,
                                  description_hash, first_seen, last_seen, closing_date)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, job_id) DO UPDATE SET
                    url = excluded.url,
                    title = excluded.title,
                    location = excluded.location,
                    description_hash = excluded.description_hash,
                    last_seen = excluded.last_seen,
                    closing_date = excluded.closing_date
                """,
                (
                    source,
                    posting.id,
                    posting.url,
                    posting.title,
                    posting.location,
                    description_hash(posting),
                    run_date,
                    run_date,
                    posting.closing_date.isoformat() if posting.closing_date else None,
                ),
            )
        conn.commit()
    finally:
        conn.close()
    logger.debug("jobs state advanced for %s: %d posting(s)", source, len(postings))
