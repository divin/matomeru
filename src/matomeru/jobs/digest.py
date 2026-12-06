"""Deterministic digest rendering for the jobs source.

Layout follows the Reddit/arXiv digests (fixed template, code-owned
paths and headings; the LLM only fills per-item summary/why_relevant
slots). The window line is replaced by a collection summary line since
jobs have no rolling window.
"""

from __future__ import annotations

from datetime import date

from matomeru.digest import _esc
from matomeru.jobs.models import JobPosting


def _collection_line(counts: dict[str, int]) -> str:
    """Header line: deterministic counts only, no excluded item names."""
    return (
        f"Collected {counts['collected']} postings across {counts['sources']} source(s), "
        f"{counts['candidates']} new/changed, ranked {counts['ranked']}, "
        f"kept {counts['kept']} after fit screening."
    )


def render_jobs_digest(
    report_date: date,
    kept: list[tuple[JobPosting, str, str]],
    counts: dict[str, int],
    errors: list[str],
) -> str:
    """Render the jobs digest body (Markdown).

    Args:
        report_date: The run's report date.
        kept: (posting, summary, why_relevant) triples in delivery order.
        counts: collected/candidates/kept/sources counters for the header.
        errors: Per-source or per-item error lines (partial runs).
    """
    lines: list[str] = ["# Matomeru Jobs Digest", f"Report date: {report_date.isoformat()}"]

    if not kept and not errors:
        lines += ["", "No new or changed postings matched the CV and jobs profile today."]
        return "\n".join(lines) + "\n"
    if not kept and errors:
        lines += ["", "Postings were collected but none could be processed:"]
        lines += [f"- {e}" for e in errors]
        return "\n".join(lines) + "\n"

    lines += ["", _collection_line(counts), ""]
    for posting, summary, why_relevant in kept:
        lines.append(f"## {posting.title}")
        meta = posting.location or "location n/a"
        if posting.closing_date:
            meta += f" | closes {posting.closing_date.isoformat()}"
        lines.append(f"Source: {posting.source} | {meta}")
        if posting.url:
            lines.append(f"Link: {posting.url}")
        lines += ["", summary, "", why_relevant, ""]
    if errors:
        lines += ["## Errors", ""]
        lines += [f"- {e}" for e in errors]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_jobs_digest_html(
    report_date: date,
    kept: list[tuple[JobPosting, str, str]],
    counts: dict[str, int],
    errors: list[str],
) -> str:
    """HTML variant of the jobs digest, mirroring the other sources."""
    parts = ["<h1>Matomeru Jobs Digest</h1>", f"<p><em>Report date: {report_date.isoformat()}</em></p>"]
    if not kept and not errors:
        parts.append("<p>No new or changed postings matched the CV and jobs profile today.</p>")
        return "\n".join(parts)
    if not kept and errors:
        parts.append("<p>Postings were collected but none could be processed:</p><ul>")
        parts.extend(f"<li>{_esc(e)}</li>" for e in errors)
        parts.append("</ul>")
        return "\n".join(parts)

    parts.append(f"<p>{_esc(_collection_line(counts))}</p>")
    for posting, summary, why_relevant in kept:
        meta = posting.location or "location n/a"
        if posting.closing_date:
            meta += f" | closes {posting.closing_date.isoformat()}"
        parts.append("<hr>")
        parts.append(f"<h2>{_esc(posting.title)}</h2>")
        parts.append(f"<p><strong>Source:</strong> {_esc(posting.source)} | {_esc(meta)}</p>")
        if posting.url:
            parts.append(f'<p><a href="{_esc(posting.url)}">{_esc(posting.url)}</a></p>')
        parts.append(f"<p>{_esc(summary)}</p>")
        parts.append(f"<p><em>{_esc(why_relevant)}</em></p>")
    if errors:
        parts.append("<h2>Errors</h2><ul>")
        parts.extend(f"<li>{_esc(e)}</li>" for e in errors)
        parts.append("</ul>")
    return "\n".join(parts)
