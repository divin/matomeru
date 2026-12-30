"""Deterministic digest rendering for the jobs source.

Layout follows the Reddit/arXiv digests (fixed template, code-owned
paths and headings; the LLM only fills per-item summary/why_relevant
slots). The window line is replaced by a collection summary line since
jobs have no rolling window.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

from matomeru.digest import _esc
from matomeru.jobs.models import JobPosting


@dataclass
class JobsDigestItem:
    """One delivered posting with its screening verdict and summary slots.

    ``verdict`` is the LLM fit-screening verdict (``fit`` or ``borderline``;
    ``no`` postings never reach the digest). ``screening_reason`` is shown
    for borderline entries only.
    """

    posting: JobPosting
    summary: str
    why_relevant: str
    verdict: Literal["fit", "borderline"] = "fit"
    screening_reason: str = ""


def _collection_line(counts: dict[str, int | float]) -> str:
    """Header line: deterministic counts only, no excluded item names."""
    return (
        f"Collected {counts['collected']} postings across {counts['sources']} source(s), "
        f"{counts['candidates']} new/changed, ranked {counts['ranked']} "
        f"(top-{counts['top_n_per_source']} per source, floor {counts['min_score']}), "
        f"kept {counts['kept']} after fit screening ({counts['borderline']} borderline)."
    )


def render_jobs_digest(
    report_date: date,
    kept: list[JobsDigestItem],
    counts: dict[str, int | float],
    errors: list[str],
) -> str:
    """Render the jobs digest body (Markdown).

    Args:
        report_date: The run's report date.
        kept: Digest items in delivery order.
        counts: collected/candidates/ranked/kept/borderline/top_n_per_source/
            min_score/sources counters for the header.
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
    for item in kept:
        posting = item.posting
        heading = f"## {posting.title}"
        if item.verdict == "borderline":
            heading += " — **Borderline fit**"
        lines.append(heading)
        meta = posting.location or "location n/a"
        if posting.closing_date:
            meta += f" | closes {posting.closing_date.isoformat()}"
        lines.append(f"Source: {posting.source} | {meta}")
        if posting.url:
            lines.append(f"Link: {posting.url}")
        lines += ["", item.summary, "", item.why_relevant, ""]
        if item.verdict == "borderline" and item.screening_reason:
            lines += [f"Screening note: {item.screening_reason}", ""]
    if errors:
        lines += ["## Errors", ""]
        lines += [f"- {e}" for e in errors]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_jobs_digest_html(
    report_date: date,
    kept: list[JobsDigestItem],
    counts: dict[str, int | float],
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
    for item in kept:
        posting = item.posting
        meta = posting.location or "location n/a"
        if posting.closing_date:
            meta += f" | closes {posting.closing_date.isoformat()}"
        parts.append("<hr>")
        title_html = _esc(posting.title)
        if item.verdict == "borderline":
            title_html += " — <strong>Borderline fit</strong>"
        parts.append(f"<h2>{title_html}</h2>")
        parts.append(f"<p><strong>Source:</strong> {_esc(posting.source)} | {_esc(meta)}</p>")
        if posting.url:
            parts.append(f'<p><a href="{_esc(posting.url)}">{_esc(posting.url)}</a></p>')
        parts.append(f"<p>{_esc(item.summary)}</p>")
        parts.append(f"<p><em>{_esc(item.why_relevant)}</em></p>")
        if item.verdict == "borderline" and item.screening_reason:
            parts.append(f"<p>Screening note: {_esc(item.screening_reason)}</p>")
    if errors:
        parts.append("<h2>Errors</h2><ul>")
        parts.extend(f"<li>{_esc(e)}</li>" for e in errors)
        parts.append("</ul>")
    return "\n".join(parts)
