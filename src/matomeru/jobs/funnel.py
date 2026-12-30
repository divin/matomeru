"""Jobs pipeline funnel: blocklist, reranker selection, location tiers."""

from __future__ import annotations

import logging

from pydantic import BaseModel

from matomeru.jobs.config import DEFAULT_BLOCKLIST_TITLE_ONLY, LocationTier, location_penalty
from matomeru.jobs.models import JobPosting

logger = logging.getLogger(__name__)

# Lowercased title-only keywords for the scope decision in the matcher.
_TITLE_ONLY_KEYWORDS = {keyword.lower() for keyword in DEFAULT_BLOCKLIST_TITLE_ONLY}


class BlocklistHit(BaseModel):
    """One posting dropped by the keyword blocklist."""

    job_id: str
    keyword: str


def apply_jobs_blocklist(
    postings: list[JobPosting], blocklist: list[str]
) -> tuple[list[JobPosting], list[BlocklistHit]]:
    """Drop postings matching a blocklist keyword.

    Keywords in ``DEFAULT_BLOCKLIST_TITLE_ONLY`` (management titles) match
    the posting TITLE only — those words appear in every description
    prose. All other keywords match ``title + description``. Matching is a
    case-insensitive substring. Dropped postings are logged by ID and
    matched keyword — never silently vanished. A posting matching several
    keywords is reported once (the first keyword in list order wins).
    """
    kept: list[JobPosting] = []
    hits: list[BlocklistHit] = []
    lowered_keywords = [keyword.lower() for keyword in blocklist]
    for posting in postings:
        title = posting.title.lower()
        haystack = f"{posting.title}\n{posting.description}".lower()
        matched = next(
            (kw for kw in lowered_keywords if (kw in title if kw in _TITLE_ONLY_KEYWORDS else kw in haystack)),
            None,
        )
        if matched is None:
            kept.append(posting)
        else:
            hits.append(BlocklistHit(job_id=posting.id, keyword=matched))
    if hits:
        logger.info(
            "jobs blocklist dropped %d posting(s): %s",
            len(hits),
            ", ".join(f"{hit.job_id} ({hit.keyword})" for hit in hits),
        )
    return kept, hits


class ScoredJob(BaseModel):
    """One scored posting: adjusted score, raw score, winning section."""

    item_id: str
    score: float  # raw max score across section queries (logit space)
    adjusted_score: float  # score + location penalty (logit space)
    section: str
    kept: bool = False
    # 1-based rank within its source by adjusted score (log-only; not persisted).
    rank: int | None = None


async def funnel_jobs_postings(
    postings: list[JobPosting],
    section_queries: list[str],
    rerank_sections,
    *,
    min_score: float,
    top_n_per_source: int,
    location_tiers: list[LocationTier],
    location_penalty_fallback: float,
) -> tuple[list[JobPosting], list[JobPosting], list[ScoredJob]]:
    """Score postings against the jobs profile; keep a per-source top-N.

    ``rerank_sections`` is the injected scoring callable (tests stub it;
    production passes the reranker client's
    ``rerank_sections_with_argmax``). Documents are ``title + description``
    truncated by the caller-shared funnel truncation.

    Selection: the raw max score across section queries picks the winning
    section; the location tier penalty is added to that raw score BEFORE
    ranking (soft ordering, not a filter — a high raw score beats the
    penalty). Within each ``posting.source`` group, postings are ranked by
    adjusted score descending (tie-break: job id ascending) and the top
    ``top_n_per_source`` with adjusted score ≥ ``min_score`` (a loose
    floor) are kept — the LLM fit-screening stage decides among them.

    Returns:
        (kept, dropped, scored) — kept sorted by adjusted score
        descending (tie-break job id), dropped in input order, one
        ScoredJob per input posting (``scored`` in input order, each
        with its within-source ``rank``).
    """
    if not postings:
        return [], [], []

    from matomeru.funnel import _section_name, _truncate_document

    documents = [_truncate_document(f"{posting.title}\n\n{posting.description}") for posting in postings]
    pairs = await rerank_sections(section_queries, documents)
    if len(pairs) != len(postings):
        raise RuntimeError("reranker returned a score count mismatch")

    scored: list[ScoredJob] = []
    for posting, (score, section_idx) in zip(postings, pairs, strict=True):
        penalty = location_penalty(posting.location, location_tiers, location_penalty_fallback)
        scored.append(
            ScoredJob(
                item_id=posting.id,
                score=score,
                adjusted_score=score + penalty,
                section=_section_name(section_queries[section_idx]),
            )
        )

    by_source: dict[str, list[int]] = {}
    for i, posting in enumerate(postings):
        by_source.setdefault(posting.source, []).append(i)
    kept_indices: set[int] = set()
    for indices in by_source.values():
        ranked = sorted(indices, key=lambda i: (-scored[i].adjusted_score, postings[i].id))
        for rank, i in enumerate(ranked, start=1):
            scored[i].rank = rank
            if rank <= top_n_per_source and scored[i].adjusted_score >= min_score:
                scored[i].kept = True
                kept_indices.add(i)
    kept = [postings[i] for i in sorted(kept_indices, key=lambda i: (-scored[i].adjusted_score, postings[i].id))]
    dropped = [p for i, p in enumerate(postings) if i not in kept_indices]
    logger.info(
        "jobs funnel scored %d posting(s), kept %d (top_n_per_source=%s, min_score=%s)",
        len(postings),
        len(kept),
        top_n_per_source,
        min_score,
    )
    return kept, dropped, scored
