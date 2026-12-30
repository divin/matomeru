"""Tests for the jobs funnel: blocklist + per-source top-N / loose floor."""

from __future__ import annotations

import asyncio

import pytest

from matomeru.jobs.config import LocationTier
from matomeru.jobs.funnel import ScoredJob, apply_jobs_blocklist, funnel_jobs_postings
from matomeru.jobs.models import JobPosting


def posting(job_id: str, source: str, location: str = "Example City") -> JobPosting:
    return JobPosting(id=job_id, title=f"Role {job_id}", source=source, location=location)


def reranker_stub(scores: list[float]):
    """Stub rerank_sections: one score per document, section 0 wins."""

    async def stub(section_queries, documents):
        return [(score, 0) for score in scores]

    return stub


TIERS = [LocationTier(pattern="Example City", penalty=0.0)]
FALLBACK = -2.0


def run_funnel(postings, scores, *, top_n=2, min_score=-6.0, tiers=TIERS, fallback=FALLBACK):
    return asyncio.run(_run_funnel(postings, scores, top_n=top_n, min_score=min_score, tiers=tiers, fallback=fallback))


async def _run_funnel(postings, scores, *, top_n=2, min_score=-6.0, tiers=TIERS, fallback=FALLBACK):
    return await funnel_jobs_postings(
        postings,
        ["goals query"],
        reranker_stub(scores),
        min_score=min_score,
        top_n_per_source=top_n,
        location_tiers=tiers,
        location_penalty_fallback=fallback,
    )


class TestTopNPerSource:
    def test_keeps_top_n_per_source_not_global(self):
        postings = [
            posting("A1", "alpha"),
            posting("A2", "alpha"),
            posting("A3", "alpha"),
            posting("B1", "beta"),
            posting("B2", "beta"),
        ]
        kept, dropped, scored = run_funnel(postings, [-1.0, -2.0, -3.0, -4.0, -5.0], top_n=2)
        assert [p.id for p in kept] == ["A1", "A2", "B1", "B2"]
        assert [p.id for p in dropped] == ["A3"]
        assert [item.rank for item in scored] == [1, 2, 3, 1, 2]
        assert [item.kept for item in scored] == [True, True, False, True, True]

    def test_floor_drops_even_with_quota_room(self):
        postings = [posting("A1", "alpha"), posting("A2", "alpha")]
        kept, dropped, _ = run_funnel(postings, [-1.0, -7.0], top_n=5, min_score=-6.0)
        assert [p.id for p in kept] == ["A1"]
        assert [p.id for p in dropped] == ["A2"]

    def test_location_penalty_applies_before_floor_and_ranking(self):
        postings = [posting("A1", "alpha", location="Example City"), posting("A2", "alpha", location="Elsewhere")]
        # Raw -5.0 each: Example City adjusted -5.0 (kept), Elsewhere -7.0 (floor).
        kept, _, scored = run_funnel(postings, [-5.0, -5.0], top_n=5, min_score=-6.0)
        assert [p.id for p in kept] == ["A1"]
        assert scored[1].adjusted_score == -7.0

    def test_tie_break_by_job_id_and_delivery_order_by_score(self):
        postings = [posting("B2", "alpha"), posting("A1", "alpha"), posting("C3", "beta")]
        kept, _, _ = run_funnel(postings, [-2.0, -2.0, -1.0], top_n=5)
        # Highest adjusted first; equal scores ordered by job_id.
        assert [p.id for p in kept] == ["C3", "A1", "B2"]

    def test_empty_input(self):
        kept, dropped, scored = run_funnel([], [])
        assert kept == [] and dropped == [] and scored == []

    def test_score_count_mismatch_raises(self):
        with pytest.raises(RuntimeError, match="score count mismatch"):
            run_funnel([posting("A1", "alpha")], [])


class TestBlocklist:
    def test_title_only_keyword_matches_title_not_description(self):
        p = posting("A1", "alpha")
        p = p.model_copy(update={"title": "Head of Department", "description": "Great team."})
        kept, hits = apply_jobs_blocklist([p], ["Head of"])
        assert kept == [] and hits[0].keyword == "head of"

    def test_scored_job_default_rank_is_none(self):
        assert ScoredJob(item_id="x", score=-1.0, adjusted_score=-1.0, section="goals").rank is None
