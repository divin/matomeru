"""Tests for the jobs pipeline orchestration (phase 8e).

All collaborators (adapters, reranker, LLM, mail, notes) are stubbed at
the module boundary of matomeru.jobs.pipeline; only the state database is
real (tmp_path). The suite stays network-free.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from matomeru.config import AppConfig, ProfileSection, RuntimeConfig
from matomeru.jobs import pipeline as jobs_pipeline
from matomeru.jobs.adapters.workday import WorkdayError
from matomeru.jobs.digest import render_jobs_digest  # noqa: F401 (import guard)
from matomeru.jobs.models import JobPosting
from matomeru.jobs.state import description_hash, load_jobs_index
from matomeru.llm import JobFitDecision, JobSummary


def make_runtime(tmp_path: Path, *, reranker_url: str | None = "http://reranker.invalid") -> RuntimeConfig:
    """A minimal RuntimeConfig with dummy delivery endpoints."""
    return RuntimeConfig(
        sagashi_mcp_url="http://sagashi.invalid",
        sagashi_mcp_token=None,
        notes_mcp_url="http://notes.invalid",
        notes_mcp_token=None,
        llm_base_url="http://llm.invalid",
        llm_api_key=None,
        llm_model="test-model",
        smtp_host="smtp.invalid",
        smtp_port=25,
        smtp_user="",
        smtp_password="",
        smtp_from="from@example.com",
        smtp_to="to@example.com",
        tz_iana="UTC",
        reranker_url=reranker_url,
        state_db_path=str(tmp_path / "state.sqlite3"),
    )


def make_app(tmp_path: Path, *sources: dict) -> AppConfig:  # type: ignore[no-untyped-def]
    """A minimal AppConfig with the given jobs sources (raw toml dicts)."""
    from matomeru.jobs.config import parse_jobs_config

    cv_path = tmp_path / "cv.yaml"
    cv_path.write_text(
        "cv:\n  name: Test Person\n  headline: Data Scientist\n"
        "  sections:\n    skills:\n      - label: Languages\n        details: Python, Rust\n"
    )
    profile_path = tmp_path / "profile.yaml"
    profile_path.write_text("goals: |\n  Research roles in ML.\npreferences: |\n  Remote preferred.\n")
    jobs = parse_jobs_config(
        {
            "sources": list(sources),
            "cv_path": str(cv_path),
            "profile_path": str(profile_path),
            "location_penalty_fallback": -2.5,
            "location_tiers": [{"pattern": "Example City", "penalty": 0.0}],
        }
    )
    return AppConfig(
        config_path="test.toml",
        profile_sections=[ProfileSection(name="About", text="test")],
        reddit_subreddits=["test"],
        reddit_posts_per_subreddit=1,
        reddit_comments_per_post=1,
        arxiv_categories=[],
        arxiv_search_terms=[],
        arxiv_category_terms={},
        arxiv_max_results=1,
        notes_reddit_folder="Reddit",
        notes_arxiv_folder="arXiv",
        jobs_sources=jobs.sources,
        jobs_location_tiers=jobs.location_tiers,
        jobs_location_penalty_fallback=jobs.location_penalty_fallback,
        jobs_cv_path=jobs.cv_path,
        jobs_profile_path=jobs.profile_path,
        reranker_jobs_min_score=-6.0,
        notes_jobs_folder="Jobs",
    )


class FakeReranker:
    """Fake reranker client: scores are pulled from a module-level table."""

    def __init__(self, url: str, token: str | None = None, timeout: float = 600.0) -> None:
        self.url = url

    async def rerank_sections_with_argmax(self, sections: list[str], documents: list[str]):
        """Return (score, section_idx) per document from FAKE_SCORES."""
        scores: list[float] = []
        return_scores = []
        for doc in documents:
            score = FAKE_SCORES.pop(0) if FAKE_SCORES else -20.0
            scores.append(score)
            return_scores.append((score, 0))
        return return_scores


FAKE_SCORES: list[float] = []


class FakeNotes:
    """Fake Notes MCP client capturing saves (class-level shared dict)."""

    saved: dict[str, str] = {}

    def __init__(self) -> None:
        pass

    async def ensure_folder(self, folder: str) -> None:  # noqa: ARG002
        return None

    async def save_note(self, path: str, body: str) -> None:
        FakeNotes.saved[path] = body


FAKE_NOTES = FakeNotes()
SENT_MESSAGES: list[tuple[str, str]] = []


def stub_delivery(monkeypatch: pytest.MonkeyPatch, *, fail_mail: bool = False) -> None:
    """Stub mail and notes delivery, capturing results."""

    async def fake_send_mail(host, port, username, password, sender, recipients, message):  # type: ignore[no-untyped-def]
        if fail_mail:
            raise Exception("smtp down")  # noqa: TRY002

    async def fake_summarize(agent, profile_text, cv_text, posting):  # type: ignore[no-untyped-def]
        return JobSummary(summary=f"Summary of {posting.id}", why_relevant=f"Why {posting.id}")

    async def fake_screen(agent, profile_text, cv_text, posting):  # type: ignore[no-untyped-def]
        from matomeru.llm import JobFitDecision

        return JobFitDecision(verdict="fit", reason="fits")

    monkeypatch.setattr(jobs_pipeline, "send_mail", fake_send_mail)
    monkeypatch.setattr(jobs_pipeline, "make_agent", lambda runtime: None)
    monkeypatch.setattr(jobs_pipeline, "summarize_job", fake_summarize)
    monkeypatch.setattr(jobs_pipeline, "screen_job", fake_screen)
    monkeypatch.setattr(jobs_pipeline, "RerankerClient", FakeReranker)

    class FakeNotesClient(FakeNotes):
        def __init__(self, url: str, token: str | None = None) -> None:
            pass

    monkeypatch.setattr(jobs_pipeline, "NotesMcpClient", FakeNotesClient)

    def fake_build(**kwargs):  # type: ignore[no-untyped-def]
        SENT_MESSAGES.append((kwargs["subject"], kwargs["body"]))
        return ("subject", "message")

    monkeypatch.setattr(jobs_pipeline, "build_digest_message", fake_build)
    SENT_MESSAGES.clear()
    FAKE_NOTES.saved.clear()


def stub_collection(monkeypatch: pytest.MonkeyPatch, results: dict[str, object]) -> None:
    """Stub fetch_listings/enrich_postings keyed by source label.

    Results values: list[JobPosting] (feed-based), or a dict with
    'listings'/'enriched' for detail-based simulation, or an Exception.
    """

    async def fake_fetch_listings(source, client=None, *, timeout=90.0, max_pages=15):  # type: ignore[no-untyped-def]
        from matomeru.jobs.config import source_label

        value = results[source_label(source)]
        if isinstance(value, Exception):
            raise value
        if isinstance(value, dict):
            return value["listings"]
        return value

    async def fake_enrich_postings(source, postings, client=None, *, timeout=90.0):  # type: ignore[no-untyped-def]
        from matomeru.jobs.config import source_label

        value = results[source_label(source)]
        if isinstance(value, dict):
            enriched = value.get("enriched", {})
            return [enriched.get(p.id, p) for p in postings]
        return postings

    monkeypatch.setattr(jobs_pipeline, "fetch_listings", fake_fetch_listings)
    monkeypatch.setattr(jobs_pipeline, "enrich_postings", fake_enrich_postings)


def run_pipeline(app: AppConfig, runtime: RuntimeConfig, **kwargs) -> int:  # type: ignore[no-untyped-def]
    """Run the pipeline on the current event loop."""
    return asyncio.run(jobs_pipeline.run_jobs_pipeline(app, runtime, **kwargs))


WORKDAY_SOURCE = {"platform": "workday", "url": "https://acme.wd3.myworkdayjobs.com/en-US/ACME", "name": "acme"}
SSF_SOURCE = {
    "platform": "successfactors-rss",
    "url": "https://jobs.example.com",
    "name": "example",
    "locale": "de_DE",
    "keywords": ["Data Science"],
    "blocklist": [],
}


def p(
    id: str, source: str, description: str = "desc", title: str = "Role", location: str = "Example City"
) -> JobPosting:
    """Build a posting."""
    return JobPosting(id=id, title=title, source=source, description=description, location=location)


class TestJobsPipeline:
    """End-to-end pipeline scenarios with stubbed collaborators."""

    def test_happy_path(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """New kept posting delivered; dropped and unchanged advance state; exit 0."""
        runtime = make_runtime(tmp_path)
        app = make_app(tmp_path, WORKDAY_SOURCE, SSF_SOURCE)
        # workday: one new posting (needs detail fetch), kept
        wd_new = p("JR1", "acme", description="ML role", title="ML Engineer")
        # ssf: one kept new, one low-scored dropped, one unchanged (hash matches)
        ssf_kept = p("S1", "example", description="Data role", title="Data Scientist")
        ssf_dropped = p("S2", "example", description="Other", title="Other Role")
        ssf_unchanged = p("S0", "example", description="same", title="Same Role")
        stub_delivery(monkeypatch)
        stub_collection(
            monkeypatch,
            {
                "acme": {"listings": [p("JR1", "acme")], "enriched": {"JR1": wd_new}},
                "example": [ssf_kept, ssf_dropped, ssf_unchanged],
            },
        )
        FAKE_SCORES.clear()
        FAKE_SCORES.extend([-1.0, -1.0, -20.0, -1.0])  # JR1, S1 kept; S2 dropped; S0 not scored

        # Seed S0 as existing with matching hash.
        jobs_pipeline.upsert_jobs(runtime.state_db_path, "example", [ssf_unchanged], "2026-12-04")

        code = run_pipeline(app, runtime)

        assert code == 0
        assert len(SENT_MESSAGES) == 1
        subject, body = SENT_MESSAGES[0]
        assert "Jobs" in subject
        assert "ML Engineer" in body and "Data Scientist" in body
        assert "S2" not in body or "Other Role" not in body
        assert FAKE_NOTES.saved and next(iter(FAKE_NOTES.saved)).startswith("Jobs/")

        state_acme = load_jobs_index(runtime.state_db_path, "acme")
        state_example = load_jobs_index(runtime.state_db_path, "example")
        assert set(state_acme) == {"JR1"}
        assert set(state_example) == {"S0", "S1", "S2"}

    def test_unchanged_excluded_and_last_seen_refreshed(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A posting already hashed and unchanged is not delivered again."""
        runtime = make_runtime(tmp_path)
        app = make_app(tmp_path, SSF_SOURCE)
        posting = p("S1", "example", description="same", title="Same Role")
        stub_delivery(monkeypatch)
        stub_collection(monkeypatch, {"example": [posting]})
        jobs_pipeline.upsert_jobs(runtime.state_db_path, "example", [posting], "2026-12-01")
        FAKE_SCORES.clear()
        FAKE_SCORES.extend([-1.0])  # would be kept if scored — but it must not be scored

        code = run_pipeline(app, runtime)

        assert code == 0
        # No candidates → no email content about the posting; no-results digest sent.
        assert len(SENT_MESSAGES) == 1
        assert "Same Role" not in SENT_MESSAGES[0][1]
        row = load_jobs_index(runtime.state_db_path, "example")["S1"]
        assert row.first_seen == "2026-12-01"  # kept from seed
        assert row.last_seen != "2026-12-01"  # refreshed

    def test_changed_posting_redelivered(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A description change re-classifies the posting as new/changed."""
        runtime = make_runtime(tmp_path)
        app = make_app(tmp_path, SSF_SOURCE)
        old = p("S1", "example", description="old text", title="Role")
        new = p("S1", "example", description="new text", title="Role")
        stub_delivery(monkeypatch)
        stub_collection(monkeypatch, {"example": [new]})
        jobs_pipeline.upsert_jobs(runtime.state_db_path, "example", [old], "2026-12-01")
        FAKE_SCORES.clear()
        FAKE_SCORES.extend([-1.0])

        code = run_pipeline(app, runtime)

        assert code == 0
        assert "Role" in SENT_MESSAGES[0][1]
        assert "Summary of S1" in SENT_MESSAGES[0][1]
        # The stored hash now matches the new description.
        row = load_jobs_index(runtime.state_db_path, "example")["S1"]
        assert row.description_hash == description_hash(new)

    def test_blocklist_drops_before_scoring(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Blocklisted postings never reach the reranker and advance state."""
        runtime = make_runtime(tmp_path)
        source = dict(SSF_SOURCE)
        source["blocklist"] = ["sales"]
        app = make_app(tmp_path, source)
        sales_posting = p("S1", "example", description="A sales job", title="Sales Manager")
        stub_delivery(monkeypatch)
        stub_collection(monkeypatch, {"example": [sales_posting]})
        FAKE_SCORES.clear()  # must stay empty: nothing scored

        code = run_pipeline(app, runtime)

        assert code == 0
        assert FAKE_SCORES == []
        assert "Sales Manager" not in SENT_MESSAGES[0][1]
        assert "S1" in load_jobs_index(runtime.state_db_path, "example")

    def test_location_penalty_applied(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Location tiers order before the threshold; raw score beats the penalty."""
        runtime = make_runtime(tmp_path)
        app = make_app(tmp_path, SSF_SOURCE)
        # Raw -5.0: Example City (tier 0.0) keeps it; Noordwijk (fallback -2.5) drops it;
        # a raw -8.0 posting passes nowhere.
        local = p("S1", "example", description="x", title="Local Role", location="Example City")
        abroad = p("S2", "example", description="x", title="Abroad Role", location="Noordwijk, NL")
        weak = p("S3", "example", description="x", title="Weak Role", location="Example City")
        stub_delivery(monkeypatch)
        stub_collection(monkeypatch, {"example": [local, abroad, weak]})
        FAKE_SCORES.clear()
        FAKE_SCORES.extend([-5.0, -5.0, -8.0])

        code = run_pipeline(app, runtime)
        assert code == 0
        body = SENT_MESSAGES[0][1]
        assert "Local Role" in body
        assert "Abroad Role" not in body  # -5.0 + (-2.5) = -7.5 < -6.0
        assert "Weak Role" not in body  # -8.0 fails even unpenalized

    def test_source_failure_is_partial(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """One failing source isolates: other source delivers, exit 1."""
        runtime = make_runtime(tmp_path)
        app = make_app(tmp_path, WORKDAY_SOURCE, SSF_SOURCE)
        stub_delivery(monkeypatch)
        stub_collection(
            monkeypatch,
            {
                "acme": WorkdayError("workday blocked"),
                "example": [p("S1", "example", description="ok", title="Data Scientist")],
            },
        )
        FAKE_SCORES.clear()
        FAKE_SCORES.extend([-1.0])

        code = run_pipeline(app, runtime)

        assert code == 1
        assert "acme" in SENT_MESSAGES[0][1]
        assert "Data Scientist" in SENT_MESSAGES[0][1]
        assert "workday blocked" in SENT_MESSAGES[0][1]
        # Failed source's state untouched.
        assert load_jobs_index(runtime.state_db_path, "acme") == {}

    def test_llm_failure_excludes_item_and_is_partial(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A failing LLM call excludes the item and exits 1; state not advanced."""
        runtime = make_runtime(tmp_path)
        app = make_app(tmp_path, SSF_SOURCE)
        stub_delivery(monkeypatch)
        stub_collection(monkeypatch, {"example": [p("S1", "example", description="x", title="Role")]})
        FAKE_SCORES.clear()
        FAKE_SCORES.extend([-1.0])

        async def failing_summarize(agent, profile_text, cv_text, posting):  # type: ignore[no-untyped-def]
            raise RuntimeError("LLM down")

        monkeypatch.setattr(jobs_pipeline, "summarize_job", failing_summarize)

        code = run_pipeline(app, runtime)

        assert code == 1
        assert "summary failed" in SENT_MESSAGES[0][1]
        assert load_jobs_index(runtime.state_db_path, "example") == {}  # retried next run

    def test_missing_reranker_url_fails_closed(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without RERANKER_URL the run fails before touching anything."""
        runtime = make_runtime(tmp_path, reranker_url=None)
        app = make_app(tmp_path, SSF_SOURCE)
        stub_delivery(monkeypatch)
        stub_collection(monkeypatch, {"example": []})

        code = run_pipeline(app, runtime)

        assert code == 1
        assert SENT_MESSAGES == []
        assert FAKE_NOTES.saved == {}

    def test_reranker_error_fails_run(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A reranker client failure fails the run (exit 1), no delivery."""
        runtime = make_runtime(tmp_path)
        app = make_app(tmp_path, SSF_SOURCE)
        stub_delivery(monkeypatch)

        class FailingReranker(FakeReranker):
            async def rerank_sections_with_argmax(self, sections: list[str], documents: list[str]):
                from matomeru.reranker_client import RerankerClientError

                raise RerankerClientError("reranker down")

        monkeypatch.setattr(jobs_pipeline, "RerankerClient", FailingReranker)
        stub_collection(monkeypatch, {"example": [p("S1", "example", description="x", title="Role")]})

        code = run_pipeline(app, runtime)

        assert code == 1
        assert SENT_MESSAGES == []
        assert load_jobs_index(runtime.state_db_path, "example") == {}

    def test_no_sources_is_a_clean_noop(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """An unconfigured jobs feature exits 0 without touching state."""
        runtime = make_runtime(tmp_path)
        app = make_app(tmp_path)
        code = run_pipeline(app, runtime)
        assert code == 0
        assert SENT_MESSAGES == []

    def test_dry_run_touches_nothing(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Dry run validates config, collects nothing, writes no state."""

        def fail_fetch(*args, **kwargs):  # type: ignore[no-untyped-def]
            raise AssertionError("dry run must not fetch")

        monkeypatch.setattr(jobs_pipeline, "fetch_listings", fail_fetch)
        stub_delivery(monkeypatch)
        runtime = make_runtime(tmp_path)
        app = make_app(tmp_path, SSF_SOURCE)

        code = run_pipeline(app, runtime, dry_run=True)

        assert code == 0
        assert SENT_MESSAGES == []
        assert FAKE_NOTES.saved == {}
        assert not Path(runtime.state_db_path).exists() or load_jobs_index(runtime.state_db_path, "example") == {}

    def test_force_reprocesses(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """--force after a completed run rescans; unchanged postings stay undelivered."""
        runtime = make_runtime(tmp_path)
        app = make_app(tmp_path, SSF_SOURCE)
        posting = p("S1", "example", description="same", title="Role")
        stub_delivery(monkeypatch)
        stub_collection(monkeypatch, {"example": [posting]})
        FAKE_SCORES.clear()
        FAKE_SCORES.extend([-1.0])

        assert run_pipeline(app, runtime) == 0
        # Second ordinary run: the completed run is skipped entirely.
        FAKE_SCORES.clear()
        assert run_pipeline(app, runtime) == 0
        assert len(SENT_MESSAGES) == 1
        # --force reprocesses: posting is unchanged now, so a no-results digest ships.
        assert run_pipeline(app, runtime, force=True) == 0
        assert len(SENT_MESSAGES) == 2
        assert "Role" in SENT_MESSAGES[0][1]
        assert "Role" not in SENT_MESSAGES[1][1]


class TestSectionQueries:
    """Prompt-only sections must never be positive reranker queries."""

    def test_preferences_and_exclusions_not_in_queries(self, tmp_path: Path) -> None:
        """Only CV + goals are queries; preferences/exclusions are prompt-only."""
        from matomeru.config import ProfileSection
        from matomeru.jobs.pipeline import _build_section_queries

        sections = [
            ProfileSection(name="goals", text="Research in ML."),
            ProfileSection(name="exclusions", text="Not sales."),
            ProfileSection(name="preferences", text="Remote preferred."),
        ]
        queries = _build_section_queries(sections, "CV TEXT")
        assert [q.split("\n\n", 1)[0] for q in queries] == ["CV", "goals"]
        assert "Not sales." not in "".join(queries)
        assert "Remote preferred." not in "".join(queries)

    def test_dry_run_without_exclusions_query(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Dry run still works when the profile has an exclusions section."""
        runtime = make_runtime(tmp_path)
        app = make_app(tmp_path, SSF_SOURCE)
        (tmp_path / "profile.yaml").write_text(
            "goals: |\n  Research.\nexclusions: |\n  No sales.\npreferences: |\n  Remote.\n"
        )
        stub_delivery(monkeypatch)
        stub_collection(monkeypatch, {"example": []})

        code = run_pipeline(app, runtime, dry_run=True)

        assert code == 0
        assert SENT_MESSAGES == []


class TestFitScreening:
    """The LLM screening pass between reranker and summaries."""

    def test_not_fitting_excluded_and_state_advanced(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A verdict=no posting is excluded (log-only), no partial, state advanced."""
        runtime = make_runtime(tmp_path)
        app = make_app(tmp_path, SSF_SOURCE)
        stub_delivery(monkeypatch)
        stub_collection(monkeypatch, {"example": [p("S1", "example", description="x", title="Role")]})
        FAKE_SCORES.clear()
        FAKE_SCORES.extend([-1.0])

        async def fake_screen(agent, profile_text, cv_text, posting):  # type: ignore[no-untyped-def]
            return JobFitDecision(verdict="no", reason="factory role, not ML")

        monkeypatch.setattr(jobs_pipeline, "screen_job", fake_screen)

        code = run_pipeline(app, runtime)

        assert code == 0  # exclusion is not a failure
        assert "Role" not in SENT_MESSAGES[0][1]
        assert "S1" in load_jobs_index(runtime.state_db_path, "example")  # not retried

    def test_screening_failure_conservative_exclusion(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A failed screening call excludes the posting without marking partial."""
        runtime = make_runtime(tmp_path)
        app = make_app(tmp_path, SSF_SOURCE)
        stub_delivery(monkeypatch)
        stub_collection(monkeypatch, {"example": [p("S1", "example", description="x", title="Role")]})
        FAKE_SCORES.clear()
        FAKE_SCORES.extend([-1.0])

        async def failing_screen(agent, profile_text, cv_text, posting):  # type: ignore[no-untyped-def]
            raise RuntimeError("LLM down")

        monkeypatch.setattr(jobs_pipeline, "screen_job", failing_screen)

        code = run_pipeline(app, runtime)

        assert code == 0  # conservative exclusion, run completes
        assert "S1" in load_jobs_index(runtime.state_db_path, "example")
        assert "summary failed" not in SENT_MESSAGES[0][1]

    def test_digest_header_shows_ranked_and_kept(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The count line distinguishes reranked from post-screening kept."""
        runtime = make_runtime(tmp_path)
        app = make_app(tmp_path, SSF_SOURCE)
        stub_delivery(monkeypatch)
        stub_collection(monkeypatch, {"example": [p("S1", "example", description="x", title="Role")]})
        FAKE_SCORES.clear()
        FAKE_SCORES.extend([-1.0])

        run_pipeline(app, runtime)

        body = SENT_MESSAGES[0][1]
        assert "ranked 1" in body
        assert "kept 1 after fit screening (0 borderline)" in body


class TestBorderlineScreening:
    """Borderline verdicts are delivered but flagged."""

    def test_borderline_kept_and_flagged(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        runtime = make_runtime(tmp_path)
        app = make_app(tmp_path, SSF_SOURCE)
        stub_delivery(monkeypatch)
        stub_collection(monkeypatch, {"example": [p("S1", "example", description="x", title="Role")]})
        FAKE_SCORES.clear()
        FAKE_SCORES.extend([-1.0])

        async def fake_screen(agent, profile_text, cv_text, posting):  # type: ignore[no-untyped-def]
            return JobFitDecision(verdict="borderline", reason="seniority ambiguous")

        monkeypatch.setattr(jobs_pipeline, "screen_job", fake_screen)
        code = run_pipeline(app, runtime)
        assert code == 0
        body = SENT_MESSAGES[0][1]
        assert "Role" in body
        assert "Borderline fit" in body
        assert "seniority ambiguous" in body
        assert "kept 1 after fit screening (1 borderline)" in body
