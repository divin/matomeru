"""Jobs pipeline orchestration: collect → dedup → blocklist → funnel → LLM → deliver.

Phase 8e. Differences from the Reddit/arXiv pipelines, by design:

- No rolling window: every run scans each source's current catalog; the
  digest contains postings that are NEW (job ID not in state) or CHANGED
  (description hash differs). Unchanged postings refresh ``last_seen``
  and are excluded.
- Selection is deterministic: blocklist → reranker threshold (with
  location tier penalties) → LLM slot-filling only.
- State advances only for postings whose processing finished; a posting
  that failed mid-pipeline is retried on the next run.
- Per-source isolation: one failing source marks the run partial, the
  others still deliver, exit non-zero.

Detail-based platforms (workday, esa, bwi) only enrich NEW postings;
their stored postings are treated as unchanged without re-fetching (a
daily full-catalog re-check would mean fetching every detail page every
run). Feed-based platforms (successfactors-rss, tuebingen, hida) carry
full descriptions and get proper new/changed classification.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

from matomeru.config import AppConfig, RuntimeConfig
from matomeru.jobs.adapters import enrich_postings, fetch_listings, needs_detail_fetch
from matomeru.jobs.adapters.ashby import AshbyError
from matomeru.jobs.adapters.bitbw import BitBWError
from matomeru.jobs.adapters.eighty_thousand_hours import EightyThousandHoursError
from matomeru.jobs.adapters.generic_html import GenericHtmlError
from matomeru.jobs.adapters.successfactors import SuccessFactorsError
from matomeru.jobs.adapters.transnetbw import TransnetBWError
from matomeru.jobs.adapters.workday import WorkdayError
from matomeru.jobs.config import JobsSource, source_label
from matomeru.jobs.digest import JobsDigestItem, render_jobs_digest, render_jobs_digest_html
from matomeru.jobs.funnel import apply_jobs_blocklist, funnel_jobs_postings
from matomeru.jobs.models import JobPosting
from matomeru.jobs.profile import load_cv_markdown, load_jobs_profile
from matomeru.jobs.state import JobsStateRow, description_hash, load_jobs_index, upsert_jobs
from matomeru.llm import Agent, JobSummary, make_agent, screen_job, summarize_job
from matomeru.mail import MailError, build_digest_message, digest_subject, send_mail
from matomeru.notes import NotesClientError, NotesMcpClient, build_note_path
from matomeru.reranker_client import RerankerClient, RerankerClientError
from matomeru.state import begin_run, complete_run, fail_run, mark_delivery, record_rerank_scores
from matomeru.window import compute_run_window

if TYPE_CHECKING:
    from matomeru.llm import JobFitDecision

logger = logging.getLogger(__name__)

JOBS_RUN_SOURCE = "jobs"

# Profile sections that inform the LLM prompt but never serve as positive
# reranker queries (see _build_section_queries).
_PROMPT_ONLY_SECTIONS = frozenset({"preferences", "exclusions"})


@dataclass
class _SourceResult:
    """Per-source collection outcome."""

    label: str
    collected: int = 0
    new_changed: list[JobPosting] = field(default_factory=list)
    unchanged: list[JobPosting] = field(default_factory=list)
    error: str | None = None


@dataclass
class _Delivery:
    """Delivery flags for one run."""

    email_sent: bool = False
    note_saved: bool = False


def _platform_error_message(label: str, error: Exception) -> str:
    """Human-readable per-source error line for the digest."""
    if isinstance(
        error,
        (
            WorkdayError,
            SuccessFactorsError,
            GenericHtmlError,
            AshbyError,
            EightyThousandHoursError,
            TransnetBWError,
            BitBWError,
        ),
    ):
        return f"{label}: {error}"
    return f"{label}: collection failed ({type(error).__name__})"


def _classify(
    source: JobsSource,
    postings: list[JobPosting],
    index: dict[str, JobsStateRow],
) -> tuple[list[JobPosting], list[JobPosting]]:
    """Split collected postings into new-or-changed vs unchanged.

    For detail-based platforms the description arrives only after a
    per-posting fetch, so classification happens against the stored
    hash AFTER enrichment; unchanged detection for known IDs is skipped
    there (they are treated as unchanged without a fetch). Feed-based
    platforms carry descriptions and get full hash comparison.
    """
    new_changed: list[JobPosting] = []
    unchanged: list[JobPosting] = []
    for posting in postings:
        stored = index.get(posting.id)
        if stored is None:
            new_changed.append(posting)
        elif needs_detail_fetch(source):
            unchanged.append(posting)  # no re-check: see module docstring
        elif description_hash(posting) != stored.description_hash:
            new_changed.append(posting)
        else:
            unchanged.append(posting)
    return new_changed, unchanged


def _build_section_queries(profile_sections, cv_text: str) -> list[str]:
    """Reranker queries: flattened CV first, then content sections only.

    ``preferences`` and ``exclusions`` are PROMPT-ONLY sections. Both
    describe wanted/unwanted role properties in prose; as positive
    queries they rank postings that merely resemble that prose — the
    2026-12-05 smoke run showed HR/manager postings winning via
    ``exclusions`` and a logistics role winning via ``preferences``
    (location similarity, which the deterministic location tiers already
    cover). Geography stays with the tier penalties; these sections keep
    informing the LLM prompt.
    """
    queries = [f"CV\n\n{cv_text}"]
    queries.extend(f"{s.name}\n\n{s.text}" for s in profile_sections if s.name not in _PROMPT_ONLY_SECTIONS)
    return queries


async def run_jobs_pipeline(
    app: AppConfig, runtime: RuntimeConfig, *, force: bool = False, dry_run: bool = False
) -> int:
    """Run the jobs pipeline end to end; returns the process exit code."""
    if not app.jobs_sources:
        logger.info("No jobs sources configured; nothing to do.")
        return 0

    # Load profiles before anything else: a ConfigError here is a hard
    # configuration failure even in dry-run.
    profile_sections = load_jobs_profile(app.jobs_profile_path)
    cv_text = load_cv_markdown(app.jobs_cv_path)
    jobs_profile_text = "\n\n".join(f"{s.name}: {s.text}" for s in profile_sections)

    window = compute_run_window(runtime.tz_iana)
    report_date_str = window.report_date.isoformat()
    section_queries = _build_section_queries(profile_sections, cv_text)

    if dry_run:
        logger.info(
            "Jobs dry run for %s: %d source(s): %s; %d reranker query section(s); "
            "blocklist defaults apply; state untouched, nothing delivered.",
            report_date_str,
            len(app.jobs_sources),
            ", ".join(source_label(s) for s in app.jobs_sources),
            len(section_queries),
        )
        return 0

    if runtime.reranker_url is None:
        logger.error("RERANKER_URL is not configured; jobs have no selection mechanism and fail closed.")
        return 1

    _report_date, action = begin_run(runtime.state_db_path, JOBS_RUN_SOURCE, window, force=force)
    if action == "skipped":
        logger.info("Jobs run for %s already completed; skipping (use --force to rerun).", report_date_str)
        return 0

    delivery = _Delivery()
    errors: list[str] = []
    partial = False

    # --- collection (per-source isolation) -----------------------------------
    source_results: list[_SourceResult] = []
    # make_agent is a single entry point; cast to the jobs output type (see cli.py).
    agent = cast("Agent[None, JobSummary]", make_agent(runtime))
    kept: list[JobsDigestItem] = []
    rerank_rows: list[tuple[str, list]] = []  # (label, ScoredJob rows)

    candidates: list[JobPosting] = []
    upsert_buffer: list[tuple[str, list[JobPosting]]] = []

    for source in app.jobs_sources:
        label = source_label(source)
        result = _SourceResult(label=label)
        source_results.append(result)
        try:
            postings = await fetch_listings(source, timeout=90.0)
            result.collected = len(postings)
            index = load_jobs_index(runtime.state_db_path, label)
            new_changed, unchanged = _classify(source, postings, index)
            if new_changed and needs_detail_fetch(source):
                new_changed = await enrich_postings(source, new_changed, timeout=90.0)
            result.new_changed = new_changed
            result.unchanged = unchanged
        except Exception as e:  # noqa: BLE001 - per-source isolation boundary
            result.error = _platform_error_message(label, e)
            errors.append(result.error)
            partial = True
            continue
        # Unchanged postings refresh last_seen unconditionally.
        if result.unchanged:
            upsert_buffer.append((label, result.unchanged))
        # Blocklist: dropped postings advance state (they must not re-notify).
        block_kept, _hits = apply_jobs_blocklist(result.new_changed, source.blocklist)
        if _hits:
            upsert_buffer.append((label, [p for p in result.new_changed if p not in block_kept]))
        candidates.extend(block_kept)

    # --- funnel (one batch across all sources) -------------------------------
    kept_postings: list[JobPosting] = []
    if candidates:
        reranker = RerankerClient(runtime.reranker_url, token=runtime.reranker_token, timeout=runtime.reranker_timeout)
        try:
            kept_postings, dropped, scored = await funnel_jobs_postings(
                candidates,
                section_queries,
                reranker.rerank_sections_with_argmax,
                min_score=app.reranker_jobs_min_score,
                top_n_per_source=app.reranker_jobs_top_n_per_source,
                location_tiers=app.jobs_location_tiers,
                location_penalty_fallback=app.jobs_location_penalty_fallback,
            )
            by_label: dict[str, list] = {}
            for posting, item in zip(candidates, scored, strict=True):
                by_label.setdefault(posting.source, []).append(item)
            rerank_rows = list(by_label.items())
            # Funnel drops advance state (rank > N or below the floor is a
            # verdict for this catalog snapshot, like a blocklist hit).
            # Use the funnel's own dropped list — do not recompute by
            # value equality, which misclassifies duplicate postings.
            by_dropped: dict[str, list[JobPosting]] = {}
            for posting in dropped:
                by_dropped.setdefault(posting.source, []).append(posting)
            for label, dropped_here in by_dropped.items():
                upsert_buffer.append((label, dropped_here))
        except RerankerClientError as e:
            logger.error("Reranker failed for jobs run %s: %s", report_date_str, e)
            errors.append(f"reranker: {e}")
            fail_run(runtime.state_db_path, JOBS_RUN_SOURCE, report_date_str)
            return 1

    # --- LLM fit screening (sequential; conservative exclusion) ---------------
    # The reranker measures similarity, not eligibility — the smoke runs put
    # lookalike postings (cross-lingual factory roles, location matches) above
    # the floor. The screening call judges actual fit: verdict 'no' OR a
    # failed call excludes the posting (log-only, like arXiv screening; not a
    # partial-run condition). 'fit' and 'borderline' both proceed to
    # summarization (borderline flagged in the digest). Excluded postings
    # advance state: re-screening them tomorrow would produce the same verdict.
    screened: list[tuple[JobPosting, JobFitDecision]] = []
    screened_labels: dict[str, list[JobPosting]] = {}
    for posting in kept_postings:
        try:
            decision = await screen_job(cast("Agent[None, JobFitDecision]", agent), jobs_profile_text, cv_text, posting)
        except Exception as e:
            logger.warning(
                "Job screening failed for %s (%s): %s — conservative exclusion",
                posting.source,
                posting.id,
                e,
            )
            screened_labels.setdefault(posting.source, []).append(posting)
            continue
        if decision.verdict == "no":
            logger.info(
                "jobs screening excluded %s (%s): %s",
                posting.source,
                posting.id,
                decision.reason,
            )
            screened_labels.setdefault(posting.source, []).append(posting)
            continue
        screened.append((posting, decision))
    for label, postings in screened_labels.items():
        upsert_buffer.append((label, postings))

    # --- LLM summaries (sequential, per-item isolation) ----------------------
    for posting, decision in screened:
        try:
            summary = await summarize_job(agent, jobs_profile_text, cv_text, posting)
            kept.append(
                JobsDigestItem(
                    posting=posting,
                    summary=summary.summary,
                    why_relevant=summary.why_relevant,
                    verdict=cast(Literal["fit", "borderline"], decision.verdict),
                    screening_reason=decision.reason,
                )
            )
        except Exception as e:
            logger.warning("Job summary failed for %s (%s): %s", posting.source, posting.id, e)
            errors.append(f"{posting.source}/{posting.id}: summary failed ({type(e).__name__})")
            partial = True
            # Posting NOT upserted: retried next run.
    # Summarized postings advance state (screened + rerank-dropped already did).
    summarized_labels: dict[str, list[JobPosting]] = {}
    for item in kept:
        summarized_labels.setdefault(item.posting.source, []).append(item.posting)
    for label, postings in summarized_labels.items():
        upsert_buffer.append((label, postings))

    # --- render and deliver --------------------------------------------------
    counts = {
        "collected": sum(r.collected for r in source_results),
        "sources": len([r for r in source_results if r.error is None]),
        "candidates": len(candidates),
        "ranked": len(kept_postings),
        "kept": len(kept),
        "borderline": sum(1 for item in kept if item.verdict == "borderline"),
        "top_n_per_source": app.reranker_jobs_top_n_per_source,
        "min_score": app.reranker_jobs_min_score,
    }
    body = render_jobs_digest(window.report_date, kept, counts, errors)
    body_html = render_jobs_digest_html(window.report_date, kept, counts, errors)

    email_state = "failed"
    recipients = [r.strip() for r in runtime.smtp_to.split(",") if r.strip()]
    try:
        message = build_digest_message(
            sender=runtime.smtp_from,
            recipients=recipients,
            subject=digest_subject("Jobs", report_date_str),
            body=body,
            sent_at=window.end_utc,
            html_body=body_html,
        )
        await send_mail(
            runtime.smtp_host,
            runtime.smtp_port,
            runtime.smtp_user or None,
            runtime.smtp_password or None,
            runtime.smtp_from,
            recipients,
            message,
        )
        email_state = "sent"
        delivery.email_sent = True
    except MailError as e:
        logger.error("Jobs digest email failed: %s", e)
        errors.append(f"email delivery failed: {e}")
    mark_delivery(
        runtime.state_db_path,
        JOBS_RUN_SOURCE,
        report_date_str,
        email_sent=(email_state == "sent"),
    )

    notes_state = "skipped"
    if not app.notes_jobs_folder:
        logger.warning("notes jobs_folder not configured; skipping notes delivery")
        delivery.note_saved = True  # disabled destination is not a failure
    else:
        notes_state = "failed"
        try:
            client = NotesMcpClient(runtime.notes_mcp_url, runtime.notes_mcp_token)
            await client.ensure_folder(app.notes_jobs_folder)
            note_path = build_note_path(app.notes_jobs_folder, report_date_str)
            await client.save_note(note_path, body)
            logger.info("saved jobs note %s", note_path)
            notes_state = "saved"
            delivery.note_saved = True
        except NotesClientError as e:
            logger.error("Jobs digest note failed: %s", e)
            errors.append(f"notes delivery failed: {e}")
    mark_delivery(
        runtime.state_db_path,
        JOBS_RUN_SOURCE,
        report_date_str,
        note_saved=(notes_state == "saved"),
    )

    # --- state advance --------------------------------------------------------
    for label, postings in upsert_buffer:
        if postings:
            upsert_jobs(runtime.state_db_path, label, postings, report_date_str)
    for label, items in rerank_rows:
        record_rerank_scores(
            runtime.state_db_path,
            label,
            report_date_str,
            items,
        )

    run_failed = partial or not delivery.email_sent or not delivery.note_saved
    if run_failed:
        fail_run(runtime.state_db_path, JOBS_RUN_SOURCE, report_date_str)
        logger.error("Jobs run %s finished partial: %s", report_date_str, "; ".join(errors))
        return 1
    complete_run(runtime.state_db_path, JOBS_RUN_SOURCE, report_date_str)
    logger.info("Jobs run %s complete: %s", report_date_str, counts)
    return 0
