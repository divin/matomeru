"""Tests for the Workday adapter: list API pagination and JSON-LD details.

Fixtures mirror the real API shapes observed during the feasibility recon
(docs/research/job-sources-feasibility.md) but use fabricated content —
no real posting text lives in the test suite. All HTTP runs through
httpx.MockTransport with sync handlers: the suite stays network-free.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable

import httpx
import pytest

from matomeru.jobs.adapters.workday import (
    WorkdayError,
    enrich_workday_postings,
    fetch_workday_detail,
    fetch_workday_listings,
    html_to_text,
)
from matomeru.jobs.config import JobsSource
from matomeru.jobs.models import JobPosting

WORKDAY_SOURCE = JobsSource(platform="workday", url="https://acme.wd3.myworkdayjobs.com/en-US/ACME", name="acme")


def _list_response(total: int, offset: int, limit: int) -> dict:
    """Build a Workday /jobs list API response page."""
    postings = [
        {
            "title": f"Engineer {offset + i}",
            "externalPath": f"/job/Example-City/Engineer-{offset + i}_JR{100000 + offset + i}",
            "locationsText": "Example City, Germany",
            "postedOn": "Posted Today",
            "bulletFields": [f"JR{100000 + offset + i}"],
        }
        for i in range(min(limit, max(0, total - offset)))
    ]
    return {"total": total, "jobPostings": postings}


def _detail_html(req_id: str, title: str, location: str, description: str) -> str:
    """Build a Workday detail page with the JSON-LD JobPosting block."""
    jsonld = {
        "@type": "JobPosting",
        "title": title,
        "identifier": {"@type": "PropertyValue", "name": title, "value": req_id},
        "datePosted": "2026-12-01",
        "employmentType": "FULL_TIME",
        "description": description,
        "jobLocation": {
            "@type": "Place",
            "address": {"@type": "PostalAddress", "addressLocality": location, "addressCountry": "Germany"},
        },
        "hiringOrganization": {"name": "ACME", "@type": "Organization"},
    }
    return (
        "<html><head><script>var x = 1;</script>"
        f'<script type="application/ld+json">{json.dumps(jsonld)}</script>'
        "</head><body><div>app shell</div></body></html>"
    )


def _mock_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
    """AsyncClient wired to a MockTransport handler."""
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _request_body(request: httpx.Request) -> dict:
    """Parse a MockTransport request's JSON body."""
    return json.loads(request.content)


def run_listings(
    handler: Callable[[httpx.Request], httpx.Response],
    source: JobsSource = WORKDAY_SOURCE,
    **kwargs,  # type: ignore[no-untyped-def]
) -> list[JobPosting]:
    """Run fetch_workday_listings against a mock transport (sync helper)."""

    async def _inner() -> list[JobPosting]:
        async with _mock_client(handler) as client:
            return await fetch_workday_listings(source, client=client, **kwargs)

    return asyncio.run(_inner())


def run_detail(
    handler: Callable[[httpx.Request], httpx.Response],
    posting: JobPosting,
    **kwargs,  # type: ignore[no-untyped-def]
) -> JobPosting:
    """Run fetch_workday_detail against a mock transport (sync helper)."""

    async def _inner() -> JobPosting:
        async with _mock_client(handler) as client:
            return await fetch_workday_detail(WORKDAY_SOURCE, posting, client=client, **kwargs)

    return asyncio.run(_inner())


def run_enrich(
    handler: Callable[[httpx.Request], httpx.Response],
    postings: list[JobPosting],
    **kwargs,  # type: ignore[no-untyped-def]
) -> list[JobPosting]:
    """Run enrich_workday_postings against a mock transport (sync helper)."""

    async def _inner() -> list[JobPosting]:
        async with _mock_client(handler) as client:
            return await enrich_workday_postings(WORKDAY_SOURCE, postings, client=client, **kwargs)

    return asyncio.run(_inner())


class TestFetchWorkdayListings:
    """Tests for the list stage."""

    def test_pagination(self) -> None:
        """All pages are fetched until the total is reached."""
        seen_offsets: list[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = _request_body(request)
            seen_offsets.append(body["offset"])
            return httpx.Response(200, json=_list_response(25, body["offset"], body["limit"]))

        postings = run_listings(handler)

        assert seen_offsets == [0, 20]
        assert len(postings) == 25
        assert postings[0].id == "JR100000"
        assert postings[0].title == "Engineer 0"
        assert postings[0].location == "Example City, Germany"
        assert postings[0].source == "acme"
        assert postings[0].url == "https://acme.wd3.myworkdayjobs.com/en-US/ACME/details/Engineer-0_JR100000"

    def test_detail_url_uses_canonical_details_shape(self) -> None:
        """Detail URLs use /{locale}/{site}/details/{slug}, not the raw externalPath."""

        def handler(request: httpx.Request) -> httpx.Response:
            body = _request_body(request)
            return httpx.Response(200, json=_list_response(1, body["offset"], body["limit"]))

        postings = run_listings(handler)
        assert postings[0].url == "https://acme.wd3.myworkdayjobs.com/en-US/ACME/details/Engineer-0_JR100000"

    def test_exact_page_boundary(self) -> None:
        """A total that is an exact multiple of the page size stops cleanly."""

        def handler(request: httpx.Request) -> httpx.Response:
            body = _request_body(request)
            return httpx.Response(200, json=_list_response(20, body["offset"], body["limit"]))

        assert len(run_listings(handler)) == 20

    def test_keywords_run_separate_searches_and_dedupe(self) -> None:
        """One server-side search per keyword; duplicate IDs are merged."""
        searches: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = _request_body(request)
            searches.append(body["searchText"])
            keyword = body["searchText"]
            shared = {
                "title": "Shared Role",
                "externalPath": "/job/Example-City/Shared-Role_JR100000",
                "locationsText": "Example City",
                "postedOn": "Posted Today",
                "bulletFields": ["JR100000"],
            }
            unique = {
                "title": f"Unique {keyword}",
                "externalPath": f"/job/Example-City/Unique-{keyword}_JR200000",
                "locationsText": "Example City",
                "postedOn": "Posted Today",
                "bulletFields": ["JR200000"],
            }
            return httpx.Response(200, json={"total": 2, "jobPostings": [shared, unique]})

        source = JobsSource(
            platform="workday", url=WORKDAY_SOURCE.url, name="acme", keywords=["data", "infrastructure"]
        )
        postings = run_listings(handler, source=source)

        assert sorted(searches) == ["data", "infrastructure"]
        assert len(postings) == 2
        assert {p.id for p in postings} == {"JR100000", "JR200000"}

    def test_non_workday_url_raises(self) -> None:
        """A source URL that is not a Workday careers site is a WorkdayError."""
        source = JobsSource(platform="workday", url="https://example.com/careers")

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={})

        with pytest.raises(WorkdayError, match="Workday"):
            run_listings(handler, source=source)

    def test_http_error_raises(self) -> None:
        """A non-200 response (e.g. Workday's bot-block 406) is a WorkdayError."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(406, json={"errorCode": "HTTP_406"})

        with pytest.raises(WorkdayError, match="406"):
            run_listings(handler)

    def test_malformed_response_raises(self) -> None:
        """A 200 response without total/jobPostings is a WorkdayError."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"unexpected": True})

        with pytest.raises(WorkdayError, match="jobPostings"):
            run_listings(handler)

    def test_pagination_does_not_terminate_raises(self) -> None:
        """A server reporting more results than max_pages allows fails loudly."""

        def handler(request: httpx.Request) -> httpx.Response:
            body = _request_body(request)
            return httpx.Response(200, json=_list_response(10**6, body["offset"], body["limit"]))

        with pytest.raises(WorkdayError, match="max_pages"):
            run_listings(handler, page_size=20, max_pages=2)

    def test_sends_browser_user_agent(self) -> None:
        """Workday blocks crawler UAs; the client must send a browser UA."""
        seen_headers: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_headers.append(request.headers.get("user-agent", ""))
            return httpx.Response(200, json=_list_response(0, 0, 20))

        run_listings(handler)

        assert len(seen_headers) == 1
        assert "Mozilla" in seen_headers[0]


class TestFetchWorkdayDetail:
    """Tests for the detail stage (JSON-LD extraction)."""

    def test_detail_enriches_posting(self) -> None:
        """Description, location, title, and id come from the JSON-LD JobPosting."""
        base_posting = JobPosting(
            id="JR100000",
            title="Engineer",
            location="Old location",
            url="https://acme.wd3.myworkdayjobs.com/job/Example-City/Engineer_JR100000",
            source="acme",
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                text=_detail_html(
                    "JR100000",
                    "Engineer, Knowledge &amp; Data",
                    "Example City",
                    "<p>About us &amp; more.</p><p>Second paragraph.</p>",
                ),
            )

        enriched = run_detail(handler, base_posting)
        assert enriched.id == "JR100000"
        assert enriched.title == "Engineer, Knowledge & Data"
        assert enriched.location == "Example City, Germany"
        assert "About us & more." in enriched.description
        assert "Second paragraph." in enriched.description
        assert "<p>" not in enriched.description

    def test_detail_without_jsonld_raises(self) -> None:
        """A detail page without a JobPosting JSON-LD block is a WorkdayError."""
        base_posting = JobPosting(
            id="JR1", title="T", source="acme", url="https://acme.wd3.myworkdayjobs.com/job/X_JR1"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="<html><body>no jsonld here</body></html>")

        with pytest.raises(WorkdayError, match="JobPosting"):
            run_detail(handler, base_posting)

    def test_detail_http_error_raises(self) -> None:
        """A failing detail fetch is a WorkdayError (fail-early, 8e isolates)."""
        base_posting = JobPosting(
            id="JR1", title="T", source="acme", url="https://acme.wd3.myworkdayjobs.com/job/X_JR1"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="error")

        with pytest.raises(WorkdayError, match="500"):
            run_detail(handler, base_posting)


class TestEnrichWorkdayPostings:
    """Tests for enriching a batch of postings with their details."""

    def test_batch_enrichment(self) -> None:
        """Every posting gets its detail fetched; postings keep their identity."""
        postings = [
            JobPosting(
                id=f"JR{100000 + i}",
                title=f"Role {i}",
                source="acme",
                url=f"https://acme.wd3.myworkdayjobs.com/job/Role-{i}_JR{100000 + i}",
            )
            for i in range(3)
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            req_id = url.rsplit("_", 1)[1]
            return httpx.Response(
                200, text=_detail_html(req_id, f"Role {req_id}", "Example City", f"<p>Description {req_id}</p>")
            )

        enriched = run_enrich(handler, postings)
        assert len(enriched) == 3
        assert all(p.description.startswith("Description JR") for p in enriched)
        assert [p.id for p in enriched] == [p.id for p in postings]


class TestHtmlToText:
    """Tests for the HTML-to-text stripping used on JSON-LD descriptions."""

    def test_strips_tags_and_unescapes_entities(self) -> None:
        """Tags are removed, entities resolved, paragraphs become newlines."""
        text = html_to_text("<p>Hello &amp; welcome.</p>\n<p>Second &lt;line&gt;</p><script>evil()</script>")
        assert text == "Hello & welcome.\nSecond <line>"

    def test_empty_input(self) -> None:
        """Empty input yields empty output."""
        assert html_to_text("") == ""
