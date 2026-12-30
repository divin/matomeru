"""Tests for the v1.4.0 JSON adapters (ashby, 80k, transnetbw, bitbw).

Network-free: httpx.MockTransport handlers serve synthetic payloads.
Fixtures use a fictional employer ("Example Co") — no real companies.
"""

from __future__ import annotations

import json

import httpx
import pytest

from matomeru.jobs.adapters.ashby import AshbyError, fetch_ashby_listings
from matomeru.jobs.adapters.bitbw import BitBWError, enrich_bitbw_postings, fetch_bitbw_listings
from matomeru.jobs.adapters.eighty_thousand_hours import (
    EightyThousandHoursError,
    fetch_eighty_thousand_hours_listings,
)
from matomeru.jobs.adapters.generic_html import _parse_enbw_listing, fetch_generic_detail
from matomeru.jobs.adapters.transnetbw import TransnetBWError, fetch_transnetbw_listings
from matomeru.jobs.config import JobsSource
from matomeru.jobs.models import JobPosting


def _client(handler) -> httpx.AsyncClient:  # type: ignore[no-untyped-def]
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _source(platform: str, url: str, **kwargs) -> JobsSource:  # type: ignore[no-untyped-def]
    return JobsSource(platform=platform, url=url, **kwargs)


def _run(coro):  # type: ignore[no-untyped-def]
    import asyncio

    return asyncio.run(coro)


# --- Ashby -----------------------------------------------------------------


def _ashby_payload() -> dict:
    return {
        "jobs": [
            {
                "id": "job-1",
                "title": "Research Engineer",
                "department": "Research",
                "team": "ML",
                "location": "Example City",
                "jobUrl": "https://jobs.ashbyhq.com/example-co/job-1",
                "descriptionPlain": "Build models.",
                "isListed": True,
            },
            {
                "id": "job-2",
                "title": "Unlisted Role",
                "jobUrl": "https://jobs.ashbyhq.com/example-co/job-2",
                "descriptionPlain": "hidden",
                "isListed": False,
            },
        ]
    }


def test_ashby_fetch_filters_unlisted() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/posting-api/job-board/example-co"
        return httpx.Response(200, json=_ashby_payload())

    postings = _run(
        fetch_ashby_listings(_source("ashby", "https://jobs.ashbyhq.com/example-co"), client=_client(handler))
    )
    assert [p.id for p in postings] == ["job-1"]
    assert postings[0].title == "Research Engineer"
    assert postings[0].description == "Build models."


def test_ashby_keywords_prefilter() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ashby_payload())

    postings = _run(
        fetch_ashby_listings(
            _source("ashby", "https://jobs.ashbyhq.com/example-co", keywords=["sales"]),
            client=_client(handler),
        )
    )
    assert postings == []


def test_ashby_http_error_is_typed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    with pytest.raises(AshbyError):
        _run(fetch_ashby_listings(_source("ashby", "https://jobs.ashbyhq.com/example-co"), client=_client(handler)))


def test_ashby_bad_payload_is_typed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"not_jobs": []})

    # Missing 'jobs' defaults to empty list, so use a non-JSON body instead.
    def bad_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json")

    with pytest.raises(AshbyError):
        _run(fetch_ashby_listings(_source("ashby", "https://jobs.ashbyhq.com/example-co"), client=_client(bad_handler)))


# --- 80,000 Hours ----------------------------------------------------------


def test_eighty_thousand_hours_fetch() -> None:
    page_html = '<script>algoliaApplicationId:"APPID",algoliaApiKey:"KEY123"</script>'
    hit = {
        "objectID": "h1",
        "title": "AI Researcher",
        "url_external": "https://example.org/job/1",
        "description": "<p>Do research.</p>",
        "card_locations": "['Example City, Germany']",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/":
            return httpx.Response(200, text=page_html)
        assert request.url.host == "appid-dsn.algolia.net"
        assert request.headers["X-Algolia-API-Key"] == "KEY123"
        body = json.loads(request.content)
        assert "query=machine" in body["params"]
        assert "filters=tags_location_80k:Germany" in body["params"]
        return httpx.Response(200, json={"hits": [hit]})

    postings = _run(
        fetch_eighty_thousand_hours_listings(
            _source("eighty-thousand-hours", "https://jobs.80000hours.org/", keywords=["machine"], locale="Germany"),
            client=_client(handler),
        )
    )
    assert len(postings) == 1
    assert postings[0].id == "h1"
    assert postings[0].location == "Example City, Germany"
    assert postings[0].description == "Do research."


def test_eighty_thousand_hours_missing_credentials_is_typed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>no keys here</html>")

    with pytest.raises(EightyThousandHoursError):
        _run(
            fetch_eighty_thousand_hours_listings(
                _source("eighty-thousand-hours", "https://jobs.80000hours.org/"), client=_client(handler)
            )
        )


# --- TransnetBW ------------------------------------------------------------


def test_transnetbw_fetch_joins_textblocks() -> None:
    payload = [
        {
            "dbjob_id": 42,
            "dbjob_title": "Data Scientist (w/m/d)",
            "umantis_stellen_id": "9001",
            "umantis_place_of_work": "Example City",
            "umantis_textblock1": "<p>Intro.</p>",
            "umantis_textblock2": "Body <b>text</b>.",
            "umantis_textblock3": "",
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    postings = _run(
        fetch_transnetbw_listings(_source("transnetbw", "https://example.org/jobs.json"), client=_client(handler))
    )
    assert len(postings) == 1
    assert postings[0].id == "42"
    assert postings[0].url.endswith("/Vacancies/9001/Application/New/1")
    assert "Intro." in postings[0].description
    assert "Body text." in postings[0].description


def test_transnetbw_non_list_payload_is_typed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"jobs": []})

    with pytest.raises(TransnetBWError):
        _run(fetch_transnetbw_listings(_source("transnetbw", "https://example.org/jobs.json"), client=_client(handler)))


# --- BITBW -----------------------------------------------------------------


def _bitbw_search_payload() -> dict:
    return {
        "jobPostings": [
            {
                "id": "abc123",
                "title": "IT Specialist",
                "url": "https://jobs.example.org/jobposting/abc123",
                "address": {"city": "Example City", "country": "de"},
            }
        ]
    }


def test_bitbw_fetch_uses_key_from_listing_config() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".min.js"):
            return httpx.Response(200, text='x.createClient({key:"testkey"})')
        body = json.loads(request.content)
        assert body["key"] == "testkey"
        assert body["customer"] == "landesoberbehoerde-it-baden-wuerttemberg"
        assert body["target"] == "fachkraefte"
        return httpx.Response(200, json=_bitbw_search_payload())

    postings = _run(
        fetch_bitbw_listings(
            _source("bitbw", "https://example.org/jobs-und-karriere/fachkraefte/"), client=_client(handler)
        )
    )
    assert [p.id for p in postings] == ["abc123"]
    assert postings[0].location == "Example City"
    assert postings[0].description == ""  # detail stage fills it


def test_bitbw_enrich_fetches_raw_page() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/raw")
        return httpx.Response(200, text="<html><main><p>Full description here.</p></main></html>")

    posting = JobPosting(id="abc123", title="IT Specialist", source="bitbw:example.org")
    posting = posting.model_copy(update={"url": "https://jobs.example.org/jobposting/abc123"})
    enriched = _run(
        enrich_bitbw_postings(_source("bitbw", "https://example.org/fachkraefte/"), [posting], client=_client(handler))
    )
    assert "Full description here." in enriched[0].description


def test_bitbw_missing_key_is_typed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="no key in this file")

    with pytest.raises(BitBWError):
        _run(fetch_bitbw_listings(_source("bitbw", "https://example.org/fachkraefte/"), client=_client(handler)))


# --- EnBW (generic-html) ---------------------------------------------------


def test_enbw_listing_parses_embedded_jobs() -> None:
    jobs = [
        {"jobId": "111", "title": "Engineer", "location": "Example City, Germany", "descriptionTeaser": "Short."},
        {"jobId": "222", "title": "Analyst", "location": "Remote", "descriptionTeaser": ""},
    ]
    html = '<div data-x>...</div>"eagerLoadRefineSearch":{"status":200,"data":{"jobs":' + json.dumps(jobs) + "}}"
    postings = _parse_enbw_listing(
        html, _source("generic-html", "https://careers.example.org/de/de/search-results?from=0&s=1", parser="enbw")
    )
    assert [p.id for p in postings] == ["111", "222"]
    assert postings[0].url == "https://careers.example.org/de/de/job/111"


def test_enbw_listing_without_jobs_raises() -> None:
    with pytest.raises(Exception, match="no embedded jobs"):
        _parse_enbw_listing(
            "<html>nothing</html>", _source("generic-html", "https://careers.example.org/x", parser="enbw")
        )


def test_enbw_detail_prefers_ml_description() -> None:
    detail_html = (
        '<script>{"ml_Description":"Full <b>description</b> text.","ml_job_overview":{"summary":"short"}}</script>'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=detail_html)

    source = _source("generic-html", "https://careers.example.org/de/de/search-results", parser="enbw")
    posting = JobPosting(id="111", title="Engineer", source="enbw", url="https://careers.example.org/de/de/job/111")
    enriched = _run(fetch_generic_detail(source, posting, client=_client(handler)))
    assert enriched.description == "Full <b>description</b> text."
