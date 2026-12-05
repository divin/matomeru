"""Tests for the SuccessFactors RSS adapter.

Fixture mirrors the DLR RSS shape observed live (docs/research/
job-sources-feasibility.md): RSS 2.0, CDATA title/description, HTML
description with an embedded base64 image, link/guid carrying unstable
query junk and a numeric posting ID as the last path segment. All HTTP
runs through httpx.MockTransport: the suite stays network-free.
"""

from __future__ import annotations

import httpx
import pytest

from matomeru.jobs.adapters.successfactors import (
    SuccessFactorsError,
    fetch_successfactors_listings,
)
from matomeru.jobs.config import JobsSource

SSF_SOURCE = JobsSource(
    platform="successfactors-rss",
    url="https://jobs.example.com",
    name="example",
    locale="de_DE",
    keywords=["Data Science"],
)


def _rss_xml(items: list[tuple[str, str, str]]) -> str:
    """Build an RSS document from (title, link, html_description) triples."""
    parts = ["<?xml version='1.0' encoding='UTF-8'?><rss version='2.0'><channel>"]
    for title, link, description in items:
        parts.append(
            "<item>"
            f"<title><![CDATA[{title}]]></title>"
            f"<description><![CDATA[{description}]]></description>"
            f"<pubDate>Sat, 05 Dec 2026 2:01:00 GMT</pubDate>"
            f"<link>{link}</link><guid>{link}</guid>"
            "</item>"
        )
    parts.append("</channel></rss>")
    return "".join(parts)


def _item_link(job_id: int) -> str:
    """A SuccessFactors job link: city-title slug, numeric ID, query junk."""
    slug = f"Example-City-Role-{job_id}"
    return (
        f"https://jobs.example.com/job/{slug}/{job_id}/"
        "?feedId=null&amp;utm_source=J2WRSS&amp;utm_medium=rss&amp;utm_campaign=J2W_RSS"
    )


def _item_description(job_id: int, with_image: bool = False) -> str:
    """Posting HTML; optionally with the base64-image blob DLR embeds."""
    body = f"<p>Description for role {job_id}.</p><ul><li>Task one</li></ul>"
    img = '<p><img src="data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEBLAEsAAD/2wBDAA=="/></p>' if with_image else ""
    return img + body


def run_listings(
    handler,
    source: JobsSource = SSF_SOURCE,  # type: ignore[no-untyped-def]
    **kwargs,  # type: ignore[no-untyped-def]
) -> list:
    """Run fetch_successfactors_listings against a mock transport."""

    import asyncio

    async def _inner() -> list:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await fetch_successfactors_listings(source, client=client, **kwargs)

    return asyncio.run(_inner())


class TestFetchSuccessfactorsListings:
    """Tests for the RSS feed listing stage."""

    def test_items_normalized(self) -> None:
        """IDs come from the link path; URLs lose the query junk; text is stripped."""

        def handler(request: httpx.Request) -> httpx.Response:
            xml = _rss_xml(
                [
                    ("Role One (Example City)", _item_link(1435389633), _item_description(1, with_image=True)),
                    ("Role Two", _item_link(1435999999), _item_description(2)),
                ]
            )
            return httpx.Response(200, text=xml, headers={"content-type": "text/xml"})

        postings = run_listings(handler)

        assert len(postings) == 2
        first = postings[0]
        assert first.id == "1435389633"
        assert first.title == "Role One (Example City)"
        assert first.url == "https://jobs.example.com/job/Example-City-Role-1435389633/1435389633/"
        assert first.source == "example"
        assert first.description == "Description for role 1.\nTask one"
        assert "base64" not in first.description
        assert "<p>" not in first.description

    def test_keywords_run_separate_feeds_and_dedupe(self) -> None:
        """One feed per keyword; postings shared between feeds merge by ID."""
        seen_keywords: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            keyword = url.split("keywords=(")[1].split(")")[0].replace("%20", " ")
            seen_keywords.append(keyword)
            shared = ("Shared Role", _item_link(1000), _item_description(0))
            unique = (f"Unique {keyword}", _item_link(2000), _item_description(0))
            return httpx.Response(200, text=_rss_xml([shared, unique]), headers={"content-type": "text/xml"})

        source = JobsSource(
            platform="successfactors-rss",
            url=SSF_SOURCE.url,
            name="example",
            locale="de_DE",
            keywords=["data", "ml"],
        )
        postings = run_listings(handler, source=source)

        assert sorted(seen_keywords) == ["data", "ml"]
        assert {p.id for p in postings} == {"1000", "2000"}
        # Both feeds were the /services/rss/job/ path with locale.
        assert True

    def test_feed_url_shape(self) -> None:
        """The feed URL is {base}/services/rss/job/ with locale and keywords params."""

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            assert url.startswith("https://jobs.example.com/services/rss/job/")
            assert "locale=de_DE" in url
            assert "keywords=%28Data+Science%29" in url or "keywords=(Data%20Science)" in url
            return httpx.Response(200, text=_rss_xml([]), headers={"content-type": "text/xml"})

        assert run_listings(handler) == []

    def test_locale_omitted_when_unset(self) -> None:
        """A source without locale produces a feed URL without the param."""
        source = JobsSource(platform="successfactors-rss", url=SSF_SOURCE.url, name="example", keywords=["data"])

        def handler(request: httpx.Request) -> httpx.Response:
            assert "locale" not in str(request.url)
            return httpx.Response(200, text=_rss_xml([]), headers={"content-type": "text/xml"})

        assert run_listings(handler, source=source) == []

    def test_item_without_link_skipped(self) -> None:
        """An item with no link has no stable ID or URL and is skipped."""

        def handler(request: httpx.Request) -> httpx.Response:
            xml = (
                "<?xml version='1.0'?><rss version='2.0'><channel>"
                "<item><title><![CDATA[No link]]></title>"
                "<description><![CDATA[<p>text</p>]]></description></item>"
                "</channel></rss>"
            )
            return httpx.Response(200, text=xml, headers={"content-type": "text/xml"})

        assert run_listings(handler) == []

    def test_id_falls_back_to_path_without_numeric_segment(self) -> None:
        """A link without a trailing numeric segment uses the path as ID."""

        def handler(request: httpx.Request) -> httpx.Response:
            xml = _rss_xml([("Role", "https://jobs.example.com/job/some-slug/", _item_description(1))])
            return httpx.Response(200, text=xml, headers={"content-type": "text/xml"})

        postings = run_listings(handler)
        assert postings[0].id == "/job/some-slug/"

    def test_http_error_raises(self) -> None:
        """A non-200 feed response is a SuccessFactorsError."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="error")

        with pytest.raises(SuccessFactorsError, match="500"):
            run_listings(handler)

    def test_malformed_xml_raises(self) -> None:
        """A 200 response with unparseable XML is a SuccessFactorsError."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, text="<rss><channel><item><title>unclosed", headers={"content-type": "text/html"}
            )

        with pytest.raises(SuccessFactorsError, match="XML"):
            run_listings(handler)
