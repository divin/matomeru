"""Tests for the generic-HTML parsers (ESA, BWI, Tübingen, HIDA).

Fixtures are fabricated but mirror the live markup shapes recorded during
the 2026-12-03 recon. All HTTP runs through httpx.MockTransport.
"""

from __future__ import annotations

import asyncio
from datetime import date

import httpx
import pytest

from matomeru.jobs.adapters.generic_html import (
    GenericHtmlError,
    UnknownParserError,
    _extract_tag_block,
    _parse_esa_date,
    enrich_generic_postings,
    fetch_generic_detail,
    fetch_generic_listings,
)
from matomeru.jobs.config import JobsSource


def run_listings(source: JobsSource, handler, **kwargs):  # type: ignore[no-untyped-def]
    """Run fetch_generic_listings against a mock transport (sync helper)."""

    async def _inner() -> list:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await fetch_generic_listings(source, client=client, **kwargs)

    return asyncio.run(_inner())


def run_detail(source: JobsSource, posting, handler):  # type: ignore[no-untyped-def]
    """Run fetch_generic_detail against a mock transport (sync helper)."""

    async def _inner():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await fetch_generic_detail(source, posting, client=client)

    return asyncio.run(_inner())


# ---------------------------------------------------------------------------
# ESA
# ---------------------------------------------------------------------------

ESA_SOURCE = JobsSource(platform="generic-html", url="https://jobs.esa.int/search/", name="esa", parser="esa")

_ESA_TILE = """
<li class="job-tile job-id-1375226433 job-row-index-1" data-url="/job/Noordwijk-TT-Engineer/1375226433/">
  <div class="job-tile-cell">
    <span class="tiletitle"><a class="jobTitle-link x" href="/job/Noordwijk-TT-Engineer/1375226433/">
      TT&amp;C Engineer</a></span>
    <div class="section-field shifttype">
      <span class="section-label y">Type of Appointment</span>
      <div id="job-1375226433-desktop-section-shifttype-value">4 years</div>
    </div>
    <div class="section-field customfield5">
      <span class="section-label y">Closing Date</span>
      <div id="job-1375226433-desktop-section-customfield5-value">19 December 2026 23:59 CET</div>
    </div>
    <div class="section-field multilocation">
      <span class="section-label y">Workplace</span>
      <div id="job-1375226433-desktop-section-multilocation-value">Noordwijk, NL</div>
    </div>
  </div>
</li>
"""


def _esa_listing_html(tiles: list[str]) -> str:
    """Wrap tiles in a minimal search-result page."""
    return f"<html><ul id='job-tile-list'>{''.join(tiles)}</ul></html>"


class TestEsa:
    """ESA tile parsing and detail extraction."""

    def test_tiles_parsed(self) -> None:
        """Title, ID, location, and closing date come from the tile fields."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=_esa_listing_html([_ESA_TILE]))

        postings = run_listings(ESA_SOURCE, handler)
        assert len(postings) == 1
        p = postings[0]
        assert p.id == "1375226433"
        assert p.title == "TT&C Engineer"
        assert p.location == "Noordwijk, NL"
        assert p.closing_date == date(2026, 12, 19)
        assert p.url == "https://jobs.esa.int/job/Noordwijk-TT-Engineer/1375226433/"
        assert p.source == "esa"

    def test_german_closing_date(self) -> None:
        """German month names parse too."""
        assert _parse_esa_date("19 Dezember 2026") == date(2026, 12, 19)
        assert _parse_esa_date("continuous sourcing") is None

    def test_detail_extracts_jobdescription(self) -> None:
        """The jobdescription block is extracted with nested divs intact."""

        def handler(request: httpx.Request) -> httpx.Response:
            html = (
                "<html><body>"
                '<div class="jobdescription"><p>Outer</p><div class="nested"><p>Nested</p></div></div>'
                '<div class="after-block">must not appear</div>'
                "</body></html>"
            )
            return httpx.Response(200, text=html)

        from matomeru.jobs.models import JobPosting

        posting = JobPosting(id="1375226433", title="TT&C Engineer", source="esa", url=ESA_SOURCE.url)
        enriched = run_detail(ESA_SOURCE, posting, handler)
        assert "Outer" in enriched.description
        assert "Nested" in enriched.description
        assert "must not appear" not in enriched.description


# ---------------------------------------------------------------------------
# BWI
# ---------------------------------------------------------------------------

BWI_SOURCE = JobsSource(
    platform="generic-html", url="https://www.bwi.de/karriere/stellenangebote", name="bwi", parser="bwi"
)


def _bwi_teaser(slug: str, title: str, location: str) -> str:
    """A BWI jobTeaser anchor."""
    return (
        f'<a class="jobTeaserLink" href="/karriere/stellenangebote/job/{slug}">'
        f'<div class="jobTeaserBody"><div class="jobTeaserTitle h">{title}</div>'
        f"<div>{location}</div><div>Division X</div></div></a>"
    )


class TestBwi:
    """BWI teaser parsing and detail extraction."""

    def test_teasers_parsed(self) -> None:
        """Title, location line, and slug-tail numeric ID are extracted."""
        html = (
            "<html><body>"
            + _bwi_teaser(
                "associate-it-project-director-m-w-d-71923", "Associate IT Project Director (m/w/d)", "Bundesweit"
            )
            + _bwi_teaser(
                "application-engineer-etl-dwh-m-w-d-68316", "Application Engineer ETL & DWH (m/w/d)", "München"
            )
            + "</body></html>"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=html)

        postings = run_listings(BWI_SOURCE, handler)
        assert len(postings) == 2
        assert postings[0].id == "71923"
        assert postings[0].title == "Associate IT Project Director (m/w/d)"
        assert postings[0].location == "Bundesweit"
        assert (
            postings[0].url
            == "https://www.bwi.de/karriere/stellenangebote/job/associate-it-project-director-m-w-d-71923"
        )

    def test_detail_extracts_main(self) -> None:
        """The <main> block becomes the description."""

        def handler(request: httpx.Request) -> httpx.Response:
            html = (
                "<html><body><nav>menu junk</nav>"
                "<main><h1>Application Engineer</h1><h2>Aufgaben</h2><ul><li>ETL</li></ul></main>"
                "<footer>footer junk</footer></body></html>"
            )
            return httpx.Response(200, text=html)

        from matomeru.jobs.models import JobPosting

        posting = JobPosting(id="68316", title="T", source="bwi", url=BWI_SOURCE.url)
        enriched = run_detail(BWI_SOURCE, posting, handler)
        assert "Application Engineer" in enriched.description
        assert "menu junk" not in enriched.description
        assert "footer junk" not in enriched.description


# ---------------------------------------------------------------------------
# Tübingen
# ---------------------------------------------------------------------------

TUE_SOURCE = JobsSource(
    platform="generic-html",
    url="https://uni-tuebingen.de/en/open-positions/",
    name="tuebingen",
    parser="tuebingen",
)

_TUE_HTML = """
<html><body>
<h6><a href="#704482panel-0-pc">Postdoc Position A (E13 TV-L, 100%)</a></h6>
<div class="collapse" id="704482panel-0-pc"><div class="ut-panel__body">
<h2>Postdoc Position A (E13 TV-L, 100%)</h2>
<p>Your tasks: ML for scientific data.</p>
</div></div>
<h6><a href="#704482panel-1-pc">HPC Systems Engineer – ML Infrastructure (m/f/d)</a></h6>
<div class="collapse" id="704482panel-1-pc"><div class="ut-panel__body">
<h2>HPC Systems Engineer</h2>
<p>Your tasks: GPU cluster operations.</p>
</div></div>
</body></html>
"""


class TestTuebingen:
    """Tübingen panel parsing."""

    def test_panels_parsed(self) -> None:
        """Each panel yields a posting with full body text as description."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=_TUE_HTML)

        postings = run_listings(TUE_SOURCE, handler)
        assert len(postings) == 2
        by_id = {p.id: p for p in postings}
        p0 = by_id["704482panel-0-pc"]
        assert p0.title == "Postdoc Position A (E13 TV-L, 100%)"
        assert p0.location == "Tübingen"
        assert "ML for scientific data" in p0.description
        assert p0.description != by_id["704482panel-1-pc"].description


# ---------------------------------------------------------------------------
# HIDA
# ---------------------------------------------------------------------------

HIDA_SOURCE = JobsSource(
    platform="generic-html",
    url="https://www.helmholtz-hida.de/jobboerse/data-science-jobboerse/",
    name="hida",
    parser="hida",
)


def _hida_entry(
    title: str, center: str, location: str, href: str, category: str = "Scientific / postdoctoral posts"
) -> str:
    """A HIDA entry anchor: category, title, center, location as child chunks."""
    return f'<a href="{href}"><span>{category}:</span><b>{title}</b><div>{center}</div><div>{location}</div></a>'


def _hida_page(entries: list[str], next_pages: list[int] | tuple[int, ...] = ()) -> str:
    """A HIDA listing page with optional pagination links."""
    links = "".join(
        f'<a href="/jobboerse/data-science-jobboerse/?tx_dreipchelmholtzjobs_job%5BcurrentPage%5D={n}">n</a>'
        for n in next_pages
    )
    return f"<html><body>{''.join(entries)}{links}</body></html>"


class TestHida:
    """HIDA entry parsing and pagination."""

    def test_entries_parsed(self) -> None:
        """Category/title/center/location split; location is the trailing chunk."""
        html = _hida_page(
            [
                _hida_entry("Postdoc Neural Mechanisms", "DZNE", "Magdeburg", "https://jobs.dzne.de/en/p/x/101700"),
                _hida_entry(
                    "PhD Student Flow", "HZDR", "Dresden", "https://www.hzdr.de/job2320", category="PHD Thesis"
                ),
            ]
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=html)

        postings = run_listings(HIDA_SOURCE, handler)
        assert len(postings) == 2
        assert postings[0].id == "https://jobs.dzne.de/en/p/x/101700"
        assert postings[0].location == "Magdeburg"
        assert "Postdoc Neural Mechanisms" in postings[0].description
        assert postings[1].location == "Dresden"

    def test_internal_links_and_nav_skipped(self) -> None:
        """Internal helmholtz-hida.de links and non-category anchors are ignored."""
        html = (
            "<html><body>"
            '<a href="/jobboerse/data-science-jobboerse/">Jobbörse</a>'
            '<a href="https://www.helmholtz-hida.de/en/">HIDA</a>'
            '<a href="https://example.com/about"><span>About:</span><b>us</b></a>'
            + _hida_entry("Postdoc X", "DESY", "Hamburg", "https://desy.de/karriere/329511")
            + "</body></html>"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=html)

        postings = run_listings(HIDA_SOURCE, handler)
        assert len(postings) == 1
        assert postings[0].id == "https://desy.de/karriere/329511"

    def test_pagination_followed(self) -> None:
        """Pagination hrefs from page 1 are fetched and merged."""
        page1 = _hida_page([_hida_entry("Postdoc A", "DESY", "Hamburg", "https://desy.de/a")], next_pages=[2, 3])
        page2 = _hida_page([_hida_entry("Postdoc B", "FZJ", "Jülich", "https://fz-juelich.de/b")], next_pages=[3])
        page3 = _hida_page([_hida_entry("Postdoc C", "MDC", "Berlin", "https://mdc-berlin.de/c")])

        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            seen.append(url)
            if "currentPage%5D=2" in url:
                return httpx.Response(200, text=page2)
            if "currentPage%5D=3" in url:
                return httpx.Response(200, text=page3)
            return httpx.Response(200, text=page1)

        postings = run_listings(HIDA_SOURCE, handler)
        assert len(postings) == 3
        assert len(seen) == 3

    def test_max_pages_guard(self) -> None:
        """Pagination beyond max_pages is truncated, not fatal."""
        page1 = _hida_page(
            [_hida_entry("Postdoc A", "DESY", "Hamburg", "https://desy.de/a")],
            next_pages=list(range(2, 12)),
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=page1)

        postings = run_listings(HIDA_SOURCE, handler, max_pages=3)
        assert len(postings) == 1


# ---------------------------------------------------------------------------
# Shared behavior
# ---------------------------------------------------------------------------


class TestGenericShared:
    """Shared adapter behavior."""

    def test_unknown_parser_rejected(self) -> None:
        """A parser name with no implementation is a clear error."""
        source = JobsSource(platform="generic-html", url="https://x.example.com", parser="nope")
        with pytest.raises(UnknownParserError, match="nope"):
            run_listings(source, lambda r: httpx.Response(200, text=""))

    def test_detail_stage_requires_parser_with_details(self) -> None:
        """Enrichment is a no-op for parsers that carry full listing text."""

        async def _inner():
            from matomeru.jobs.models import JobPosting

            async with httpx.AsyncClient(
                transport=httpx.MockTransport(lambda r: httpx.Response(200, text=""))
            ) as client:
                return await enrich_generic_postings(
                    TUE_SOURCE,
                    [JobPosting(id="x", title="t", source="tuebingen", url=TUE_SOURCE.url)],
                    client=client,
                )

        postings = asyncio.run(_inner())
        assert postings[0].description == ""

    def test_http_error_raises(self) -> None:
        """A non-200 listing response is a GenericHtmlError."""
        with pytest.raises(GenericHtmlError, match="500"):
            run_listings(ESA_SOURCE, lambda r: httpx.Response(500, text="err"))

    def test_extract_tag_block_balances_nested_tags(self) -> None:
        """Nested same-tag elements do not end the block early."""
        html = '<div class="outer"><div class="inner">x</div>after-inner</div>after-outer'
        block = _extract_tag_block(html, "div", "outer")
        assert block is not None
        assert "after-inner" in block
        assert "after-outer" not in block

    def test_extract_tag_block_missing(self) -> None:
        """No matching block returns None."""
        assert _extract_tag_block("<p>nothing</p>", "main") is None


# ---------------------------------------------------------------------------
# Cyber Valley
# ---------------------------------------------------------------------------

CV_SOURCE = JobsSource(
    platform="generic-html", url="https://cyber-valley.de/de/karriere/", name="cyber-valley", parser="cyber-valley"
)

_CV_LISTING = (
    "<html><body>"
    '<a href="https://cyber-valley.de/de/job/data-scientist/" target="_self">Data Scientist</a>'
    '<a href="https://cyber-valley.de/de/job/ai-research-engineering/">AI Research Engineering</a>'
    '<a href="https://cyber-valley.de/de/job/data-scientist/" target="_self">Data Scientist</a>'
    "</body></html>"
)

_CV_DETAIL = (
    "<html><body><main>nav</main>"
    '<div class="entry-content"><h1>Data Scientist</h1><p>ML research in Tuebingen.</p>'
    '<div class="nested"><p>Second paragraph</p></div></div></body></html>'
)


class TestCyberValley:
    """Cyber Valley listing anchors and 429-tolerant detail fetch."""

    def test_listing_dedupes_by_slug(self) -> None:
        """Duplicate anchors collapse to one posting."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=_CV_LISTING)

        postings = run_listings(CV_SOURCE, handler)
        assert len(postings) == 2
        assert postings[0].id == "data-scientist"
        assert postings[0].title == "Data Scientist"
        assert postings[0].url == "https://cyber-valley.de/de/job/data-scientist/"

    def test_detail_retries_429(self) -> None:
        """A 429 is retried with a backoff and then parsed."""
        from matomeru.jobs.models import JobPosting

        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(429, text="slow down")
            return httpx.Response(200, text=_CV_DETAIL)

        posting = JobPosting(id="data-scientist", title="Data Scientist", source="cyber-valley", url=CV_SOURCE.url)
        enriched = run_detail(CV_SOURCE, posting, handler)
        assert calls["n"] == 2
        assert "ML research in Tuebingen." in enriched.description
        assert "nav" not in enriched.description


# ---------------------------------------------------------------------------
# EURAXESS
# ---------------------------------------------------------------------------

EURAXESS_SOURCE = JobsSource(
    platform="generic-html",
    url="https://euraxess.ec.europa.eu/jobs/search?f%5B0%5D=job_country%3A794",
    name="euraxess",
    parser="euraxess",
)


def _euraxess_page(items: list[tuple[str, str, str]]) -> str:
    """(id, title, snippet) rows in the EURAXESS shape."""
    rows = "".join(
        f'<div class="row"><span class="ecl-meta">Posted on: 3 December 2026</span>'
        f'<a href="/jobs/{jid}" class="ecl-link ecl-link--standalone"><span>{title}</span></a>'
        f"<p>{snippet}</p></div>"
        for jid, title, snippet in items
    )
    return f"<html><body>{rows}</body></html>"


class TestEuraxess:
    """EURAXESS rows, snippet descriptions, and page walking."""

    def test_rows_parsed(self) -> None:
        """ID, title, and the following snippet become the description."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                text=_euraxess_page(
                    [
                        ("483286", "PhD Position in Mainz", "We are looking for a motivated candidate (65% TV-L E13)."),
                        ("483535", "Postdoc in Jülich", "AI for self-driving labs."),
                    ]
                ),
            )

        postings = run_listings(EURAXESS_SOURCE, handler)
        assert len(postings) == 2
        assert postings[0].id == "483286"
        assert postings[0].url == "https://euraxess.ec.europa.eu/jobs/483286"
        assert "TV-L E13" in postings[0].description
        assert postings[1].description == "AI for self-driving labs."

    def test_pagination_stops_on_repeat(self) -> None:
        """Walking stops when a page yields no new IDs."""

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "page=1" in url:
                return httpx.Response(200, text=_euraxess_page([("483286", "PhD Position in Mainz", "seen again")]))
            return httpx.Response(200, text=_euraxess_page([("483286", "PhD Position in Mainz", "first")]))

        postings = run_listings(EURAXESS_SOURCE, handler, max_pages=5)
        assert len(postings) == 1


# ---------------------------------------------------------------------------
# EUSPA Space Career Launchpad
# ---------------------------------------------------------------------------

EUSPA_SOURCE = JobsSource(
    platform="generic-html",
    url="https://eu-space.europa.eu/economy/skills-and-education/space-career-launchpad/job-openings",
    name="euspa",
    parser="euspa",
)


def _euspa_card(slug: str, title: str, company: str, location: str) -> str:
    """One launchpad card in the observed shape."""
    base = "https://eu-space.europa.eu/economy/skills-and-education/space-career-launchpad/job-openings"
    return (
        f'<div class="card"><div class="card__img"></div><div class="card__body">'
        f'<div class="card__content"><div class="card__title">'
        f'<a href="{base}/{slug}">{title}</a></div>'
        f'<div class="card__subtitle text-black">{company}</div>'
        f'<div class="card__text "><div class="text-secondary"> {location} </div>'
        f"</div></div></div></div>"
    )


class TestEuspa:
    """EUSPA cards, company suffix, pagination, and detail extraction."""

    def test_cards_parsed(self) -> None:
        """Title gets the company suffix; location and detail URL carry over."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                text=_euspa_card(
                    "software-and-platform-engineer",
                    "Software and Platform Engineer",
                    "GMV",
                    "Ramonville-Saint-Agne, France",
                )
                + _euspa_card(
                    "flight-dynamics-engineer", "Flight Dynamics Software Engineer", "GMV", "Darmstadt, Germany"
                ),
            )

        postings = run_listings(EUSPA_SOURCE, handler)
        assert len(postings) == 2
        assert postings[0].id == "software-and-platform-engineer"
        assert postings[0].title == "Software and Platform Engineer (GMV)"
        assert postings[0].location == "Ramonville-Saint-Agne, France"
        assert "Software and Platform Engineer at GMV" in postings[0].description

    def test_pagination_and_detail(self) -> None:
        """Page walking appends page=N; detail uses the <main> block."""
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            if "page=1" in str(request.url):
                return httpx.Response(200, text="<html><body>no cards</body></html>")
            return httpx.Response(
                200,
                text=_euspa_card("software-and-platform-engineer", "Software and Platform Engineer", "GMV", "France"),
            )

        postings = run_listings(EUSPA_SOURCE, handler, max_pages=5)
        assert len(postings) == 1
        assert any("page=1" in u for u in seen)

        from matomeru.jobs.models import JobPosting

        posting = JobPosting(id="x", title="T", source="euspa", url=EUSPA_SOURCE.url)
        enriched = run_detail(
            EUSPA_SOURCE, posting, lambda r: httpx.Response(200, text="<main><p>Job description</p></main>")
        )
        assert enriched.description == "Job description"
