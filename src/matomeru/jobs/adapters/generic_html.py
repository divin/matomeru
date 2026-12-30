"""Generic-HTML adapter: per-site parsers for server-rendered career pages.

Each ``generic-html`` source selects one parser via its ``parser`` field
(esa, bwi, tuebingen, hida). Parsers are deterministic per-site functions
over the site's real markup (shapes verified live 2026-12-03; see
docs/research/job-sources-feasibility.md). ESA and BWI listings carry no
full description, so those two sites also get per-posting detail fetches;
Tübingen renders full posting text and HIDA entry summaries on the
listing page itself.

Fail-early: transport, HTTP, and parse failures raise
GenericHtmlError; per-source isolation is the pipeline's job (8e).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import date
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import httpx

from matomeru.jobs.adapters.html_text import html_to_text, unescape_html
from matomeru.jobs.config import JobsSource, source_label
from matomeru.jobs.models import JobPosting

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 60.0
# HIDA pagination guard: pages are followed from page-1 pagination hrefs.
DEFAULT_MAX_PAGES = 15


class GenericHtmlError(Exception):
    """Raised when a generic-HTML fetch fails or a page cannot be parsed."""


class UnknownParserError(GenericHtmlError):
    """Raised when a source names a parser that does not exist."""


# Parsers that need per-posting detail fetches for descriptions.
_PARSERS_WITH_DETAILS = ("esa", "bwi", "cyber-valley", "euspa", "enbw")


async def fetch_generic_listings(
    source: JobsSource,
    client: httpx.AsyncClient | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> list[JobPosting]:
    """Fetch and parse the listing page(s) for a generic-html source.

    Raises:
        UnknownParserError: If the source's parser field names no parser.
        GenericHtmlError: On transport/HTTP/parse failures.
    """
    parser = source.parser.strip()
    if parser == "esa":
        return await _esa_listings(source, client=client, timeout=timeout)
    if parser == "bwi":
        return await _bwi_listings(source, client=client, timeout=timeout)
    if parser == "tuebingen":
        return await _tuebingen_listings(source, client=client, timeout=timeout)
    if parser == "hida":
        return await _hida_listings(source, client=client, timeout=timeout, max_pages=max_pages)
    if parser == "cyber-valley":
        return await _cyber_valley_listings(source, client=client, timeout=timeout)
    if parser == "euraxess":
        return await _euraxess_listings(source, client=client, timeout=timeout, max_pages=max_pages)
    if parser == "euspa":
        return await _euspa_listings(source, client=client, timeout=timeout, max_pages=max_pages)
    if parser == "enbw":
        return await _enbw_listings(source, client=client, timeout=timeout)
    raise UnknownParserError(f"No generic-html parser named {source.parser!r}")


async def enrich_generic_postings(
    source: JobsSource,
    postings: list[JobPosting],
    client: httpx.AsyncClient | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> list[JobPosting]:
    """Fetch detail descriptions for parsers that need them; others pass through."""
    if source.parser not in _PARSERS_WITH_DETAILS:
        return postings
    enriched: list[JobPosting] = []
    for posting in postings:
        enriched.append(await fetch_generic_detail(source, posting, client=client, timeout=timeout))
    return enriched


async def fetch_generic_detail(
    source: JobsSource,
    posting: JobPosting,
    client: httpx.AsyncClient | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> JobPosting:
    """Fetch one posting's detail page and fill its description.

    Raises:
        UnknownParserError: If the parser has no detail stage.
        GenericHtmlError: On transport/HTTP failures or missing content.
    """
    if source.parser == "esa":
        html = await _get_html(posting.url, client=client, timeout=timeout)
        # jobdescription is a <span> on live pages (a div variant exists on
        # some tenants); try both.
        block = _extract_tag_block(html, "div", "jobdescription") or _extract_tag_block(html, "span", "jobdescription")
        if block is None:
            raise GenericHtmlError(f"ESA detail page has no jobdescription block: {posting.url}")
        return posting.model_copy(update={"description": html_to_text(block)})
    if source.parser == "bwi":
        html = await _get_html(posting.url, client=client, timeout=timeout)
        block = _extract_tag_block(html, "main")
        if block is None:
            raise GenericHtmlError(f"BWI detail page has no <main> block: {posting.url}")
        return posting.model_copy(update={"description": html_to_text(block)})
    if source.parser == "cyber-valley":
        html = await _get_html_with_retry(posting.url, client=client, timeout=timeout)
        block = _extract_tag_block(html, "div", "entry-content") or _extract_tag_block(html, "main")
        if block is None:
            raise GenericHtmlError(f"Cyber Valley detail page has no content block: {posting.url}")
        return posting.model_copy(update={"description": html_to_text(block)})
    if source.parser == "euspa":
        html = await _get_html(posting.url, client=client, timeout=timeout)
        block = _extract_tag_block(html, "main")
        if block is None:
            raise GenericHtmlError(f"EUSPA detail page has no <main> block: {posting.url}")
        return posting.model_copy(update={"description": html_to_text(block)})
    if source.parser == "enbw":
        html = await _get_html(posting.url, client=client, timeout=timeout)
        description = _enbw_description_from_html(html)
        if not description:
            raise GenericHtmlError(f"EnBW detail page has no description: {posting.url}")
        return posting.model_copy(update={"description": description})
    raise UnknownParserError(f"Parser {source.parser!r} has no detail stage")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


async def _get_html(url: str, *, client: httpx.AsyncClient | None, timeout: float) -> str:
    """GET a page and return its text body."""
    headers = {"Accept": "text/html", "User-Agent": BROWSER_UA}
    try:
        if client is None:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as owned:
                response = await owned.get(url, headers=headers)
        else:
            response = await client.get(url, headers=headers, timeout=timeout, follow_redirects=True)
    except httpx.HTTPError as e:
        raise GenericHtmlError(f"Request to {url} failed: {e}") from e
    if response.status_code != 200:
        raise GenericHtmlError(f"Request to {url} returned HTTP {response.status_code}")
    return response.text


async def _get_html_with_retry(
    url: str,
    *,
    client: httpx.AsyncClient | None,
    timeout: float,
    retries: int = 2,
    backoff_seconds: float = 20.0,
) -> str:
    """GET a page, retrying HTTP 429 rate limits with a pause.

    Cyber Valley's WordPress rate limiter answers bursts of detail fetches
    with 429; a short backoff clears it. Other statuses and transport
    errors are not retried.
    """
    for attempt in range(retries + 1):
        try:
            if client is None:
                async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as owned:
                    response = await owned.get(url, headers={"User-Agent": BROWSER_UA})
            else:
                response = await client.get(
                    url, headers={"User-Agent": BROWSER_UA}, timeout=timeout, follow_redirects=True
                )
        except httpx.HTTPError as e:
            raise GenericHtmlError(f"Request to {url} failed: {e}") from e
        if response.status_code == 429 and attempt < retries:
            logger.info("429 from %s; backing off %.0fs (attempt %d)", url, backoff_seconds, attempt + 1)
            await asyncio.sleep(backoff_seconds)
            continue
        if response.status_code != 200:
            raise GenericHtmlError(f"Request to {url} returned HTTP {response.status_code}")
        return response.text
    raise GenericHtmlError(f"Request to {url} kept returning HTTP 429 after {retries} retries")


class _TagBlockExtractor(HTMLParser):
    """Capture the inner HTML of one tag block, matched by class substring.

    Tracks nesting depth for the target tag so nested same-tag elements
    do not end the block early.
    """

    def __init__(self, tag: str, class_substring: str | None) -> None:
        super().__init__(convert_charrefs=False)
        self._tag = tag
        self._class_substring = class_substring
        self._chunks: list[str] = []
        self._depth = 0
        self._started = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == self._tag:
            if not self._started:
                if self._class_substring is None or any(
                    k == "class" and v and self._class_substring in v for k, v in attrs
                ):
                    self._started = True
                    self._depth = 0
            if self._started:
                self._depth += 1
        if self._started:
            self._chunks.append(self.get_starttag_text() or f"<{tag}>")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._started:
            self._chunks.append(self.get_starttag_text() or f"<{tag}/>")

    def handle_endtag(self, tag: str) -> None:
        if self._started and tag == self._tag:
            self._depth -= 1
            if self._depth == 0:
                self._started = False
        if self._started:
            self._chunks.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        if self._started:
            self._chunks.append(data)

    def html(self) -> str:
        """The captured inner+outer block HTML, or '' if never started."""
        return "".join(self._chunks)


def _extract_tag_block(html: str, tag: str, class_substring: str | None = None) -> str | None:
    """Extract the first ``<tag class~="...">…</tag>`` block as raw HTML.

    Returns None when no matching block exists.
    """
    extractor = _TagBlockExtractor(tag, class_substring)
    extractor.feed(html)
    found = extractor.html()
    return found or None


# ---------------------------------------------------------------------------
# ESA (Phenom platform)
# ---------------------------------------------------------------------------


# One listing tile: <li class="job-tile job-id-N" data-url="/job/...">…</li>.
_ESA_TILE_RE = re.compile(r'<li class="job-tile job-id-(\d+)[^"]*".*?</li>', re.DOTALL)
_ESA_TITLE_RE = re.compile(r'class="jobTitle-link[^"]*"[^>]*>\s*(.*?)\s*</a>', re.DOTALL)
# Label/value pairs: <span class="section-label...">Label</span><div id="...-value">Value</div>.
_ESA_FIELD_RE = re.compile(
    r'class="section-label[^"]*"[^>]*>\s*(.*?)\s*</span>\s*<div id="[^"]*">\s*(.*?)\s*</div>', re.DOTALL
)

# Closing-date month names, English and German (ESA mixes locales).
_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
    "januar": 1,
    "februar": 2,
    "märz": 3,
    "maerz": 3,
    "mai": 5,
    "juni": 6,
    "juli": 7,
    "oktober": 10,
    "dezember": 12,
}
_ESA_DATE_RE = re.compile(r"(\d{1,2})\s+(\w+)\s+(\d{4})")


def _parse_esa_date(value: str) -> date | None:
    """Parse an ESA closing date like '19 December 2026' or '19 Dezember 2026'."""
    match = _ESA_DATE_RE.search(value)
    if not match:
        return None
    day, month_name, year = match.groups()
    month = _MONTHS.get(month_name.lower())
    if month is None:
        return None
    return date(int(year), month, int(day))


def _parse_esa_listing(html: str, source: JobsSource) -> list[JobPosting]:
    """Parse ESA search-result tiles into postings (without descriptions)."""
    label = source_label(source)
    base = f"{urlparse(source.url).scheme}://{urlparse(source.url).netloc}"
    by_id: dict[str, JobPosting] = {}
    for match in _ESA_TILE_RE.finditer(html):
        job_id, tile = match.group(1), match.group(0)
        if job_id in by_id:
            continue
        title_match = _ESA_TITLE_RE.search(tile)
        if not title_match:
            logger.warning("ESA tile %s without title link skipped for %s", job_id, label)
            continue
        url_path_match = re.search(r'data-url="([^"]+)"', tile)
        closing_date = None
        location = ""
        for field_label, field_value in _ESA_FIELD_RE.findall(tile):
            field_label = html_to_text(field_label)
            field_value = html_to_text(field_value)
            if field_label.lower().startswith("closing"):
                closing_date = _parse_esa_date(field_value)
            elif "workplace" in field_label.lower() or "duty station" in field_label.lower():
                location = field_value
        by_id[job_id] = JobPosting(
            id=job_id,
            title=html_to_text(title_match.group(1)),
            location=location,
            url=urljoin(base, url_path_match.group(1)) if url_path_match else f"{base}/job/{job_id}/",
            closing_date=closing_date,
            source=label,
        )
    return list(by_id.values())


async def _esa_listings(source: JobsSource, *, client: httpx.AsyncClient | None, timeout: float) -> list[JobPosting]:
    """Fetch the ESA search page and parse its tiles."""
    html = await _get_html(source.url, client=client, timeout=timeout)
    return _parse_esa_listing(html, source)


# ---------------------------------------------------------------------------
# BWI (TYPO3)
# ---------------------------------------------------------------------------

_BWI_TEASER_RE = re.compile(
    r'<a class="jobTeaserLink" href="(/karriere/stellenangebote/job/[^"]+)">(.*?)</a>', re.DOTALL
)
_BWI_ID_RE = re.compile(r"-(\d+)$")


def _parse_bwi_listing(html: str, source: JobsSource) -> list[JobPosting]:
    """Parse BWI job teasers: title line, location line, slug-tail ID."""
    label = source_label(source)
    base = f"{urlparse(source.url).scheme}://{urlparse(source.url).netloc}"
    by_id: dict[str, JobPosting] = {}
    for match in _BWI_TEASER_RE.finditer(html):
        href, inner = match.group(1), match.group(2)
        id_match = _BWI_ID_RE.search(href)
        if not id_match:
            logger.warning("BWI teaser without numeric slug tail skipped for %s: %s", label, href)
            continue
        job_id = id_match.group(1)
        if job_id in by_id:
            continue
        lines = [line for line in html_to_text(inner).split("\n") if line]
        title = lines[0] if lines else ""
        location = lines[1] if len(lines) > 1 else ""
        by_id[job_id] = JobPosting(
            id=job_id,
            title=title,
            location=location,
            url=urljoin(base, href),
            source=label,
        )
    return list(by_id.values())


async def _bwi_listings(source: JobsSource, *, client: httpx.AsyncClient | None, timeout: float) -> list[JobPosting]:
    """Fetch the BWI vacancies page and parse its teasers."""
    html = await _get_html(source.url, client=client, timeout=timeout)
    return _parse_bwi_listing(html, source)


# ---------------------------------------------------------------------------
# Tübingen ML Cluster (TYPO3 panels with full posting text)
# ---------------------------------------------------------------------------

# Summary links: <h6><a href="#{panel_id}">Title</a></h6>; the full posting
# text sits in the collapsible panel with id="{panel_id}".
_TUE_LINK_RE = re.compile(r'<a[^>]*href="#(\d+panel-\d+-pc)"[^>]*>(.*?)</a>', re.DOTALL)
_TUE_PANEL_RE = re.compile(r'id="(\d+panel-\d+-pc)"')


def _parse_tuebingen_listing(html: str, source: JobsSource) -> list[JobPosting]:
    """Parse Tübingen cluster panels: title from the h6 link, body from the panel."""
    label = source_label(source)
    panel_spans = [(m.group(1), m.start()) for m in _TUE_PANEL_RE.finditer(html)]
    panel_body: dict[str, str] = {}
    for i, (panel_id, start) in enumerate(panel_spans):
        end = panel_spans[i + 1][1] if i + 1 < len(panel_spans) else len(html)
        panel_body[panel_id] = html_to_text(html[start:end])
    by_id: dict[str, JobPosting] = {}
    for match in _TUE_LINK_RE.finditer(html):
        panel_id, title = match.group(1), match.group(2)
        if panel_id in by_id:
            continue
        by_id[panel_id] = JobPosting(
            id=panel_id,
            title=html_to_text(title),
            location="Tübingen",  # approximation: cluster posts are Tübingen-based
            url=source.url,
            description=panel_body.get(panel_id, ""),
            source=label,
        )
    return list(by_id.values())


async def _tuebingen_listings(
    source: JobsSource, *, client: httpx.AsyncClient | None, timeout: float
) -> list[JobPosting]:
    """Fetch the Tübingen cluster open-positions page and parse its panels."""
    html = await _get_html(source.url, client=client, timeout=timeout)
    return _parse_tuebingen_listing(html, source)


# ---------------------------------------------------------------------------
# HIDA (TYPO3 aggregator over per-center systems, paginated)
# ---------------------------------------------------------------------------

# Entries are anchors to external per-center systems whose text contains a
# category prefix ("Scientific / postdoctoral posts:", "PHD Thesis:", ...).
_HIDA_ANCHOR_RE = re.compile(r'<a[^>]*href="(https?://[^"]+)"[^>]*>(.*?)</a>', re.DOTALL)
_HIDA_CATEGORY_RE = re.compile(r"^(scientific|sonstiges|wissenschaft|phd thesis|doctoral|postdoc)", re.IGNORECASE)


class _AnchorTexts(HTMLParser):
    """Collect per-child text chunks inside anchor tags on a page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.entries: list[list[str]] = []
        self._anchor_depth = 0
        self._current: list[str] = []
        self._child_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self._anchor_depth += 1
            if self._anchor_depth == 1:
                self._current = []
                self._child_depth = 0
        elif self._anchor_depth > 0:
            if self._child_depth == 0:
                self._child_depth = 1
            else:
                self._child_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._anchor_depth > 0:
            self._anchor_depth -= 1
            if self._anchor_depth == 0 and self._current:
                self.entries.append(list(self._current))

    def handle_data(self, data: str) -> None:
        if self._anchor_depth > 0:
            self._current.append(data)


def _parse_hida_page(html: str, source: JobsSource, base_url: str) -> list[JobPosting]:
    """Parse one HIDA page's external job anchors into postings."""
    label = source_label(source)
    by_id: dict[str, JobPosting] = {}
    for match in _HIDA_ANCHOR_RE.finditer(html):
        href, inner = match.group(1), match.group(2)
        if urlparse(href).netloc.endswith("helmholtz-hida.de"):
            continue  # internal links (nav, pagination)
        entry_text = html_to_text(inner)
        if not _HIDA_CATEGORY_RE.search(entry_text):
            continue  # not a job entry shape
        texts = _anchor_child_texts(match.group(0))
        title = entry_text
        # Location is the trailing chunk of the entry text; center precedes it.
        location = texts[-1] if len(texts) >= 2 else ""
        by_id[href] = JobPosting(
            id=href,  # external per-center URLs are the stable identity
            title=title,
            location=location,
            url=href,
            description=html_to_text(inner),
            source=label,
        )
    _ = base_url
    return list(by_id.values())


def _anchor_child_texts(anchor_html: str) -> list[str]:
    """Collect one whitespace-collapsed text chunk per child element of an anchor."""
    parser = _AnchorTexts()
    parser.feed(anchor_html)
    if not parser.entries:
        return []
    return [" ".join(chunk.split()) for chunk in parser.entries[0] if chunk.strip()]


async def _hida_listings(
    source: JobsSource, *, client: httpx.AsyncClient | None, timeout: float, max_pages: int
) -> list[JobPosting]:
    """Fetch HIDA pages breadth-first, following pagination as it appears.

    Live finding (2026-12-03): the server redirects any page >= 2 back to
    page 1 (cHash validation fallback), so pagination beyond page 1 is
    unreachable over plain HTTP — the funnel sees page 1's ~10 entries of
    the ~67 listed jobs. When a fetched page yields zero new postings the
    walk stops: further pages are the same content re-served.
    """
    postings_by_id: dict[str, JobPosting] = {}
    visited: set[str] = set()
    queue: list[str] = [source.url]
    fetched = 0
    while queue and fetched < max_pages:
        page_url = queue.pop(0)
        if page_url in visited:
            continue
        visited.add(page_url)
        html = await _get_html(page_url, client=client, timeout=timeout)
        fetched += 1
        before = len(postings_by_id)
        for posting in _parse_hida_page(html, source, page_url):
            postings_by_id.setdefault(posting.id, posting)
        got_new = len(postings_by_id) > before
        if not got_new:
            # Same content re-served (pagination fallback): stop walking.
            queue.clear()
            break
        for url in _hida_pagination_urls(html, source.url):
            if url not in visited and url not in queue:
                queue.append(url)
    if queue:
        logger.warning(
            "HIDA pagination for %s stopped at max_pages=%d with %d pages unfetched",
            source_label(source),
            max_pages,
            len(queue),
        )
    return list(postings_by_id.values())


def _hida_pagination_urls(html: str, first_page_url: str) -> list[str]:
    """Collect pagination hrefs from the page, page 1 first, deduplicated."""
    urls: list[str] = [first_page_url]
    seen = {first_page_url}
    for href in re.findall(r'href="([^"]*currentPage%5D=\d+[^"]*)"', html):
        url = urljoin(first_page_url, html_unescape_href(href))
        if url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def html_unescape_href(href: str) -> str:
    """Unescape &amp; in href attributes."""
    return unescape_html(href) if "&amp;" in href else href


# ---------------------------------------------------------------------------
# Cyber Valley (WordPress; 429 rate-limits aggressive fetching)
# ---------------------------------------------------------------------------

# Listing: <a href="https://cyber-valley.de/de/job/{slug}/">Title</a>.
_CV_ANCHOR_RE = re.compile(r'<a[^>]*href="(https://cyber-valley\.de/de/job/[^"]+)"[^>]*>(.*?)</a>', re.DOTALL)


def _parse_cyber_valley_listing(html: str, source: JobsSource) -> list[JobPosting]:
    """Parse Cyber Valley job anchors into postings (no descriptions)."""
    label = source_label(source)
    by_id: dict[str, JobPosting] = {}
    for match in _CV_ANCHOR_RE.finditer(html):
        href, title = match.group(1), match.group(2)
        slug = href.rstrip("/").split("/")[-1]
        if slug in by_id:
            continue
        by_id[slug] = JobPosting(id=slug, title=html_to_text(title), url=href, source=label)
    return list(by_id.values())


async def _cyber_valley_listings(
    source: JobsSource, *, client: httpx.AsyncClient | None, timeout: float
) -> list[JobPosting]:
    """Fetch the Cyber Valley careers page and parse its anchors."""
    html = await _get_html(source.url, client=client, timeout=timeout)
    return _parse_cyber_valley_listing(html, source)


# ---------------------------------------------------------------------------
# EURAXESS (Drupal; filtered search, snippet descriptions on the listing)
# ---------------------------------------------------------------------------

_EURAXESS_ANCHOR_RE = re.compile(r'<a href="(/jobs/\d+)"[^>]*>(.*?)</a>', re.DOTALL)
_EURAXESS_BASE = "https://euraxess.ec.europa.eu"


def _parse_euraxess_listing(html: str, source: JobsSource) -> list[JobPosting]:
    """Parse one EURAXESS search page: title anchors plus following snippet text.

    Each row renders a meta line (Posted on…), the title anchor, and a
    description snippet. The chunk between one job anchor and the next is
    the row's text; it is used as-is as the description.
    """
    label = source_label(source)
    matches = list(_EURAXESS_ANCHOR_RE.finditer(html))
    by_id: dict[str, JobPosting] = {}
    for i, match in enumerate(matches):
        job_path, title = match.group(1), match.group(2)
        job_id = job_path.split("/")[-1]
        if job_id in by_id:
            continue
        end = matches[i + 1].start() if i + 1 < len(matches) else len(html)
        snippet = html_to_text(html[match.end() : end])
        by_id[job_id] = JobPosting(
            id=job_id,
            title=html_to_text(title),
            url=f"{_EURAXESS_BASE}{job_path}",
            description=snippet,
            source=label,
        )
    return list(by_id.values())


def _euraxess_page_url(url: str, page: int) -> str:
    """Return the search URL for a page number (appends/replaces page=N)."""
    if re.search(r"[?&]page=\d+", url):
        return re.sub(r"page=\d+", f"page={page}", url)
    separator = "&" if "?" in url else "?"
    return f"{url}{separator}page={page}"


async def _euraxess_listings(
    source: JobsSource, *, client: httpx.AsyncClient | None, timeout: float, max_pages: int
) -> list[JobPosting]:
    """Walk EURAXESS search pages (page 0 first) until no new postings appear."""
    postings_by_id: dict[str, JobPosting] = {}
    seen_ids: set[str] = set()
    for page in range(max_pages):
        html = await _get_html(_euraxess_page_url(source.url, page), client=client, timeout=timeout)
        postings = _parse_euraxess_listing(html, source)
        new = [p for p in postings if p.id not in seen_ids]
        for posting in new:
            seen_ids.add(posting.id)
            postings_by_id[posting.id] = posting
        if not new:
            break
    else:
        logger.warning("EURAXESS pagination for %s stopped at max_pages=%d", source_label(source), max_pages)
    return list(postings_by_id.values())


# ---------------------------------------------------------------------------
# EUSPA Space Career Launchpad (Drupal cards; detail pages carry the text)
# ---------------------------------------------------------------------------

_EUSPA_CARD_RE = re.compile(
    r'<div class="card__title">\s*<a href="(?P<url>[^"]+)">(?P<title>[^<]+)</a>\s*</div>\s*'
    r'<div class="card__subtitle[^"]*">(?P<company>[^<]*)</div>\s*<div class="card__text[^"]*">\s*'
    r'<div class="text-secondary">\s*(?P<location>[^<]+?)\s*</div>',
    re.DOTALL,
)


def _parse_euspa_listing(html: str, source: JobsSource) -> list[JobPosting]:
    """Parse EUSPA launchpad cards: title, company, location, detail URL."""
    label = source_label(source)
    by_id: dict[str, JobPosting] = {}
    for match in _EUSPA_CARD_RE.finditer(html):
        url = match.group("url")
        title = html_to_text(match.group("title"))
        company = html_to_text(match.group("company"))
        location = html_to_text(match.group("location"))
        description = f"{title} at {company}. {location}."
        by_id[url] = JobPosting(
            id=url.rstrip("/").split("/")[-1],
            title=f"{title} ({company})" if company else title,
            location=location,
            url=url,
            description=description,
            source=label,
        )
    return list(by_id.values())


def _euspa_page_url(url: str, page: int) -> str:
    """Return the launchpad URL for a page number (appends/replaces page=N)."""
    if re.search(r"[?&]page=\d+", url):
        return re.sub(r"page=\d+", f"page={page}", url)
    separator = "&" if "?" in url else "?"
    return f"{url}{separator}page={page}"


async def _euspa_listings(
    source: JobsSource, *, client: httpx.AsyncClient | None, timeout: float, max_pages: int
) -> list[JobPosting]:
    """Walk launchpad pages (page 0 first) until no new postings appear."""
    postings_by_id: dict[str, JobPosting] = {}
    seen_ids: set[str] = set()
    for page in range(max_pages):
        html = await _get_html(_euspa_page_url(source.url, page), client=client, timeout=timeout)
        postings = _parse_euspa_listing(html, source)
        new = [p for p in postings if p.id not in seen_ids]
        for posting in new:
            seen_ids.add(posting.id)
            postings_by_id[posting.id] = posting
        if not new:
            break
    else:
        logger.warning("EUSPA pagination for %s stopped at max_pages=%d", source_label(source), max_pages)
    return list(postings_by_id.values())


def _parse_enbw_listing(html: str, source: JobsSource) -> list[JobPosting]:
    """Parse EnBW's Phenom listing page.

    The server-rendered page embeds the first page of results as JSON
    under ``eagerLoadRefineSearch.data.jobs``. Each entry carries a
    ``jobId``, ``title``, ``location``, and a short ``descriptionTeaser``;
    the full text comes from the detail fetch. The listing URL's
    ``from=`` offset paginates, but one page (10 hits) is enough for the
    funnel's top-N; callers fetch the page the source URL points at.
    """
    label = source_label(source)
    jobs_marker = html.find('"jobs":[')
    if jobs_marker < 0:
        raise GenericHtmlError("EnBW listing page has no embedded jobs array")
    try:
        jobs, _end = json.JSONDecoder().raw_decode(html, jobs_marker + len('"jobs":'))
    except ValueError as e:
        raise GenericHtmlError(f"EnBW listing page jobs array is not valid JSON: {e}") from e
    if not isinstance(jobs, list):
        raise GenericHtmlError("EnBW listing page jobs array is not a list")
    postings: list[JobPosting] = []
    for entry in jobs:
        if not isinstance(entry, dict):
            continue
        job_id = entry.get("jobId")
        title = entry.get("title")
        if not isinstance(job_id, str) or not job_id or not isinstance(title, str) or not title:
            continue
        postings.append(
            JobPosting(
                id=job_id,
                title=title,
                location=str(entry.get("location") or ""),
                url=_enbw_detail_url(source.url, job_id),
                description=str(entry.get("descriptionTeaser") or ""),
                source=label,
            )
        )
    return postings


def _enbw_detail_url(listing_url: str, job_id: str) -> str:
    """Detail URL: origin + locale path segments + ``/job/{job_id}``."""
    parsed = urlparse(listing_url)
    segments = [segment for segment in parsed.path.split("/") if segment]
    locale_path = "/".join(segments[:2]) if len(segments) >= 2 else ""
    return (
        f"{parsed.scheme}://{parsed.netloc}/{locale_path}/job/{job_id}"
        if locale_path
        else f"{parsed.scheme}://{parsed.netloc}/job/{job_id}"
    )


def _enbw_description_from_html(html: str) -> str:
    """Extract the full description from a Phenom detail page.

    Prefers the machine-readable ``ml_Description`` field, falling back
    to the ``ml_job_overview`` summary and then the page's plain text.
    """
    for key in ("ml_Description",):
        marker = html.find(f'"{key}":')
        if marker >= 0:
            try:
                value, _end = json.JSONDecoder().raw_decode(html, marker + len(f'"{key}":'))
            except ValueError:
                value = None
            if isinstance(value, str) and value.strip():
                return value.strip()
    overview_marker = html.find('"ml_job_overview"')
    if overview_marker >= 0:
        try:
            overview, _end = json.JSONDecoder().raw_decode(html, overview_marker + len('"ml_job_overview":'))
        except ValueError:
            overview = None
        if isinstance(overview, dict) and isinstance(overview.get("summary"), str):
            return overview["summary"].strip()
    return html_to_text(html)


async def _enbw_listings(source: JobsSource, *, client: httpx.AsyncClient | None, timeout: float) -> list[JobPosting]:
    """Fetch and parse the EnBW search-results page the URL points at."""
    html = await _get_html(source.url, client=client, timeout=timeout)
    return _parse_enbw_listing(html, source)
