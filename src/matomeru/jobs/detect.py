"""Job source platform detection from a careers URL (probe)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse

# Host pattern for Workday career sites: {tenant}.wd{n}.myworkdayjobs.com.
# The tenant is the first host label; the site is the first non-locale
# path segment.
WORKDAY_HOST_RE = re.compile(r"^([a-z0-9-]+)\.wd\d+\.myworkdayjobs\.com$", re.IGNORECASE)

# Host patterns for SuccessFactors career sites (the RSS trick applies to
# every SuccessFactors tenant). A generic "jobs.*" prefix is deliberately
# NOT a detection signal — jobs.sap.com runs Happydance, not SuccessFactors.
SUCCESSFACTORS_HOST_RE = re.compile(r"\.(successfactors\.com|sapsf\.com|sapsf\.eu)$", re.IGNORECASE)

# Locale-like path segments (compared lowercased) to skip when extracting
# the Workday site name.
LOCALE_SEGMENTS = {"en-us", "en-gb", "de-de", "en", "de", "fr", "nl", "es"}

# Per-platform toml snippet templates. Adapters derive remaining params
# (Workday tenant/site, RSS keyword feeds) from these fields.
_WORKDAY_SNIPPET = """\
[[jobs.sources]]
platform = "workday"
url = "{careers_url}"
"""

_SUCCESSFACTORS_SNIPPET = """\
[[jobs.sources]]
platform = "successfactors-rss"
url = "{base_url}"
keywords = ["<your search terms>"]
locale = "<e.g. de_DE>"
"""

_UNKNOWN_HINT = """\
Could not detect a supported platform for this URL.

Supported auto-detection: Workday (wd*.myworkdayjobs.com) and
SuccessFactors (*.successfactors.com, *.sapsf.com, *.sapsf.eu).

If this site is a SuccessFactors career portal, you can configure it
manually with platform = "successfactors-rss". Otherwise it needs a
generic-html source entry with a per-site parser:

    [[jobs.sources]]
    platform = "generic-html"
    url = "<this URL>"
    parser = "<site name>"
"""

_CSOD_MESSAGE = (
    "This is a Cornerstone (CSOD) career site. Cornerstone is not supported "
    "in matomeru v1.2.0: its listing API is token-gated and the listings do "
    "not render for crawlers (see docs/research/job-sources-feasibility.md)."
)


@dataclass
class Detection:
    """Result of probing a careers URL."""

    platform: str | None
    message: str
    snippet: str = ""
    tenant: str = ""
    site: str = ""


def parse_workday_url(url: str) -> tuple[str, str]:
    """Extract (tenant, site) from a Workday careers URL.

    Raises:
        ValueError: If the URL is not a Workday careers site or has no
            site segment.
    """
    parsed = urlparse(url)
    match = WORKDAY_HOST_RE.match(parsed.netloc.lower())
    if not match:
        raise ValueError(f"Not a Workday careers URL: {url!r}")
    tenant = match.group(1)
    for segment in (s for s in parsed.path.split("/") if s):
        if segment.lower() not in LOCALE_SEGMENTS:
            return tenant, segment
    raise ValueError(f"Workday URL has no site segment: {url!r}")


def detect_platform(url: str) -> Detection:
    """Detect the job platform behind a careers URL.

    Pure URL inspection — no network requests. Returns a Detection whose
    ``platform`` is None when the URL is unrecognized or recognized but
    unsupported; ``message`` then explains why and what to do. Never raises
    for input problems: bad URLs come back as a Detection with a message.
    """
    try:
        parsed = urlparse(url)
    except ValueError:
        return Detection(platform=None, message=f"Could not parse URL: {url!r}")
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return Detection(platform=None, message=f"Not an http(s) URL: {url!r}")

    host = parsed.netloc.lower()

    workday_match = WORKDAY_HOST_RE.match(host)
    if workday_match:
        return _detect_workday(url, parsed, workday_match.group(1))

    if SUCCESSFACTORS_HOST_RE.search(host):
        base_url = f"{parsed.scheme}://{parsed.netloc}"
        return Detection(
            platform="successfactors-rss",
            message="SuccessFactors career site detected; jobs are read via the per-keyword RSS feed.",
            snippet=_SUCCESSFACTORS_SNIPPET.format(base_url=base_url),
        )

    if host.endswith(".csod.com"):
        return Detection(platform=None, message=_CSOD_MESSAGE)

    message = _UNKNOWN_HINT
    if host.startswith("jobs."):
        message = (
            "Could not confirm the platform. Hosts starting with 'jobs.' are often "
            "SuccessFactors career portals; if so, configure platform = "
            '"successfactors-rss" manually (its RSS feed exposes keyword searches).\n\n' + _UNKNOWN_HINT
        )
    return Detection(platform=None, message=message)


def _detect_workday(url: str, parsed, tenant: str) -> Detection:  # type: ignore[no-untyped-def]
    """Build the Detection for a Workday URL, extracting site and careers URL."""
    segments = [s for s in parsed.path.split("/") if s]
    site = ""
    for segment in segments:
        if segment.lower() not in LOCALE_SEGMENTS:
            site = segment
            break
    careers_url = f"{parsed.scheme}://{parsed.netloc}"
    if segments:
        locale = segments[0] if segments[0].lower() in LOCALE_SEGMENTS else ""
        if locale and site:
            careers_url += f"/{locale}/{site}"
        elif site:
            careers_url += f"/{site}"
    snippet = _WORKDAY_SNIPPET.format(careers_url=careers_url)
    message = f"Workday careers site detected (tenant: {tenant}, site: {site or '<site missing from URL>'})."
    return Detection(platform="workday", message=message, snippet=snippet, tenant=tenant, site=site)
