"""[jobs] TOML table parsing: sources, location tiers, profile paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import urlparse

from matomeru.config import ConfigError

# Platforms with an implemented adapter in v1. Detection in detect.py and
# validation here must stay in sync with this set.
KNOWN_PLATFORMS = (
    "workday",
    "successfactors-rss",
    "generic-html",
    "ashby",
    "eighty-thousand-hours",
    "transnetbw",
    "bitbw",
)

# Default penalty applied to a posting whose location matches no tier.
DEFAULT_LOCATION_PENALTY_FALLBACK = -1.0

# Default reranker inclusion threshold for jobs, in raw logit space.
# Same calibration procedure as arxiv_min_score; -6.0 mirrors its default.
# This is a LOOSE FLOOR, not a strict gate: the funnel keeps the top
# DEFAULT_JOBS_TOP_N_PER_SOURCE postings per source above it and the LLM
# fit-screening stage decides among them.
DEFAULT_JOBS_MIN_SCORE = -6.0

# Default per-source top-N kept by the jobs funnel before LLM screening.
DEFAULT_JOBS_TOP_N_PER_SOURCE = 5


# Agreed default blocklist (grilled 2026-12-03): working students,
# internships/traineeships, sales/presales/advisory, people management,
# uniformed military service. Clearance roles and PhD positions are
# deliberately NOT excluded. A source without a 'blocklist' key gets the
# defaults; an explicitly empty list disables filtering for that source.
#
# Two scopes, because the first live sweep proved the distinction:
# - DEFAULT_BLOCKLIST matches title+description (student/sales/military
#   markers appear in body text).
# - DEFAULT_BLOCKLIST_TITLE_ONLY matches the title only — management
#   words like "Head of"/"Director" appear in every description prose
#   ("reports to the Head of…", "Directorate"), which blocked every ESA
#   posting. A management KEYWORD in a posting TITLE is the signal.
# Note: no bare "intern" — it substring-matches "international" and
# German "interne". Student keywords cover the German variants seen on
# DLR/HIDA (Duales Studium, theses).
DEFAULT_BLOCKLIST = [
    "Werkstudent",
    "working student",
    "Praktikum",
    "Praktikant",
    "internship",
    "trainee",
    "Traineeship",
    "Duales Studium",
    "Bachelorthesis",
    "Bachelorarbeit",
    "Masterarbeit",
    "master thesis",
    "master student",
    "bachelor thesis",
    "Sales",
    "Vertrieb",
    "presales",
    "Offizier",
    "Soldat",
]
DEFAULT_BLOCKLIST_TITLE_ONLY = [
    "Account Manager",
    "Head of",
    "Director",
    "Direktor",
    "Team Lead",
    "Teamleiter",
    "Abteilungsleiter",
]


@dataclass
class JobsSource:
    """One [[jobs.sources]] entry: a platform adapter plus its parameters."""

    platform: str
    url: str
    name: str = ""
    keywords: list[str] = field(default_factory=list)
    locale: str = ""
    parser: str = ""
    blocklist: list[str] = field(default_factory=list)


@dataclass
class LocationTier:
    """One [[jobs.location_tiers]] entry: location pattern and logit penalty."""

    pattern: str
    penalty: float


@dataclass
class JobsConfig:
    """Parsed [jobs] table; empty sources mean the feature is disabled."""

    sources: list[JobsSource] = field(default_factory=list)
    location_tiers: list[LocationTier] = field(default_factory=list)
    location_penalty_fallback: float = DEFAULT_LOCATION_PENALTY_FALLBACK
    cv_path: str = ""
    profile_path: str = ""


def parse_jobs_config(raw: dict) -> JobsConfig:
    """Validate and copy the [jobs] table into a JobsConfig.

    Raises:
        ConfigError: If any field has the wrong type or an invalid value.
    """
    sources_raw = raw.get("sources", [])
    if not isinstance(sources_raw, list):
        raise ConfigError(f"Configuration file [jobs] 'sources' must be an array of tables, got: {sources_raw!r}")
    sources = [_parse_source(entry, i) for i, entry in enumerate(sources_raw)]

    tiers_raw = raw.get("location_tiers", [])
    if not isinstance(tiers_raw, list):
        raise ConfigError(f"Configuration file [jobs] 'location_tiers' must be an array of tables, got: {tiers_raw!r}")
    tiers = [_parse_tier(entry, i) for i, entry in enumerate(tiers_raw)]

    fallback = raw.get("location_penalty_fallback", DEFAULT_LOCATION_PENALTY_FALLBACK)
    if not isinstance(fallback, (int, float)) or isinstance(fallback, bool):
        raise ConfigError(f"Configuration file [jobs] 'location_penalty_fallback' must be a number, got: {fallback!r}")

    cv_path = raw.get("cv_path", "")
    profile_path = raw.get("profile_path", "")
    if sources:
        if not isinstance(cv_path, str) or not cv_path.strip():
            raise ConfigError("Configuration file [jobs] 'cv_path' is required when jobs sources are configured")
        if not isinstance(profile_path, str) or not profile_path.strip():
            raise ConfigError("Configuration file [jobs] 'profile_path' is required when jobs sources are configured")

    return JobsConfig(
        sources=sources,
        location_tiers=tiers,
        location_penalty_fallback=float(fallback),
        cv_path=cv_path,
        profile_path=profile_path,
    )


def _parse_source(entry: object, index: int) -> JobsSource:
    """Validate one [[jobs.sources]] entry."""
    context = f"Configuration file [jobs] source {index}"
    if not isinstance(entry, dict):
        raise ConfigError(f"{context} must be a table, got: {entry!r}")
    platform = entry.get("platform")
    if platform not in KNOWN_PLATFORMS:
        raise ConfigError(f"{context} 'platform' must be one of {', '.join(KNOWN_PLATFORMS)}, got: {platform!r}")
    url = entry.get("url")
    if not isinstance(url, str) or not url.strip():
        raise ConfigError(f"{context} needs a non-empty 'url'")
    if not url.startswith(("http://", "https://")):
        raise ConfigError(f"{context} 'url' must start with http:// or https://, got: {url!r}")
    blocklist = entry.get("blocklist")
    if blocklist is None:
        blocklist = list(DEFAULT_BLOCKLIST) + list(DEFAULT_BLOCKLIST_TITLE_ONLY)
    else:
        blocklist = _parse_string_list(blocklist, f"{context} 'blocklist'")
    keywords = _parse_string_list(entry.get("keywords", []), f"{context} 'keywords'")
    locale = entry.get("locale", "")
    parser = entry.get("parser", "")
    name = entry.get("name", "")
    for field_name, value in (("locale", locale), ("parser", parser), ("name", name)):
        if not isinstance(value, str):
            raise ConfigError(f"{context} '{field_name}' must be a string, got: {value!r}")
    if platform == "generic-html" and not parser.strip():
        raise ConfigError(f"{context} needs a non-empty 'parser' for the generic-html platform")
    return JobsSource(
        platform=platform,
        url=url,
        name=name,
        keywords=keywords,
        locale=locale,
        parser=parser,
        blocklist=blocklist,
    )


def source_label(source: JobsSource) -> str:
    """Stable label for a source: its configured name or platform:host.

    Used as the JobPosting.source value and therefore as part of the
    state dedup key — must be stable across runs for the same entry.
    """
    if source.name.strip():
        return source.name
    host = urlparse(source.url).netloc
    return f"{source.platform}:{host}"


def _parse_string_list(raw: object, context: str) -> list[str]:
    """Validate a list of non-empty strings, raising ConfigError otherwise."""
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ConfigError(f"{context} must be a list of strings, got: {raw!r}")
    return list(raw)


def _parse_tier(entry: object, index: int) -> LocationTier:
    """Validate one [[jobs.location_tiers]] entry."""
    context = f"Configuration file [jobs] location tier {index}"
    if not isinstance(entry, dict):
        raise ConfigError(f"{context} must be a table, got: {entry!r}")
    pattern = entry.get("pattern")
    if not isinstance(pattern, str) or not pattern.strip():
        raise ConfigError(f"{context} needs a non-empty 'pattern'")
    penalty = entry.get("penalty")
    if not isinstance(penalty, (int, float)) or isinstance(penalty, bool):
        raise ConfigError(f"{context} 'penalty' must be a number, got: {penalty!r}")
    return LocationTier(pattern=pattern, penalty=float(penalty))


def location_penalty(location: str, tiers: list[LocationTier], fallback: float) -> float:
    """Return the penalty for a posting location.

    Tiers are evaluated in configured order; the first pattern that appears
    as a case-insensitive substring of the location wins. Unmatched
    locations get the fallback penalty.
    """
    lowered = location.lower()
    for tier in tiers:
        if tier.pattern.lower() in lowered:
            return tier.penalty
    return fallback
