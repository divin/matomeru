"""Tests for the jobs [jobs] TOML table parsing (sources, tiers, profile paths)."""

from __future__ import annotations

import pytest

from matomeru.config import ConfigError, load_app_config
from matomeru.jobs.config import JobsSource, LocationTier, parse_jobs_config

MINIMAL_TOML = """[profile]
[[profile.sections]]
name = "About me"
text = "Python, Rust, AI"

[reddit]
subreddits = ["python"]

[arxiv]
categories = ["cs.AI"]
"""


class TestParseJobsConfig:
    """Tests for parse_jobs_config."""

    def test_absent_section_gives_defaults(self) -> None:
        """No [jobs] table means the feature is disabled: empty sources, no tiers."""
        jobs = parse_jobs_config({})
        assert jobs.sources == []
        assert jobs.location_tiers == []
        assert jobs.location_penalty_fallback == -1.0
        assert jobs.cv_path == ""
        assert jobs.profile_path == ""

    def test_happy_path(self) -> None:
        """All fields parse: sources, tiers, paths, fallback penalty."""
        raw = {
            "sources": [
                {
                    "platform": "workday",
                    "url": "https://ag.wd3.myworkdayjobs.com/en-US/Airbus",
                    "blocklist": ["Staatsbürgerschaft"],
                },
                {
                    "platform": "successfactors-rss",
                    "url": "https://jobs.dlr.de",
                    "keywords": ["Data Scientists"],
                    "locale": "de_DE",
                },
                {
                    "platform": "generic-html",
                    "url": "https://jobs.esa.int",
                    "parser": "esa",
                },
            ],
            "location_tiers": [
                {"pattern": "Example City", "penalty": 0.0},
                {"pattern": "Baden-Württemberg", "penalty": -0.5},
                {"pattern": "Germany", "penalty": -1.0},
                {"pattern": "Europe", "penalty": -2.0},
            ],
            "location_penalty_fallback": -2.5,
            "cv_path": "profile/en_cv.yaml",
            "profile_path": "profile/jobs_profile.yaml",
        }
        jobs = parse_jobs_config(raw)
        assert [s.platform for s in jobs.sources] == ["workday", "successfactors-rss", "generic-html"]
        assert jobs.sources[0].blocklist == ["Staatsbürgerschaft"]
        assert jobs.sources[1].keywords == ["Data Scientists"]
        assert jobs.sources[1].locale == "de_DE"
        assert jobs.sources[2].parser == "esa"
        assert jobs.location_tiers == [
            LocationTier(pattern="Example City", penalty=0.0),
            LocationTier(pattern="Baden-Württemberg", penalty=-0.5),
            LocationTier(pattern="Germany", penalty=-1.0),
            LocationTier(pattern="Europe", penalty=-2.0),
        ]
        assert jobs.location_penalty_fallback == -2.5
        assert jobs.cv_path == "profile/en_cv.yaml"
        assert jobs.profile_path == "profile/jobs_profile.yaml"

    def test_unknown_platform_rejected(self) -> None:
        """Only the three implemented platforms are accepted."""
        raw = {"sources": [{"platform": "cornerstone", "url": "https://x.example.com"}]}
        with pytest.raises(ConfigError, match="platform"):
            parse_jobs_config(raw)

    def test_missing_or_bad_url_rejected(self) -> None:
        """A source needs a URL and it must start with http(s)://."""
        with pytest.raises(ConfigError, match="url"):
            parse_jobs_config({"sources": [{"platform": "workday"}]})
        with pytest.raises(ConfigError, match="http"):
            parse_jobs_config({"sources": [{"platform": "workday", "url": "ftp://example.com"}]})

    def test_generic_html_needs_parser(self) -> None:
        """The generic-html platform selects a per-site parser by name."""
        raw = {"sources": [{"platform": "generic-html", "url": "https://jobs.esa.int"}]}
        with pytest.raises(ConfigError, match="parser"):
            parse_jobs_config(raw)

    def test_blocklist_and_keywords_must_be_string_lists(self) -> None:
        """Non-string list members are a ConfigError naming the field."""
        with pytest.raises(ConfigError, match="blocklist"):
            parse_jobs_config(
                {"sources": [{"platform": "workday", "url": "https://x.example.com", "blocklist": [1, 2]}]}
            )
        with pytest.raises(ConfigError, match="keywords"):
            parse_jobs_config(
                {"sources": [{"platform": "successfactors-rss", "url": "https://x.example.com", "keywords": "x"}]}
            )

    def test_location_tier_validation(self) -> None:
        """Tiers need a non-empty pattern and a numeric penalty."""
        with pytest.raises(ConfigError, match="pattern"):
            parse_jobs_config({"location_tiers": [{"penalty": 0.0}]})
        with pytest.raises(ConfigError, match="penalty"):
            parse_jobs_config({"location_tiers": [{"pattern": "Example City", "penalty": "zero"}]})

    def test_sources_require_profile_paths(self) -> None:
        """With sources configured, both profile file paths are required."""
        raw = {"sources": [{"platform": "workday", "url": "https://x.example.com"}]}
        with pytest.raises(ConfigError, match="cv_path"):
            parse_jobs_config(raw)
        with pytest.raises(ConfigError, match="profile_path"):
            parse_jobs_config({**raw, "cv_path": "profile/en_cv.yaml"})


class TestJobsLocationPenalty:
    """Tests for the location tier penalty application."""

    def test_first_matching_tier_wins(self) -> None:
        """Tiers are evaluated in configured order; first match applies."""
        from matomeru.jobs.config import location_penalty

        tiers = [LocationTier(pattern="Example City", penalty=0.0), LocationTier(pattern="Germany", penalty=-1.0)]
        assert location_penalty("Example City, Germany", tiers, -2.0) == 0.0
        assert location_penalty("Jülich, Germany", tiers, -2.0) == -1.0
        assert location_penalty("Noordwijk, NL", tiers, -2.0) == -2.0

    def test_matching_is_case_insensitive_substring(self) -> None:
        """Matching is substring-based and case-insensitive."""
        from matomeru.jobs.config import location_penalty

        tiers = [LocationTier(pattern="example state", penalty=-0.5)]
        assert location_penalty("Example Town, Example State", tiers, -1.0) == -0.5


class TestJobsInAppConfig:
    """Integration tests: load_app_config picks up the [jobs] table."""

    def test_jobs_table_loads_into_app_config(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """load_app_config exposes jobs sources, tiers, paths, and notes folder."""
        toml_path = tmp_path / "matomeru.toml"
        toml_path.write_text(
            MINIMAL_TOML
            + """
[jobs]
cv_path = "profile/en_cv.yaml"
profile_path = "profile/jobs_profile.yaml"

[[jobs.sources]]
platform = "workday"
url = "https://ag.wd3.myworkdayjobs.com/en-US/Airbus"

[[jobs.location_tiers]]
pattern = "Example City"
penalty = 0.0

[notes]
reddit_folder = "Reddit"
arxiv_folder = "arXiv"
jobs_folder = "Jobs"

[reranker]
jobs_min_score = -5.5
"""
        )
        config = load_app_config(str(toml_path))
        assert len(config.jobs_sources) == 1
        assert config.jobs_sources[0].platform == "workday"
        assert config.reranker_jobs_min_score == -5.5
        assert config.notes_jobs_folder == "Jobs"
        assert config.jobs_cv_path == "profile/en_cv.yaml"
        assert config.jobs_profile_path == "profile/jobs_profile.yaml"

    def test_jobs_absent_leaves_defaults(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Without a [jobs] table, existing behavior is unchanged."""
        toml_path = tmp_path / "matomeru.toml"
        toml_path.write_text(MINIMAL_TOML)
        config = load_app_config(str(toml_path))
        assert config.jobs_sources == []
        assert config.reranker_jobs_min_score == -6.0
        assert config.notes_jobs_folder == ""

    def test_jobs_table_without_profile_path_fails(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """Sources configured but missing profile paths raise ConfigError."""
        toml_path = tmp_path / "matomeru.toml"
        toml_path.write_text(
            MINIMAL_TOML
            + """
[jobs]

[[jobs.sources]]
platform = "workday"
url = "https://ag.wd3.myworkdayjobs.com/en-US/Airbus"
"""
        )
        with pytest.raises(ConfigError):
            load_app_config(str(toml_path))


class TestJobsSourceDefaults:
    """JobsSource dataclass defaults."""

    def test_defaults(self) -> None:
        """Optional fields default to empty."""
        source = JobsSource(platform="workday", url="https://x.example.com")
        assert source.keywords == []
        assert source.locale == ""
        assert source.parser == ""
        assert source.blocklist == []


class TestParseWorkdayUrl:
    """Shared tenant/site extraction used by probe and the workday adapter."""

    def test_happy_path(self) -> None:
        """Tenant comes from the host, site from the first non-locale path segment."""
        from matomeru.jobs.detect import parse_workday_url

        assert parse_workday_url("https://ag.wd3.myworkdayjobs.com/en-US/Airbus/details/JR1") == ("ag", "Airbus")

    def test_rejects_non_workday(self) -> None:
        """Non-Workday URLs raise ValueError."""
        import pytest

        from matomeru.jobs.detect import parse_workday_url

        with pytest.raises(ValueError, match="Workday"):
            parse_workday_url("https://jobs.sap.com/en/jobs/")


class TestDefaultBlocklist:
    """Sources without a 'blocklist' key get the agreed default."""

    def test_default_applied_when_absent(self) -> None:
        """No blocklist key resolves to DEFAULT_BLOCKLIST."""
        from matomeru.jobs.config import DEFAULT_BLOCKLIST, parse_jobs_config

        jobs = parse_jobs_config(
            {
                "sources": [{"platform": "workday", "url": "https://x.example.com"}],
                "cv_path": "c.yaml",
                "profile_path": "p.yaml",
            }
        )
        assert "Werkstudent" in jobs.sources[0].blocklist
        assert "Head of" in jobs.sources[0].blocklist  # title-only scope included
        assert "Werkstudent" in DEFAULT_BLOCKLIST

    def test_explicit_empty_disables(self) -> None:
        """An explicit empty list disables filtering for that source."""
        from matomeru.jobs.config import parse_jobs_config

        jobs = parse_jobs_config(
            {
                "sources": [{"platform": "workday", "url": "https://x.example.com", "blocklist": []}],
                "cv_path": "c.yaml",
                "profile_path": "p.yaml",
            }
        )
        assert jobs.sources[0].blocklist == []

    def test_explicit_override(self) -> None:
        """An explicit list replaces the default entirely."""
        from matomeru.jobs.config import parse_jobs_config

        jobs = parse_jobs_config(
            {
                "sources": [{"platform": "workday", "url": "https://x.example.com", "blocklist": ["X"]}],
                "cv_path": "c.yaml",
                "profile_path": "p.yaml",
            }
        )
        assert jobs.sources[0].blocklist == ["X"]
