"""Tests for jobs source URL platform detection (probe)."""

from __future__ import annotations

from matomeru.jobs.detect import detect_platform


class TestWorkdayDetection:
    """Workday careers URLs are detected with tenant and site extracted."""

    def test_details_url(self) -> None:
        """A full Workday details URL detects platform, tenant, and site."""
        d = detect_platform(
            "https://ag.wd3.myworkdayjobs.com/en-US/Airbus/details/ML-Data---Infrastructure-Engineer--m-f-_JR10459530"
        )
        assert d.platform == "workday"
        assert d.tenant == "ag"
        assert d.site == "Airbus"
        assert "workday" in d.snippet
        assert "https://ag.wd3.myworkdayjobs.com/en-US/Airbus" in d.snippet

    def test_bare_careers_url(self) -> None:
        """A bare careers URL without a details path also works."""
        d = detect_platform("https://ag.wd3.myworkdayjobs.com/en-US/Airbus")
        assert d.platform == "workday"
        assert d.site == "Airbus"

    def test_nonstandard_locale_segment(self) -> None:
        """Locale-like first segments are skipped when picking the site."""
        d = detect_platform("https://acme.wd12.myworkdayjobs.com/de-DE/ACME")
        assert d.platform == "workday"
        assert d.tenant == "acme"
        assert d.site == "ACME"


class TestSuccessFactorsDetection:
    """Known SuccessFactors host patterns detect as successfactors-rss."""

    def test_sapsf_host(self) -> None:
        """A *.sapsf.com career host is detected."""
        d = detect_platform("https://company.sapsf.com/career?company=company")
        assert d.platform == "successfactors-rss"
        assert "https://company.sapsf.com" in d.snippet

    def test_successfactors_host(self) -> None:
        """A *.successfactors.com host is detected."""
        d = detect_platform("https://company.successfactors.com/career?company=company")
        assert d.platform == "successfactors-rss"


class TestUnsupportedDetection:
    """Known-but-unsupported platforms get an explanatory rejection."""

    def test_cornerstone_csod_rejected(self) -> None:
        """A Cornerstone CSOD URL is recognized but rejected for v1."""
        d = detect_platform("https://career-ohb.csod.com/ux/ats/careersite/4/home?c=career-ohb")
        assert d.platform is None
        assert "Cornerstone" in d.message


class TestUnknownDetection:
    """Unrecognized URLs get a hint about manual generic-html config."""

    def test_unknown_url(self) -> None:
        """An unknown URL yields platform None and a hint message."""
        d = detect_platform("https://jobs.sap.com/en/jobs/")
        assert d.platform is None
        assert "generic-html" in d.message

    def test_successfactors_like_host_gets_rss_hint(self) -> None:
        """A jobs.* host hints at the SuccessFactors RSS possibility."""
        d = detect_platform("https://jobs.dlr.de/search/")
        assert d.platform is None
        assert "successfactors-rss" in d.message

    def test_invalid_url(self) -> None:
        """A non-URL string yields platform None with an error message."""
        d = detect_platform("not a url")
        assert d.platform is None
        assert d.message
