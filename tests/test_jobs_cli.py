"""Tests for the matomeru-jobs CLI (probe subcommand and run stub)."""

from __future__ import annotations

from matomeru.jobs_cli import main


class TestProbeCommand:
    """Tests for `matomeru-jobs probe <url>`."""

    def test_workday_url_exits_zero_with_snippet(self, capsys) -> None:  # type: ignore[no-untyped-def]
        """A detected platform prints the toml snippet and exits 0."""
        code = main(["probe", "https://ag.wd3.myworkdayjobs.com/en-US/Airbus"])
        assert code == 0
        out = capsys.readouterr().out
        assert "[[jobs.sources]]" in out
        assert "workday" in out

    def test_unsupported_url_exits_one(self, capsys) -> None:  # type: ignore[no-untyped-def]
        """A recognized-but-unsupported platform exits 1 with the reason."""
        code = main(["probe", "https://career-ohb.csod.com/ux/ats/careersite/4/home?c=career-ohb"])
        assert code == 1
        assert "Cornerstone" in capsys.readouterr().out

    def test_unknown_url_exits_one(self, capsys) -> None:  # type: ignore[no-untyped-def]
        """An unrecognized URL exits 1 with the hint."""
        code = main(["probe", "https://example.com/careers"])
        assert code == 1
        assert "generic-html" in capsys.readouterr().out


class TestRunCommand:
    """Tests for the bare run command (pipeline, phase 8e)."""

    def test_run_without_configuration_exits_one(self, capsys) -> None:  # type: ignore[no-untyped-def]
        """Missing runtime configuration is a clean Configuration error, exit 1."""
        code = main([])
        assert code == 1
        assert "Configuration error" in capsys.readouterr().err
