"""Tests for the jobs JobPosting model."""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from matomeru.jobs.models import JobPosting


class TestJobPosting:
    """Tests for the JobPosting pydantic model."""

    def test_minimal_fields(self) -> None:
        """A posting with only the required fields defaults the rest."""
        posting = JobPosting(id="JR1", title="ML Engineer", source="airbus")
        assert posting.id == "JR1"
        assert posting.title == "ML Engineer"
        assert posting.source == "airbus"
        assert posting.location == ""
        assert posting.url == ""
        assert posting.description == ""
        assert posting.closing_date is None

    def test_full_fields(self) -> None:
        """All fields round-trip, including an optional closing date."""
        posting = JobPosting(
            id="JR10459530",
            title="ML, Knowledge Data & Infrastructure Engineer",
            location="Taufkirchen / Ottobrunn",
            url="https://ag.wd3.myworkdayjobs.com/en-US/Airbus/details/JR10459530",
            description="About us ...",
            source="airbus",
            closing_date=date(2026, 12, 31),
        )
        assert posting.closing_date == date(2026, 12, 31)
        assert posting.description == "About us ..."

    def test_missing_required_fields_raise(self) -> None:
        """id, title, and source are required; ValidationError on omission."""
        with pytest.raises(ValidationError):
            JobPosting.model_validate({"id": "JR1", "title": "ML Engineer"})
        with pytest.raises(ValidationError):
            JobPosting.model_validate({"title": "ML Engineer", "source": "airbus"})
