"""Tests for the jobs profile YAML and rendercv CV flattening."""

from __future__ import annotations

from pathlib import Path

import pytest

from matomeru.config import ConfigError, ProfileSection
from matomeru.jobs.profile import flatten_rendercv, load_cv_markdown, load_jobs_profile

# Synthetic rendercv-style fixture: same shape as a real en_cv.yaml, no
# personal data. Tests must never embed the user's real CV.
RENDERCV_FIXTURE: dict = {
    "cv": {
        "name": "Test Person",
        "headline": "Data Scientist with Physics Background",
        "location": "Example City, Germany",
        "sections": {
            "education": [
                {
                    "institution": "University of Example",
                    "area": "Physics",
                    "degree": "MS",
                    "start_date": "2021-11",
                    "end_date": "2023-03",
                    "highlights": ["Thesis on deep learning for X-ray data"],
                }
            ],
            "experience": [
                {
                    "company": "Example Corp",
                    "position": "Data Scientist",
                    "start_date": "2023-03",
                    "end_date": "present",
                    "highlights": ["ML pipelines", "MLOps with MLflow"],
                }
            ],
            "publications": [{"title": "Example paper", "journal": "Example Journal", "date": "2021-02"}],
            "skills": [
                {"label": "Programming Languages", "details": "Python, Rust, SQL"},
                {"label": "Languages", "details": "German (native), English (fluent)"},
            ],
        },
    }
}


class TestLoadJobsProfile:
    """Tests for load_jobs_profile."""

    def _write(self, tmp_path: Path, content: str) -> Path:
        """Write a jobs profile YAML and return its path."""
        path = tmp_path / "jobs_profile.yaml"
        path.write_text(content)
        return path

    def test_happy_path(self, tmp_path: Path) -> None:
        """All three sections load as ProfileSection objects, order preserved."""
        path = self._write(
            tmp_path,
            "goals: |\n  Research first, engineering second.\npreferences: |\n  Remote preferred.\nexclusions: |\n  No sales roles.\n",
        )
        sections = load_jobs_profile(str(path))
        assert sections == [
            ProfileSection(name="goals", text="Research first, engineering second."),
            ProfileSection(name="preferences", text="Remote preferred."),
            ProfileSection(name="exclusions", text="No sales roles."),
        ]

    def test_subset_of_sections_allowed(self, tmp_path: Path) -> None:
        """Any non-empty subset of the known sections is valid."""
        path = self._write(tmp_path, "goals: |\n  Research.\n")
        sections = load_jobs_profile(str(path))
        assert sections == [ProfileSection(name="goals", text="Research.")]

    def test_unknown_section_name_rejected(self, tmp_path: Path) -> None:
        """Typo protection: only goals/preferences/exclusions are accepted."""
        path = self._write(tmp_path, "goels: |\n  Research.\n")
        with pytest.raises(ConfigError, match="goels"):
            load_jobs_profile(str(path))

    def test_empty_section_rejected(self, tmp_path: Path) -> None:
        """A section with empty text is a ConfigError."""
        path = self._write(tmp_path, 'goals: ""\n')
        with pytest.raises(ConfigError, match="goals"):
            load_jobs_profile(str(path))

    def test_empty_file_rejected(self, tmp_path: Path) -> None:
        """A profile with no sections at all is a ConfigError."""
        path = self._write(tmp_path, "{}\n")
        with pytest.raises(ConfigError, match="no sections"):
            load_jobs_profile(str(path))

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        """A missing profile file raises ConfigError with the path."""
        with pytest.raises(ConfigError, match="jobs_profile.yaml"):
            load_jobs_profile(str(tmp_path / "jobs_profile.yaml"))


class TestFlattenRendercv:
    """Tests for flatten_rendercv."""

    def test_renders_all_present_sections(self) -> None:
        """Name, headline, location, and every section appear in the text."""
        text = flatten_rendercv(RENDERCV_FIXTURE)
        assert "Test Person" in text
        assert "Data Scientist with Physics Background" in text
        assert "Example City, Germany" in text
        assert "## Education" in text
        assert "University of Example" in text
        assert "Thesis on deep learning for X-ray data" in text
        assert "## Experience" in text
        assert "Example Corp" in text
        assert "ML pipelines" in text
        assert "## Publications" in text
        assert "Example paper" in text
        assert "## Skills" in text
        assert "Python, Rust, SQL" in text

    def test_deterministic(self) -> None:
        """Two calls on the same input produce byte-identical output."""
        assert flatten_rendercv(RENDERCV_FIXTURE) == flatten_rendercv(RENDERCV_FIXTURE)

    def test_missing_sections_tolerated(self) -> None:
        """A CV with only some sections still flattens without errors."""
        minimal = {"cv": {"name": "Test Person", "sections": {"skills": [{"label": "Tools", "details": "Git"}]}}}
        text = flatten_rendercv(minimal)
        assert "Test Person" in text
        assert "## Skills" in text
        assert "## Education" not in text

    def test_missing_cv_key_raises(self) -> None:
        """A YAML without the top-level cv key raises ValueError."""
        with pytest.raises(ValueError, match="cv"):
            flatten_rendercv({"other": {}})


class TestLoadCvMarkdown:
    """Tests for load_cv_markdown (file + flatten combined)."""

    def test_round_trip(self, tmp_path: Path) -> None:
        """A rendercv YAML file loads and flattens."""
        import yaml

        path = tmp_path / "en_cv.yaml"
        path.write_text(yaml.safe_dump(RENDERCV_FIXTURE, allow_unicode=True))
        text = load_cv_markdown(str(path))
        assert "Test Person" in text
        assert "University of Example" in text

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        """A missing CV file raises ConfigError with the path."""
        with pytest.raises(ConfigError, match="en_cv.yaml"):
            load_cv_markdown(str(tmp_path / "en_cv.yaml"))
