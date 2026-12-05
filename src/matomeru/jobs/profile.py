"""Jobs profile YAML loading and rendercv CV flattening."""

from __future__ import annotations

from pathlib import Path

import yaml

from matomeru.config import ConfigError, ProfileSection

# The only section names accepted in the jobs profile file. Anything else
# is a typo and gets rejected so a misspelled section never silently
# drops out of the reranker queries.
KNOWN_JOBS_PROFILE_SECTIONS = ("goals", "preferences", "exclusions")

# Section keys of the rendercv CV rendered in this fixed order; sections
# absent from the file are skipped.
RENDERCV_SECTION_ORDER = (
    "education",
    "experience",
    "publications",
    "projects",
    "skills",
)

# Human headings for the rendercv section keys.
RENDERCV_SECTION_HEADINGS = {
    "education": "Education",
    "experience": "Experience",
    "publications": "Publications",
    "projects": "Projects",
    "skills": "Skills",
}

# rendercv entry fields rendered, per section, in this order. Fields
# missing from an entry are skipped; unknown fields are ignored.
RENDERCV_ENTRY_FIELDS: dict[str, tuple[str, ...]] = {
    "education": ("degree", "area", "institution", "location"),
    "experience": ("position", "company", "location"),
    "publications": ("title", "journal", "date"),
    "projects": ("name", "location"),
    "skills": ("label", "details"),
}


def load_jobs_profile(path: str) -> list[ProfileSection]:
    """Load the jobs profile YAML into validated ProfileSection objects.

    The file holds the authored sections (goals / preferences / exclusions).
    Any non-empty subset of KNOWN_JOBS_PROFILE_SECTIONS is valid; unknown
    names, empty text, and empty files raise ConfigError.

    Raises:
        ConfigError: If the file is missing, unparseable, or invalid.
    """
    file = Path(path)
    if not file.exists():
        raise ConfigError(f"Jobs profile file not found: {file}")
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"Failed to parse jobs profile {file}: {e}") from e
    except OSError as e:
        raise ConfigError(f"Failed to read jobs profile file {file}: {e}") from e
    if not isinstance(data, dict) or not data:
        raise ConfigError(f"Jobs profile file {file} contains no sections")

    sections: list[ProfileSection] = []
    for name, text in data.items():
        if name not in KNOWN_JOBS_PROFILE_SECTIONS:
            raise ConfigError(
                f"Jobs profile file {file} has unknown section {name!r}; "
                f"expected one of {', '.join(KNOWN_JOBS_PROFILE_SECTIONS)}"
            )
        if not isinstance(text, str) or not text.strip():
            raise ConfigError(f"Jobs profile file {file} section {name!r} needs non-empty text")
        sections.append(ProfileSection(name=name, text=text.rstrip()))
    return sections


def load_cv_markdown(path: str) -> str:
    """Load a rendercv YAML file and flatten it to plain Markdown text.

    Raises:
        ConfigError: If the file is missing, unparseable, or unreadable.
    """
    file = Path(path)
    if not file.exists():
        raise ConfigError(f"CV file not found: {file}")
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"Failed to parse CV file {file}: {e}") from e
    except OSError as e:
        raise ConfigError(f"Failed to read CV file {file}: {e}") from e
    return flatten_rendercv(data)


def flatten_rendercv(data: dict) -> str:
    """Flatten a parsed rendercv document into deterministic plain text.

    Renders the header (name, headline, location) followed by the known
    CV sections in RENDERCV_SECTION_ORDER. Sections missing from the
    document are skipped; unknown entry fields are ignored. Two calls on
    the same document produce byte-identical output.

    Raises:
        ValueError: If the document lacks the top-level 'cv' key.
    """
    cv = data.get("cv")
    if not isinstance(cv, dict):
        raise ValueError(f"rendercv document is missing the top-level 'cv' key: {data!r}")

    lines: list[str] = []
    for header_field in ("name", "headline", "location"):
        value = cv.get(header_field)
        if isinstance(value, str) and value.strip():
            lines.append(value.strip())

    sections = cv.get("sections")
    if not isinstance(sections, dict):
        sections = {}

    for section_key in RENDERCV_SECTION_ORDER:
        entries = sections.get(section_key)
        if not isinstance(entries, list) or not entries:
            continue
        lines.append("")
        lines.append(f"## {RENDERCV_SECTION_HEADINGS[section_key]}")
        for entry in entries:
            entry_lines = _render_entry(section_key, entry)
            if entry_lines:
                lines.append(f"- {entry_lines[0]}")
                lines.extend(f"  {extra}" for extra in entry_lines[1:])
    return "\n".join(lines).rstrip() + "\n"


def _render_entry(section_key: str, entry: object) -> list[str]:
    """Render one CV entry as lines; the first line is the bullet text."""
    if not isinstance(entry, dict):
        return []
    fields = RENDERCV_ENTRY_FIELDS.get(section_key, ())
    parts = [_entry_value(entry.get(field)) for field in fields]
    parts = [part for part in parts if part]
    lines: list[str] = []
    if parts:
        lines.append(": ".join(parts[:2]) if len(parts) > 1 else parts[0])
        if len(parts) > 2:
            lines.append(", ".join(parts[2:]))
    highlights = entry.get("highlights")
    if isinstance(highlights, list):
        lines.extend(f"* {h}" for h in highlights if isinstance(h, str) and h.strip())
    if isinstance(entry.get("summary"), str) and entry["summary"].strip():
        lines.append(f"* {entry['summary'].strip()}")
    return lines


def _entry_value(value: object) -> str:
    """Convert one entry field to its text form, empty for missing values."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return ""
