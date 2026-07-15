"""Domain models for learning paths.

All persisted state is described here. The store layer serialises these
models to JSON; the server layer validates tool input against them.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #


class Level(str, Enum):
    """Target proficiency level of a learning path."""

    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class ModuleStatus(str, Enum):
    """Where a learner stands on a single module."""

    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    SKIPPED = "skipped"


class ResourceKind(str, Enum):
    """What sort of material a resource is."""

    COURSE = "course"
    BOOK = "book"
    DOCS = "docs"
    VIDEO = "video"
    ARTICLE = "article"
    PAPER = "paper"
    EXERCISE = "exercise"
    PROJECT = "project"
    OTHER = "other"


class ResponseFormat(str, Enum):
    """Output format for tool responses."""

    MARKDOWN = "markdown"
    JSON = "json"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

_SLUG_STRIP = re.compile(r"[^a-z0-9]+")
_SLUG_EDGES = re.compile(r"^-+|-+$")


def slugify(text: str, max_len: int = 48) -> str:
    """Turn arbitrary text into a short, human-readable, URL-safe id.

    Human-readable ids matter here: an agent reasoning over
    'python-for-data-analysis' makes far fewer mistakes than one juggling
    UUIDs.

    Args:
        text (str): Source text, e.g. a path title.
        max_len (int): Maximum length of the returned slug.

    Returns:
        str: A lowercase hyphenated slug, never empty (falls back to 'path').
    """
    slug = _SLUG_STRIP.sub("-", text.strip().lower())
    slug = _SLUG_EDGES.sub("", slug)[:max_len]
    slug = _SLUG_EDGES.sub("", slug)
    return slug or "path"


def utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string with second precision."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# --------------------------------------------------------------------------- #
# Core models
# --------------------------------------------------------------------------- #


class Resource(BaseModel):
    """A single piece of study material attached to a module."""

    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    title: str = Field(..., description="Resource title", min_length=1, max_length=200)
    kind: ResourceKind = Field(
        default=ResourceKind.OTHER, description="Type of resource"
    )
    url: Optional[str] = Field(
        default=None, description="Link to the resource, if it has one", max_length=500
    )
    notes: Optional[str] = Field(
        default=None, description="Why this resource, or how to use it", max_length=1000
    )

    @field_validator("url")
    @classmethod
    def _validate_url(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        if not v.startswith(("http://", "https://")):
            raise ValueError("url must start with http:// or https://")
        return v.strip()


class StudySession(BaseModel):
    """A logged chunk of study time against a module."""

    model_config = ConfigDict(str_strip_whitespace=True)

    logged_at: str = Field(default_factory=utc_now, description="ISO-8601 UTC timestamp")
    module_id: str = Field(..., description="Module this session applies to")
    hours: float = Field(..., description="Hours studied", gt=0, le=24)
    notes: Optional[str] = Field(
        default=None, description="What was covered or what got stuck", max_length=2000
    )


class Module(BaseModel):
    """One unit of a learning path — roughly a week's worth of work."""

    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    id: str = Field(..., description="Stable id, unique within its path (e.g. 'm3')")
    title: str = Field(..., description="Module title", min_length=1, max_length=200)
    summary: Optional[str] = Field(
        default=None, description="What this module covers", max_length=2000
    )
    order: int = Field(..., description="Position in the path, 1-based", ge=1)
    est_hours: float = Field(
        default=0.0, description="Estimated hours to complete", ge=0, le=1000
    )
    objectives: List[str] = Field(
        default_factory=list,
        description="Concrete things the learner can do after this module",
    )
    resources: List[Resource] = Field(
        default_factory=list, description="Study material for this module"
    )
    prerequisites: List[str] = Field(
        default_factory=list, description="Module ids that should come first"
    )
    status: ModuleStatus = Field(
        default=ModuleStatus.NOT_STARTED, description="Learner progress on this module"
    )
    hours_logged: float = Field(
        default=0.0, description="Actual hours logged against this module", ge=0
    )
    notes: Optional[str] = Field(
        default=None, description="Learner's running notes", max_length=4000
    )
    completed_at: Optional[str] = Field(
        default=None, description="ISO-8601 UTC timestamp of completion"
    )


class LearningPath(BaseModel):
    """A complete curriculum: metadata plus an ordered list of modules."""

    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    id: str = Field(..., description="Human-readable slug id, unique across the store")
    title: str = Field(..., description="Path title", min_length=1, max_length=200)
    topic: str = Field(..., description="Subject area", min_length=1, max_length=200)
    goal: Optional[str] = Field(
        default=None,
        description="What the learner wants to be able to do at the end",
        max_length=2000,
    )
    level: Level = Field(default=Level.BEGINNER, description="Target starting level")
    hours_per_week: float = Field(
        default=5.0, description="Time the learner can commit weekly", gt=0, le=168
    )
    modules: List[Module] = Field(default_factory=list, description="Ordered modules")
    sessions: List[StudySession] = Field(
        default_factory=list, description="Logged study sessions"
    )
    tags: List[str] = Field(default_factory=list, description="Free-form tags")
    created_at: str = Field(default_factory=utc_now, description="ISO-8601 UTC")
    updated_at: str = Field(default_factory=utc_now, description="ISO-8601 UTC")

    # ----------------------------- derived state ---------------------------- #

    def active_modules(self) -> List[Module]:
        """Modules that count toward completion (i.e. not skipped)."""
        return [m for m in self.modules if m.status is not ModuleStatus.SKIPPED]

    def progress(self) -> Dict[str, Any]:
        """Compute a progress summary for this path.

        Returns:
            dict: Keys are total_modules, completed, in_progress, not_started,
                skipped, percent_complete, est_hours_total,
                est_hours_remaining, hours_logged, est_weeks_remaining.
        """
        counts = {s.value: 0 for s in ModuleStatus}
        for m in self.modules:
            counts[m.status.value] += 1

        active = self.active_modules()
        denominator = len(active)
        percent = (
            round(100.0 * counts[ModuleStatus.COMPLETED.value] / denominator, 1)
            if denominator
            else 0.0
        )

        est_total = round(sum(m.est_hours for m in active), 1)
        est_remaining = round(
            sum(
                m.est_hours
                for m in active
                if m.status is not ModuleStatus.COMPLETED
            ),
            1,
        )
        hours_logged = round(sum(m.hours_logged for m in self.modules), 1)
        weeks_remaining = (
            round(est_remaining / self.hours_per_week, 1) if self.hours_per_week else None
        )

        return {
            "total_modules": len(self.modules),
            "completed": counts[ModuleStatus.COMPLETED.value],
            "in_progress": counts[ModuleStatus.IN_PROGRESS.value],
            "not_started": counts[ModuleStatus.NOT_STARTED.value],
            "skipped": counts[ModuleStatus.SKIPPED.value],
            "percent_complete": percent,
            "est_hours_total": est_total,
            "est_hours_remaining": est_remaining,
            "hours_logged": hours_logged,
            "est_weeks_remaining": weeks_remaining,
        }

    def next_module_id(self) -> str:
        """Generate the next free module id in the 'mN' sequence."""
        used = set()
        for m in self.modules:
            if m.id.startswith("m") and m.id[1:].isdigit():
                used.add(int(m.id[1:]))
        n = 1
        while n in used:
            n += 1
        return f"m{n}"

    def find_module(self, module_id: str) -> Optional[Module]:
        """Return the module with the given id, or None."""
        return next((m for m in self.modules if m.id == module_id), None)

    def unmet_prerequisites(self, module: Module) -> List[str]:
        """Return prerequisite module ids that are not yet completed."""
        unmet = []
        for pid in module.prerequisites:
            pre = self.find_module(pid)
            if pre is None:
                continue
            if pre.status not in (ModuleStatus.COMPLETED, ModuleStatus.SKIPPED):
                unmet.append(pid)
        return unmet
