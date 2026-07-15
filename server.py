"""learning_path_mcp — an MCP server for designing and tracking learning paths.

Design note
-----------
This server does not generate curricula. It has no model inside it and makes
no network calls. The *client* LLM designs the path — it already knows the
subject matter — and this server gives that design a schema, a memory, and a
progress engine.

That split is deliberate. A server that wrapped an LLM behind
`generate_path(topic)` would be a black box the agent could not refine,
re-order, or reason about. Instead every module is addressable, so the agent
can create a path, revise week 4, mark a module skipped, and ask what to
study next given three free hours.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, List, Optional

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, Field

from .formatting import (
    paginate,
    path_payload,
    render_module,
    render_path,
    render_path_summary,
    respond,
    to_json,
)
from .models import (
    LearningPath,
    Level,
    Module,
    ModuleStatus,
    Resource,
    ResponseFormat,
    StudySession,
    utc_now,
)
from .store import PathStore, StoreError

mcp = FastMCP("learning_path_mcp")

# Rebound by main() when --db-path is passed; tools read through _store().
_STORE: Optional[PathStore] = None

MAX_MODULES_PER_CALL = 40


def _store() -> PathStore:
    """Return the process-wide store, creating a default one on first use."""
    global _STORE
    if _STORE is None:
        _STORE = PathStore()
    return _STORE


def _error(exc: Exception) -> str:
    """Format an exception as an actionable message for the calling agent."""
    if isinstance(exc, StoreError):
        return f"Error: {exc}"
    if isinstance(exc, ValueError):
        return f"Error: invalid input — {exc}"
    if isinstance(exc, PermissionError):
        return (
            "Error: permission denied writing the learning path database. "
            "Set LEARNING_PATH_DB to a writable location and retry."
        )
    if isinstance(exc, OSError):
        return (
            f"Error: could not access the learning path database ({exc.strerror}). "
            "Check that LEARNING_PATH_DB points somewhere writable."
        )
    return f"Error: unexpected {type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------- #
# Input models
# --------------------------------------------------------------------------- #


class CreatePathInput(BaseModel):
    """Input for creating a new, empty learning path."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    title: str = Field(
        ...,
        description="Path title (e.g. 'Python for Data Analysis')",
        min_length=1,
        max_length=200,
    )
    topic: str = Field(
        ...,
        description="Subject area (e.g. 'python', 'AML compliance')",
        min_length=1,
        max_length=200,
    )
    goal: Optional[str] = Field(
        default=None,
        description="What the learner should be able to DO at the end. Concrete "
        "outcomes beat vague ones: 'ship a Flask API with tests' not 'learn Python'.",
        max_length=2000,
    )
    level: Level = Field(
        default=Level.BEGINNER, description="Starting level: beginner/intermediate/advanced"
    )
    hours_per_week: float = Field(
        default=5.0, description="Hours the learner can commit per week", gt=0, le=168
    )
    tags: List[str] = Field(default_factory=list, description="Free-form tags", max_length=10)
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN, description="'markdown' or 'json'"
    )


class ResourceInput(BaseModel):
    """A resource to attach to a module."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    title: str = Field(..., description="Resource title", min_length=1, max_length=200)
    kind: str = Field(
        default="other",
        description="course|book|docs|video|article|paper|exercise|project|other",
    )
    url: Optional[str] = Field(default=None, description="http(s) link", max_length=500)
    notes: Optional[str] = Field(
        default=None, description="How to use this resource", max_length=1000
    )


class ModuleInput(BaseModel):
    """A module to add to a path."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    title: str = Field(..., description="Module title", min_length=1, max_length=200)
    summary: Optional[str] = Field(
        default=None, description="What this module covers", max_length=2000
    )
    est_hours: float = Field(
        default=0.0, description="Estimated hours to complete", ge=0, le=1000
    )
    objectives: List[str] = Field(
        default_factory=list,
        description="Concrete capabilities gained (e.g. 'write a groupby aggregation')",
        max_length=15,
    )
    resources: List[ResourceInput] = Field(
        default_factory=list, description="Study material", max_length=15
    )
    prerequisites: List[str] = Field(
        default_factory=list,
        description="Module ids that must come first (e.g. ['m1','m2'])",
        max_length=10,
    )


class AddModulesInput(BaseModel):
    """Input for appending modules to an existing path."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    path_id: str = Field(..., description="Target path id", min_length=1)
    modules: List[ModuleInput] = Field(
        ...,
        description="Modules to append, in study order",
        min_length=1,
        max_length=MAX_MODULES_PER_CALL,
    )
    response_format: ResponseFormat = Field(default=ResponseFormat.MARKDOWN)


class ListPathsInput(BaseModel):
    """Input for listing stored paths."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    topic_contains: Optional[str] = Field(
        default=None, description="Case-insensitive filter on topic/title", max_length=100
    )
    tag: Optional[str] = Field(default=None, description="Only paths with this tag", max_length=50)
    limit: int = Field(default=20, description="Max results", ge=1, le=100)
    offset: int = Field(default=0, description="Results to skip", ge=0)
    response_format: ResponseFormat = Field(default=ResponseFormat.MARKDOWN)


class GetPathInput(BaseModel):
    """Input for fetching a single path."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    path_id: str = Field(..., description="Path id", min_length=1)
    verbose: bool = Field(
        default=True,
        description="Include objectives/resources per module. Set false for a compact outline.",
    )
    response_format: ResponseFormat = Field(default=ResponseFormat.MARKDOWN)


class UpdateModuleInput(BaseModel):
    """Input for updating a module's progress or content."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    path_id: str = Field(..., description="Path id", min_length=1)
    module_id: str = Field(..., description="Module id (e.g. 'm3')", min_length=1)
    status: Optional[ModuleStatus] = Field(
        default=None, description="not_started|in_progress|completed|skipped"
    )
    notes: Optional[str] = Field(
        default=None, description="Replace the module's notes", max_length=4000
    )
    est_hours: Optional[float] = Field(
        default=None, description="Revise the hour estimate", ge=0, le=1000
    )
    add_resources: List[ResourceInput] = Field(
        default_factory=list, description="Resources to append", max_length=10
    )
    response_format: ResponseFormat = Field(default=ResponseFormat.MARKDOWN)


class LogSessionInput(BaseModel):
    """Input for logging study time."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    path_id: str = Field(..., description="Path id", min_length=1)
    module_id: str = Field(..., description="Module studied", min_length=1)
    hours: float = Field(..., description="Hours studied in this session", gt=0, le=24)
    notes: Optional[str] = Field(
        default=None, description="What was covered, what got stuck", max_length=2000
    )
    mark_in_progress: bool = Field(
        default=True,
        description="Flip a not_started module to in_progress automatically",
    )
    response_format: ResponseFormat = Field(default=ResponseFormat.MARKDOWN)


class NextUpInput(BaseModel):
    """Input for asking what to study next."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    path_id: str = Field(..., description="Path id", min_length=1)
    hours_available: Optional[float] = Field(
        default=None,
        description="Time on hand right now. Filters to what actually fits.",
        gt=0,
        le=168,
    )
    limit: int = Field(default=3, description="Max suggestions", ge=1, le=10)
    response_format: ResponseFormat = Field(default=ResponseFormat.MARKDOWN)


class ReorderInput(BaseModel):
    """Input for reordering a path's modules."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    path_id: str = Field(..., description="Path id", min_length=1)
    module_ids: List[str] = Field(
        ...,
        description="ALL module ids of the path, in the new study order",
        min_length=1,
        max_length=200,
    )
    response_format: ResponseFormat = Field(default=ResponseFormat.MARKDOWN)


class DeletePathInput(BaseModel):
    """Input for permanently deleting a path."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    path_id: str = Field(..., description="Path id to delete", min_length=1)
    confirm: bool = Field(
        ...,
        description="Must be true. Deletion is permanent and removes all logged progress.",
    )


class StatsInput(BaseModel):
    """Input for cross-path statistics."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    response_format: ResponseFormat = Field(default=ResponseFormat.MARKDOWN)


# --------------------------------------------------------------------------- #
# Tools — write
# --------------------------------------------------------------------------- #


@mcp.tool(
    name="lp_create_path",
    annotations={
        "title": "Create Learning Path",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": False,
    },
)
async def lp_create_path(params: CreatePathInput) -> str:
    """Create a new, empty learning path and return its generated id.

    Call this first, then lp_add_modules to fill in the curriculum you design.
    The id is a slug derived from the title (e.g. 'Python for Data Analysis'
    -> 'python-for-data-analysis'), suffixed with -2, -3 ... on collision.

    Args:
        params (CreatePathInput): Validated input containing:
            - title (str): Path title
            - topic (str): Subject area
            - goal (Optional[str]): Concrete target outcome
            - level (Level): beginner|intermediate|advanced
            - hours_per_week (float): Weekly time budget
            - tags (List[str]): Free-form tags
            - response_format (ResponseFormat): markdown|json

    Returns:
        str: Markdown confirmation, or JSON of the created path with keys
            id, title, topic, goal, level, hours_per_week, modules, sessions,
            tags, created_at, updated_at, progress.
    """
    try:
        store = _store()
        path = LearningPath(
            id=store.allocate_id(params.title),
            title=params.title,
            topic=params.topic,
            goal=params.goal,
            level=params.level,
            hours_per_week=params.hours_per_week,
            tags=params.tags,
        )
        store.save(path)
        md = (
            f"Created learning path **{path.title}** with id `{path.id}`.\n\n"
            f"Next: design the curriculum and add it with `lp_add_modules` "
            f"(path_id=`{path.id}`). At {path.hours_per_week:g}h/week, aim modules "
            f"at roughly {path.hours_per_week:g}h each so one module ≈ one week."
        )
        return respond(params.response_format, md, path_payload(path))
    except Exception as exc:  # noqa: BLE001 - surfaced to the agent as text
        return _error(exc)


@mcp.tool(
    name="lp_add_modules",
    annotations={
        "title": "Add Modules to Path",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": False,
    },
)
async def lp_add_modules(params: AddModulesInput) -> str:
    """Append modules to a path, in study order. Ids are assigned automatically.

    Design the whole curriculum yourself, then submit it in one call. Modules
    are appended after any that already exist; ordering is contiguous and
    1-based. Prerequisites reference module ids ('m1'), so when adding a batch
    that depends on itself, add the earlier modules first or call twice.

    Args:
        params (AddModulesInput): Validated input containing:
            - path_id (str): Target path
            - modules (List[ModuleInput]): Each with title, summary, est_hours,
              objectives, resources, prerequisites
            - response_format (ResponseFormat): markdown|json

    Returns:
        str: Markdown of the updated path, or JSON with keys path_id,
            added (list of {id, title, order}), progress.
    """
    try:
        store = _store()
        path = store.get(params.path_id)
        known_ids = {m.id for m in path.modules}
        next_order = max((m.order for m in path.modules), default=0) + 1

        added: List[Dict[str, Any]] = []
        for spec in params.modules:
            for pid in spec.prerequisites:
                if pid not in known_ids:
                    return (
                        f"Error: module '{spec.title}' lists prerequisite '{pid}', "
                        f"which does not exist in path '{path.id}'. Known module ids: "
                        f"{', '.join(sorted(known_ids)) or 'none'}. Add prerequisite "
                        f"modules first, then reference their ids."
                    )
            module = Module(
                id=path.next_module_id(),
                title=spec.title,
                summary=spec.summary,
                order=next_order,
                est_hours=spec.est_hours,
                objectives=spec.objectives,
                resources=[Resource(**r.model_dump()) for r in spec.resources],
                prerequisites=spec.prerequisites,
            )
            path.modules.append(module)
            known_ids.add(module.id)
            added.append({"id": module.id, "title": module.title, "order": module.order})
            next_order += 1

        store.save(path)
        md = f"Added {len(added)} module(s) to `{path.id}`.\n\n" + render_path(path)
        return respond(
            params.response_format,
            md,
            {"path_id": path.id, "added": added, "progress": path.progress()},
        )
    except Exception as exc:  # noqa: BLE001
        return _error(exc)


@mcp.tool(
    name="lp_update_module",
    annotations={
        "title": "Update Module",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def lp_update_module(params: UpdateModuleInput) -> str:
    """Update a module's status, notes, hour estimate, or resources.

    Setting status='completed' stamps completed_at. Marking a module complete
    while its prerequisites are unfinished is allowed but reported back, since
    it usually means the path order needs revising.

    Args:
        params (UpdateModuleInput): Validated input containing:
            - path_id (str), module_id (str)
            - status (Optional[ModuleStatus]): new status
            - notes (Optional[str]): replaces existing notes
            - est_hours (Optional[float]): revised estimate
            - add_resources (List[ResourceInput]): resources to append
            - response_format (ResponseFormat): markdown|json

    Returns:
        str: Markdown of the updated module plus path progress, or JSON with
            keys path_id, module, progress, warnings.
    """
    try:
        store = _store()
        path = store.get(params.path_id)
        module = path.find_module(params.module_id)
        if module is None:
            ids = ", ".join(f"'{m.id}'" for m in path.modules) or "none"
            return (
                f"Error: path '{path.id}' has no module '{params.module_id}'. "
                f"Valid module ids: {ids}."
            )

        warnings: List[str] = []
        if params.status is not None:
            if params.status is ModuleStatus.COMPLETED:
                unmet = path.unmet_prerequisites(module)
                if unmet:
                    warnings.append(
                        f"Completed out of order — prerequisites still open: "
                        f"{', '.join(unmet)}"
                    )
                module.completed_at = utc_now()
            else:
                module.completed_at = None
            module.status = params.status

        if params.notes is not None:
            module.notes = params.notes
        if params.est_hours is not None:
            module.est_hours = params.est_hours
        for r in params.add_resources:
            module.resources.append(Resource(**r.model_dump()))

        store.save(path)
        p = path.progress()
        md_lines = [
            f"Updated `{module.id}` in `{path.id}`.",
            "",
            render_module(module, path),
            "",
            f"Path progress: {p['percent_complete']}% "
            f"({p['completed']}/{len(path.active_modules())}), "
            f"{p['est_hours_remaining']:g}h remaining.",
        ]
        md_lines.extend(f"\n⚠ {w}" for w in warnings)
        return respond(
            params.response_format,
            "\n".join(md_lines),
            {
                "path_id": path.id,
                "module": module.model_dump(mode="json"),
                "progress": p,
                "warnings": warnings,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return _error(exc)


@mcp.tool(
    name="lp_log_session",
    annotations={
        "title": "Log Study Session",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": False,
    },
)
async def lp_log_session(params: LogSessionInput) -> str:
    """Log study time against a module and return recalibrated pacing.

    Logged hours accumulate on the module and drive the estimate-vs-actual
    signal, which is the honest answer to 'am I on track?'.

    Args:
        params (LogSessionInput): Validated input containing:
            - path_id (str), module_id (str)
            - hours (float): hours studied, 0 < h <= 24
            - notes (Optional[str]): session notes
            - mark_in_progress (bool): auto-flip not_started -> in_progress
            - response_format (ResponseFormat): markdown|json

    Returns:
        str: Markdown pacing summary, or JSON with keys path_id, module_id,
            hours_logged_total, est_hours, pace, progress.
    """
    try:
        store = _store()
        path = store.get(params.path_id)
        module = path.find_module(params.module_id)
        if module is None:
            ids = ", ".join(f"'{m.id}'" for m in path.modules) or "none"
            return (
                f"Error: path '{path.id}' has no module '{params.module_id}'. "
                f"Valid module ids: {ids}."
            )

        module.hours_logged = round(module.hours_logged + params.hours, 2)
        if params.mark_in_progress and module.status is ModuleStatus.NOT_STARTED:
            module.status = ModuleStatus.IN_PROGRESS
        path.sessions.append(
            StudySession(
                module_id=module.id, hours=params.hours, notes=params.notes
            )
        )
        store.save(path)

        pace = None
        if module.est_hours:
            ratio = module.hours_logged / module.est_hours
            pace = (
                "over estimate"
                if ratio > 1.15
                else "on estimate"
                if ratio >= 0.85
                else "under estimate"
            )

        p = path.progress()
        md = [
            f"Logged {params.hours:g}h on **{module.title}** (`{module.id}`).",
            f"Module total: {module.hours_logged:g}h"
            + (f" of ~{module.est_hours:g}h est — {pace}." if pace else "."),
            f"Path: {p['hours_logged']:g}h logged, {p['est_hours_remaining']:g}h est remaining"
            + (
                f" (~{p['est_weeks_remaining']:g} weeks at {path.hours_per_week:g}h/week)."
                if p["est_weeks_remaining"] is not None
                else "."
            ),
        ]
        return respond(
            params.response_format,
            "\n".join(md),
            {
                "path_id": path.id,
                "module_id": module.id,
                "hours_logged_total": module.hours_logged,
                "est_hours": module.est_hours,
                "pace": pace,
                "progress": p,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return _error(exc)


@mcp.tool(
    name="lp_reorder_modules",
    annotations={
        "title": "Reorder Modules",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def lp_reorder_modules(params: ReorderInput) -> str:
    """Reorder a path's modules. Pass every module id in the new study order.

    Requires the complete id list so the result is unambiguous — a partial
    list is rejected rather than guessed at.

    Args:
        params (ReorderInput): Validated input containing:
            - path_id (str)
            - module_ids (List[str]): ALL module ids, new order
            - response_format (ResponseFormat): markdown|json

    Returns:
        str: Markdown of the reordered path, or JSON with keys path_id, order.
    """
    try:
        store = _store()
        path = store.get(params.path_id)
        current = {m.id for m in path.modules}
        given = list(params.module_ids)

        if len(set(given)) != len(given):
            return "Error: module_ids contains duplicates. Each id must appear once."
        if set(given) != current:
            missing = sorted(current - set(given))
            unknown = sorted(set(given) - current)
            bits = []
            if missing:
                bits.append(f"missing: {', '.join(missing)}")
            if unknown:
                bits.append(f"unknown: {', '.join(unknown)}")
            return (
                "Error: module_ids must list every module in the path exactly once "
                f"({'; '.join(bits)}). Call lp_get_path to see the current ids."
            )

        position = {mid: i + 1 for i, mid in enumerate(given)}
        for m in path.modules:
            m.order = position[m.id]
        path.modules.sort(key=lambda m: m.order)
        store.save(path)

        return respond(
            params.response_format,
            f"Reordered `{path.id}`.\n\n" + render_path(path, verbose=False),
            {"path_id": path.id, "order": given},
        )
    except Exception as exc:  # noqa: BLE001
        return _error(exc)


@mcp.tool(
    name="lp_delete_path",
    annotations={
        "title": "Delete Learning Path",
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def lp_delete_path(params: DeletePathInput) -> str:
    """Permanently delete a learning path and all its logged progress.

    Irreversible. Requires confirm=true. Ask the user before calling this.

    Args:
        params (DeletePathInput): Validated input containing:
            - path_id (str): Path to delete
            - confirm (bool): Must be true

    Returns:
        str: Confirmation message, or an error explaining what to fix.
    """
    try:
        if not params.confirm:
            return (
                "Error: deletion not confirmed. This permanently removes the path and "
                "all logged study history. Re-call with confirm=true only after the "
                "user has explicitly agreed."
            )
        store = _store()
        path = store.get(params.path_id)
        title = path.title
        hours = path.progress()["hours_logged"]
        store.delete(params.path_id)
        return (
            f"Deleted learning path '{title}' (`{params.path_id}`), "
            f"including {hours:g}h of logged study history."
        )
    except Exception as exc:  # noqa: BLE001
        return _error(exc)


# --------------------------------------------------------------------------- #
# Tools — read
# --------------------------------------------------------------------------- #


@mcp.tool(
    name="lp_list_paths",
    annotations={
        "title": "List Learning Paths",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def lp_list_paths(params: ListPathsInput) -> str:
    """List stored learning paths with progress, newest first.

    Args:
        params (ListPathsInput): Validated input containing:
            - topic_contains (Optional[str]): case-insensitive title/topic filter
            - tag (Optional[str]): exact tag filter
            - limit (int): page size, 1-100, default 20
            - offset (int): results to skip
            - response_format (ResponseFormat): markdown|json

    Returns:
        str: Markdown list, or JSON with keys total, count, offset, items,
            has_more, next_offset — each item having id, title, topic, level,
            progress.
    """
    try:
        paths = _store().list_paths()
        if params.topic_contains:
            needle = params.topic_contains.lower()
            paths = [
                p
                for p in paths
                if needle in p.topic.lower() or needle in p.title.lower()
            ]
        if params.tag:
            paths = [p for p in paths if params.tag in p.tags]

        page = paginate(paths, params.limit, params.offset)
        items = [
            {
                "id": p.id,
                "title": p.title,
                "topic": p.topic,
                "level": p.level.value,
                "tags": p.tags,
                "created_at": p.created_at,
                "progress": p.progress(),
            }
            for p in page["items"]
        ]

        if not page["items"]:
            md = "No learning paths match. Use `lp_create_path` to start one."
        else:
            header = f"**{page['total']} path(s)**"
            if page["has_more"]:
                header += (
                    f" — showing {page['count']} from offset {page['offset']}; "
                    f"next_offset={page['next_offset']}"
                )
            md = header + "\n\n" + "\n".join(render_path_summary(p) for p in page["items"])

        return respond(params.response_format, md, {**page, "items": items})
    except Exception as exc:  # noqa: BLE001
        return _error(exc)


@mcp.tool(
    name="lp_get_path",
    annotations={
        "title": "Get Learning Path",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def lp_get_path(params: GetPathInput) -> str:
    """Fetch one learning path in full, with per-module progress.

    Args:
        params (GetPathInput): Validated input containing:
            - path_id (str): Path id
            - verbose (bool): include objectives/resources per module
            - response_format (ResponseFormat): markdown|json

    Returns:
        str: Markdown rendering, or JSON of the path with keys id, title,
            topic, goal, level, hours_per_week, modules, sessions, tags,
            created_at, updated_at, progress.
    """
    try:
        path = _store().get(params.path_id)
        return respond(
            params.response_format,
            render_path(path, verbose=params.verbose),
            path_payload(path),
        )
    except Exception as exc:  # noqa: BLE001
        return _error(exc)


@mcp.tool(
    name="lp_next_up",
    annotations={
        "title": "What To Study Next",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def lp_next_up(params: NextUpInput) -> str:
    """Recommend what to study next, respecting order and prerequisites.

    In-progress modules are surfaced before untouched ones — finishing beats
    starting. If hours_available is given, each suggestion is marked as fitting
    the session or not, using remaining estimated hours.

    Args:
        params (NextUpInput): Validated input containing:
            - path_id (str)
            - hours_available (Optional[float]): time on hand right now
            - limit (int): max suggestions, 1-10, default 3
            - response_format (ResponseFormat): markdown|json

    Returns:
        str: Markdown suggestions, or JSON with keys path_id, hours_available,
            suggestions (each with module_id, title, status, est_hours,
            hours_remaining, fits_session, blocked_by), all_done.
    """
    try:
        path = _store().get(params.path_id)
        candidates = [
            m
            for m in sorted(path.modules, key=lambda x: x.order)
            if m.status in (ModuleStatus.IN_PROGRESS, ModuleStatus.NOT_STARTED)
        ]
        # Finish what's started before opening something new.
        candidates.sort(
            key=lambda m: (0 if m.status is ModuleStatus.IN_PROGRESS else 1, m.order)
        )

        ready = [m for m in candidates if not path.unmet_prerequisites(m)]
        blocked = [m for m in candidates if path.unmet_prerequisites(m)]
        chosen = ready[: params.limit]

        suggestions = []
        for m in chosen:
            remaining = max(m.est_hours - m.hours_logged, 0.0) if m.est_hours else None
            fits = (
                None
                if params.hours_available is None or remaining is None
                else remaining <= params.hours_available
            )
            suggestions.append(
                {
                    "module_id": m.id,
                    "title": m.title,
                    "status": m.status.value,
                    "est_hours": m.est_hours,
                    "hours_remaining": None if remaining is None else round(remaining, 1),
                    "fits_session": fits,
                    "blocked_by": [],
                }
            )

        all_done = not candidates
        if all_done:
            md = (
                f"**{path.title}** is complete — every module is finished or skipped. "
                f"{path.progress()['hours_logged']:g}h logged in total."
            )
        elif not chosen:
            md = (
                "Nothing is unblocked. Every remaining module is waiting on unfinished "
                "prerequisites:\n"
                + "\n".join(
                    f"- `{m.id}` {m.title} — needs {', '.join(path.unmet_prerequisites(m))}"
                    for m in blocked[: params.limit]
                )
                + "\n\nUse `lp_reorder_modules` or complete the prerequisites first."
            )
        else:
            lines = [f"**Next up in {path.title}**", ""]
            for s in suggestions:
                bit = f"- `{s['module_id']}` **{s['title']}** ({s['status']})"
                if s["hours_remaining"] is not None:
                    bit += f" — ~{s['hours_remaining']:g}h left"
                if s["fits_session"] is True:
                    bit += " ✓ fits your session"
                elif s["fits_session"] is False:
                    bit += " — longer than the time you have; plan a partial pass"
                lines.append(bit)
            if params.hours_available:
                lines.append("")
                lines.append(f"_Filtered against {params.hours_available:g}h available._")
            md = "\n".join(lines)

        return respond(
            params.response_format,
            md,
            {
                "path_id": path.id,
                "hours_available": params.hours_available,
                "suggestions": suggestions,
                "all_done": all_done,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return _error(exc)


@mcp.tool(
    name="lp_stats",
    annotations={
        "title": "Learning Stats",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    },
)
async def lp_stats(params: StatsInput) -> str:
    """Aggregate progress across every stored learning path.

    Args:
        params (StatsInput): Validated input containing:
            - response_format (ResponseFormat): markdown|json

    Returns:
        str: Markdown summary, or JSON with keys path_count, total_modules,
            completed_modules, hours_logged, est_hours_remaining,
            estimate_accuracy, paths_complete, per_path.
    """
    try:
        paths = _store().list_paths()
        if not paths:
            return respond(
                params.response_format,
                "No learning paths yet. Use `lp_create_path` to start one.",
                {"path_count": 0, "per_path": []},
            )

        per_path = [{"id": p.id, "title": p.title, **p.progress()} for p in paths]
        total_modules = sum(x["total_modules"] for x in per_path)
        completed = sum(x["completed"] for x in per_path)
        hours_logged = round(sum(x["hours_logged"] for x in per_path), 1)
        remaining = round(sum(x["est_hours_remaining"] for x in per_path), 1)
        complete_paths = sum(1 for x in per_path if x["percent_complete"] == 100.0)

        # Estimate accuracy: logged vs estimated on finished modules only —
        # comparing against unfinished work would flatter the number.
        est_done = sum(
            m.est_hours
            for p in paths
            for m in p.modules
            if m.status is ModuleStatus.COMPLETED
        )
        logged_done = sum(
            m.hours_logged
            for p in paths
            for m in p.modules
            if m.status is ModuleStatus.COMPLETED
        )
        accuracy = round(logged_done / est_done, 2) if est_done else None

        payload = {
            "path_count": len(paths),
            "total_modules": total_modules,
            "completed_modules": completed,
            "hours_logged": hours_logged,
            "est_hours_remaining": remaining,
            "estimate_accuracy": accuracy,
            "paths_complete": complete_paths,
            "per_path": per_path,
        }

        md = [
            "# Learning stats",
            "",
            f"- **Paths:** {len(paths)} ({complete_paths} complete)",
            f"- **Modules:** {completed}/{total_modules} done",
            f"- **Hours logged:** {hours_logged:g}",
            f"- **Estimated remaining:** {remaining:g}h",
        ]
        if accuracy is not None:
            verdict = (
                "you under-estimate"
                if accuracy > 1.15
                else "you over-estimate"
                if accuracy < 0.85
                else "your estimates are well calibrated"
            )
            md.append(
                f"- **Estimate accuracy:** {accuracy:g}× on completed modules — {verdict}."
            )
        md += ["", "## Per path", ""]
        md += [render_path_summary(p) for p in paths]
        return respond(params.response_format, "\n".join(md), payload)
    except Exception as exc:  # noqa: BLE001
        return _error(exc)


# --------------------------------------------------------------------------- #
# Resource + prompt
# --------------------------------------------------------------------------- #


@mcp.resource("learningpath://{path_id}")
async def learning_path_resource(path_id: str) -> str:
    """Expose a learning path as a readable markdown resource.

    Lets a client pull a path into context without spending a tool call.

    Args:
        path_id (str): Path id.

    Returns:
        str: Markdown rendering of the path, or an error message.
    """
    try:
        return render_path(_store().get(path_id))
    except Exception as exc:  # noqa: BLE001
        return _error(exc)


@mcp.prompt(name="design_learning_path")
def design_learning_path(
    topic: str, level: str = "beginner", hours_per_week: str = "5"
) -> str:
    """Scaffold for designing a rigorous learning path on a topic.

    Args:
        topic (str): Subject to learn.
        level (str): beginner|intermediate|advanced.
        hours_per_week (str): Weekly time budget.

    Returns:
        str: A prompt instructing the model how to design and store the path.
    """
    return f"""Design a learning path for: {topic}
Starting level: {level}. Time budget: {hours_per_week} hours/week.

Before designing, ask me anything genuinely load-bearing you can't infer —
above all what I want to *do* with this, and what I already know. One round of
questions, not an interrogation.

Then:
1. Call lp_create_path with a concrete, outcome-shaped goal.
2. Design the curriculum yourself, then submit it via lp_add_modules.

Hold the design to this standard:
- Size each module to roughly one week at {hours_per_week}h, so pace is legible.
- Objectives must be demonstrable ("parse a CSV and chart a rolling mean"),
  never vague ("understand pandas"). If it can't be demonstrated, it can't be
  assessed, and I won't know whether I've learned it.
- Every module earns its place. Cut anything that's there for completeness
  rather than capability — a shorter path I finish beats a thorough one I abandon.
- Order by dependency, and encode real dependencies in `prerequisites`.
- Prefer primary sources and one strong resource per module over a link dump.
- Include at least one build-something module. Recall fades; artifacts don't.

Finally, show me the path and tell me plainly what it does NOT cover, so I know
the shape of the gap I'm choosing.
"""


# --------------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------------- #


def main() -> None:
    """CLI entrypoint. Runs the server over stdio by default."""
    global _STORE

    parser = argparse.ArgumentParser(
        prog="learning-path-mcp",
        description="MCP server for designing and tracking learning paths.",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Path to the JSON database "
        "(default: $LEARNING_PATH_DB or ~/.learning_path_mcp/paths.json)",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="Transport to serve on (default: stdio)",
    )
    args = parser.parse_args()

    _STORE = PathStore(args.db_path) if args.db_path else PathStore()
    # stdio transport owns stdout — anything chatty must go to stderr.
    print(f"learning_path_mcp: db={_STORE.db_path}", file=sys.stderr)

    if args.transport == "streamable-http":
        mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
