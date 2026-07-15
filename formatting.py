"""Response rendering shared by every tool.

Two formats, one code path each. Markdown is the default because the
consumer is usually an LLM relaying to a human; JSON is there for
programmatic composition.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .models import LearningPath, Module, ModuleStatus, ResponseFormat

STATUS_MARK = {
    ModuleStatus.NOT_STARTED: "[ ]",
    ModuleStatus.IN_PROGRESS: "[~]",
    ModuleStatus.COMPLETED: "[x]",
    ModuleStatus.SKIPPED: "[-]",
}


def to_json(payload: Any) -> str:
    """Serialise any payload to indented JSON."""
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str)


def _progress_bar(percent: float, width: int = 20) -> str:
    """Render a fixed-width text progress bar."""
    filled = int(round(width * percent / 100.0))
    return "#" * filled + "." * (width - filled)


def render_module(module: Module, path: LearningPath, verbose: bool = True) -> str:
    """Render a single module as markdown."""
    mark = STATUS_MARK[module.status]
    head = f"{mark} **{module.order}. {module.title}** `{module.id}`"
    meta = []
    if module.est_hours:
        meta.append(f"~{module.est_hours:g}h est")
    if module.hours_logged:
        meta.append(f"{module.hours_logged:g}h logged")
    if module.prerequisites:
        meta.append("after " + ", ".join(f"`{p}`" for p in module.prerequisites))
    if meta:
        head += f"  _({'; '.join(meta)})_"

    lines = [head]
    if not verbose:
        return lines[0]

    if module.summary:
        lines.append(f"    {module.summary}")
    if module.objectives:
        lines.append("    Objectives:")
        lines.extend(f"      - {o}" for o in module.objectives)
    if module.resources:
        lines.append("    Resources:")
        for r in module.resources:
            bit = f"      - ({r.kind.value}) {r.title}"
            if r.url:
                bit += f" — {r.url}"
            lines.append(bit)
            if r.notes:
                lines.append(f"          {r.notes}")
    if module.notes:
        lines.append(f"    Notes: {module.notes}")

    unmet = path.unmet_prerequisites(module)
    if unmet:
        lines.append(f"    ⚠ Blocked by incomplete: {', '.join(unmet)}")
    return "\n".join(lines)


def render_path(path: LearningPath, verbose: bool = True) -> str:
    """Render a full learning path as markdown."""
    p = path.progress()
    lines = [
        f"# {path.title}  `{path.id}`",
        "",
        f"**Topic:** {path.topic}  |  **Level:** {path.level.value}  "
        f"|  **Budget:** {path.hours_per_week:g}h/week",
    ]
    if path.goal:
        lines.append(f"**Goal:** {path.goal}")
    if path.tags:
        lines.append(f"**Tags:** {', '.join(path.tags)}")

    lines += [
        "",
        f"`{_progress_bar(p['percent_complete'])}` {p['percent_complete']}% "
        f"({p['completed']}/{len(path.active_modules())} modules)",
        "",
        f"- Remaining: {p['est_hours_remaining']:g}h of {p['est_hours_total']:g}h est"
        + (
            f" (~{p['est_weeks_remaining']:g} weeks at current budget)"
            if p["est_weeks_remaining"] is not None
            else ""
        ),
        f"- Logged: {p['hours_logged']:g}h",
    ]
    if p["skipped"]:
        lines.append(f"- Skipped: {p['skipped']} module(s)")

    lines += ["", "## Modules", ""]
    if not path.modules:
        lines.append("_No modules yet. Use `lp_add_modules` to design the curriculum._")
    else:
        for m in sorted(path.modules, key=lambda x: x.order):
            lines.append(render_module(m, path, verbose=verbose))
            lines.append("")
    return "\n".join(lines).rstrip()


def render_path_summary(path: LearningPath) -> str:
    """Render a one-line summary of a path, for list views."""
    p = path.progress()
    return (
        f"- **{path.title}** `{path.id}` — {path.topic} / {path.level.value} — "
        f"{p['percent_complete']}% ({p['completed']}/{len(path.active_modules())}), "
        f"{p['est_hours_remaining']:g}h left"
    )


def path_payload(path: LearningPath) -> Dict[str, Any]:
    """Build the canonical JSON payload for a path (model + derived progress)."""
    data = path.model_dump(mode="json")
    data["progress"] = path.progress()
    return data


def respond(
    fmt: ResponseFormat,
    markdown: str,
    payload: Any,
) -> str:
    """Return either the markdown or the JSON rendering.

    Args:
        fmt (ResponseFormat): Requested format.
        markdown (str): Pre-rendered markdown.
        payload (Any): JSON-serialisable structure.

    Returns:
        str: The chosen rendering.
    """
    return markdown if fmt is ResponseFormat.MARKDOWN else to_json(payload)


def paginate(
    items: List[Any], limit: int, offset: int
) -> Dict[str, Any]:
    """Slice a list and return it with standard pagination metadata.

    Args:
        items (List[Any]): Full result set.
        limit (int): Page size.
        offset (int): Number of items to skip.

    Returns:
        dict: Keys total, count, offset, items, has_more, next_offset.
    """
    total = len(items)
    page = items[offset : offset + limit]
    has_more = total > offset + len(page)
    return {
        "total": total,
        "count": len(page),
        "offset": offset,
        "items": page,
        "has_more": has_more,
        "next_offset": offset + len(page) if has_more else None,
    }
