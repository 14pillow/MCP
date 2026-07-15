"""End-to-end smoke test: drives every tool through the FastMCP layer.

Run: .venv/bin/python test_smoke.py
Uses a throwaway database so it never touches real data.
"""

import asyncio
import json
import tempfile
from pathlib import Path

import learning_path_mcp.server as srv
from learning_path_mcp.store import PathStore

FAILURES = []


def check(label, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {label}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(label)


async def call(name, args):
    """Invoke a tool the way a real MCP client would."""
    result = await srv.mcp.call_tool(name, args)
    # FastMCP returns (content_blocks, structured) across recent versions.
    blocks = result[0] if isinstance(result, tuple) else result
    return blocks[0].text


async def main():
    tmp = Path(tempfile.mkdtemp()) / "paths.json"
    srv._STORE = PathStore(tmp)
    print(f"db: {tmp}\n")

    # ---- registration -----------------------------------------------------
    print("Tool registration")
    tools = await srv.mcp.list_tools()
    names = {t.name for t in tools}
    expected = {
        "lp_create_path", "lp_add_modules", "lp_list_paths", "lp_get_path",
        "lp_update_module", "lp_log_session", "lp_next_up",
        "lp_reorder_modules", "lp_delete_path", "lp_stats",
    }
    check("all 10 tools registered", expected <= names, f"missing {expected - names}")
    check("every tool has a description", all(t.description for t in tools))
    check("every tool has an inputSchema", all(t.inputSchema for t in tools))
    prompts = await srv.mcp.list_prompts()
    check("prompt registered", any(p.name == "design_learning_path" for p in prompts))

    # ---- create -----------------------------------------------------------
    print("\nlp_create_path")
    out = await call("lp_create_path", {"params": {
        "title": "Python for Data Analysis", "topic": "python",
        "goal": "Ship a reproducible analysis notebook", "level": "beginner",
        "hours_per_week": 6, "tags": ["data"], "response_format": "json",
    }})
    path = json.loads(out)
    pid = path["id"]
    check("slug id generated", pid == "python-for-data-analysis", pid)
    check("progress block present", "progress" in path)

    # id collision handling
    out2 = await call("lp_create_path", {"params": {
        "title": "Python for Data Analysis", "topic": "python",
        "response_format": "json",
    }})
    check("collision suffixed", json.loads(out2)["id"] == "python-for-data-analysis-2")

    # ---- add modules ------------------------------------------------------
    print("\nlp_add_modules")
    out = await call("lp_add_modules", {"params": {
        "path_id": pid,
        "modules": [
            {"title": "Python fundamentals", "est_hours": 6,
             "objectives": ["write a function with type hints"],
             "resources": [{"title": "Python docs", "kind": "docs",
                            "url": "https://docs.python.org/3/"}]},
            {"title": "pandas basics", "est_hours": 6,
             "objectives": ["load a CSV and group by a column"]},
            {"title": "Visualisation", "est_hours": 5},
        ],
        "response_format": "json",
    }})
    added = json.loads(out)["added"]
    check("3 modules added", len(added) == 3)
    check("ids sequential", [m["id"] for m in added] == ["m1", "m2", "m3"])
    check("order 1-based", [m["order"] for m in added] == [1, 2, 3])

    # second batch, with a prerequisite on the first batch
    out = await call("lp_add_modules", {"params": {
        "path_id": pid,
        "modules": [{"title": "Capstone project", "est_hours": 8,
                     "prerequisites": ["m2", "m3"]}],
        "response_format": "json",
    }})
    check("append continues order", json.loads(out)["added"][0]["order"] == 4)

    # bad prerequisite is rejected with a useful message
    out = await call("lp_add_modules", {"params": {
        "path_id": pid,
        "modules": [{"title": "Bogus", "prerequisites": ["m99"]}],
    }})
    check("unknown prereq rejected", out.startswith("Error:") and "m99" in out)
    check("rejection lists known ids", "m1" in out)

    # ---- next_up ----------------------------------------------------------
    print("\nlp_next_up")
    out = await call("lp_next_up", {"params": {"path_id": pid, "response_format": "json"}})
    nxt = json.loads(out)
    check("suggests m1 first", nxt["suggestions"][0]["module_id"] == "m1")
    check("capstone excluded (blocked)",
          "m4" not in [s["module_id"] for s in nxt["suggestions"]])

    out = await call("lp_next_up", {"params": {
        "path_id": pid, "hours_available": 2, "response_format": "json"}})
    check("fits_session false for 6h module vs 2h",
          json.loads(out)["suggestions"][0]["fits_session"] is False)

    # ---- log session ------------------------------------------------------
    print("\nlp_log_session")
    out = await call("lp_log_session", {"params": {
        "path_id": pid, "module_id": "m1", "hours": 3,
        "notes": "list comprehensions", "response_format": "json"}})
    sess = json.loads(out)
    check("hours accumulate", sess["hours_logged_total"] == 3)
    check("auto in_progress", srv._STORE.get(pid).find_module("m1").status.value == "in_progress")

    await call("lp_log_session", {"params": {"path_id": pid, "module_id": "m1", "hours": 4}})
    out = await call("lp_log_session", {"params": {
        "path_id": pid, "module_id": "m1", "hours": 1, "response_format": "json"}})
    check("pace flags over-estimate", json.loads(out)["pace"] == "over estimate")

    out = await call("lp_log_session", {"params": {
        "path_id": pid, "module_id": "nope", "hours": 1}})
    check("bad module id errors usefully", out.startswith("Error:") and "m1" in out)

    # ---- update -----------------------------------------------------------
    print("\nlp_update_module")
    out = await call("lp_update_module", {"params": {
        "path_id": pid, "module_id": "m1", "status": "completed",
        "response_format": "json"}})
    upd = json.loads(out)
    check("marked completed", upd["module"]["status"] == "completed")
    check("completed_at stamped", upd["module"]["completed_at"] is not None)
    check("no false warning", upd["warnings"] == [])
    check("progress recalculated", upd["progress"]["completed"] == 1)

    out = await call("lp_update_module", {"params": {
        "path_id": pid, "module_id": "m4", "status": "completed",
        "response_format": "json"}})
    check("out-of-order completion warns", len(json.loads(out)["warnings"]) == 1)

    # ---- skipped excluded from denominator --------------------------------
    print("\nskip semantics")
    await call("lp_update_module", {"params": {
        "path_id": pid, "module_id": "m3", "status": "skipped"}})
    p = srv._STORE.get(pid).progress()
    check("skipped drops out of denominator", p["skipped"] == 1 and p["percent_complete"] == 66.7,
          f"pct={p['percent_complete']}")

    # ---- reorder ----------------------------------------------------------
    print("\nlp_reorder_modules")
    out = await call("lp_reorder_modules", {"params": {
        "path_id": pid, "module_ids": ["m2", "m1", "m3", "m4"],
        "response_format": "json"}})
    check("reorder applied", json.loads(out)["order"] == ["m2", "m1", "m3", "m4"])
    check("m2 now first", srv._STORE.get(pid).find_module("m2").order == 1)

    out = await call("lp_reorder_modules", {"params": {
        "path_id": pid, "module_ids": ["m1", "m2"]}})
    check("partial reorder rejected", out.startswith("Error:") and "missing" in out)
    out = await call("lp_reorder_modules", {"params": {
        "path_id": pid, "module_ids": ["m1", "m1", "m2", "m3", "m4"]}})
    check("duplicate ids rejected", "duplicates" in out)

    # ---- list + pagination ------------------------------------------------
    print("\nlp_list_paths")
    out = await call("lp_list_paths", {"params": {"response_format": "json"}})
    lst = json.loads(out)
    check("both paths listed", lst["total"] == 2)
    out = await call("lp_list_paths", {"params": {"limit": 1, "response_format": "json"}})
    pg = json.loads(out)
    check("pagination has_more", pg["has_more"] is True and pg["next_offset"] == 1)
    out = await call("lp_list_paths", {"params": {"tag": "data", "response_format": "json"}})
    check("tag filter", json.loads(out)["total"] == 1)
    out = await call("lp_list_paths", {"params": {
        "topic_contains": "PYTHON", "response_format": "json"}})
    check("filter case-insensitive", json.loads(out)["total"] == 2)

    # ---- get + resource ---------------------------------------------------
    print("\nlp_get_path / resource")
    md = await call("lp_get_path", {"params": {"path_id": pid}})
    check("markdown renders title", "Python for Data Analysis" in md)
    check("markdown shows progress bar", "#" in md and "%" in md)
    out = await call("lp_get_path", {"params": {"path_id": "ghost"}})
    check("missing path errors with valid ids", "Error:" in out and pid in out)
    res = await srv.learning_path_resource(pid)
    check("resource renders path", "Python for Data Analysis" in res)

    # ---- stats ------------------------------------------------------------
    print("\nlp_stats")
    out = await call("lp_stats", {"params": {"response_format": "json"}})
    st = json.loads(out)
    check("counts paths", st["path_count"] == 2)
    check("aggregates logged hours", st["hours_logged"] == 8)
    check("estimate accuracy computed", st["estimate_accuracy"] is not None)

    # ---- delete -----------------------------------------------------------
    print("\nlp_delete_path")
    out = await call("lp_delete_path", {"params": {"path_id": pid, "confirm": False}})
    check("unconfirmed delete refused", out.startswith("Error:"))
    check("path survives refusal", srv._STORE.exists(pid))
    out = await call("lp_delete_path", {"params": {"path_id": pid, "confirm": True}})
    check("confirmed delete works", "Deleted" in out)
    check("path gone", not srv._STORE.exists(pid))

    # ---- persistence ------------------------------------------------------
    print("\npersistence")
    fresh = PathStore(tmp)
    check("survives a fresh store", len(fresh.list_paths()) == 1)
    check("db is valid json", isinstance(json.loads(tmp.read_text())["paths"], dict))

    print("\n" + "=" * 46)
    if FAILURES:
        print(f"{len(FAILURES)} FAILURE(S): {FAILURES}")
        raise SystemExit(1)
    print("All checks passed.")


if __name__ == "__main__":
    asyncio.run(main())
