# learning-path-mcp

An MCP server for designing and tracking structured learning paths.

## The design decision worth knowing

**This server has no LLM inside it.** It makes no network calls and holds no API key.

The obvious build is `generate_path(topic) -> curriculum`, with a model call buried in the server. That's the wrong shape. It makes the server a black box the agent can't refine, reorder, or reason about — and it duplicates knowledge the client model already has.

So the split is: **the client model designs the curriculum; this server gives that design a schema, a memory, and a progress engine.** Every module is individually addressable, which is what lets an agent create a path, revise week 4, skip a module you already know, and answer "what should I study tonight, I have two hours?"

Practical upshots: no API costs, works offline, your data is a JSON file you can read.

## Install

```bash
cd learning-path-mcp
python3 -m venv .venv
.venv/bin/pip install -e .
```

Requires Python 3.10+.

## Wire it into Claude Desktop

Add to `claude_desktop_config.json`:

- **macOS** — `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows** — `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "learning-path": {
      "command": "/absolute/path/to/learning-path-mcp/.venv/bin/python",
      "args": ["-m", "learning_path_mcp.server"],
      "env": {
        "LEARNING_PATH_DB": "/absolute/path/to/your/paths.json"
      }
    }
  }
}
```

Use absolute paths — the client doesn't inherit your shell. Restart Claude Desktop after editing. On Windows the command is `...\.venv\Scripts\python.exe`.

`LEARNING_PATH_DB` is optional; it defaults to `~/.learning_path_mcp/paths.json`.

## Tools

| Tool | Does | Read-only |
| --- | --- | --- |
| `lp_create_path` | Create an empty path, return its slug id | no |
| `lp_add_modules` | Append modules in study order, auto-assign ids | no |
| `lp_get_path` | Full path with per-module progress | yes |
| `lp_list_paths` | List paths, filter by topic/tag, paginated | yes |
| `lp_next_up` | What to study next, filtered by hours on hand | yes |
| `lp_update_module` | Set status, notes, estimates; add resources | no |
| `lp_log_session` | Log study time, get pacing feedback | no |
| `lp_reorder_modules` | Reorder the curriculum | no |
| `lp_stats` | Aggregate progress + estimate calibration | yes |
| `lp_delete_path` | Delete permanently (needs `confirm=true`) | no |

Every read tool takes `response_format: "markdown" | "json"`.

**Resource:** `learningpath://{path_id}` — pulls a path into context without a tool call.

**Prompt:** `design_learning_path(topic, level, hours_per_week)` — a scaffold that holds the model to demonstrable objectives and a real build-something module.

## Usage

Talk to it in plain language once it's connected.

**Start a path**
> "Build me a learning path for UAE corporate tax. Intermediate — I know accounting but not tax. About 4 hours a week."

Claude asks what you want to *do* with it, designs the curriculum, calls `lp_create_path` then `lp_add_modules`.

**Study**
> "I did 2 hours on transfer pricing, the arm's length stuff didn't land."

Calls `lp_log_session` and stores the note against the module.

**Get moving**
> "I've got 90 minutes tonight, what should I do?"

Calls `lp_next_up` with `hours_available=1.5` and suggests only what fits.

**Course-correct**
> "Skip the pandas module, I use it daily already."

Calls `lp_update_module` with `status="skipped"` — skipped modules leave the completion denominator, so your percentage stays honest.

## What it tracks that's actually useful

- **Prerequisites** — `lp_next_up` won't suggest a module whose dependencies are open, and completing one out of order tells you so.
- **Estimate calibration** — `lp_stats` compares logged vs estimated hours *on completed modules only*. Including unfinished work would flatter the number. Ratio above ~1.15 means you under-estimate, and future paths should be planned accordingly.
- **Skipped ≠ incomplete** — skipping is a legitimate choice, not a failure, and the maths reflects that.

## Data

One JSON file. Human-readable, diffable, `cp`-able. No database, no daemon, no cloud.

```json
{
  "schema_version": 1,
  "paths": {
    "uae-corporate-tax-essentials": { "title": "...", "modules": [...] }
  }
}
```

Writes are atomic (temp file + `os.replace`), so an interrupted write can't truncate your history.

## Test

```bash
.venv/bin/pip install "mcp[cli]" pydantic
.venv/bin/python test_smoke.py
```

46 checks across every tool, through the real MCP layer — registration, slug collisions, prerequisite rejection, pagination, skip semantics, atomic persistence, and the error paths.

Interactive inspection:

```bash
.venv/bin/mcp dev learning_path_mcp/server.py
```

## Extending

- `models.py` — the domain. Add a field here and it flows through storage and rendering.
- `store.py` — persistence. Swap in SQLite by reimplementing `PathStore`'s five methods; nothing else changes.
- `formatting.py` — rendering. All markdown/JSON lives here, so tools stay thin.
- `server.py` — tools. Copy an existing one; keep the `lp_` prefix, Pydantic input model, and annotations.

## Known limits

- **Single-user, single-process.** No file locking — two servers on one DB can lose a write. Fine for stdio (one client, one subprocess); fix before going HTTP.
- **No spaced repetition.** Tracks modules, not recall. Pair with Anki for retention.
- **Estimates are yours.** The calibration signal only gets useful after ~5 completed modules.
