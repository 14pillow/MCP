"""Persistence for learning paths.

A single JSON document on disk. Deliberately boring: this data is small
(tens of paths, hundreds of modules), and a plain file keeps the server
dependency-free and the data trivially inspectable, diffable, and
backed-up by the user.

Writes are atomic (temp file + os.replace) so an interrupted write can
never leave a truncated database behind.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from .models import LearningPath, slugify, utc_now

DEFAULT_DB_DIR = Path.home() / ".learning_path_mcp"
DEFAULT_DB_FILE = "paths.json"
SCHEMA_VERSION = 1


class StoreError(Exception):
    """Raised when the store cannot satisfy a request.

    The message is intended to be shown to an agent, so it should say what
    to do next, not just what went wrong.
    """


class PathStore:
    """Load/save learning paths from a JSON file.

    The whole document is read and written per operation. At this data
    scale that costs microseconds and buys us crash-safety and zero
    cache-invalidation bugs.
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        """Initialise the store.

        Args:
            db_path (Optional[Path]): Explicit database file path. Falls back
                to $LEARNING_PATH_DB, then ~/.learning_path_mcp/paths.json.
        """
        if db_path is None:
            env = os.environ.get("LEARNING_PATH_DB")
            db_path = Path(env) if env else DEFAULT_DB_DIR / DEFAULT_DB_FILE
        self.db_path = Path(db_path).expanduser()

    # ------------------------------ io ---------------------------------- #

    def _read(self) -> Dict[str, dict]:
        """Read the raw document, returning an empty dict if absent."""
        if not self.db_path.exists():
            return {}
        try:
            with self.db_path.open("r", encoding="utf-8") as fh:
                doc = json.load(fh)
        except json.JSONDecodeError as exc:
            raise StoreError(
                f"The learning path database at {self.db_path} is not valid JSON "
                f"({exc}). Move or repair the file, then retry."
            ) from exc
        return doc.get("paths", {})

    def _write(self, paths: Dict[str, dict]) -> None:
        """Atomically write the document back to disk."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "schema_version": SCHEMA_VERSION,
            "updated_at": utc_now(),
            "paths": paths,
        }
        fd, tmp = tempfile.mkstemp(
            dir=str(self.db_path.parent), prefix=".paths-", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(doc, fh, indent=2, ensure_ascii=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.db_path)
        except BaseException:
            # Never leave a stray temp file behind on failure.
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    # ---------------------------- queries -------------------------------- #

    def list_paths(self) -> List[LearningPath]:
        """Return every path, newest first."""
        raw = self._read()
        paths = [LearningPath(**v) for v in raw.values()]
        return sorted(paths, key=lambda p: p.created_at, reverse=True)

    def get(self, path_id: str) -> LearningPath:
        """Fetch one path by id.

        Raises:
            StoreError: If no such path exists. The message lists valid ids.
        """
        raw = self._read()
        if path_id not in raw:
            known = ", ".join(sorted(raw.keys())) or "none yet"
            raise StoreError(
                f"No learning path with id '{path_id}'. "
                f"Known ids: {known}. Use lp_list_paths to see them all."
            )
        return LearningPath(**raw[path_id])

    def exists(self, path_id: str) -> bool:
        """Return True if a path with this id is stored."""
        return path_id in self._read()

    # ---------------------------- mutations ------------------------------ #

    def allocate_id(self, title: str) -> str:
        """Produce an unused, human-readable id derived from a title."""
        base = slugify(title)
        raw = self._read()
        if base not in raw:
            return base
        n = 2
        while f"{base}-{n}" in raw:
            n += 1
        return f"{base}-{n}"

    def save(self, path: LearningPath) -> LearningPath:
        """Insert or update a path, refreshing its updated_at stamp."""
        raw = self._read()
        path.updated_at = utc_now()
        raw[path.id] = path.model_dump(mode="json")
        self._write(raw)
        return path

    def delete(self, path_id: str) -> None:
        """Remove a path permanently.

        Raises:
            StoreError: If no such path exists.
        """
        raw = self._read()
        if path_id not in raw:
            raise StoreError(
                f"No learning path with id '{path_id}' to delete. "
                f"Use lp_list_paths to see valid ids."
            )
        del raw[path_id]
        self._write(raw)
