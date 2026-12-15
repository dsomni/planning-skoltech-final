"""Content-addressed run store.

A run is identified by a hash of the full configuration (task, planner, seed,
budget, parameters) plus a fingerprint of the implementation source. Changing a
plot script does not invalidate results; changing a planner or an environment
does. Raw solution events are stored as JSONL so new metrics can be derived
without re-running anything.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from planbench.core.planner import Budget, RunResult
from planbench.core.task import Task

_REPO = Path(__file__).resolve().parents[3]


def _hash_source() -> str:
    """Fingerprint the implementation files that affect numerical results."""
    digest = hashlib.sha256()
    for folder in ("core", "planners", "envs"):
        for path in sorted((_REPO / "src" / "planbench" / folder).rglob("*.py")):
            digest.update(path.relative_to(_REPO).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


_SOURCE_HASH: str | None = None


def source_hash() -> str:
    global _SOURCE_HASH
    if _SOURCE_HASH is None:
        _SOURCE_HASH = _hash_source()
    return _SOURCE_HASH


def _git() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_REPO, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=_REPO, text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        return sha, dirty
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown", True


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def build_config(
    task: Task,
    planner_cls: type,
    seed: int,
    budget: Budget,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Everything that can change the numerical result of a run."""
    return {
        "task": task.config(),
        "planner": getattr(planner_cls, "name", planner_cls.__name__),
        "planner_class": planner_cls.__name__,
        "seed": int(seed),
        "budget": budget.to_dict(),
        "params": {key: _jsonable(value) for key, value in params.items()},
        "source_hash": source_hash(),
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return repr(value)


def run_id(config: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(config).encode()).hexdigest()[:16]


class RunStore:
    """Filesystem store for run artifacts and the consolidated index."""

    def __init__(self, root: str | Path = "results") -> None:
        self.root = Path(root)
        self.runs_dir = self.root / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ paths
    def run_dir(self, rid: str) -> Path:
        return self.runs_dir / rid

    def exists(self, rid: str) -> bool:
        return (self.run_dir(rid) / "record.json").exists()

    # ------------------------------------------------------------------- save
    def save(self, result: RunResult, config: dict[str, Any], rid: str) -> None:
        directory = self.run_dir(rid)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
        sha, dirty = _git()
        meta = {
            "run_id": rid,
            "timestamp": datetime.now(UTC).isoformat(),
            "git_sha": sha,
            "git_dirty": dirty,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "source_hash": source_hash(),
            "wall_time": result.wall_time,
            "status": result.status,
            "planner": result.planner_name,
            "task": result.task.name,
            "seed": result.seed,
        }
        (directory / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

        with (directory / "events.jsonl").open("w") as handle:
            for event in result.events:
                handle.write(json.dumps(event.to_dict()) + "\n")

        if result.best_path is not None:
            np.savez_compressed(directory / "path.npz", path=result.best_path)

        record = {
            **result.record(),
            "run_id": rid,
            "params": config["params"],
            "git_sha": sha,
            "git_dirty": dirty,
            "timestamp": meta["timestamp"],
        }
        (directory / "record.json").write_text(json.dumps(record, indent=2) + "\n")

    # ------------------------------------------------------------------- read
    def record(self, rid: str) -> dict[str, Any]:
        return json.loads((self.run_dir(rid) / "record.json").read_text())

    def config(self, rid: str) -> dict[str, Any]:
        return json.loads((self.run_dir(rid) / "config.json").read_text())

    def meta(self, rid: str) -> dict[str, Any]:
        return json.loads((self.run_dir(rid) / "meta.json").read_text())

    def events(self, rid: str, *, include_path: bool = False) -> pd.DataFrame:
        """Return the solution-event history for a run.

        ``include_path`` keeps the stored path arrays; the default drops them
        because most analyses only need times and primary-objective costs.
        """
        path = self.run_dir(rid) / "events.jsonl"
        if not path.exists():
            return pd.DataFrame(columns=["time", "work", "cost", "kind"])
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        frame = pd.DataFrame(rows)
        if not include_path:
            frame = frame.drop(columns=["path"], errors="ignore")
        return frame

    def path(self, rid: str) -> np.ndarray | None:
        file = self.run_dir(rid) / "path.npz"
        return np.load(file)["path"] if file.exists() else None

    def index(self) -> pd.DataFrame:
        """Consolidated table of all recorded runs."""
        records = []
        for record_file in sorted(self.runs_dir.glob("*/record.json")):
            records.append(json.loads(record_file.read_text()))
        return pd.DataFrame(records)

    def refresh_index(self) -> pd.DataFrame:
        frame = self.index()
        if not frame.empty:
            frame.to_parquet(self.root / "index.parquet", index=False)
        return frame

    # -------------------------------------------------------------------- run
    def run(
        self,
        planner_cls: type,
        task: Task,
        seed: int,
        budget: Budget,
        **params: Any,
    ) -> dict[str, Any]:
        """Return a cached record, or execute and save a new run."""
        config = build_config(task, planner_cls, seed, budget, params)
        rid = run_id(config)
        if self.exists(rid):
            return self.record(rid)
        # Imported lazily to avoid a store <-> runner import cycle.
        from planbench.eval.runner import execute

        result = execute(planner_cls, task, seed, budget, **params)
        self.save(result, config, rid)
        return self.record(rid)
