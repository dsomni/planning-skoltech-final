"""Shared on-disk layout for editable environment maps.

Editable maps live in ``data/<environment>/<name>/`` with a ``map.json`` file
and any companion preview images. The loading code accepts a map directory, a
``map.json`` path, a legacy flat JSON file, or a short map name so notebooks can
pass whichever form is convenient.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def save_map_payload(
    payload: dict[str, Any],
    name: str,
    *,
    directory: str | Path,
) -> Path:
    """Write ``payload`` as ``directory/<name>/map.json`` and return its directory.

    The saved name is the plain directory stem; a trailing ``.json`` is removed
    for convenience. Names with path components are rejected so a map cannot be
    written outside its environment directory.
    """
    stem = str(name)
    if stem.endswith(".json"):
        stem = stem[:-5]
    if not stem or Path(stem).name != stem:
        raise ValueError("map name must be a plain filename stem")
    map_dir = Path(directory) / stem
    map_dir.mkdir(parents=True, exist_ok=True)
    stored = dict(payload)
    stored["name"] = stem
    (map_dir / "map.json").write_text(json.dumps(stored, indent=2) + "\n")
    return map_dir


def resolve_map_path(source: str | Path, *, directory: str | Path) -> Path:
    """Resolve a map directory, JSON file, legacy flat file, or short name."""
    source_path = Path(source)
    directory_path = Path(directory)

    if source_path.exists():
        return source_path / "map.json" if source_path.is_dir() else source_path

    if source_path.suffix == ".json":
        # A legacy flat file that has since been migrated to the directory
        # layout: fall back to <name>/map.json when the flat file is gone.
        migrated = directory_path / source_path.stem / "map.json"
        if migrated.exists():
            return migrated
        return source_path

    new_layout = directory_path / source_path.name / "map.json"
    if new_layout.exists():
        return new_layout
    return directory_path / f"{source_path.name}.json"


def load_map_payload(source: str | Path, *, directory: str | Path) -> dict[str, Any]:
    """Load a map JSON payload using :func:`resolve_map_path`."""
    path = resolve_map_path(source, directory=directory)
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object at the top level")
    return data
