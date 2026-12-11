"""Download the MotionBenchMaker Panda data used by the smoke test.

The data is taken from the VAMP repository at a pinned commit. VAMP ships the
MotionBenchMaker problem archive as ROS moveit scene/request YAML files plus a
spherized Panda URDF (sphere collision geometry). We only need those files: the
obstacles in the `table_pick` scene are primitives, so no mesh assets are
required.

Usage:
    uv run python scripts/fetch_mbm.py [--force]

The files are written to ``data/mbm/panda/`` (git-ignored).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

VAMP_COMMIT = "7a5052da0565ac17825af217ea82978ad46b28f6"
BASE = f"https://raw.githubusercontent.com/KavrakiLab/vamp/{VAMP_COMMIT}/resources/panda"
FILES = {
    "problems.tar.bz2": (
        f"{BASE}/problems.tar.bz2",
        "4e1509e99c53da769ee6a338cf1173ecf601e4ec16f24081d3894ef358243b69",
    ),
    "panda_spherized.urdf": (
        f"{BASE}/panda_spherized.urdf",
        "d7d891b892e805d399d506a5c3f3cfc698ac75e48ec55449bde025dc7403291c",
    ),
}

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "mbm" / "panda"


def _download(url: str, dest: Path) -> None:
    """Stream ``url`` to ``dest`` with a small progress indicator."""
    print(f"  downloading {url}")
    with urllib.request.urlopen(url) as response, dest.open("wb") as handle:
        total = int(response.headers.get("content-length", 0))
        seen = 0
        while chunk := response.read(1 << 20):
            handle.write(chunk)
            seen += len(chunk)
            if total:
                print(f"\r  {seen / total:6.1%}", end="", flush=True)
    if total:
        print()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download and re-extract")
    args = parser.parse_args()

    DEST.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        target = DEST / name
        if target.exists() and not args.force and _sha256(target) == expected:
            print(f"  {name}: up to date")
            continue
        _download(url, target)
        actual = _sha256(target)
        if actual != expected:
            raise RuntimeError(f"checksum mismatch for {name}: {actual} != {expected}")

    problems = DEST / "problems"
    if args.force and problems.exists():
        shutil.rmtree(problems)
    if not problems.exists():
        print("  extracting problems.tar.bz2")
        with tarfile.open(DEST / "problems.tar.bz2") as archive:
            archive.extractall(DEST, filter="data")

    (DEST.parent / "PROVENANCE.md").write_text(
        "# MotionBenchMaker data provenance\n\n"
        f"- Source: https://github.com/KavrakiLab/vamp (commit `{VAMP_COMMIT}`)\n"
        "- Files: `resources/panda/problems.tar.bz2`, `resources/panda/panda_spherized.urdf`\n"
        "- Original dataset: MotionBenchMaker, Chamzas et al., IEEE RA-L 2022\n"
        "- License: see the VAMP and MotionBenchMaker repositories\n"
        "- Recreate with `uv run python scripts/fetch_mbm.py --force`\n"
    )
    print(f"done: {DEST}")


if __name__ == "__main__":
    main()
