"""Prepare deterministic Stage 2B dashboard inputs (CSV template and example)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from silicon_guard import dashboard  # noqa: E402


def main() -> None:
    paths = dashboard.write_templates()
    for kind, path in paths.items():
        print(f"{kind}: {path.relative_to(PROJECT_ROOT).as_posix()} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
