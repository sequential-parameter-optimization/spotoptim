#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Set and verify the project version.

``pyproject.toml`` is the single source of truth. Invoked by the ``release``
target in the Makefile; there is no CI, so running it out of band is the only
other way it fires.

Unlike the sibling projects, spotoptim carries no second copy of the version to
keep in sync: there is no model card, and the documentation resolves its version
through ``version_config.py``, which reads it from the *installed* distribution
on every render. So this script only has to write ``pyproject.toml`` correctly
-- and refuse to guess if it cannot.

Usage:
    # Set the release version (first step of `make release`)
    python scripts/update_version.py --set 3.4.0

    # Show the current version
    python scripts/update_version.py

    # Dry run
    python scripts/update_version.py --set 3.4.0 --dry-run
"""

import argparse
import re
import sys
from pathlib import Path

PYPROJECT = Path(__file__).parent.parent / "pyproject.toml"

# Only the `version` key at the start of a line is ever rewritten, so
# dependency specifiers and tool tables that happen to contain the word
# "version" (e.g. `target-version`, `python-version`) are never touched.
VERSION_LINE = re.compile(r'^version\s*=\s*["\'][^"\']+["\']', re.MULTILINE)


def get_version() -> str:
    """Return the version recorded in pyproject.toml."""
    if not PYPROJECT.exists():
        raise FileNotFoundError(f"pyproject.toml not found at {PYPROJECT}")

    match = VERSION_LINE.search(PYPROJECT.read_text())
    if not match:
        raise ValueError("Could not locate the project version line in pyproject.toml")

    return match.group(0).split("=", 1)[1].strip().strip("\"'")


def set_version(version: str, dry_run: bool = False) -> bool:
    """Write ``version`` into pyproject.toml. Returns True if anything changed."""
    if not PYPROJECT.exists():
        raise FileNotFoundError(f"pyproject.toml not found at {PYPROJECT}")

    content = PYPROJECT.read_text()
    updated, count = VERSION_LINE.subn(f'version = "{version}"', content, count=1)

    if count != 1:
        raise ValueError(
            "Could not locate the project version line in pyproject.toml; "
            "refusing to guess."
        )

    if updated == content:
        print(f"pyproject.toml is already at version {version} - nothing to do")
        return False

    if dry_run:
        print(f"[DRY RUN] Would set pyproject.toml version to {version}")
        return True

    PYPROJECT.write_text(updated)
    print(f"Set pyproject.toml version to {version}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Set or show the spotoptim project version."
    )
    parser.add_argument(
        "--set",
        metavar="X.Y.Z",
        dest="set_version",
        help="Set the release version in pyproject.toml",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the change without modifying files",
    )
    args = parser.parse_args()

    try:
        if args.set_version:
            if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", args.set_version):
                print(f"Invalid version '{args.set_version}': expected X.Y.Z")
                return 1
            set_version(args.set_version, dry_run=args.dry_run)
        else:
            print(get_version())
        return 0
    except Exception as exc:  # noqa: BLE001 - surfaced to the caller as exit 1
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
