#!/usr/bin/env python3
"""Verify that a spoke repository's vendored gfx906_kit matches its pinned manifest byte-for-byte.

Zero external dependencies (Python 3.9+ stdlib only). Copy into every *-gfx906 spoke repo via
gfx906-kit/tools/sync_to_spoke.py and run as part of CI / pre-merge checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

MANIFEST_NAME = "GFX906_KIT_MANIFEST.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dir(kit_dir: Path) -> int:
    manifest_path = kit_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        print(f"FAIL: missing manifest {manifest_path}", file=sys.stderr)
        return 1

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"FAIL: invalid JSON in {manifest_path}: {exc}", file=sys.stderr)
        return 1

    expected_files: dict[str, str] = manifest.get("files", {})
    if not expected_files:
        print(f"FAIL: manifest {manifest_path} lists zero files", file=sys.stderr)
        return 1

    errors: list[str] = []

    # 1. Verify every expected file exists and matches SHA256
    for rel, want_sha in sorted(expected_files.items()):
        p = kit_dir / rel
        if not p.is_file():
            errors.append(f"missing file: {rel}")
            continue
        got_sha = sha256_file(p)
        if got_sha != want_sha:
            errors.append(f"modified file (local drift forbidden): {rel} (got {got_sha[:12]}, want {want_sha[:12]})")

    # 2. Verify no untracked/extra files exist inside the vendored kit directory
    actual_rel = set()
    for p in kit_dir.rglob("*"):
        if p.is_file():
            rel = p.relative_to(kit_dir).as_posix()
            if rel == MANIFEST_NAME:
                continue
            actual_rel.add(rel)

    extras = sorted(actual_rel - set(expected_files.keys()))
    for rel in extras:
        errors.append(f"unexpected extra file in vendored kit: {rel}")

    # 3. Cross-check version.h string against manifest version
    version_h = kit_dir / "version.h"
    if version_h.is_file():
        m = re.search(r'#define\s+GFX906_KIT_VERSION_STRING\s+"([^"]+)"', version_h.read_text(encoding="utf-8"))
        if not m or m.group(1) != manifest.get("version"):
            errors.append(
                f"version mismatch: version.h={m.group(1) if m else None!r} vs manifest={manifest.get('version')!r}"
            )

    if errors:
        print(f"FAIL: vendored gfx906_kit verification failed ({len(errors)} issue(s)):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        print("Fix changes in the upstream gfx906-kit repo and re-sync with sync_to_spoke.py.", file=sys.stderr)
        return 1

    print(
        f"OK: vendored gfx906_kit v{manifest.get('version')} "
        f"(commit {str(manifest.get('commit', 'unknown'))[:12]}, {len(expected_files)} files) verified at {kit_dir}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True, help="Path to vendored gfx906_kit directory inside spoke repo")
    args = ap.parse_args()
    return verify_dir(args.dir.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
