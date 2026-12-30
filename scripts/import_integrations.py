"""Safely import cataloged external CCTV/AI repositories into integrations/vendor/.

- Uses shallow clones (`--depth 1`) into gitignored `integrations/vendor/<pillar>/<id>`.
- Never modifies `ai/`, `backend/`, `frontend/`, `cloud_app.py`, or `requirements.txt`.
- Supports `--list`, `--ids`, `--pillar`, `--all`, and `--dry-run`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = PROJECT_ROOT / "integrations" / "registry.json"


def load_registry() -> dict:
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def target_dir(entry: dict, vendor_root: Path) -> Path:
    return vendor_root / entry["pillar"] / entry["id"]


def list_entries(entries: list[dict], vendor_root: Path) -> None:
    print(f"{'ID':<24} {'PILLAR':<24} {'MODE':<20} {'STATUS':<10} LICENSE")
    print("-" * 102)
    for e in entries:
        dest = target_dir(e, vendor_root)
        status = "cloned" if (dest / ".git").exists() else "available"
        print(f"{e['id']:<24} {e['pillar']:<24} {e['mode']:<20} {status:<10} {e.get('license', '')}")


def clone_entry(entry: dict, vendor_root: Path, dry_run: bool = False) -> bool:
    dest = target_dir(entry, vendor_root)
    if (dest / ".git").exists():
        print(f"[SKIP] {entry['id']} already cloned at {dest}")
        return True
    cmd = ["git", "clone", "--depth", "1", entry["repo_url"], str(dest)]
    if dry_run:
        print(f"[DRY-RUN] {' '.join(cmd)}")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[CLONE] {entry['id']} -> {dest.relative_to(PROJECT_ROOT)}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[ERROR] {entry['id']}: {res.stderr.strip() or res.stdout.strip()}", file=sys.stderr)
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Safe isolated importer for CCTV/AI GitHub repos.")
    parser.add_argument("--list", action="store_true", help="List all cataloged integrations and local status")
    parser.add_argument("--pillar", action="append", default=[], help="Filter by pillar name (repeatable)")
    parser.add_argument("--ids", nargs="+", default=[], help="Specific integration IDs to clone")
    parser.add_argument("--all", action="store_true", help="Clone all cataloged integrations into integrations/vendor/")
    parser.add_argument("--dry-run", action="store_true", help="Show git clone commands without running them")
    args = parser.parse_args()

    registry = load_registry()
    vendor_root = PROJECT_ROOT / registry.get("vendor_root", "integrations/vendor")
    entries: list[dict] = registry.get("integrations", [])

    if args.list or (not args.pillar and not args.ids and not args.all):
        list_entries(entries, vendor_root)
        return 0

    selected: list[dict]
    if args.all:
        selected = entries
    else:
        id_set = set(args.ids)
        pillar_set = set(args.pillar)
        selected = [e for e in entries if e["id"] in id_set or e["pillar"] in pillar_set]

    if not selected:
        print("No matching integrations found. Run with --list to see valid IDs and pillars.", file=sys.stderr)
        return 1

    failures = 0
    for entry in selected:
        if not clone_entry(entry, vendor_root, dry_run=args.dry_run):
            failures += 1

    print(f"\nDone: {len(selected) - failures}/{len(selected)} succeeded.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
