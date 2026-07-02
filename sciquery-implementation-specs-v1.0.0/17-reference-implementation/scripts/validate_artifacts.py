#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
errors: list[str] = []

for path in ROOT.rglob("*.json"):
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"invalid JSON {path.relative_to(ROOT)}: {exc}")

required = [
    ROOT / "README.md",
    ROOT / "MASTER-SPEC.md",
    ROOT / "09-api-and-contracts/openapi.yaml",
    ROOT / "04-data-and-storage/canonical-schema.sql",
    ROOT / "14-delivery-plan-and-backlog/IMPLEMENTATION-BACKLOG.csv",
]
for path in required:
    if not path.exists():
        errors.append(f"missing required artifact {path.relative_to(ROOT)}")

for path in ROOT.rglob("*"):
    if path.is_file() and path.stat().st_size > 100 * 1024 * 1024:
        errors.append(f"unexpected file over 100 MiB: {path.relative_to(ROOT)}")

if errors:
    print("\n".join(errors), file=sys.stderr)
    raise SystemExit(1)
print(f"artifact validation passed: {sum(1 for p in ROOT.rglob('*') if p.is_file())} files")
