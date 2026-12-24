#!/usr/bin/env bash
# Runs one snapshot pass. Called by the Windows scheduled task (see
# register_snapshot_task.ps1) every few hours; safe to run by hand too.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p data/logs
{
  echo "=== snapshot $(date -Is) ==="
  python -m sir.cli snapshot
} >> "data/logs/snapshot_$(date +%Y%m%d).log" 2>&1
