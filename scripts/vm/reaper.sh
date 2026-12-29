#!/usr/bin/env bash
# Destroy snowblind-* Vast instances older than 6 h; runs every 10 min.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOG="${HOME}/.local/state/snowblind-reaper.log"
INTERVAL="${REAPER_INTERVAL:-600}"
MAX_AGE=21600

set -a
# shellcheck disable=SC1091
. "$REPO_ROOT/.env"
set +a

mkdir -p "$(dirname "$LOG")"

cycle() {
  local now json ids id label started age
  now="$(date -u +%s)"
  json="$(python3 - "$now" "$MAX_AGE" <<'EOF'
import json, subprocess, sys

now = int(sys.argv[1])
max_age = int(sys.argv[2])
out = subprocess.check_output(["vastai", "show", "instances", "--raw"], text=True)
instances = json.loads(out or "[]")
if isinstance(instances, dict):
    instances = instances.get("instances", [])
for inst in instances:
    label = str(inst.get("label") or "")
    started = inst.get("start_date") or inst.get("created_at") or 0
    if not label.startswith("snowblind-"):
        continue
    if started and now - float(started) > max_age:
        print(f"{inst.get('id')}\t{label}\t{int(float(started))}")
EOF
)"
  if [[ -z "$json" ]]; then
    echo "[$(date -u +%FT%TZ)] reaper cycle: no expired snowblind instances"
    return
  fi
  while IFS=$'\t' read -r id label started; do
    if vastai destroy instance "$id" >/dev/null 2>&1; then
      echo "[$(date -u +%FT%TZ)] destroyed expired instance $id label=$label started=$started"
    else
      echo "[$(date -u +%FT%TZ)] WARN destroy failed for instance $id label=$label"
    fi
  done <<< "$json"
}

while true; do
  cycle >>"$LOG" 2>&1 || echo "[$(date -u +%FT%TZ)] reaper cycle failed" >>"$LOG"
  sleep "$INTERVAL"
done
