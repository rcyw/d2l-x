#!/usr/bin/env bash
set -euo pipefail

SOURCES_FILE="${SOURCES_FILE:-references/sources.yaml}"

if [[ ! -f "$SOURCES_FILE" ]]; then
  printf "Sources file not found: %s\n" "$SOURCES_FILE" >&2
  exit 1
fi

python3 - "$SOURCES_FILE" <<'PY' | while IFS='|' read -r name path; do
import sys

path = sys.argv[1]
records = []
current = {}

with open(path, encoding="utf-8") as f:
    for raw in f:
        line = raw.rstrip()
        stripped = line.strip()
        if stripped.startswith("- name:"):
            if current:
                records.append(current)
            current = {"name": stripped.split(":", 1)[1].strip()}
        elif stripped.startswith("local_path:"):
            current["local_path"] = stripped.split(":", 1)[1].strip()
if current:
    records.append(current)

for record in records:
    print("|".join([
        record.get("name", ""),
        record.get("local_path", ""),
    ]))
PY
  printf "\n## %s\n" "$name"
  if [[ ! -d "$path/.git" ]]; then
    printf "missing: %s\n" "$path"
    continue
  fi

  branch="$(git -C "$path" branch --show-current)"
  short_commit="$(git -C "$path" rev-parse --short HEAD)"
  printf "path: %s\n" "$path"
  printf "branch: %s\n" "${branch:-detached}"
  printf "commit: %s\n" "$short_commit"

  status="$(git -C "$path" status --short)"
  if [[ -n "$status" ]]; then
    printf "status:\n%s\n" "$status"
  else
    printf "status: clean\n"
  fi
done
