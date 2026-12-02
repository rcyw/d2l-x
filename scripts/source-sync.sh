#!/usr/bin/env bash
set -euo pipefail

SOURCES_FILE="${SOURCES_FILE:-references/sources.yaml}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: scripts/source-sync.sh [--dry-run]

Clone missing repos from references/sources.yaml and pull existing ones.

Options:
  --dry-run   Print actions without running git commands
  -h, --help  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf "Unknown argument: %s\n\n" "$1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ ! -f "$SOURCES_FILE" ]]; then
  printf "Sources file not found: %s\n" "$SOURCES_FILE" >&2
  exit 1
fi

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf "[dry-run] %s\n" "$*"
    return 0
  fi
  "$@"
}

cloned_count=0
pulled_count=0
skipped_count=0
failed_count=0

while IFS='|' read -r name path remote branch; do
  printf "\n## %s\n" "$name"

  if [[ -z "$path" || -z "$remote" ]]; then
    printf "skip: missing local_path or remote in sources file\n"
    skipped_count=$((skipped_count + 1))
    continue
  fi

  branch="${branch:-main}"

  if [[ -d "$path/.git" ]]; then
    status="$(git -C "$path" status --porcelain)"
    if [[ -n "$status" ]]; then
      printf "skip: repository has local changes: %s\n" "$path"
      skipped_count=$((skipped_count + 1))
      continue
    fi

    current_branch="$(git -C "$path" branch --show-current)"
    if [[ "$current_branch" != "$branch" ]]; then
      printf "skip: current branch '%s' differs from configured branch '%s': %s\n" \
        "${current_branch:-detached}" "$branch" "$path"
      skipped_count=$((skipped_count + 1))
      continue
    fi

    if run_cmd git -C "$path" pull --ff-only origin "$branch"; then
      printf "pulled: %s\n" "$path"
      pulled_count=$((pulled_count + 1))
    else
      printf "failed: pull %s\n" "$path" >&2
      failed_count=$((failed_count + 1))
    fi
    continue
  fi

  if [[ -e "$path" ]]; then
    printf "skip: path exists but is not a git repository: %s\n" "$path"
    skipped_count=$((skipped_count + 1))
    continue
  fi

  parent_dir="$(dirname "$path")"
  run_cmd mkdir -p "$parent_dir"

  if run_cmd git clone --branch "$branch" --single-branch "$remote" "$path"; then
    printf "cloned: %s\n" "$path"
    cloned_count=$((cloned_count + 1))
  else
    printf "failed: clone %s\n" "$path" >&2
    failed_count=$((failed_count + 1))
  fi
done <<< "$(python3 - "$SOURCES_FILE" <<'PY'
import sys

source_file = sys.argv[1]
records = []
current = {}

with open(source_file, encoding="utf-8") as f:
    for raw in f:
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("- name:"):
            if current:
                records.append(current)
            current = {"name": stripped.split(":", 1)[1].strip()}
        elif stripped.startswith("local_path:"):
            current["local_path"] = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("remote:"):
            current["remote"] = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("branch:"):
            current["branch"] = stripped.split(":", 1)[1].strip()

if current:
    records.append(current)

for record in records:
    print("|".join([
        record.get("name", ""),
        record.get("local_path", ""),
        record.get("remote", ""),
        record.get("branch", "main"),
    ]))
PY
)"

printf "\nDone.\n"
printf "  cloned:  %d\n" "$cloned_count"
printf "  pulled:  %d\n" "$pulled_count"
printf "  skipped: %d\n" "$skipped_count"
printf "  failed:  %d\n" "$failed_count"

if [[ "$failed_count" -gt 0 ]]; then
  exit 1
fi
