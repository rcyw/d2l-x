#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  areal-d2l-gpu-copy-run.sh [options] [-- remote-smoke-options...]

Options:
  --host HOST               SSH host alias. Default: d2l-gpu
  --repo-dir PATH           Remote d2l-x repository path.
                            Default: $HOME/github-projects/rcyw/d2l-x
  --remote-script PATH      Temporary script path on remote machine.
                            Default: /tmp/areal-d2l-gpu-smoke.sh
  --help                    Show this help and exit.

Example:
  bash dev/areal/scripts/areal-d2l-gpu-copy-run.sh \
    --host d2l-gpu \
    --repo-dir $HOME/github-projects/rcyw/d2l-x \
    -- --trial-name single-gpu-lowmem4
EOF
}

HOST_ALIAS="d2l-gpu"
REMOTE_REPO_DIR=""
REMOTE_SCRIPT_PATH="/tmp/areal-d2l-gpu-smoke.sh"
SCRIPT_COPIED="false"

REMOTE_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HOST_ALIAS="$2"
      shift 2
      ;;
    --repo-dir)
      REMOTE_REPO_DIR="$2"
      shift 2
      ;;
    --remote-script)
      REMOTE_SCRIPT_PATH="$2"
      shift 2
      ;;
    --help)
      usage
      exit 0
      ;;
    --)
      shift
      REMOTE_ARGS=("$@")
      break
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

LOCAL_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_SMOKE_SCRIPT="${LOCAL_SCRIPT_DIR}/areal-d2l-gpu-smoke.sh"

cleanup_remote_script() {
  if [[ "${SCRIPT_COPIED}" == "true" ]]; then
    echo "Cleaning up temporary remote script"
    ssh "${HOST_ALIAS}" "rm -f -- $(printf '%q' "${REMOTE_SCRIPT_PATH}")" >/dev/null 2>&1 || true
  fi
}

trap cleanup_remote_script EXIT INT TERM

if [[ ! -f "${LOCAL_SMOKE_SCRIPT}" ]]; then
  echo "Local smoke script not found: ${LOCAL_SMOKE_SCRIPT}" >&2
  exit 1
fi

echo "Copying smoke script to ${HOST_ALIAS}:${REMOTE_SCRIPT_PATH}"
scp "${LOCAL_SMOKE_SCRIPT}" "${HOST_ALIAS}:${REMOTE_SCRIPT_PATH}"
SCRIPT_COPIED="true"

REMOTE_CMD_ARGS=(
  "bash" "${REMOTE_SCRIPT_PATH}"
)
if [[ -n "${REMOTE_REPO_DIR}" ]]; then
  REMOTE_CMD_ARGS+=("--repo-dir" "${REMOTE_REPO_DIR}")
fi
if [[ ${#REMOTE_ARGS[@]} -gt 0 ]]; then
  REMOTE_CMD_ARGS+=("${REMOTE_ARGS[@]}")
fi

echo "Running smoke script on ${HOST_ALIAS}"
ssh "${HOST_ALIAS}" "${REMOTE_CMD_ARGS[@]}"

echo "Removing temporary remote script"
ssh "${HOST_ALIAS}" "rm -f -- $(printf '%q' "${REMOTE_SCRIPT_PATH}")"
SCRIPT_COPIED="false"

echo "Remote copy-and-run finished successfully."
