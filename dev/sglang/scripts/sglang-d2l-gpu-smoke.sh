#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  sglang-d2l-gpu-smoke.sh [options]

Options:
  --repo-dir PATH           Remote d2l-x path.
                            Default: auto-detect, fallback to
                            $HOME/github-projects/rcyw/d2l-x
  --python PATH             Python interpreter containing SGLang.
                            Default: external/sglang/.venv. Pass this option
                            explicitly only for integration-environment tests.
  --model-id ID             Served model name.
                            Default: Qwen/Qwen2.5-0.5B-Instruct
  --model-path PATH_OR_ID   Model path passed to SGLang. When omitted, use a
                            local Hugging Face snapshot if one exists.
  --host HOST               Listen host. Default: 127.0.0.1
  --port PORT               Listen port. Default: 30000
  --context-length N        Maximum context length. Default: 1024
  --mem-fraction-static F   Static GPU memory fraction. Default: 0.6
  --wait-seconds N          Server readiness timeout. Default: 180
  --request-timeout N       Chat completion timeout. Default: 120
  --smoke-max-tokens N      Smoke completion token limit. Default: 32
  --smoke-ignore-eos        Force the smoke request to reach its token limit.
  --suppress-response-text  Validate but do not print generated response text.
  --proxy-url URL           Proxy used only when no local model snapshot exists.
                            Default: http://127.0.0.1:7890
  --expected-ref REF        Expected source study ref. Default: read from
                            references/sources.yaml.
  --expected-commit SHA     Expected source study commit. Default: read from
                            references/sources.yaml.
  --log-file PATH           Server log. Default: /tmp/sglang-d2l-gpu-smoke.log
  --pid-file PATH           Managed-server PID file. Default:
                            /tmp/sglang-d2l-gpu-<port>.pid
  --preflight-only          Check the environment without starting the server.
  --keep-server             Leave the server running after a successful request.
  --stop-server             Stop the server recorded in --pid-file after
                            verifying its command and port.
  --allow-dirty             Allow a modified source checkout and mark the run
                            as development evidence rather than baseline evidence.
  --help                    Show this help.
EOF
}

REPO_CANDIDATE=""
if [[ -n "${BASH_SOURCE[0]:-}" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_CANDIDATE="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
fi

REPO_DIR="$HOME/github-projects/rcyw/d2l-x"
if [[ -n "${REPO_CANDIDATE}" && -d "${REPO_CANDIDATE}/external/sglang" ]]; then
  REPO_DIR="${REPO_CANDIDATE}"
fi

PYTHON_BIN=""
PYTHON_EXPLICIT="false"
MODEL_ID="Qwen/Qwen2.5-0.5B-Instruct"
MODEL_PATH=""
HOST="127.0.0.1"
PORT="30000"
CONTEXT_LENGTH="1024"
MEM_FRACTION_STATIC="0.6"
WAIT_SECONDS="180"
REQUEST_TIMEOUT="120"
SMOKE_MAX_TOKENS="32"
SMOKE_IGNORE_EOS="false"
SUPPRESS_RESPONSE_TEXT="false"
PROXY_URL="http://127.0.0.1:7890"
LOG_FILE="/tmp/sglang-d2l-gpu-smoke.log"
PID_FILE=""
PREFLIGHT_ONLY="false"
KEEP_SERVER="false"
STOP_SERVER="false"
ALLOW_DIRTY="false"
EXPECTED_REF=""
EXPECTED_COMMIT=""
SERVER_PID=""
RESPONSE_FILE=""
REQUEST_FILE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-dir) REPO_DIR="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; PYTHON_EXPLICIT="true"; shift 2 ;;
    --model-id) MODEL_ID="$2"; shift 2 ;;
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --context-length) CONTEXT_LENGTH="$2"; shift 2 ;;
    --mem-fraction-static) MEM_FRACTION_STATIC="$2"; shift 2 ;;
    --wait-seconds) WAIT_SECONDS="$2"; shift 2 ;;
    --request-timeout) REQUEST_TIMEOUT="$2"; shift 2 ;;
    --smoke-max-tokens) SMOKE_MAX_TOKENS="$2"; shift 2 ;;
    --smoke-ignore-eos) SMOKE_IGNORE_EOS="true"; shift ;;
    --suppress-response-text) SUPPRESS_RESPONSE_TEXT="true"; shift ;;
    --proxy-url) PROXY_URL="$2"; shift 2 ;;
    --expected-ref) EXPECTED_REF="$2"; shift 2 ;;
    --expected-commit) EXPECTED_COMMIT="$2"; shift 2 ;;
    --log-file) LOG_FILE="$2"; shift 2 ;;
    --pid-file) PID_FILE="$2"; shift 2 ;;
    --preflight-only) PREFLIGHT_ONLY="true"; shift ;;
    --keep-server) KEEP_SERVER="true"; shift ;;
    --stop-server) STOP_SERVER="true"; shift ;;
    --allow-dirty) ALLOW_DIRTY="true"; shift ;;
    --help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

PID_FILE="${PID_FILE:-/tmp/sglang-d2l-gpu-${PORT}.pid}"

for value_name in PORT CONTEXT_LENGTH WAIT_SECONDS REQUEST_TIMEOUT SMOKE_MAX_TOKENS; do
  value="${!value_name}"
  if [[ ! "${value}" =~ ^[0-9]+$ ]] || [[ "${value}" -lt 1 ]]; then
    echo "Invalid ${value_name}: ${value}" >&2
    exit 1
  fi
done

if [[ "${STOP_SERVER}" == "true" ]]; then
  if [[ ! -f "${PID_FILE}" ]]; then
    echo "Managed SGLang PID file not found: ${PID_FILE}" >&2
    exit 1
  fi
  managed_pid="$(tr -d '[:space:]' <"${PID_FILE}")"
  if [[ ! "${managed_pid}" =~ ^[0-9]+$ ]] || ! kill -0 "${managed_pid}" 2>/dev/null; then
    echo "Removing stale or invalid SGLang PID file: ${PID_FILE}" >&2
    rm -f "${PID_FILE}"
    exit 1
  fi
  managed_cmd="$(tr '\0' ' ' <"/proc/${managed_pid}/cmdline")"
  if [[ "${managed_cmd}" != *"sglang.launch_server"* || "${managed_cmd}" != *"--port ${PORT}"* ]]; then
    echo "Refusing to stop PID ${managed_pid}; it is not the managed SGLang server on port ${PORT}." >&2
    echo "cmdline=${managed_cmd}" >&2
    exit 1
  fi
  echo "Stopping managed SGLang server (pid=${managed_pid}, port=${PORT})"
  kill "${managed_pid}"
  for _ in {1..20}; do
    if ! kill -0 "${managed_pid}" 2>/dev/null; then
      rm -f "${PID_FILE}"
      echo "Managed SGLang server stopped."
      exit 0
    fi
    sleep 0.5
  done
  echo "SGLang PID ${managed_pid} did not stop within 10 seconds; PID file retained." >&2
  exit 1
fi

if [[ -z "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="${REPO_DIR}/external/sglang/.venv/bin/python"
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python interpreter not found or not executable: ${PYTHON_BIN}" >&2
  echo "Initialize the source environment with sglang-source-env-setup.sh." >&2
  exit 1
fi

if [[ -n "${EXPECTED_REF}" || -n "${EXPECTED_COMMIT}" ]]; then
  if [[ -z "${EXPECTED_REF}" || -z "${EXPECTED_COMMIT}" ]]; then
    echo "--expected-ref and --expected-commit must be provided together." >&2
    exit 1
  fi
  expected_ref="${EXPECTED_REF}"
  expected_commit="${EXPECTED_COMMIT}"
else
  study_config="$("${PYTHON_BIN}" - "${REPO_DIR}/references/sources.yaml" <<'PY'
import sys

active = False
values = {}
with open(sys.argv[1], encoding="utf-8") as file:
    for raw in file:
        stripped = raw.strip()
        if stripped.startswith("- name:"):
            active = stripped.split(":", 1)[1].strip() == "sglang"
            continue
        if active and stripped.startswith(("study_ref:", "study_commit:")):
            key, value = stripped.split(":", 1)
            values[key] = value.strip()

try:
    print(f"{values['study_ref']}|{values['study_commit']}")
except KeyError as error:
    raise SystemExit(f"missing SGLang {error.args[0]} in sources.yaml")
PY
)"
  IFS='|' read -r expected_ref expected_commit <<<"${study_config}"
fi
expected_version="${expected_ref#v}"
expected_kernel="$(
  sed -n 's/^[[:space:]]*"sglang-kernel==\([^"]*\)".*/\1/p' \
    "${REPO_DIR}/external/sglang/python/pyproject.toml" | head -1
)"
if [[ -z "${expected_kernel}" ]]; then
  echo "Unable to determine expected sglang-kernel version." >&2
  exit 1
fi

"${PYTHON_BIN}" - "${MEM_FRACTION_STATIC}" <<'PY'
import sys

value = float(sys.argv[1])
if not 0 < value < 1:
    raise SystemExit("--mem-fraction-static must be between 0 and 1")
PY

NVIDIA_SMI="$(command -v nvidia-smi || true)"
if [[ -z "${NVIDIA_SMI}" && -x /usr/lib/wsl/lib/nvidia-smi ]]; then
  NVIDIA_SMI="/usr/lib/wsl/lib/nvidia-smi"
fi
if [[ -z "${NVIDIA_SMI}" ]]; then
  echo "nvidia-smi not found." >&2
  exit 1
fi

echo "== GPU =="
"${NVIDIA_SMI}" --query-gpu=name,memory.total,memory.used,driver_version \
  --format=csv,noheader

echo "== Python environment =="
"${PYTHON_BIN}" - \
  "${REPO_DIR}/external/sglang" \
  "${PYTHON_EXPLICIT}" \
  "${expected_version}" \
  "${expected_kernel}" <<'PY'
import importlib.metadata as metadata
from pathlib import Path
import sys

import sglang
import torch

source_checkout = Path(sys.argv[1]).resolve()
source_package = source_checkout / "python" / "sglang"
import_package = Path(sglang.__file__).resolve().parent
is_source_editable = import_package == source_package
source_mode = sys.argv[2] != "true"
expected_version = sys.argv[3]
expected_kernel = sys.argv[4]
if source_mode and not is_source_editable:
    raise SystemExit(
        f"Default smoke must import the SGLang checkout: {import_package} != {source_package}"
    )

installed_version = metadata.version("sglang")
installed_kernel = metadata.version("sglang-kernel")
if source_mode and installed_version != expected_version:
    raise SystemExit(f"SGLang version mismatch: {installed_version} != {expected_version}")
if source_mode and installed_kernel != expected_kernel:
    raise SystemExit(f"sglang-kernel mismatch: {installed_kernel} != {expected_kernel}")
if source_mode and torch.version.cuda != "12.9":
    raise SystemExit(f"Torch CUDA runtime mismatch: {torch.version.cuda} != 12.9")
if not torch.cuda.is_available():
    raise SystemExit("torch.cuda.is_available() is false")

print(f"python_sglang={sglang.__file__}")
print(f"source_editable={is_source_editable}")
print(f"sglang={installed_version}")
print(f"sglang-kernel={installed_kernel}")
print(f"torch={torch.__version__}")
print(f"torch_cuda={torch.version.cuda}")
print(f"cuda_available={torch.cuda.is_available()}")
PY

if [[ "${PYTHON_EXPLICIT}" != "true" ]]; then
  current_commit="$(git -C "${REPO_DIR}/external/sglang" rev-parse HEAD)"
  if [[ "${current_commit}" != "${expected_commit}" ]]; then
    echo "SGLang commit mismatch: ${current_commit} != ${expected_commit}" >&2
    exit 1
  fi
  source_status="$(git -C "${REPO_DIR}/external/sglang" status --porcelain)"
  if [[ -n "${source_status}" && "${ALLOW_DIRTY}" != "true" ]]; then
    echo "SGLang source checkout has local changes; commit/stash them or pass --allow-dirty:" >&2
    printf '%s\n' "${source_status}" >&2
    exit 1
  fi
  echo "sglang_git_ref=$(git -C "${REPO_DIR}/external/sglang" describe --tags --exact-match HEAD 2>/dev/null || git -C "${REPO_DIR}/external/sglang" branch --show-current)"
  echo "sglang_git_commit=${current_commit}"
  if [[ -n "${source_status}" ]]; then
    echo "source_dirty=true (development evidence explicitly allowed)"
  else
    echo "source_dirty=false"
  fi
else
  echo "source_checkout_verification=skipped (explicit integration environment)"
fi

NVCC_BIN=""
if [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
  NVCC_BIN="${CUDA_HOME}/bin/nvcc"
elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
  export CUDA_HOME=/usr/local/cuda
  NVCC_BIN="${CUDA_HOME}/bin/nvcc"
else
  NVCC_BIN="$(command -v nvcc || true)"
  if [[ -n "${NVCC_BIN}" ]]; then
    CUDA_HOME="$(cd "$(dirname "${NVCC_BIN}")/.." && pwd)"
    export CUDA_HOME
  fi
fi

if [[ -z "${NVCC_BIN}" ]]; then
  cat >&2 <<'EOF'
CUDA Toolkit preflight failed: nvcc is not available.

SGLang 0.5.10+ JIT-compiles CUDA kernels used by CUDA Graph capture,
overlap scheduling, RoPE, and KV-cache operations. The WSL driver stub makes
CUDA visible to PyTorch, but it does not provide the CUDA compiler toolchain.

Install the NVIDIA WSL-Ubuntu CUDA Toolkit package (toolkit only; do not install
a Linux NVIDIA driver in WSL), then verify:
  nvcc --version
  test -d /usr/local/cuda
EOF
  exit 2
fi

case ":${PATH}:" in
  *:"${CUDA_HOME}/bin":*) ;;
  *) export PATH="${CUDA_HOME}/bin:${PATH}" ;;
esac
case ":${LD_LIBRARY_PATH:-}:" in
  *:"${CUDA_HOME}/lib64":*) ;;
  *) export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}" ;;
esac

echo "CUDA_HOME=${CUDA_HOME:-<unset>}"
echo "nvcc=${NVCC_BIN}"
"${NVCC_BIN}" --version | tail -1

if ! command -v ninja >/dev/null 2>&1; then
  cat >&2 <<'EOF'
Build-tool preflight failed: ninja is not available.

FlashInfer uses Ninja to build its JIT CUDA extensions. Install it with:
  sudo apt-get install -y ninja-build
  ninja --version
EOF
  exit 2
fi
echo "ninja=$(command -v ninja) ($(ninja --version))"

if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  echo "Preflight passed."
  exit 0
fi

if ss -ltn | grep -q ":${PORT} "; then
  echo "Port ${PORT} is already in use." >&2
  exit 1
fi

if [[ -f "${PID_FILE}" ]]; then
  existing_pid="$(tr -d '[:space:]' <"${PID_FILE}")"
  if [[ "${existing_pid}" =~ ^[0-9]+$ ]] && kill -0 "${existing_pid}" 2>/dev/null; then
    echo "Managed PID file already points to a running process: ${PID_FILE} (${existing_pid})." >&2
    exit 1
  fi
  rm -f "${PID_FILE}"
fi

if [[ -z "${MODEL_PATH}" ]]; then
  cache_name="models--${MODEL_ID//\//--}"
  cache_root="${HOME}/.cache/huggingface/hub/${cache_name}"
  snapshot_root="${cache_root}/snapshots"
  ref_file="${cache_root}/refs/main"
  if [[ -f "${ref_file}" ]]; then
    snapshot_revision="$(tr -d '[:space:]' <"${ref_file}")"
    if [[ -d "${snapshot_root}/${snapshot_revision}" ]]; then
      MODEL_PATH="${snapshot_root}/${snapshot_revision}"
    fi
  fi
  if [[ -z "${MODEL_PATH}" && -d "${snapshot_root}" ]]; then
    mapfile -t snapshot_candidates < <(
      find "${snapshot_root}" -mindepth 1 -maxdepth 1 -type d -print | sort
    )
    if [[ "${#snapshot_candidates[@]}" -eq 1 ]]; then
      MODEL_PATH="${snapshot_candidates[0]}"
    elif [[ "${#snapshot_candidates[@]}" -gt 1 ]]; then
      echo "Multiple cached snapshots exist without a usable refs/main; pass --model-path explicitly." >&2
      printf '  %s\n' "${snapshot_candidates[@]}" >&2
      exit 1
    fi
  fi
  if [[ -z "${MODEL_PATH}" ]]; then
    MODEL_PATH="${MODEL_ID}"
  fi
fi

if [[ -d "${MODEL_PATH}" ]]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY || true
  echo "Using offline model snapshot: ${MODEL_PATH}"
else
  export http_proxy="${PROXY_URL}"
  export https_proxy="${PROXY_URL}"
  export HTTP_PROXY="${PROXY_URL}"
  export HTTPS_PROXY="${PROXY_URL}"
  echo "Using model id with proxy: ${MODEL_PATH}"
fi
export no_proxy="127.0.0.1,localhost,::1,${HOST}"
export NO_PROXY="${no_proxy}"

cleanup() {
  if [[ -n "${REQUEST_FILE}" ]]; then
    rm -f "${REQUEST_FILE}"
  fi
  if [[ -n "${RESPONSE_FILE}" ]]; then
    rm -f "${RESPONSE_FILE}"
  fi
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "Stopping SGLang server (pid=${SERVER_PID})"
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "Starting SGLang; log=${LOG_FILE}"
"${PYTHON_BIN}" -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --served-model-name "${MODEL_ID}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --context-length "${CONTEXT_LENGTH}" \
  --mem-fraction-static "${MEM_FRACTION_STATIC}" \
  >"${LOG_FILE}" 2>&1 &
SERVER_PID="$!"

base_url="http://${HOST}:${PORT}"
ready="false"
for ((elapsed = 0; elapsed < WAIT_SECONDS; elapsed += 2)); do
  if curl --connect-timeout 1 --max-time 2 -fsS \
    "${base_url}/model_info" >/dev/null 2>&1; then
    ready="true"
    break
  fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "SGLang exited before becoming ready." >&2
    tail -80 "${LOG_FILE}" >&2 || true
    exit 1
  fi
  sleep 2
done

if [[ "${ready}" != "true" ]]; then
  echo "SGLang did not become ready within ${WAIT_SECONDS}s." >&2
  tail -80 "${LOG_FILE}" >&2 || true
  exit 1
fi

REQUEST_FILE="$(mktemp /tmp/sglang-smoke-request.XXXXXX.json)"
RESPONSE_FILE="$(mktemp /tmp/sglang-smoke-response.XXXXXX.json)"
"${PYTHON_BIN}" - \
  "${MODEL_ID}" \
  "${SMOKE_MAX_TOKENS}" \
  "${SMOKE_IGNORE_EOS}" \
  "${REQUEST_FILE}" <<'PY'
import json
import sys

model_id, max_tokens, ignore_eos, output_path = sys.argv[1:]
payload = {
    "model": model_id,
    "messages": [{"role": "user", "content": "一句话解释 KV cache"}],
    "temperature": 0,
    "max_tokens": int(max_tokens),
}
if ignore_eos == "true":
    payload["ignore_eos"] = True
with open(output_path, "w", encoding="utf-8") as file:
    json.dump(payload, file, ensure_ascii=False)
PY
curl --connect-timeout 3 --max-time "${REQUEST_TIMEOUT}" -fsS \
  "${base_url}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  --data-binary "@${REQUEST_FILE}" \
  >"${RESPONSE_FILE}"

"${PYTHON_BIN}" - "${RESPONSE_FILE}" "${SUPPRESS_RESPONSE_TEXT}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as file:
    payload = json.load(file)
content = payload["choices"][0]["message"]["content"]
if not content.strip():
    raise SystemExit("Empty completion content")
if sys.argv[2] != "true":
    print(f"response={content.strip()}")
else:
    print("response_content_nonempty=true")
print(f"usage={payload.get('usage')}")
PY
rm -f "${RESPONSE_FILE}"
RESPONSE_FILE=""
rm -f "${REQUEST_FILE}"
REQUEST_FILE=""

echo "== GPU after request =="
"${NVIDIA_SMI}" --query-gpu=memory.used,utilization.gpu,power.draw \
  --format=csv,noheader
echo "Smoke request succeeded."

if [[ "${KEEP_SERVER}" == "true" ]]; then
  printf '%s\n' "${SERVER_PID}" >"${PID_FILE}"
  trap - EXIT INT TERM
  echo "Server kept running with pid=${SERVER_PID}; pid_file=${PID_FILE}"
fi
