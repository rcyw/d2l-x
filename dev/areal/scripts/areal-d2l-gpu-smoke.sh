#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  areal-d2l-gpu-smoke.sh [options]

Options:
  --repo-dir PATH             Remote d2l-x repository path.
                              Default: auto-detect from script path,
                                       fallback $HOME/github-projects/rcyw/d2l-x
  --proxy-url URL             HTTP/HTTPS proxy URL for external downloads.
                              Default: http://127.0.0.1:7890
  --python-version VERSION    Python version managed by uv.
                              Default: 3.12
  --model MODEL_ID            Hugging Face model for smoke run.
                              Default: Qwen/Qwen2.5-0.5B-Instruct
  --experiment-name NAME      AReaL experiment name.
                              Default: gsm8k-sft-smoke
  --trial-name NAME           AReaL trial name.
                              Default: single-gpu-lowmem4
  --skip-sync                 Skip "uv sync --extra cuda".
  --help                      Show this help and exit.
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_CANDIDATE="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

REPO_DIR="$HOME/github-projects/rcyw/d2l-x"
if [[ -d "${REPO_CANDIDATE}/external/areal" ]]; then
  REPO_DIR="${REPO_CANDIDATE}"
fi
PROXY_URL="http://127.0.0.1:7890"
PYTHON_VERSION="3.12"
MODEL_ID="Qwen/Qwen2.5-0.5B-Instruct"
EXPERIMENT_NAME="gsm8k-sft-smoke"
TRIAL_NAME="single-gpu-lowmem4"
SKIP_SYNC="false"

has_usable_venv() {
  [[ -x ".venv/bin/python" ]] || return 1
  .venv/bin/python - <<'PY' >/dev/null 2>&1
import datasets
import torch
import transformers
PY
}

has_flash_attn() {
  [[ -x ".venv/bin/python" ]] || return 1
  .venv/bin/python - <<'PY' >/dev/null 2>&1
from flash_attn import flash_attn_func
PY
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-dir)
      REPO_DIR="$2"
      shift 2
      ;;
    --proxy-url)
      PROXY_URL="$2"
      shift 2
      ;;
    --python-version)
      PYTHON_VERSION="$2"
      shift 2
      ;;
    --model)
      MODEL_ID="$2"
      shift 2
      ;;
    --experiment-name)
      EXPERIMENT_NAME="$2"
      shift 2
      ;;
    --trial-name)
      TRIAL_NAME="$2"
      shift 2
      ;;
    --skip-sync)
      SKIP_SYNC="true"
      shift
      ;;
    --help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

AREAL_DIR="${REPO_DIR}/external/areal"
if [[ ! -d "${AREAL_DIR}" ]]; then
  echo "AReaL repo not found: ${AREAL_DIR}" >&2
  echo "Please make sure external/areal exists before running this script." >&2
  exit 1
fi

if [[ ! -d "${REPO_DIR}" ]]; then
  echo "Repository path not found: ${REPO_DIR}" >&2
  exit 1
fi

if [[ ! -d "${REPO_DIR}/external/sglang" || ! -d "${REPO_DIR}/external/verl" ]]; then
  echo "Expected external repos are missing under ${REPO_DIR}/external." >&2
  echo "Expected: areal, sglang, verl" >&2
  exit 1
fi

export PATH="${HOME}/.local/bin:${PATH}"

if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl --proxy "${PROXY_URL}" -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi

echo "Using uv: $(uv --version)"

export http_proxy="${PROXY_URL}"
export https_proxy="${PROXY_URL}"
export HTTP_PROXY="${PROXY_URL}"
export HTTPS_PROXY="${PROXY_URL}"

echo "Installing Python ${PYTHON_VERSION} via uv..."
uv python install "${PYTHON_VERSION}"

cd "${AREAL_DIR}"

if [[ "${SKIP_SYNC}" == "true" ]]; then
  echo "Skipping uv sync by request."
  if ! has_usable_venv; then
    echo "skip-sync is set but .venv is not ready. Remove --skip-sync or run uv sync first." >&2
    exit 1
  fi
elif has_usable_venv; then
  echo "Detected a usable existing .venv; skipping uv sync (auto)."
else
  echo "Running uv sync..."
  uv sync --extra cuda --python "${PYTHON_VERSION}"
fi

if has_flash_attn; then
  echo "flash-attn is already available in .venv; skipping install."
else
  echo "Installing flash-attn prebuilt wheel..."
  uv pip install --python .venv/bin/python \
    "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.16/flash_attn-2.8.3+cu128torch2.9-cp312-cp312-linux_x86_64.whl"
fi

WSL_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
if [[ -z "${WSL_IP}" ]]; then
  WSL_IP="127.0.0.1"
fi

NO_PROXY_LIST="127.0.0.1,localhost,::1,${WSL_IP}"
export no_proxy="${NO_PROXY_LIST}"
export NO_PROXY="${NO_PROXY_LIST}"

echo "Running AReaL smoke training..."
.venv/bin/python examples/math/gsm8k_sft.py \
  --config examples/math/gsm8k_sft.yaml \
  scheduler.type=local \
  experiment_name="${EXPERIMENT_NAME}" \
  trial_name="${TRIAL_NAME}" \
  actor.backend=fsdp:d1p1t1 \
  cluster.n_nodes=1 \
  cluster.n_gpus_per_node=1 \
  actor.path="${MODEL_ID}" \
  total_train_epochs=1 \
  +total_train_steps=1 \
  +actor.attn_impl=sdpa \
  train_dataset.batch_size=1 \
  valid_dataset.batch_size=1 \
  train_dataset.num_workers=0 \
  valid_dataset.num_workers=0 \
  +train_dataset.max_length=128 \
  +valid_dataset.max_length=128 \
  actor.mb_spec.max_tokens_per_mb=128 \
  stats_logger.wandb.mode=disabled

echo "Smoke run finished successfully."
