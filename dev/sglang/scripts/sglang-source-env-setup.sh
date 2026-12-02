#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  sglang-source-env-setup.sh [options]

Options:
  --repo-dir PATH       d2l-x repository root.
                       Default: $HOME/github-projects/rcyw/d2l-x
  --python VERSION      Python used by uv. Default: 3.12
  --ref REF             Required checked-out SGLang ref. Default: v0.5.10.post1
  --cuda-tag TAG        CUDA wheel tag. Default: cu129
  --proxy-url URL       Optional HTTP(S) proxy.
  --allow-dirty         Allow tracked or untracked source changes and mark the
                        environment as a development build.
  --recreate            Remove and rebuild external/sglang/.venv.
  --help                Show this help.
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_CANDIDATE="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
REPO_DIR="$HOME/github-projects/rcyw/d2l-x"
if [[ -d "${REPO_CANDIDATE}/external/sglang" ]]; then
  REPO_DIR="${REPO_CANDIDATE}"
fi

PYTHON_VERSION="3.12"
SGLANG_REF="v0.5.10.post1"
CUDA_TAG="cu129"
PROXY_URL=""
RECREATE="false"
ALLOW_DIRTY="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-dir) REPO_DIR="$2"; shift 2 ;;
    --python) PYTHON_VERSION="$2"; shift 2 ;;
    --ref) SGLANG_REF="$2"; shift 2 ;;
    --cuda-tag) CUDA_TAG="$2"; shift 2 ;;
    --proxy-url) PROXY_URL="$2"; shift 2 ;;
    --allow-dirty) ALLOW_DIRTY="true"; shift ;;
    --recreate) RECREATE="true"; shift ;;
    --help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

SGLANG_DIR="${REPO_DIR}/external/sglang"
VENV_DIR="${SGLANG_DIR}/.venv"
if [[ ! -f "${SGLANG_DIR}/python/pyproject.toml" ]]; then
  echo "SGLang source checkout not found: ${SGLANG_DIR}" >&2
  exit 1
fi

study_config="$(python3 - "${REPO_DIR}/references/sources.yaml" <<'PY'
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
IFS='|' read -r configured_ref configured_commit <<<"${study_config}"
if [[ "${SGLANG_REF}" != "${configured_ref}" ]]; then
  echo "--ref ${SGLANG_REF} does not match references/sources.yaml study_ref ${configured_ref}." >&2
  exit 1
fi

tag_commit="$(git -C "${SGLANG_DIR}" rev-parse "${SGLANG_REF}^{commit}" 2>/dev/null || true)"
current_commit="$(git -C "${SGLANG_DIR}" rev-parse HEAD)"
if [[ -z "${tag_commit}" || "${current_commit}" != "${tag_commit}" || "${current_commit}" != "${configured_commit}" ]]; then
  cat >&2 <<EOF
SGLang checkout is not pinned to ${SGLANG_REF}.
current=${current_commit}
tag=${tag_commit:-<ref not fetched>}
configured=${configured_commit}

Fetch and switch the source checkout before creating its environment.
EOF
  exit 1
fi

source_status="$(git -C "${SGLANG_DIR}" status --porcelain)"
if [[ -n "${source_status}" && "${ALLOW_DIRTY}" != "true" ]]; then
  echo "SGLang source checkout has local changes; commit/stash them or pass --allow-dirty:" >&2
  printf '%s\n' "${source_status}" >&2
  exit 1
fi
if [[ -n "${source_status}" ]]; then
  echo "source_dirty=true (development build explicitly allowed)"
else
  echo "source_dirty=false"
fi

UV_BIN="$(command -v uv || true)"
if [[ -z "${UV_BIN}" && -x "${HOME}/.local/bin/uv" ]]; then
  UV_BIN="${HOME}/.local/bin/uv"
fi
if [[ -z "${UV_BIN}" ]]; then
  echo "uv not found; install uv before initializing the source environment." >&2
  exit 1
fi

if [[ "${CUDA_TAG}" != "cu129" ]]; then
  echo "This learning setup is currently validated only for --cuda-tag cu129." >&2
  exit 1
fi

if [[ -n "${PROXY_URL}" ]]; then
  export http_proxy="${PROXY_URL}"
  export https_proxy="${PROXY_URL}"
  export HTTP_PROXY="${PROXY_URL}"
  export HTTPS_PROXY="${PROXY_URL}"
fi

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export UV_LINK_MODE=copy
export SGLANG_BUILD_RUST_EXTS=none
if [[ "${SGLANG_REF}" == v* ]]; then
  export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG="${SGLANG_REF#v}"
fi

if [[ "${RECREATE}" == "true" && -d "${VENV_DIR}" ]]; then
  rm -rf "${VENV_DIR}"
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  "${UV_BIN}" venv "${VENV_DIR}" --python "${PYTHON_VERSION}" --seed
fi

PYTHON_BIN="${VENV_DIR}/bin/python"
uv_pip_install() {
  "${UV_BIN}" pip install --python "${PYTHON_BIN}" "$@"
}

torch_version="$(
  sed -n 's/^[[:space:]]*"torch==\([^"]*\)".*/\1/p' \
    "${SGLANG_DIR}/python/pyproject.toml" | head -1
)"
torchaudio_version="$(
  sed -n 's/^[[:space:]]*"torchaudio==\([^"]*\)".*/\1/p' \
    "${SGLANG_DIR}/python/pyproject.toml" | head -1
)"
if [[ -z "${torch_version}" || -z "${torchaudio_version}" ]]; then
  echo "Unable to determine pinned torch/torchaudio versions from pyproject.toml." >&2
  exit 1
fi
if [[ "${SGLANG_REF}" == "v0.5.10.post1" ]]; then
  torchvision_version="0.24.1"
else
  echo "No validated torchvision mapping for ${SGLANG_REF}." >&2
  exit 1
fi

echo "Preinstalling the pinned ${CUDA_TAG} PyTorch wheels."
uv_pip_install \
  "torch==${torch_version}+${CUDA_TAG}" \
  "torchaudio==${torchaudio_version}+${CUDA_TAG}" \
  "torchvision==${torchvision_version}+${CUDA_TAG}" \
  --index-url "https://download.pytorch.org/whl/${CUDA_TAG}" \
  --force-reinstall --no-deps

echo "Installing current SGLang checkout in editable mode."
rm -f "${SGLANG_DIR}/python/sglang/_version.py"
uv_pip_install -e "${SGLANG_DIR}/python" \
  --extra-index-url "https://download.pytorch.org/whl/${CUDA_TAG}" \
  --index-strategy unsafe-best-match

kernel_version="$(
  sed -n 's/^[[:space:]]*"sglang-kernel==\([^"]*\)".*/\1/p' \
    "${SGLANG_DIR}/python/pyproject.toml" | head -1
)"
if [[ -z "${kernel_version}" ]]; then
  echo "Unable to determine sglang-kernel version from pyproject.toml." >&2
  exit 1
fi
uv_pip_install "sglang-kernel==${kernel_version}" \
  --index-url "https://docs.sglang.ai/whl/${CUDA_TAG}/" \
  --force-reinstall --no-deps

deep_gemm_version="$(
  sed -n 's/^[[:space:]]*"sgl-deep-gemm==\([^"]*\)".*/\1/p' \
    "${SGLANG_DIR}/python/pyproject.toml" | head -1
)"
if [[ -n "${deep_gemm_version}" ]]; then
  wheel="https://github.com/sgl-project/whl/releases/download/v${deep_gemm_version}/sgl_deep_gemm-${deep_gemm_version}+cu129-py3-none-manylinux2014_$(uname -m).whl"
  uv_pip_install "${wheel}" --force-reinstall --no-deps
fi

flashinfer_version="$(
  sed -n 's/.*flashinfer_python\(\[[^]]*\]\)\?==\([^" ]*\).*/\2/p' \
    "${SGLANG_DIR}/python/pyproject.toml" | head -1
)"
if [[ -n "${flashinfer_version}" ]]; then
  cache_dir="${HOME}/.cache/flashinfer-wheels"
  mkdir -p "${cache_dir}"
  cache_wheel="$(find "${cache_dir}" -maxdepth 1 -type f \
    -name "flashinfer_jit_cache-${flashinfer_version}+${CUDA_TAG}*.whl" | head -1)"
  if [[ -z "${cache_wheel}" ]]; then
    "${PYTHON_BIN}" -m pip download \
      "flashinfer-jit-cache==${flashinfer_version}" \
      --index-url "https://flashinfer.ai/whl/${CUDA_TAG}" \
      --dest "${cache_dir}"
    cache_wheel="$(find "${cache_dir}" -maxdepth 1 -type f \
      -name "flashinfer_jit_cache-${flashinfer_version}+${CUDA_TAG}*.whl" | head -1)"
  fi
  if [[ -n "${cache_wheel}" ]]; then
    uv_pip_install "${cache_wheel}" --force-reinstall --no-deps
  fi
fi

"${PYTHON_BIN}" - \
  "${SGLANG_DIR}" \
  "${SGLANG_REF#v}" \
  "${torch_version}+${CUDA_TAG}" \
  "${kernel_version}" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys

import sglang
import torch

source_dir = (Path(sys.argv[1]) / "python" / "sglang").resolve()
expected_version = sys.argv[2]
expected_torch = sys.argv[3]
expected_kernel = sys.argv[4]
import_dir = Path(sglang.__file__).resolve().parent
if import_dir != source_dir:
    raise SystemExit(f"sglang import is not editable source: {import_dir} != {source_dir}")

installed_version = version("sglang")
if installed_version != expected_version:
    raise SystemExit(
        f"sglang version does not match pinned ref: {installed_version} != {expected_version}"
    )
if version("sglang-kernel") != expected_kernel:
    raise SystemExit(
        f"sglang-kernel does not match source metadata: "
        f"{version('sglang-kernel')} != {expected_kernel}"
    )
if torch.__version__ != expected_torch:
    raise SystemExit(f"torch does not match CUDA baseline: {torch.__version__} != {expected_torch}")
if torch.version.cuda != "12.9":
    raise SystemExit(f"torch CUDA runtime is not 12.9: {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("torch.cuda.is_available() is false")

print(f"sglang_source={import_dir}")
print(f"sglang={installed_version}")
print(f"sglang-kernel={version('sglang-kernel')}")
print(f"torch={torch.__version__}")
print(f"torch_cuda={torch.version.cuda}")
print(f"cuda_available={torch.cuda.is_available()}")
PY

"${PYTHON_BIN}" -m pip check

echo "SGLang source environment is ready: ${VENV_DIR}"
