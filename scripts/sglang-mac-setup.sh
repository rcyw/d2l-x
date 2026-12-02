#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SGLANG_DIR="$ROOT_DIR/external/sglang"
VENV_DIR="$SGLANG_DIR/.venv"
PYTHON_VERSION="${SGLANG_PYTHON_VERSION:-3.12}"
SGLANG_PROXY="${SGLANG_PROXY-http://127.0.0.1:7890}"

# 默认使用本地 7890 代理；可通过 SGLANG_PROXY 覆盖，显式设为空表示直连。
if [[ -n "$SGLANG_PROXY" ]]; then
  export HTTP_PROXY="$SGLANG_PROXY"
  export HTTPS_PROXY="$SGLANG_PROXY"
  export http_proxy="$SGLANG_PROXY"
  export https_proxy="$SGLANG_PROXY"
else
  unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy || true
fi
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

if ! command -v uv >/dev/null 2>&1; then
  echo "未检测到 uv，请先安装 uv 后重试。"
  echo "参考: https://docs.astral.sh/uv/getting-started/installation/"
  exit 1
fi

if [[ ! -d "$SGLANG_DIR/python" ]]; then
  echo "未检测到 SGLang 源码目录: $SGLANG_DIR/python"
  echo "请先确认 external/sglang 已按 references/sources.yaml 拉取。"
  exit 1
fi

echo "准备 SGLang macOS/MLX 环境..."
echo "  sglang_dir=$SGLANG_DIR"
echo "  venv=$VENV_DIR"
echo "  python=$PYTHON_VERSION"
echo "  proxy=${SGLANG_PROXY:-<direct>}"

if [[ ! -d "$VENV_DIR" ]]; then
  uv venv --python "$PYTHON_VERSION" "$VENV_DIR"
fi

PYTHON="$VENV_DIR/bin/python"
REQ_FILE="$(mktemp)"
trap 'rm -f "$REQ_FILE"' EXIT

# macOS/MLX 的 best-effort 安装策略：
# 跟随上游 pyproject 获取基础运行依赖，过滤本地 mac 环境不适合的 CUDA/Linux 包。
# 如果后续 SGLang 上游新增 mac 不兼容依赖，需要在 blocked 中继续补充过滤项。
"$PYTHON" - "$SGLANG_DIR/python/pyproject.toml" "$REQ_FILE" <<'PY'
import sys
import tomllib

pyproject_path, req_path = sys.argv[1], sys.argv[2]
blocked = (
    "cuda-python",
    "flash-attn",
    "flashinfer",
    "nvidia-",
    "quack-kernels",
    "sgl-deep-gemm",
    "sglang-kernel",
    "tilelang",
    "tokenspeed_mla",
    "torch_memory_saver",
    "torchcodec",
)

with open(pyproject_path, "rb") as f:
    deps = tomllib.load(f)["project"]["dependencies"]

mac_deps = []
for dep in deps:
    dep_lower = dep.lower()
    if any(name in dep_lower for name in blocked):
        continue
    mac_deps.append(dep)

with open(req_path, "w", encoding="utf-8") as f:
    f.write("\n".join(mac_deps))
    f.write("\n")
PY

uv pip install --python "$PYTHON" -r "$REQ_FILE"
uv pip install --python "$PYTHON" mlx mlx-lm

uv pip install --python "$PYTHON" --no-deps -e "$SGLANG_DIR/python"

"$PYTHON" - <<'PY'
import importlib.metadata
import mlx.core
import sglang

print("SGLang 环境检查通过")
print(f"  sglang={importlib.metadata.version('sglang')}")
print(f"  mlx={importlib.metadata.version('mlx')}")
print(f"  sglang_file={sglang.__file__}")
print(f"  mlx_file={mlx.core.__file__}")
PY

echo
echo "下一步可运行:"
echo "  ./scripts/sglang-mac-run.sh --smoke-test"
