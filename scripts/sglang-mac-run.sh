#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SGLANG_DIR="$ROOT_DIR/external/sglang"
VENV_DIR="$SGLANG_DIR/.venv"

MODEL_PATH="${SGLANG_MODEL_PATH:-mlx-community/Qwen3-0.6B-4bit}"
HOST="${SGLANG_HOST:-127.0.0.1}"
PORT="${SGLANG_PORT:-30000}"
WAIT_SECONDS="${SGLANG_WAIT_SECONDS:-90}"
READY_LOG_INTERVAL="${SGLANG_READY_LOG_INTERVAL:-5}"
LAST_READY_LOG="0"
export SGLANG_USE_MLX="${SGLANG_USE_MLX:-1}"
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

# 只固定保留本地免代理白名单，避免健康检测/本地接口被代理拦截。
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

CURL_OPTS=(--noproxy "127.0.0.1,localhost")

PROGRAM_NAME="$(basename "$0")"
HELP_MSG="使用方式: ${PROGRAM_NAME} [--smoke-test]\n\
\
  --smoke-test   启动服务、跑一次关键能力验证，完成后自动退出\n\
  --help         显示本帮助\n"

run_curl_check() {
  local title="$1"
  local url="$2"
  local expect="$3"
  local tmp_file
  local err_file
  tmp_file="$(mktemp)"
  err_file="$(mktemp)"

  echo "[Smoke] 检查${title}: $url"
  if ! curl -fsS "${CURL_OPTS[@]}" "${@:4}" "$url" > "$tmp_file" 2> "$err_file"; then
    echo "[Smoke][FAIL] ${title}"
    if [[ -s "$err_file" ]]; then
      echo "[Smoke][ERR] curl 错误: $(cat "$err_file")"
    fi
    if [[ -n "${LOG_FILE:-}" && -f "$LOG_FILE" ]]; then
      echo "[Smoke][ERR] 服务日志（最后 20 行）:"
      tail -n 20 "$LOG_FILE"
    fi
    rm -f "$tmp_file" "$err_file"
    return 1
  fi

  if [[ -n "$expect" ]] && ! grep -qF "$expect" "$tmp_file"; then
    echo "[Smoke][FAIL] ${title}"
    echo "[Smoke][ERR] 响应未包含: $expect"
    echo "[Smoke][ERR] 响应片段:"
    sed -n '1,20p' "$tmp_file"
    rm -f "$tmp_file" "$err_file"
    return 1
  fi

  rm -f "$tmp_file" "$err_file"
  echo "[Smoke][OK] ${title}"
  return 0
}

run_checks() {
  local base="http://$HOST:$PORT"
  local failed=0

  if ! run_curl_check "服务健康" "$base/health" ""; then
    failed=1
  fi

  if ! run_curl_check "模型元信息" "$base/model_info" '"model_path"'; then
    failed=1
  fi

  if ! run_curl_check "模型列表" "$base/v1/models" '"object":"list"'; then
    failed=1
  fi

  if ! run_curl_check "文本补全" "$base/v1/completions" '"object":"text_completion"' \
    -H 'Content-Type: application/json' \
    -d '{"model":"'"$MODEL_PATH"'","prompt":"你好，介绍一下SGLang。","max_tokens":12}' ; then
    failed=1
  fi

  if ! run_curl_check "聊天补全" "$base/v1/chat/completions" '"object":"chat.completion"' \
    -H 'Content-Type: application/json' \
    -d '{"model":"'"$MODEL_PATH"'","messages":[{"role":"user","content":"一句话解释 SGLang"}]}' ; then
    failed=1
  fi

  if ! run_curl_check "文本生成" "$base/generate" '"text"' \
    -H 'Content-Type: application/json' \
    -d '{"text":"你好，写一句很短的中文问候","sampling_params":{"max_new_tokens":6,"temperature":0.2},"stream":false}'; then
    failed=1
  fi

  if (( failed != 0 )); then
    return 1
  fi

  return 0
}

wait_for_ready() {
  local base="http://$HOST:$PORT/health"
  local end=$((SECONDS + WAIT_SECONDS))

  echo "等待服务就绪（$WAIT_SECONDS 秒超时）: $base"
  while (( SECONDS < end )); do
    if curl -fsS "${CURL_OPTS[@]}" "$base" > /tmp/sglang_health.json 2>/dev/null; then
      echo "[Smoke] 服务已就绪"
      return 0
    fi

    if (( (SECONDS - LAST_READY_LOG) >= READY_LOG_INTERVAL )); then
      echo "[Smoke] 继续等待服务就绪..."
      LAST_READY_LOG=$SECONDS
    fi
    sleep 1
  done

  echo "[Smoke][FAIL] 服务在 ${WAIT_SECONDS}s 内未就绪"
  return 1
}

kill_server() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "停止 SGLang 服务 (pid=$SERVER_PID)"
      kill "$SERVER_PID" || true
      wait "$SERVER_PID" 2>/dev/null || true
    fi
  fi
}

if [[ ! -d "$VENV_DIR" ]]; then
  echo "未检测到 SGLang 虚拟环境: $VENV_DIR"
  echo "请先在 external/sglang 中完成环境安装：uv venv ... 后重新执行。"
  exit 1
fi

if [[ ! -d "$SGLANG_DIR/.git" && ! -d "$SGLANG_DIR/.venv" ]]; then
  # 仅在 external/sglang 不完整时给出更明确提示
  echo "external/sglang 目录可能未正确初始化，请确认子项目已拉取。"
  exit 1
fi

MODE="start"
if [[ $# -gt 0 ]]; then
  case "$1" in
    --smoke-test)
      MODE="smoke"
      shift
      ;;
    --help|-h)
      echo -e "$HELP_MSG"
      exit 0
      ;;
    *)
      echo "未知参数: $1"
      echo -e "$HELP_MSG"
      exit 1
      ;;
  esac
fi

# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"
cd "$SGLANG_DIR"

python_args=(--model-path "$MODEL_PATH" --host "$HOST" --port "$PORT")
# mac 默认禁用 CUDA graph（避免 mac 环境下的兼容风险）
python_args+=(--cuda-graph-backend-decode=disabled --cuda-graph-backend-prefill=disabled)

echo "启动 SGLang（MLX）..."
echo "  model_path=$MODEL_PATH"
echo "  host=$HOST"
echo "  port=$PORT"
echo "  env SGLANG_USE_MLX=$SGLANG_USE_MLX"
echo "  env SGLANG_PROXY=${SGLANG_PROXY:-<direct>}"
echo "  env HTTP_PROXY=${HTTP_PROXY:-<unset>}"
echo "  env HTTPS_PROXY=${HTTPS_PROXY:-<unset>}"
echo "  env NO_PROXY=${NO_PROXY:-<unset>}"

if [[ "$MODE" == "smoke" ]]; then
  LOG_FILE="/tmp/sglang-mac-run-smoke-${PORT}.log"
  sglang serve "${python_args[@]}" >"$LOG_FILE" 2>&1 &
  SERVER_PID=$!
  trap kill_server EXIT INT TERM

  if wait_for_ready; then
    if run_checks; then
      echo "[Smoke] 所有关键能力验证通过"
      exit 0
    else
      echo "[Smoke] 验证失败，查看日志: $LOG_FILE"
      exit 1
    fi
  else
    echo "启动日志（最后 40 行）:"
    tail -n 40 "$LOG_FILE" || true
    exit 1
  fi
else
  sglang serve "${python_args[@]}"
fi
