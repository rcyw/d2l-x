# macOS 上的 SGLang MLX 本地运行手册

## 1. 适用范围

这套流程用于在 macOS 上从 `external/sglang` 源码启动 MLX 后端，适合验证服务启动、OpenAI-compatible API 和基础生成行为。它不经过 CUDA，不能替代 `d2l-gpu` 上的显存、kernel、CUDA Graph 或吞吐验证。

本地环境跟随 `external/sglang` 当前 checkout，并以 editable 方式安装源码。上游依赖变化后应重新执行环境初始化和 smoke；需要可重复的 GPU 性能基线时，使用固定 release 的 [d2l-gpu SGLang Runbook](d2l-gpu-smoke-runbook.md)。

## 2. 前置条件

- macOS 和可用的 MLX 运行环境。
- 已安装 `uv` 和 `curl`。
- `external/sglang/python` 已按 `references/sources.yaml` 拉取。
- 下载依赖和模型时默认使用 `http://127.0.0.1:7890`；可通过 `SGLANG_PROXY` 指定其他代理，显式设为空字符串则使用直连。本地服务地址始终绕过代理。

检查外部源码：

```shell
make sources-status
```

缺少源码时执行：

```shell
make sources-sync
```

## 3. 初始化源码环境

以下两种调用方式等价：

```shell
make sglang-mac-setup

# 或直接调用
./scripts/sglang-mac-setup.sh
```

初始化脚本会：

1. 在 `external/sglang/.venv` 创建或复用 Python 3.12 环境。
2. 从上游 `python/pyproject.toml` 读取依赖，并过滤 CUDA/Linux 专属包。
3. 安装 `mlx`、`mlx-lm`，再以 editable 方式安装 `external/sglang/python`。
4. 打印 SGLang、MLX 版本和实际 import 路径。

该过滤规则是面向当前源码的兼容策略。上游新增 macOS 不兼容依赖时，应更新 `scripts/sglang-mac-setup.sh` 中的过滤列表并重新验证。

## 4. 启动与 smoke 验证

前台启动服务：

```shell
make sglang-mac-run

# 或直接调用
./scripts/sglang-mac-run.sh
```

服务默认监听 `http://127.0.0.1:30000`。使用 `Ctrl-C` 停止前台服务。

执行一次自动清理的 smoke：

```shell
make sglang-mac-smoke

# 或直接调用
./scripts/sglang-mac-run.sh --smoke-test
```

smoke 会等待 `/health` 就绪，然后验证：

- `/model_info`
- `/v1/models`
- `/v1/completions`
- `/v1/chat/completions`
- `/generate`

成功或失败后都会停止脚本启动的服务。失败日志保存在 `/tmp/sglang-mac-run-smoke-<port>.log`。

## 5. 可配置参数

通过环境变量覆盖默认值：

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `SGLANG_PYTHON_VERSION` | `3.12` | 初始化环境使用的 Python 版本 |
| `SGLANG_MODEL_PATH` | `mlx-community/Qwen3-0.6B-4bit` | 模型标识或路径 |
| `SGLANG_HOST` | `127.0.0.1` | 服务监听地址 |
| `SGLANG_PORT` | `30000` | 服务监听端口 |
| `SGLANG_USE_MLX` | `1` | 启用 MLX 后端 |
| `SGLANG_WAIT_SECONDS` | `90` | smoke 等待服务就绪的超时秒数 |
| `SGLANG_READY_LOG_INTERVAL` | `5` | 等待期间的状态输出间隔秒数 |
| `SGLANG_PROXY` | `http://127.0.0.1:7890` | 下载依赖和模型使用的代理；空字符串表示直连 |

例如：

```shell
SGLANG_PORT=30001 \
SGLANG_MODEL_PATH=mlx-community/Qwen3-0.6B-4bit \
make sglang-mac-smoke
```

不使用代理时：

```shell
SGLANG_PROXY= make sglang-mac-smoke
```

macOS 启动脚本固定使用 MLX，并禁用 decode/prefill CUDA Graph 后端。这是本地功能验证配置，不应与远端 CUDA 基线的性能数据直接比较。

## 6. 常见问题

| 现象 | 检查与处理 |
| --- | --- |
| 找不到 `external/sglang/python` | 运行 `make sources-status`，缺少源码时运行 `make sources-sync` |
| 找不到 `uv` | 按脚本输出的 uv 官方安装地址完成安装 |
| 依赖或模型下载失败 | 检查 `SGLANG_PROXY`；代理不可用但网络支持直连时，设置 `SGLANG_PROXY=` |
| 服务未在超时内就绪 | 查看 `/tmp/sglang-mac-run-smoke-<port>.log`，必要时增大 `SGLANG_WAIT_SECONDS` |
| 上游更新后出现依赖不兼容 | 重新运行 setup；若仍失败，检查上游依赖并更新 macOS 过滤规则 |
