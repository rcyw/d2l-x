# d2l-gpu 上的 SGLang 源码环境与 GPU Runbook

## 1. 长期环境策略

SGLang 自身的学习、源码修改、serving 和性能实验统一使用：

```text
源码：external/sglang
环境：external/sglang/.venv
基线：v0.5.10.post1 @ 7c35342c10e201899e22fe2972d40e60da19ff3e
分支：study/v0.5.10.post1
```

不要再把 `external/areal/.venv` 当作 SGLang 默认环境。AReaL venv 只用于 AReaL→SGLang 集成测试，并通过 `--python` 显式选择。

采用两条版本轨道：

- **稳定学习轨道**：固定 release tag、commit、Python/CUDA/PyTorch/kernel，积累可比较的实验数据。
- **上游跟踪轨道**：查看 `origin/main`，需要升级时使用独立 worktree/venv 做迁移验证；通过全部基线后再更新稳定轨道。

选择 `v0.5.10.post1` 是因为它的依赖与本机已验证栈一致：Torch 2.9.1、CUDA Python 12.9、SGLang kernel 0.4.1、Transformers 5.3.0。从官方 `v0.5.11` 开始，默认依赖代际迁移到 CUDA 13 和 Torch 2.11，不适合在同一个基线环境中无验证滚动升级。版本变化见 [SGLang Releases](https://github.com/sgl-project/sglang/releases)。

## 2. 已验证基线

```text
OS: Ubuntu 22.04.5 LTS on WSL2
GPU: NVIDIA GeForce RTX 4060 Ti
VRAM: 8188 MiB
Driver: 591.86（driver API 显示 CUDA 13.1）
Linux CUDA Toolkit: 12.9.86
Python: 3.12.13
SGLang checkout/package: v0.5.10.post1
sglang-kernel: 0.4.1
PyTorch: 2.9.1+cu129
Ninja: 1.10.1 system / 1.13.0 venv
Model: Qwen/Qwen2.5-0.5B-Instruct
```

环境身份必须同时满足：

1. `sglang.__file__` 指向 `external/sglang/python/sglang`；
2. package version 是 `0.5.10.post1`；
3. Git HEAD 是固定 commit；
4. checkout 默认没有 tracked 或 untracked 修改；
5. `torch.version.cuda == 12.9` 且 `torch.cuda.is_available()` 为真。

`sglang-d2l-gpu-smoke.sh --preflight-only` 会逐项验证这些条件，任一不满足都会失败。源码修改实验必须显式传入 `--allow-dirty`，输出会标记为 development evidence，不能混入固定基线数据。

## 3. 初始化源码与独立环境

### 3.1 固定源码版本

首次初始化：

```shell
ssh d2l-gpu
cd $HOME/github-projects/rcyw/d2l-x/external/sglang

export https_proxy=http://127.0.0.1:7890
git fetch --depth=1 origin tag v0.5.10.post1
git switch -c study/v0.5.10.post1 v0.5.10.post1
git status --short --branch
git rev-parse HEAD
```

已有分支时使用：

```shell
git switch study/v0.5.10.post1
test "$(git rev-parse HEAD)" = 7c35342c10e201899e22fe2972d40e60da19ff3e
```

不要在有未提交源码修改时切换版本。

### 3.2 创建 editable venv

从 d2l-x 根目录执行：

```shell
bash dev/sglang/scripts/sglang-source-env-setup.sh \
  --ref v0.5.10.post1 \
  --cuda-tag cu129 \
  --proxy-url http://127.0.0.1:7890
```

脚本会：

- 使用 uv 和 Python 3.12 创建 `external/sglang/.venv`；
- editable 安装 `external/sglang/python`；
- 把 Torch、SGLang kernel 和 FlashInfer JIT cache 对齐到 cu129；
- 校验源码 import 路径、tag package version 和 CUDA 可见性；
- 根据 `references/sources.yaml` 校验固定 ref 和 commit；
- 默认拒绝有本地修改的 checkout；源码开发环境需显式传入 `--allow-dirty`。

完全重建：

```shell
bash dev/sglang/scripts/sglang-source-env-setup.sh \
  --ref v0.5.10.post1 \
  --cuda-tag cu129 \
  --proxy-url http://127.0.0.1:7890 \
  --recreate
```

首次环境约占 `19 GB`，缓存的 cu129 FlashInfer wheel 约 `1.8 GB`。uv/FlashInfer cache 会加速后续重建。`.venv` 和 cache 都不能提交。

### 3.3 release tag 版本生成注意事项

该 tag 的 `get_version_tag.py --tag-only` 不能正确排序带点的 `v0.5.10.post1`，editable 安装曾错误生成 `0.5.6` metadata。setup 脚本通过标准的 `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG=0.5.10.post1` 固定版本，并在结束时硬校验 package version；不要手工修改上游 `_version.py`。

## 4. 共享机器前置条件

日常检查：

```shell
ssh d2l-gpu 'nvidia-smi && nvcc --version && ninja --version'
```

CUDA Toolkit、Ninja 的安装命令、WSL driver 边界、shell PATH 配置和回滚方法统一记录在 [远程 GPU 实验机环境](../remote-gpu.md#2-已验证环境)。SGLang smoke 不完全依赖 shell dotfile，会独立检查 `nvcc` 并只为自己的子进程补充 `LD_LIBRARY_PATH`。

## 5. 日常验证流程

### 5.1 从本地快速验证

在本地仓库根目录执行环境预检或完整 smoke：

```shell
make sglang-gpu-preflight
make sglang-gpu-smoke
```

`sglang-gpu-smoke` 会启动服务、完成真实 chat completion，然后自动清理。需要保留服务供本地客户端调用时：

```shell
make sglang-gpu-start
```

命令成功后会把 PID 写入远端受管 pidfile。另开一个本地终端建立 SSH tunnel：

```shell
make sglang-gpu-tunnel
curl -fsS http://127.0.0.1:30000/health
```

结束 tunnel 后，通过 pidfile、进程命令和端口三重校验停止远端服务：

```shell
make sglang-gpu-stop
```

这些 Make targets 会把当前本地 smoke 脚本通过 SSH stdin 传给远端执行，同时从本地 `references/sources.yaml` 传入固定 ref/commit，并显式使用 `GPU_REPO_DIR` 下的 SGLang checkout 和 `.venv`，因此不要求先把脚本或基线配置同步到远端仓库。模型、源码环境和日志仍位于远端。

默认连接 `d2l-gpu`，远端仓库为 `$HOME/github-projects/rcyw/d2l-x`，本地和远端端口均为 `30000`。需要覆盖时传入 `GPU_HOST`、`GPU_REPO_DIR`、`GPU_LOCAL_PORT` 或 `GPU_REMOTE_PORT`，例如：

```shell
make sglang-gpu-tunnel GPU_LOCAL_PORT=30001
```

### 5.2 在远端直接验证

同步 d2l-x 中的脚本后，在远端执行：

```shell
ssh d2l-gpu
cd $HOME/github-projects/rcyw/d2l-x

bash dev/sglang/scripts/sglang-d2l-gpu-smoke.sh --preflight-only
bash dev/sglang/scripts/sglang-d2l-gpu-smoke.sh
```

smoke 默认且只自动选择 `external/sglang/.venv/bin/python`，并要求 editable source import。它优先按照 Hugging Face `refs/main` 选择本地 snapshot；没有可用 ref 且存在多个 snapshot 时会要求显式传入 `--model-path`，不会任意选择。随后脚本使用 offline 模式启动默认 FlashInfer + CUDA Graph、完成真实 chat completion，并默认清理服务。

### 5.3 Cache 与并发实验

在远端继续做 cache/concurrency 实验：

```shell
bash dev/sglang/scripts/sglang-d2l-gpu-smoke.sh --keep-server
python dev/sglang/scripts/sglang-d2l-gpu-study.py
```

`--keep-server` 会打印 PID 和 pidfile。使用同一个脚本安全停止：

```shell
bash dev/sglang/scripts/sglang-d2l-gpu-smoke.sh --stop-server
! ss -ltn | grep -q ':30000 '
! ps -eo cmd= | grep -E '[s]glang.launch_server|[s]gl_engine' >/dev/null
nvidia-smi --query-gpu=memory.used --format=csv,noheader
```

如果远端 d2l-x 与本地 commit 不同，不要为了验证而覆盖远端仓库。可先用 `scp` 把待验证脚本放入 `/tmp`，代码正常同步后再使用上面的稳定路径。

## 6. AReaL 集成边界

只有验证 AReaL 自己锁定的 SGLang 依赖时，才显式指定：

```shell
bash dev/sglang/scripts/sglang-d2l-gpu-smoke.sh \
  --python $HOME/github-projects/rcyw/d2l-x/external/areal/.venv/bin/python
```

这类结果标记为“集成环境”，不能作为 `external/sglang` 当前源码的运行证据。升级 SGLang 基线也不能直接修改 AReaL venv；AReaL 依赖升级应作为独立任务验证完整 RL 集成。

## 7. 源码基线实测结果

固定源码基线已在 source editable 环境复验：

```text
weights: 0.98 GB
KV cache: 1.57 GB K + 1.57 GB V
KV capacity: 273732 tokens
chat usage: prompt 33, completion 27, total 60 tokens
GPU during request: 5761 MiB
GPU after cleanup: 295 MiB
```

Radix Cache 和小规模并发：

| 实验 | source baseline |
| --- | ---: |
| cold cached tokens / E2E | `0/43`, `0.4111 s` |
| warm cached tokens / E2E | `42/43`, `0.1713 s` |
| concurrency 1 | `219.13` aggregate output tok/s |
| concurrency 2 | `425.40` aggregate output tok/s |
| concurrency 4 | `847.91` aggregate output tok/s |

这些是功能性单批数据，不是正式 benchmark。请求内容只验证链路，不评价 0.5B 模型回答质量。

## 8. 实验 D：静态显存比例

实验脚本会依次启动独立服务，每档强制生成 256 tokens，同时用 `nvidia-smi` 采样峰值。服务退出后还会检查显存是否回落和端口是否释放：

```shell
python dev/sglang/scripts/sglang-d2l-gpu-memory-matrix.py \
  --fractions 0.5,0.6,0.7 \
  --max-new-tokens 256 \
  --output /tmp/sglang-experiment-d.json
```

固定模型、context length `1024`，实测结果：

| `mem_fraction_static` | KV tokens | piecewise graph 后余量 | 请求峰值 | 峰值余量 | 清理后 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.5` | 213,717 | 2.40 GB | 5,260 MiB | 2,928 MiB | 519 MiB |
| `0.6` | 273,732 | 1.63 GB | 5,952 MiB | 2,236 MiB | 519 MiB |
| `0.7` | 333,747 | 0.98 GB | 6,624 MiB | 1,564 MiB | 519 MiB |

安全判定要求 graph 后余量至少 `0.75 GB`、峰值余量至少 `768 MiB`，且退出后显存不高于初始值 `128 MiB` 以上。三档都通过，脚本为这组固定工作负载推荐 `0.7`。

本轮空闲基线为 `519 MiB`，早期 smoke 曾记录 `295 MiB`。WSL/driver 的空闲占用可能随宿主机状态变化，因此安全判断使用每轮矩阵开始时的同机基线，不把某个历史空闲值写成恒定条件。

这不表示 `0.7` 对所有模型和上下文都是通用默认值。日常 smoke 继续使用更保守的 `0.6`；实验 E 在同一个 0.5B/1024 context 基线上显式使用 `0.7`。

## 9. 实验 E：Streaming latency/throughput benchmark

先以实验 D 选出的比例保留服务：

```shell
bash dev/sglang/scripts/sglang-d2l-gpu-smoke.sh \
  --mem-fraction-static 0.7 \
  --pid-file /tmp/sglang-experiment-e.pid \
  --log-file /tmp/sglang-experiment-e-server.log \
  --keep-server
```

再执行 2 轮 warmup 和 10 轮正式采样。每个请求包含 361 个输入 tokens，并强制生成 128 个输出 tokens：

```shell
python dev/sglang/scripts/sglang-d2l-gpu-benchmark.py \
  --concurrency 1,2,4,8 \
  --cache-modes cold,warm \
  --warmup-rounds 2 \
  --rounds 10 \
  --max-tokens 128 \
  --prompt-repeat 8 \
  --mem-fraction-static 0.7 \
  --output /tmp/sglang-experiment-e.json
```

结束后安全停止：

```shell
bash dev/sglang/scripts/sglang-d2l-gpu-smoke.sh \
  --pid-file /tmp/sglang-experiment-e.pid \
  --stop-server
```

实测结果：

| cache | 并发 | TTFT P50/P95 ms | TPOT P50/P95 ms | E2E P50/P95 ms | aggregate output tok/s | 峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | 1 | 16.52 / 17.53 | 4.516 / 4.522 | 590.21 / 590.81 | 216.82 | 6,626 |
| warm | 1 | 11.88 / 15.45 | 4.514 / 4.518 | 585.36 / 588.68 | 218.31 | 6,626 |
| cold | 2 | 26.95 / 31.22 | 4.525 / 4.565 | 602.17 / 603.67 | 424.80 | 6,626 |
| warm | 2 | 17.99 / 23.48 | 4.512 / 4.529 | 591.07 / 595.17 | 432.45 | 6,628 |
| cold | 4 | 48.89 / 50.47 | 4.606 / 4.821 | 634.07 / 635.33 | 806.63 | 6,642 |
| warm | 4 | 18.72 / 25.01 | 4.611 / 4.638 | 604.33 / 610.17 | 844.74 | 6,642 |
| cold | 8 | 73.79 / 155.68 | 4.872 / 5.272 | 692.57 / 701.69 | 1,451.96 | 6,644 |
| warm | 8 | 24.84 / 26.90 | 4.823 / 4.889 | 637.36 / 639.41 | 1,602.76 | 6,644 |

结论：

- warm cache 的主要收益在 prefill/TTFT；各档 TPOT 基本接近，因为 decode 路径没有被前缀缓存消除。
- warm 并发 8 的 aggregate throughput 是 warm 并发 1 的约 `7.34x`，说明 continuous batching 接近但没有达到理想线性扩展。
- cold 并发 8 的 TTFT P95 达到 `155.68 ms`，显著高于 P50 `73.79 ms`；warm 后 P95 降到 `26.90 ms`，前缀缓存明显降低了高并发 prefill 尾延迟。
- 从并发 1 到 8，峰值只从 `6,626 MiB` 增至 `6,644 MiB`，这组短上下文实验的显存主要由静态 pool 决定。

TTFT、TPOT 和 E2E 都是客户端通过 OpenAI-compatible SSE 流观测的时间；TPOT 按 `(E2E - TTFT) / (completion_tokens - 1)` 计算。并发请求通过 barrier 同时释放，减少客户端线程启动偏差。

这是固定机器上的学习基线，不是生产级容量结论。JSON 原始样本保存在 `/tmp`，不提交到仓库；修改模型、context、输出长度、版本或其他机器负载后必须重新测量。

## 10. 升级基线流程

不要直接对稳定分支执行 `git pull` 后继续沿用旧数据。升级时：

1. 获取目标 release 的官方 release notes，记录 CUDA/PyTorch/kernel 代际变化。
2. 用独立 worktree 和独立 venv 初始化候选版本。
3. 依次通过 preflight、chat smoke、Radix Cache、并发和显存实验。
4. 与当前基线比较功能、显存和依赖体积。
5. 通过后再更新 setup 默认 ref、固定 commit、文档和 `references/sources.yaml` 说明。
6. AReaL 集成另行验证，不随 serving 基线自动升级。

`main` 适合阅读新实现和准备迁移，不适合作为长期性能笔记的唯一基准。

`references/sources.yaml` 继续把 `main` 作为上游跟踪分支，并单独记录 `study_ref`/`study_commit`。`source-sync.sh` 在 checkout 位于 study 分支时会明确跳过，不会把 `origin/main` pull 到稳定基线分支。

## 11. 历史排障摘要

| 现象 | 根因与处理 |
| --- | --- |
| `nvidia-smi` 正常但 graph capture 找不到 `nvcc` | WSL driver runtime 不等于 Toolkit；安装 `cuda-toolkit-12-9` |
| 安装 Toolkit 后找不到 `ninja` | 安装 `ninja-build` |
| 关闭 graph/overlap 后仍在 RoPE/KV 路径失败 | JIT 不只服务于 CUDA Graph，不继续用关闭功能绕过工具链 |
| 模型 ID 触发 Hub TLS/代理错误 | 使用本地 snapshot + `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` |
| PyPI `nvidia-cuda-nvcc-cu12` 不提供完整 nvcc frontend | 已立即卸载，不能替代系统 Toolkit |
| editable package 错误显示 `0.5.6` | `.post1` tag 版本生成问题；setup 使用 setuptools-scm pretend version 并硬校验 |
| AReaL venv 能运行但源码不是 `external/sglang` | 建立独立 source editable venv，AReaL 降为显式集成环境 |

完整实验分析见 [SGLang 单卡 GPU Serving 实验与源码学习笔记](../../large-language-models/sglang/d2l-gpu-serving-study.md)。
