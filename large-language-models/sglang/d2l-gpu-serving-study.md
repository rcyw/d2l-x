# SGLang 单卡 GPU Serving 实验与源码学习笔记

> 一句话模型：SGLang 是一个把 HTTP/OpenAI 请求转换成 GPU 上持续批处理推理的多进程 runtime；固定源码基线已在 8GB RTX 4060 Ti 上跑通 0.5B 模型的默认 FlashInfer、CUDA Graph、OpenAI-compatible API、Radix Cache 和小规模并发。

## 1. 文档范围与证据边界

本文记录在 `d2l-gpu` 上执行 SGLang GPU serving smoke 的真实过程，并把运行现象映射到 `external/sglang` 源码。

证据分为两类：

- **源码基线运行证据**：远端 `external/sglang` 的 `v0.5.10.post1@7c35342c10e2`，通过独立 `.venv` editable 运行。
- **上游对照证据**：架构阅读时检查过 `main@23b2c6f1c`；它只用于理解演进，不作为当前性能基线。

当前功能与性能结论以源码基线为准。跨版本架构结论同时由固定 release 和 main 对照；具体行号、默认参数和错误文本可能随上游变化。

文档放在 `large-language-models/sglang/`，因为这里已经是 d2l-x 中的 SGLang 源码阅读和学习笔记目录。远端执行步骤放在 [dev/sglang/d2l-gpu-smoke-runbook.md](../../dev/sglang/d2l-gpu-smoke-runbook.md)。

### 源码运行证据的身份要求

一个环境能导入 SGLang，不代表它运行的是正在阅读的 checkout。本文只把 package version、Git commit、干净的工作区和源码 import path 同时对齐的结果视为固定基线运行证据；显式允许本地修改的运行应单独标记为 development evidence：

```text
external/sglang/.venv/bin/python
  → external/sglang/python/sglang
  → v0.5.10.post1
  → 7c35342c10e201899e22fe2972d40e60da19ff3e
```

## 2. 为什么这台机器适合学 SGLang

完整 RL 后训练需要同时放置训练 actor、optimizer state、rollout engine 等组件，8GB 显存非常紧张；独立 SGLang serving 只需要推理模型、KV cache 和执行临时空间，因此资源模型不同。

实测 Qwen2.5 0.5B BF16：

| 阶段 | 远端日志 |
| --- | --- |
| 启动前显存 | `295 MiB / 8188 MiB` |
| 模型权重加载 | `mem usage=0.98 GB` |
| KV cache | K `1.57 GB` + V `1.57 GB` |
| KV token 容量 | `273732` tokens |
| memory pool 后剩余 | `2.67 GB` |
| CUDA Graph 后剩余 | `1.74 GB` |
| 请求执行时显存 | `5761 MiB / 8188 MiB` |

安装 CUDA Toolkit 12.9 和 Ninja 后，默认配置完成了真实 chat completion。因此这台机器不仅容量足够，而且已经形成可复现的 SGLang 单卡学习基线。硬件适合学习：

- 模型加载和 dtype 对显存的影响；
- KV cache 容量计算；
- continuous batching；
- Radix Cache 共享前缀；
- OpenAI API 到 scheduler 的请求路径；
- 单卡 TTFT、TPOT 和吞吐之间的关系。

不适合把学习重点放在：

- 多 GPU TP/PP/EP；
- Prefill/Decode disaggregation；
- 大模型或长上下文容量测试；
- SGLang 与训练 actor 同卡常驻的完整 RL 闭环。

## 3. 从一次请求理解整体架构

```mermaid
flowchart TD
  Client["curl / OpenAI client"] --> HTTP["FastAPI HTTP server"]
  HTTP --> TM["TokenizerManager（主进程）"]
  TM -->|"ZMQ IPC"| Scheduler["Scheduler 子进程"]
  Scheduler --> Policy["SchedulePolicy / continuous batching"]
  Scheduler --> Radix["Radix Cache"]
  Scheduler --> Worker["TpModelWorker"]
  Worker --> Runner["ModelRunner"]
  Runner --> Model["Qwen2ForCausalLM on CUDA"]
  Model --> KV["GPU KV memory pool"]
  Scheduler -->|"ZMQ IPC"| Detok["DetokenizerManager 子进程"]
  Detok -->|"ZMQ IPC"| TM
  TM --> HTTP
  HTTP --> Client
```

源码入口：

- `python/sglang/launch_server.py`：解析参数并选择 HTTP、gRPC、Ray 等入口。
- `python/sglang/srt/entrypoints/http_server.py::launch_server`：创建 engine 子进程并启动 HTTP server。
- `python/sglang/srt/managers/scheduler.py`：调度循环和 batch 执行。
- `python/sglang/srt/managers/tp_worker.py`：GPU worker 包装。
- `python/sglang/srt/model_executor/model_runner.py`：模型加载和 forward。
- `python/sglang/srt/mem_cache/`：KV memory pool 与 Radix Cache。

### 一次 chat completion 的时序

```mermaid
sequenceDiagram
  participant C as Client
  participant H as HTTP/FastAPI
  participant T as TokenizerManager
  participant S as Scheduler
  participant M as ModelRunner/GPU
  participant D as DetokenizerManager

  C->>H: POST /v1/chat/completions
  H->>T: OpenAI request
  T->>T: chat template + tokenize
  T->>S: token ids（ZMQ）
  S->>S: prefix match + batch scheduling
  S->>M: prefill batch
  M-->>S: first sampled token
  loop decode until stop
    S->>M: continuous decode batch
    M-->>S: next token
    S->>D: token ids
    D-->>T: incremental text
  end
  T-->>H: result or stream chunks
  H-->>C: OpenAI-compatible response
```

关键理解：HTTP server 本身不执行 Transformer forward。它负责协议和请求生命周期；真正占用 GPU 并循环执行 batch 的是 scheduler/model worker 进程。

## 4. 启动过程：到底发生了什么

`launch_server.py` 的默认分支导入 `srt.entrypoints.http_server.launch_server`。后者的注释直接确认：

1. HTTP server、Engine 和 TokenizerManager 在主进程；
2. Scheduler 与 DetokenizerManager 是子进程；
3. 进程间使用 ZMQ IPC。

启动可分为五段：

1. 解析 `ServerArgs`，确定模型、dtype、attention backend、内存比例和调度模式。
2. Scheduler 子进程初始化 torch distributed 和 GPU device。
3. `ModelRunner` 加载模型权重。
4. 根据 `mem_fraction_static` 分配 KV memory pool，并捕获/编译优化 kernel。
5. FastAPI/Uvicorn 启动并执行 warmup。

在 Toolkit 安装前，日志已经走到第 5 步并多次出现：

```text
Application startup complete.
Uvicorn running on http://127.0.0.1:30000
GET /model_info 200 OK
```

但 warmup 请求一进入模型执行就触发 JIT 编译，因此“端口已监听”不能当作 smoke 成功。安装 Toolkit 与 Ninja 后，warmup 和真实 chat completion 均通过。正确健康检查仍必须至少生成一次 token。

## 5. `mem_fraction_static` 的真实含义

最容易误解的是：它不是单纯的“KV cache 百分比”。源码 `model_runner_kv_cache_mixin.py::_profile_available_bytes` 给出的模型是：

```text
非静态余量 = 加载模型前可用显存 × (1 - mem_fraction_static)
KV pool 预算 = 模型加载后可用显存 - 非静态余量
```

也就是说，静态区同时容纳：

- 模型权重；
- KV cache memory pool；
- 其他被计入静态预算的常驻结构。

剩余部分留给：

- activation；
- CUDA Graph buffers；
- 临时 workspace；
- 请求执行时的动态内存。

这解释了两个看似矛盾的现象：

- 值太小：静态区连模型和最小 KV pool 都放不下，SGLang 会提示提高它。
- 值太大：动态执行余量太小，可能在 graph capture 或 forward 时 OOM。

在当前 8GB 卡、Qwen2.5 0.5B 上，`0.6` 已成功完成权重和 KV cache 分配，可作为下一轮基线，而不是通用最优值。

## 6. Scheduler：continuous batching 的核心

当前源码的 `Scheduler.event_loop_normal` 清楚展示了核心循环：

```text
接收请求
  → 处理并放入队列
  → 选择下一个 batch
  → GPU forward
  → 处理结果
  → 下一轮
```

请求不需要等一个完整请求结束才进入下一批。prefill 完成后的多个 decode 请求可以在后续循环中重新组合，这就是 continuous batching。

`dispatch_event_loop` 会根据配置选择 normal 或 overlap loop。overlap 模式让 CPU 调度下一批时，GPU 同时执行上一批；这是吞吐优化，但也引入 future token buffer 和额外 JIT kernel。

工具链排障中遇到的一个错误来自 overlap 路径：

```text
resolve_future_token_ids
  → sglang.jit_kernel
  → tvm_ffi load_inline
  → Could not find CUDA installation
```

加 `--disable-overlap-schedule` 后该错误消失，但模型 forward 的 RoPE 仍然需要 JIT，说明 overlap 不是唯一依赖 Toolkit 的模块。

## 7. 为什么有驱动仍然需要 `nvcc`

WSL 中需要区分三层 CUDA 能力，以及一个执行 JIT 构建图的工具：

| 层 | 当前状态 | 能做什么 |
| --- | --- | --- |
| Windows NVIDIA driver 映射 | 已有 | `nvidia-smi`、CUDA driver API |
| PyTorch CUDA runtime wheels | 已有 | 已编译 PyTorch CUDA 算子 |
| Linux CUDA Toolkit 12.9 | 已安装 | `nvcc`、headers、链接与运行时扩展编译 |
| Ninja 1.10.1 | 已安装 | 执行 FlashInfer JIT 生成的构建任务 |

PyTorch 能看到 GPU，只证明前两层存在。SGLang `0.5.10.post1` 的若干路径使用 `tvm_ffi.load_inline` 或 FlashInfer JIT，在目标机器上即时编译特化 kernel，所以 Toolkit 和实际执行构建图的 Ninja 也是运行前置。

已确认的 JIT 触发点包括：

| 阶段 | 调用路径 | 作用 |
| --- | --- | --- |
| Decode CUDA Graph | FlashInfer graph capture | 为不同 batch size 捕获执行图 |
| Piecewise CUDA Graph | prefill graph warmup | 为不同 token bucket 编译/捕获 |
| Overlap scheduler | `resolve_future_token_ids` | 解析异步 batch 的 future token |
| Qwen2 forward | `jit_kernel/rope.py` | Rotary Position Embedding |
| KV cache | JIT KV-cache kernel | cache 写入/搬运 |

因此，关闭 CUDA Graph 只是关闭一种优化，不能把当前 SGLang 变成完全不需要 Toolkit 的 runtime。

## 8. 为什么使用本地 snapshot 和 offline 模式

第三次尝试已经表明：即使权重在 Hugging Face cache 中，传入 `Qwen/Qwen2.5-0.5B-Instruct` 仍可能触发：

- `hf_api.file_exists`；
- tokenizer/model metadata 查询；
- Transformers 对模型类型的远端检查。

这发生在不同子进程中，因此只在父进程“预下载一次”并不能保证完全离线。

可复现实验应使用：

```shell
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

并把 `--model-path` 指向 snapshot 绝对路径，同时通过 `--served-model-name` 保留稳定的 API model 名称。这样把“模型文件”和“对外 API 标识”分离开。

## 9. 实验时间线与判断

| 次序 | 关键变化 | 到达阶段 | 失败原因 |
| --- | --- | --- | --- |
| 1 | 默认 FlashInfer | 权重、KV cache、decode graph capture | 无 `nvcc` |
| 2 | 关闭 decode CUDA Graph | piecewise graph | 无 `nvcc` |
| 3 | Triton + 关闭两类 graph | 配置/tokenizer 初始化 | Hub 代理 TLS EOF |
| 4 | 本地 snapshot + offline | Uvicorn ready、warmup | overlap future-token JIT 无 Toolkit |
| 5 | 再关闭 overlap | 模型 forward | RoPE JIT 无 Toolkit |
| 6 | FSDP on-policy native fallback | 模型 forward | batch-invariant dtype 不兼容 |
| 7 | 统一 FP32 尝试 | 模型 forward | fallback 仍非普通 serving 可用路径 |
| 8 | 临时安装 PyPI `nvidia-cuda-nvcc-cu12` | 工具链检查 | 只有部分工具，没有完整 `nvcc` frontend；立即卸载 |
| 9 | 安装 CUDA Toolkit 12.9 | FlashInfer graph capture | 找不到 `ninja` |
| 10 | 安装 `ninja-build`，恢复默认配置 | warmup、chat completion | 成功 |
| 11 | 固定 `v0.5.10.post1` 并创建 source editable venv | package 身份检查 | `.post1` tag 版本生成错误显示 `0.5.6` |
| 12 | setup 固定 setuptools-scm version 并对齐 cu129 wheel | source smoke、cache、并发 | 全部成功 |

结论分级：

- **已确认**：默认 FlashInfer、decode/piecewise CUDA Graph、warmup、native `/generate` 和 OpenAI-compatible chat completion 均成功。
- **已确认**：源码环境中 43-token prompt 的冷请求命中 `0` token，第二次相同请求命中 `42` token，server E2E 从 `0.4111 s` 降到 `0.1713 s`。
- **已确认**：小样本并发 `1/2/4` 均成功，固定输出长度时 aggregate output throughput 随并发提升。
- **尚未确认**：streaming TTFT、TPOT、重复多轮后的 P50/P95，以及不同 `mem_fraction_static` 的边界。

## 10. 关键结论与证据

| 问题 | 结论 | 证据 |
| --- | --- | --- |
| 这台 8GB 卡能否学习 SGLang？ | 能，0.5B 权重和大规模 KV pool 已成功分配 | 远端显存日志 |
| 为什么安装 Toolkit 前 `nvidia-smi` 正常仍失败？ | driver runtime 不提供 JIT 所需的 `nvcc` | 多条 JIT 错误栈 |
| HTTP 200 是否代表推理成功？ | 不代表；warmup 的真实 forward 仍可能失败 | `/model_info 200` 后 scheduler 异常 |
| 谁执行 GPU forward？ | Scheduler 子进程中的 worker/model runner | `scheduler.py`、`tp_worker.py`、`model_runner.py` |
| 进程如何通信？ | 主进程 TokenizerManager 与子进程通过 ZMQ IPC | `http_server.py::launch_server` 注释与实现 |
| `mem_fraction_static` 是否只控制 KV cache？ | 否，控制模型权重与 KV pool 的整体静态预算 | `model_runner_kv_cache_mixin.py` |
| 可以一直关优化绕过 Toolkit 吗？ | 不可以；基础 RoPE/KV 路径也会 JIT | 远端错误栈与 `jit_kernel/rope.py` |
| 为什么不用 `rl_on_policy_target` 当 fallback？ | 它改变算子和数值语义，且实测 dtype 路径失败 | `server_args.py`、`rotary_embedding/base.py`、运行日志 |
| Radix Cache 是否真实命中？ | 是；相同 43-token prompt 的第二次请求复用 42 tokens | `/generate` 的 `meta_info.cached_tokens` |
| 并发是否进入批处理？ | 是；并发 4 的 256 个输出 token 约在单请求相近墙钟时间内完成 | 可重复学习脚本输出与 scheduler 日志 |

## 11. 实验结果与解读

### 实验 A：单请求基线

目标：证明模型能生成，记录稳定起点。

实测：

- 模型权重 `0.98 GB`；
- KV cache `3.14 GB`、`273732` tokens；
- OpenAI chat usage：prompt `33`、completion `27`、total `60` tokens；
- 请求采样时 `5761 MiB` 显存；
- 正常退出后回到 `295 MiB`，没有遗留 serving 进程。

输出内容只是验证生成链路，不用于评价 0.5B 模型的事实准确性。

### 实验 B：Radix Cache

先调用 `/flush_cache`，再对完全相同的 43-token prompt 请求两次：

| 请求 | cached tokens | server E2E | client E2E |
| --- | ---: | ---: | ---: |
| cold | 0 | 0.4111 s | 0.4128 s |
| warm | 42 | 0.1713 s | 0.1728 s |

为什么不是 43/43 需要结合 cache match 的 token 边界进一步 trace；当前只把 `meta_info.cached_tokens=42` 作为运行事实，不把解释写死。这个短实验中 warm latency 明显下降，但不能直接推广到其他 prompt、输出长度或并发。

### 实验 C：continuous batching 小样本

每个请求强制生成 64 tokens，每个并发档位前清空 cache：

| 并发 | 总输出 tokens | batch wall time | 平均请求延迟 | aggregate output tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 64 | 0.2921 s | 0.2917 s | 219.13 |
| 2 | 128 | 0.3009 s | 0.3005 s | 425.40 |
| 4 | 256 | 0.3019 s | 0.3009 s | 847.91 |

这是一次功能性、小样本观察：并发 4 把多个 decode 请求组合后，总输出吞吐提高，而单请求延迟在本轮基本持平。它不是正式 benchmark；请求很短、只测一批、没有统计 P95，也没有测 streaming TTFT。

这次“进入批处理”还有 scheduler 日志证据，而不只由墙钟时间推断：并发 4 时先 prefill 1 条请求，随后同一 prefill batch 接收另外 3 条，decode 日志显示 `#running-req: 4`。

### 实验 D：静态显存比例

固定模型和 context length `1024`，每档完成一次强制 256-token 生成，并持续采样显存：

| `mem_fraction_static` | KV tokens | graph 后余量 | 请求峰值 | 峰值余量 | 清理后 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.5` | 213,717 | 2.40 GB | 5,260 MiB | 2,928 MiB | 519 MiB |
| `0.6` | 273,732 | 1.63 GB | 5,952 MiB | 2,236 MiB | 519 MiB |
| `0.7` | 333,747 | 0.98 GB | 6,624 MiB | 1,564 MiB | 519 MiB |

`mem_fraction_static` 每提高 `0.1`，这组配置增加约 60,015 个 KV tokens，同时减少动态显存余量。三档都完成生成并清理干净；按照 graph 后至少 `0.75 GB`、峰值至少 `768 MiB` 余量的预设规则，`0.7` 是该固定工作负载在已测档位中的最高安全值。

本轮空闲占用为 `519 MiB`，与实验 A 的 `295 MiB` 不同，说明 WSL/driver 空闲占用会随宿主机状态变化。矩阵安全判断使用同一轮开始时的基线和相对回落，不依赖历史绝对值。

这里不能推出“0.7 永远最佳”：更大的模型、context、并发或不同 kernel 可能需要更多动态空间。日常 smoke 保留 `0.6`，正式 benchmark 显式使用本轮选出的 `0.7`。

### 实验 E：Streaming latency/throughput benchmark

固定 361 个输入 tokens、128 个输出 tokens，分别测 cold/warm cache；每组先 warmup 2 轮，再采样 10 轮：

| cache | 并发 | TTFT P50/P95 ms | TPOT P50/P95 ms | E2E P50/P95 ms | aggregate output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| cold | 1 | 16.52 / 17.53 | 4.516 / 4.522 | 590.21 / 590.81 | 216.82 |
| warm | 1 | 11.88 / 15.45 | 4.514 / 4.518 | 585.36 / 588.68 | 218.31 |
| cold | 2 | 26.95 / 31.22 | 4.525 / 4.565 | 602.17 / 603.67 | 424.80 |
| warm | 2 | 17.99 / 23.48 | 4.512 / 4.529 | 591.07 / 595.17 | 432.45 |
| cold | 4 | 48.89 / 50.47 | 4.606 / 4.821 | 634.07 / 635.33 | 806.63 |
| warm | 4 | 18.72 / 25.01 | 4.611 / 4.638 | 604.33 / 610.17 | 844.74 |
| cold | 8 | 73.79 / 155.68 | 4.872 / 5.272 | 692.57 / 701.69 | 1,451.96 |
| warm | 8 | 24.84 / 26.90 | 4.823 / 4.889 | 637.36 / 639.41 | 1,602.76 |

这些数据把 prefill 与 decode 的差异表现得很清楚：

- warm cache 显著压低 TTFT，且并发越高收益越明显；并发 8 的 TTFT P95 比 cold 低 `82.7%`。
- warm/cold 的 TPOT 很接近，说明前缀复用减少的是 prefill 工作，没有消除逐 token decode。
- warm 并发 8 的 aggregate throughput 是 warm 并发 1 的约 `7.34x`；并发带来总吞吐，但单请求 output tok/s 会下降。
- cold 并发 8 出现明显 TTFT/E2E 尾延迟，不能只报告平均值或 P50。
- 并发 1–8 的峰值显存在 `6,626–6,644 MiB`，短上下文下额外并发请求相对静态 pool 的增量很小。

这是 10 轮学习基线，不是生产压测。它证明测量方法和趋势可复现；正式容量规划还需要更长时间、随机化执行顺序、更多 prompt length 和系统负载控制。

这些延迟是客户端通过 OpenAI-compatible SSE 流观测的结果；TPOT 按 `(E2E - TTFT) / (completion_tokens - 1)` 计算。每批并发请求通过 barrier 同时释放，避免把线程启动顺序直接当成服务端排队。

## 12. 源码阅读路线

1. `docs/get_started/install.md`、`docs/basic_usage/openai_api.rst`：先看固定 release 的用户入口。
2. `python/sglang/launch_server.py`：理解入口分流与进程清理。
3. `python/sglang/srt/entrypoints/http_server.py::launch_server`：理解 HTTP 与 engine 边界。
4. `python/sglang/srt/managers/tokenizer_manager.py`：追踪请求如何变成 token ids。
5. `python/sglang/srt/managers/scheduler.py::event_loop_normal`：掌握 continuous batching 主循环。
6. `python/sglang/srt/managers/schedule_policy.py`：理解 FCFS/LPM 等策略。
7. `python/sglang/srt/managers/tp_worker.py`：看 scheduler 如何调用 model runner。
8. `python/sglang/srt/model_executor/model_runner.py`：看模型加载、forward 和 graph 初始化。
9. `python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py`：理解显存预算。
10. `python/sglang/srt/mem_cache/radix_cache.py`：理解 prefix match、insert、evict。
11. `python/sglang/jit_kernel/` 和 `sgl-kernel/`：最后再进入 kernel 层。

阅读时始终用运行问题驱动：

- 参数在哪里被解析？
- 哪个进程拥有这段状态？
- 哪一步从 CPU 控制流跨到 GPU 执行？
- 这个优化改变吞吐、延迟还是显存？
- 失败时谁负责终止其他子进程？

## 13. 后续开放问题

- 当前 4060 Ti 上 Triton 与 FlashInfer 的差异多大？
- 共享前缀达到多少 token 后，Radix Cache 收益能稳定超过调度开销？
- cold 并发 8 的 TTFT 尾延迟来自 prefill 排队、请求到达偏差还是其他调度路径？
- 输入长度扩展到 128/512/896 tokens 时，`0.7` 的动态显存余量和吞吐曲线如何变化？
- 在独立 worktree 中升级到 CUDA 13/Torch 2.11 release 后，显存、JIT 和吞吐相对当前基线如何变化？

这些问题应以重复实验回答，而不是从一次 smoke 或单批并发结果推断。
