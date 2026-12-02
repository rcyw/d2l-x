# SGLang 架构深度分析

> SGLang 是一个多进程、基于 ZMQ IPC 的 LLM 推理引擎，结合了前缀缓存基数树（RadixAttention）、零开销连续批处理调度器、可插拔的模型/硬件后端，在单 GPU 到机架级集群上实现高吞吐低延迟推理。

## 1. 核心问题与设计目标

大语言模型推理面临三个核心挑战：

| 挑战 | 问题 | SGLang 解决方案 |
|------|------|---------------|
| **吞吐** | 逐请求处理浪费 GPU 计算，decode 阶段内存受限 | 连续批处理（continuous batching）+ 混合 chunked prefill |
| **延迟** | 共享前缀（系统提示、few-shot）重复计算 | RadixAttention 前缀缓存树 |
| **灵活性** | 生产系统需要兼容 OpenAI API、结构化输出、多模态、推测解码、LoRA、PD 分离 | 模块化运行时 + 可插拔后端 |

SGLang **不解决**的问题：
- 模型训练（仅推理，但可作为 RL rollout 后端被 verl/AReaL 集成）
- Agent 框架（`lang/` 是轻量 DSL，不是 LangChain 级别的编排框架）
- 托管云部署（运行时自托管，云集成由用户/合作伙伴完成）

## 2. 仓库结构

```
sglang/
├── python/sglang/             # 主 Python 包
│   ├── srt/                   # SGLang Runtime（推理引擎核心）
│   │   ├── entrypoints/       # HTTP/gRPC/Engine API 入口
│   │   ├── managers/          # Scheduler, TokenizerManager, DetokenizerManager
│   │   ├── model_executor/    # ModelRunner, CUDA Graph, forward 逻辑
│   │   ├── models/            # 100+ 模型实现（Llama, DeepSeek, Qwen...）
│   │   ├── layers/            # Attention, MoE, 量化, RoPE
│   │   │   ├── attention/     # 20+ 注意力后端
│   │   │   ├── moe/           # MoE 层和 EP 分发
│   │   │   └── quantization/  # FP8/FP4/GPTQ/AWQ/Marlin/...
│   │   ├── mem_cache/         # Radix 前缀缓存, KV 内存池
│   │   ├── disaggregation/    # Prefill-Decode 分离
│   │   ├── speculative/       # EAGLE/N-gram/MTP 推测解码
│   │   ├── constrained/       # 语法/结构化输出（xgrammar/outlines）
│   │   ├── lora/             # Multi-LoRA 批量推理
│   │   ├── multimodal/        # 视觉/音频处理器
│   │   ├── distributed/       # TP/PP/EP/DP 并行状态
│   │   ├── observability/     # Prometheus 指标, OpenTelemetry 追踪
│   │   └── ...
│   ├── lang/                  # 前端 DSL（Python → IR → Backend）
│   ├── cli/                   # CLI（sglang serve/generate）
│   └── jit_kernel/            # Triton 自定义 kernel
├── sgl-kernel/                # 独立 CUDA/Triton kernel 包（C++/CUDA）
├── sgl-model-gateway/         # 外部路由/负载均衡器（Rust 实现）
└── docs/                      # 文档
```

## 3. 整体架构

```mermaid
flowchart TD
    subgraph External["外部层"]
        CLI["sglang serve CLI"]
        Gateway["sgl-model-gateway<br/>(Rust 路由器)"]
    end

    subgraph Server["HTTP/gRPC 服务进程"]
        HTTP["FastAPI HTTP Server<br/>entrypoints/http_server.py"]
        OAPI["OpenAI 兼容 API<br/>entrypoints/openai/"]
        TM["TokenizerManager<br/>(异步, 主进程)"]
        DT["DetokenizerManager<br/>(子进程)"]
    end

    subgraph Scheduler["调度器子进程"]
        SCH["Scheduler<br/>managers/scheduler.py"]
        SP["SchedulePolicy<br/>(LPM / FCFS / DFS-weight)"]
        RC["RadixCache<br/>前缀缓存树"]
    end

    subgraph Worker["GPU Worker"]
        TPW["TpModelWorker<br/>managers/tp_worker.py"]
        MR["ModelRunner<br/>model_executor/model_runner.py"]
        CG["CUDAGraphRunner"]
        MODEL["Model (Llama, DeepSeek, ...)"]
        KV["KV Cache 内存池"]
    end

    subgraph DP["数据并行 (可选)"]
        DPC["DataParallelController"]
    end

    CLI --> HTTP
    Gateway -->|"HTTP 分发"| HTTP
    HTTP --> OAPI
    OAPI --> TM
    TM -->|"ZMQ IPC"| DPC
    DPC -->|"ZMQ IPC"| SCH
    TM -->|"ZMQ IPC (dp=1)"| SCH
    SCH --> SP
    SCH --> RC
    SCH -->|"forward"| TPW
    TPW --> MR
    MR --> CG
    MR --> MODEL
    MODEL --> KV
    SCH -->|"ZMQ IPC"| DT
    DT -->|"ZMQ IPC"| TM
```

## 4. 进程模型

SGLang 采用 **多进程 + ZMQ IPC** 架构，这是其实现「零开销调度」的关键设计：

| 进程 | 职责 | 源码位置 |
|------|------|----------|
| **Main（HTTP）** | FastAPI 路由 + TokenizerManager（异步） | `entrypoints/http_server.py` |
| **Scheduler** | 批调度、GPU forward、前缀缓存管理 | `managers/scheduler.py`（每 GPU rank 一个） |
| **Detokenizer** | 增量 token → text 转换 | `managers/detokenizer_manager.py` |
| **DP Controller** | 跨 DP worker 负载均衡 | `managers/data_parallel_controller.py` |

**为什么选择多进程而非多线程？**
- Scheduler 运行同步 `while True` 循环（非 async），彻底避免 Python GIL 争用
- ZMQ PUSH/PULL 实现无锁的跨进程通信
- 每个 GPU rank 独立进程，NUMA 亲和性绑定

### 进程启动链

```mermaid
sequenceDiagram
    participant CLI as CLI / launch_server
    participant HTTP as HTTP Server
    participant SCH as Scheduler(s)
    participant DT as DetokenizerManager
    participant TM as TokenizerManager

    CLI->>HTTP: launch_server(server_args)
    HTTP->>SCH: mp.Process(run_scheduler_process) × N
    SCH-->>HTTP: pipe.send(init_info)
    HTTP->>DT: mp.Process(run_detokenizer_process)
    HTTP->>TM: init TokenizerManager(ZMQ connect)
    HTTP->>HTTP: uvicorn.run(app)
    Note over HTTP,TM: SubprocessWatchdog 监控子进程健康
```

**启动模式分发**（`launch_server.py`）：
- `encoder_only` → 嵌入专用服务
- `grpc_mode` → gRPC 服务
- `use_ray` → Ray Actor 部署
- 默认 → FastAPI HTTP 模式

## 5. 调度器与连续批处理

### 5.1 事件循环

`Scheduler` 是引擎的心脏（~4000 行），提供两种事件循环模式：

**Normal 模式**（`event_loop_normal`）：
```python
while True:
    recv_reqs = self.request_receiver.recv_requests()   # ZMQ 非阻塞接收
    self.process_input_requests(recv_reqs)              # 入队 waiting_queue

    batch = self.get_next_batch_to_run()                # 调度策略
    if batch:
        result = self.run_batch(batch)                  # GPU forward
        self.process_batch_result(batch, result)        # 完成/继续判断
    else:
        self.on_idle()                                  # 空闲时自检
```

**Overlap 模式**（`event_loop_overlap`）：
- 使用独立 CUDA stream（`schedule_stream` 和 `forward_stream`）
- CPU 调度（下一 batch 的 prefix match + 内存分配）与当前 batch 的 GPU forward 重叠
- 通过 WAR barrier（`schedule_stream.wait_stream(forward_stream)`）保证内存安全
- 批结果延迟一个迭代处理

### 5.2 调度策略

`SchedulePolicy`（`managers/schedule_policy.py`）决定 waiting_queue 中哪些请求优先 prefill：

| 策略 | 类型 | 机制 |
|------|------|------|
| **LPM** | Cache-aware | 最长前缀匹配优先 — 最大化缓存复用 |
| **DFS-weight** | Cache-aware | 基于 radix 树深度优先搜索加权 |
| **FCFS** | Cache-agnostic | 先到先服务（默认） |
| **LOF** | Cache-agnostic | 最长输出优先 |
| **Routing-key** | Cache-agnostic | 按路由键频率优先（multi-tenant 场景） |

额外机制：
- **In-batch prefix caching**: 当 waiting_queue 中多个请求共享前缀时，合并 prefill
- **Priority scheduling**: 支持请求优先级 + 抢占式调度
- **Prefill delayer**: 延迟 prefill 以等待更多可合并请求（DP 场景下跨 rank 同步）
- **`CLIP_MAX_NEW_TOKENS`**: 裁剪 max_new_tokens 估计值，避免过度保守

### 5.3 连续批处理与混合 Chunked Prefill

SGLang 的 continuous batching 将 **prefill（extend）请求** 和 **decode 请求** 在同一 GPU batch 中执行：

- `chunked_prefill_size` 控制单次 prefill 的最大 token 数
- `enable_mixed_chunk=True` 时，decode tokens 可以填充 prefill batch 的空闲 slots
- 长 prompt 自动分多个迭代完成 prefill（`chunked_req` 跟踪中间状态）
- Pipeline Parallel 场景下支持动态 chunking（`enable_dynamic_chunking`）

### 5.4 内存管理与调度约束

调度受以下约束限制：
- `max_total_num_tokens`: GPU KV 缓存总容量
- `max_running_requests`: 最大并发请求数
- `max_prefill_tokens`: 单次迭代最大 prefill token 数
- `NewTokenRatioTracker`: 动态追踪 decode/prefill token 比率，自适应内存预留

## 6. RadixAttention 前缀缓存

### 6.1 设计思想

RadixAttention 是 SGLang 的核心创新之一。其核心观察是：

- 大量请求共享相同的前缀（系统提示、few-shot 示例、对话历史）
- 传统 KV 缓存在请求结束后丢弃，新请求重新计算
- Radix 树可以按 token 序列索引 KV 缓存，实现跨请求复用

### 6.2 数据结构

```mermaid
flowchart LR
    subgraph RadixTree["Radix 前缀树"]
        ROOT["Root"] --> SYS["System prompt<br/>[1024 tokens]"]
        SYS --> A["User A context<br/>[256 tokens]"]
        SYS --> B["User B context<br/>[128 tokens]"]
        A --> A1["Query 1"]
        A --> A2["Query 2"]
    end

    subgraph Pool["三级内存池"]
        P1["ReqToTokenPool<br/>请求 → token slot 映射"]
        P2["TokenToKVPoolAllocator<br/>token slot → KV index 分配"]
        P3["KVCache 物理张量<br/>GPU 上的 K/V tensors (paged)"]
    end

    RadixTree -->|"value = KV indices"| Pool
```

**核心类**（`mem_cache/radix_cache.py`）：
- `RadixKey`: token_ids + extra_key（LoRA ID / cache salt），支持 bigram 模式（EAGLE）
- `TreeNode`: children dict + value(KV indices tensor) + lock_ref + LRU timestamp + host_value
- `RadixCache`: 树的顶层管理器，提供 `match_prefix` / `insert` / `evict`

**缓存层次**：
- **Device tier**: GPU 上的 KV 缓存（主要）
- **Host tier**: CPU 内存备份（HiCache）
- **External storage**: Mooncake / NIXL / LMCache / HF3FS

### 6.3 前缀匹配流程

```python
# schedule_policy.py: match_prefix_for_req
match_result = tree_cache.match_prefix(
    MatchPrefixParams(key=RadixKey(token_ids, extra_key=req.extra_key))
)
req.prefix_indices = match_result.device_indices      # GPU 上已缓存的 KV indices
req.host_hit_length = match_result.host_hit_length    # Host 层命中长度
req.num_matched_prefix_tokens = min(len(prefix_indices) + host_hit_length, max_len)
```

匹配到的前缀跳过 prefill 计算，仅需计算未匹配的后缀部分。

### 6.4 驱逐策略

通过 `eviction_strategy` 支持 LRU 和其他策略。Page-aligned 驱逐确保内存碎片最小化。Lock-ref 计数防止正在使用的缓存被驱逐。

### 6.5 RadixAttention vs RadixCache

两者是**不同概念**：

| 名称 | 位置 | 职责 |
|------|------|------|
| `RadixCache` | `mem_cache/radix_cache.py` | 前缀 KV 缓存索引树 |
| `RadixAttention` | `layers/radix_attention.py` | 模型中的 attention 层 `nn.Module` |

`RadixAttention.forward(q, k, v, forward_batch)` 将注意力计算委托给配置的后端（FlashInfer/Triton/...），通过 memory pool 系统读写 KV 缓存。

## 7. 模型执行

### 7.1 ModelRunner

`ModelRunner`（`model_executor/model_runner.py`, ~3600 行）是 GPU 前向传播的核心：

- 初始化分布式环境（NCCL, TP/PP groups）
- 通过 `model_loader/` 加载模型权重
- 管理 CUDA Graph 捕获/重放（decode 固定 batch shape）
- 协调 attention 后端选择
- 处理 FP8/FP4/INT4 量化

**CUDA Graph 优化**：
- Decode 阶段 batch shape 变化有限 → 预捕获常见 shape 的 CUDA Graph
- `CUDAGraphRunner` / `PiecewiseCudaGraphRunner` / `BreakableCudaGraphRunner` 三种实现
- 避免每次 decode 的 kernel launch 开销

### 7.2 TpModelWorker

`TpModelWorker`（`managers/tp_worker.py`）是 Scheduler 与 ModelRunner 之间的桥梁：
- 拥有 `ModelRunner` 实例
- `forward_batch_generation()`: 构建 `ForwardBatch` → 调用 model forward → 采样 token
- 提供容量信息（`max_total_num_tokens`, `max_running_requests`）

### 7.3 注意力后端系统

SGLang 支持 **20+ 注意力后端**，通过注册表模式管理（`layers/attention/attention_registry.py`）：

| 后端 | 适用场景 |
|------|---------|
| **flashinfer** | 默认，通用 MHA（NVIDIA SM80+） |
| **flashinfer_mla** | DeepSeek MLA 架构 |
| **triton** | 跨平台 Triton 实现 |
| **fa3 / fa4** | FlashAttention v3/v4 (SM80-90) |
| **dsa** | DeepSeek Sparse Attention |
| **dsv4** | DeepSeek V4 专用 |
| **flashmla / cutlass_mla / trtllm_mla** | MLA 变体 |
| **aiter** | AMD ROCm 专用 |
| **wave** | Wave Computing |
| **ascend** | 华为 Ascend NPU |
| **intel_amx** | Intel Xeon CPU |
| **dual_chunk_flash_attn** | 双 chunk 长上下文 |
| **torch_native / flex_attention** | PyTorch 原生 |

选择逻辑：`--attention-backend` CLI 参数 → `ATTENTION_BACKENDS` 注册表 → 工厂函数创建实例。

### 7.4 量化支持

`layers/quantization/` 提供全面的量化方案：

| 类别 | 支持方案 |
|------|---------|
| Weight-only | GPTQ, AWQ, Marlin, GGUF, BitsAndBytes |
| Weight+Activation | FP8 (W8A8), INT8, BlockwiseINT8 |
| 极低精度 | FP4, MXFP4 |
| KV 缓存量化 | FP4 KV, FP8 KV |
| 厂商专用 | ModelOpt (NVIDIA), ModelSlim, AutoRound |

## 8. 推测解码（Speculative Decoding）

### 8.1 支持的算法

通过 `SpeculativeAlgorithm` 枚举统一管理（`speculative/spec_info.py`）：

| 算法 | 原理 | Worker 类 | Overlap 兼容 |
|------|------|-----------|-------------|
| **EAGLE** | Draft model 树搜索推测 | `EAGLEWorker(V2)` | 支持 spec-v2 |
| **EAGLE3** | EAGLE3 + aux hidden + hot vocab | 同上 | 支持 spec-v2 |
| **STANDALONE** | 独立 draft 模型 | `StandaloneWorker(V2)` | 支持 spec-v2 |
| **FROZEN_KV_MTP** | MTP draft 只读 target KV | `FrozenKVMTPWorker` | 不支持 |
| **DFLASH** | DFlash 推测解码 | `DFlashWorker` | 不支持 |
| **NGRAM** | CPU N-gram trie 查找（无 draft 权重）| `NGRAMWorker` | 不支持 |

另外支持通过插件注册自定义算法：`@SpeculativeAlgorithm.register("MY_SPEC")`

### 8.2 集成架构

```mermaid
flowchart TD
    CLI["--speculative-algorithm EAGLE"]
    SA["SpeculativeAlgorithm.from_string()"]
    SCH["Scheduler"]
    TP["TpModelWorker (target)"]
    SPEC["Spec Worker<br/>(create_worker())"]

    CLI --> SA
    SA --> SCH
    SCH -->|"init_model_worker()"| TP
    SCH -->|"maybe_init_draft_worker()"| SPEC
    SCH -->|"model_worker = draft_worker"| SPEC
    SPEC -->|"内部驱动"| TP

    subgraph SpecV2["Spec-V2 Decode 循环 (EAGLE)"]
        D["draft() → 候选 tokens"]
        V["verify(batch) → 验证结果"]
        DE["draft_extend() → 为下一轮准备"]
        D --> V --> DE
    end

    SPEC --> SpecV2
```

**关键设计**：当启用推测解码时，`Scheduler.model_worker` 指向 spec worker 而非 target worker。Spec worker 内部协调 draft → verify → draft_extend 流程，对调度器透明。

### 8.3 Spec-V2 与 Overlap 流水线

Spec-V2 路径（EAGLE/EAGLE3/STANDALONE）将 verify 和 draft_extend 分布在相邻迭代中，通过 `FutureMap` 传递中间状态，实现 CPU 调度和 GPU 计算的最大重叠。

## 9. 结构化输出（Constrained Generation）

### 9.1 架构分层

```mermaid
flowchart TB
    API["SamplingParams<br/>json_schema | regex | ebnf | structural_tag"]
    GM["GrammarManager<br/>异步编译 + 缓存 + 编译队列"]
    REQ["Req.grammar<br/>BaseGrammarObject (FSM 状态机)"]
    SB["ScheduleBatch.sampling_info"]
    MASK["update_regex_vocab_mask()<br/>填充 allowed-token bitmask"]
    LOGITS["apply_logits_bias(logits)<br/>penalties + grammar mask → -inf"]
    SAMP["Sampler (top-k / top-p / greedy)"]
    POST["accept_token(token)<br/>推进 FSM 状态"]

    API --> GM
    GM -->|"异步编译/缓存"| REQ
    REQ --> SB
    SB --> MASK
    MASK --> LOGITS
    LOGITS --> SAMP
    SAMP --> POST
    POST -->|"下一 token"| MASK
```

### 9.2 Grammar 后端

通过 `--grammar-backend` 选择：

| 后端 | 支持格式 | 特点 |
|------|---------|------|
| **xgrammar**（默认） | JSON Schema, Regex, EBNF, Structural Tag | 高性能，支持 vocab mask 批量生成 |
| **outlines** | Regex, JSON | FSM + Jump-forward 优化 |
| **llguidance** | Microsoft Guidance 约束 | 支持复杂语法 |

### 9.3 关键流程

1. **编译阶段**：请求到达 → GrammarManager 查找缓存或提交异步编译 → `ThreadPoolExecutor`
2. **等待阶段**：编译中的请求在 `grammar_queue`（不在 `waiting_queue`），编译完成后转移
3. **推理阶段**：每步 forward 后，grammar 填充 vocab mask → 非法 token logit 设为 `-inf` → 采样
4. **状态推进**：采样 token 后调用 `grammar.accept_token(token)`，推进 FSM 状态
5. **终止判断**：`grammar.is_terminated()` → 请求完成

**与 penalty 的关系**：Grammar mask 是硬约束（`-inf`），penalties 是软惩罚（加减乘），两者独立但共享 `apply_logits_bias()` 管道。

## 10. 多模态推理

### 10.1 处理流水线

```mermaid
flowchart LR
    A["API 请求<br/>image/video/audio + prompt"] --> B["BaseMultimodalProcessor<br/>load_mm_data (并行 IO)"]
    B --> C["HF AutoProcessor<br/>pixel_values / grid metadata"]
    C --> D["MultimodalDataItem<br/>features + offsets + pad_value"]
    D --> E["Scheduler / ForwardBatch"]
    E --> F["embed_mm_inputs<br/>ViT encode + cache"]
    F --> G["LLM forward<br/>合并文本+视觉 embeddings"]
```

### 10.2 四阶段处理

| 阶段 | 位置 | 操作 |
|------|------|------|
| **加载** | TokenizerManager | 并行加载原始媒体（线程池），支持 GPU 解码加速 |
| **预处理** | BaseMultimodalProcessor | 调用 HF AutoProcessor 生成 pixel_values 等张量 |
| **打包** | process_and_combine_mm_data | 构建 MultimodalDataItem，计算 content hash 用于缓存 |
| **嵌入** | embed_mm_inputs | ViT 编码（支持 CUDA Graph），替换 placeholder tokens |

**优化**：
- 每个 model 注册独立的 Processor 子类（~40 个，覆盖 Qwen-VL, LLaVA, InternVL 等）
- `MultiModalStaticCache` 按 hash 缓存 ViT 输出，避免重复编码
- `ViTCudaGraphRunner` 对固定 shape 的 ViT forward 做 CUDA Graph 捕获
- Chunked prefill 场景下只编码当前 chunk 覆盖的图像
- 支持 CUDA IPC 跨进程传输多模态张量

## 11. Multi-LoRA 批量推理

### 11.1 核心设计

SGLang 基于 S-LoRA / Punica 论文实现 multi-LoRA 高效推理：

```mermaid
flowchart TD
    A["Batch: 请求携带不同 lora_id"] --> B["LoRAMemoryPool<br/>GPU 固定 slot 池 (max_loras_per_batch)"]
    B -->|"fetch_new_loras()"| C["LRU 驱逐/加载<br/>按需换入 adapter 权重"]
    C --> D["prepare_lora_batch()<br/>weight_indices + ranks + scalings"]
    D --> E["Triton Segment-GEMM<br/>tokens 按 adapter 排序, 分段矩阵乘"]
    E --> F["y = Wx + scaling · B(Ax)"]
```

### 11.2 关键机制

- **固定 GPU 池**：预分配 `max_loras_per_batch` 个 slot，每 slot 存储一个 adapter 的 A/B 权重
- **LRU 驱逐**：batch 中新出现的 adapter 替换最近最少使用的 slot，pinned adapter 受保护
- **分段 GEMM**：tokens 按 lora_id 排序后形成连续段，Triton kernel 一次 launch 处理多个 adapter
- **CUDA Graph 兼容**：decode 阶段预分配 `cuda_graph_batch_info`
- **Overlap Loading**：`LoRAOverlapLoader` 在侧 CUDA stream 异步预加载 adapter

**支持的目标层**：qkv_proj, gate_up_proj, down_proj, MoE experts, embed_tokens, lm_head。

## 12. Prefill-Decode 分离（PD Disaggregation）

### 12.1 动机

- Prefill 是计算密集型（长序列矩阵乘），Decode 是内存带宽密集型（逐 token 自回归）
- 混合部署导致相互干扰（decode 延迟抖动、prefill 被 decode 抢占 memory）
- 分离后各自独立扩缩容

### 12.2 实现

通过 Scheduler mixin 组合实现：
- `SchedulerDisaggregationPrefillMixin`: Prefill 节点完成后传输 KV 到 decode 节点
- `SchedulerDisaggregationDecodeMixin`: Decode 节点接收 KV，管理 `DecodePreallocQueue` / `DecodeTransferQueue`

**传输后端**：
| 后端 | 位置 | 传输方式 |
|------|------|---------|
| **NIXL** | `disaggregation/nixl/` | RDMA / GPU Direct |
| **Mooncake** | `disaggregation/mooncake/` | Mooncake KV 传输 |
| **MoRI** | `disaggregation/mori/` | Memory-oriented |
| **gRPC** | `disaggregation/encode_grpc_server.py` | gRPC 流式传输 |

### 12.3 外部路由支持

`sgl-model-gateway` 的 `MiniLoadBalancer` 和 Rust Router 支持 PD 模式：将请求按 prefill/decode 角色路由到不同 worker pool。

## 13. 路由与负载均衡

三层路由系统：

| 层级 | 位置 | 策略 | 适用场景 |
|------|------|------|---------|
| **外部路由** | `sgl-model-gateway/`（Rust） | cache_aware, round_robin, power_of_two | 多节点集群 |
| **DP 控制器** | `managers/data_parallel_controller.py` | round_robin, total_tokens, total_requests | 单节点多 GPU DP |
| **Expert-Parallel LB** | `srt/eplb/` | Expert placement 策略 | MoE 模型 Expert 分布 |

**外部路由器**（Rust 实现，Python bindings）：
- Cache-aware 策略：根据请求前缀哈希路由到最可能有缓存命中的 worker
- 支持 PD 分离路由：分离的 prefill/decode worker pool

## 14. 模型注册与加载

### 14.1 自动发现机制

```mermaid
flowchart LR
    Scan["pkgutil.iter_modules<br/>扫描 srt/models/*.py"] --> Entry["查找 EntryClass<br/>属性"]
    Entry --> Map["注册: class.__name__ → class<br/>(如 LlamaForCausalLM)"]
    Map --> Registry["ModelRegistry.models dict"]
    Load["HF config.architectures"] --> Resolve["resolve_model_cls()"]
    Resolve --> Match["逐个匹配 registry"]
    Match --> Fallback["无匹配 → TransformersForCausalLM<br/>通用 fallback"]
```

### 14.2 扩展方式

- `SGLANG_EXTERNAL_MODEL_PACKAGE` 环境变量注册外部模型包
- `SGLANG_DISABLED_MODEL_ARCHS` 禁用特定模型
- 每个模型文件导出 `EntryClass`（单个 class 或 class 列表）

## 15. 前端 DSL（SGLang Language）

### 15.1 编程模型

```python
import sglang as sgl

@sgl.function
def multi_turn(s, question):
    s += sgl.system("You are a helpful assistant.")
    s += sgl.user(question)
    s += sgl.assistant(sgl.gen("answer", max_tokens=256))

# 执行
state = multi_turn.run(question="What is SGLang?", backend=sgl.Runtime("meta-llama/..."))
print(state["answer"])
```

### 15.2 执行链

```mermaid
flowchart LR
    User["@sgl.function<br/>用户 Python 函数"] --> API["api.py<br/>gen/select/system/user"]
    API --> IR["ir.py<br/>SglGen, SglSelect, SglRoleBegin"]
    IR --> Exec["interpreter.py<br/>StreamExecutor"]
    Exec --> Backend["backend/*.py<br/>适配器"]
    Backend --> Runtime["本地 SRT / OpenAI / Anthropic"]
```

**IR 节点类型**：`SglGen`（生成）、`SglSelect`（选择）、`SglRoleBegin/End`（角色）、`SglImage/Video`（多模态）、`SglFork`（并行分支）、`SglSamplingParams`

**后端适配器**：`runtime_endpoint.py`（本地 SRT）, `openai.py`, `anthropic.py`, `vertexai.py`, `litellm.py`

## 16. 可观测性

### 16.1 Prometheus 指标

| 类别 | 代表指标 |
|------|---------|
| 队列/运行状态 | `sglang:num_running_reqs`, `sglang:num_queue_reqs`, `sglang:gen_throughput` |
| KV 缓存 | `sglang:token_usage`, `sglang:cache_hit_rate`, `sglang:kv_available_tokens` |
| 延迟 | `sglang:time_to_first_token_seconds`, `sglang:e2e_request_latency_seconds` |
| 推测解码 | `sglang:spec_accept_rate`, `sglang:spec_accept_length` |
| LoRA | `sglang:lora_pool_slots_used`, `sglang:lora_pool_utilization` |
| Grammar | compilation time, cache hits, schema size histograms |
| 执行 | `sglang:forward_execution_seconds_total`, CUDA graph passes |

### 16.2 分布式追踪

- **OpenTelemetry OTLP**: gRPC/HTTP 导出，W3C trace context 传播
- **请求生命周期 Span**: tokenize → prefill_forward → decode_loop → detokenize
- **PD 分离 Span**: prefill_bootstrap → transfer_kv_cache → decode_bootstrap

### 16.3 实时遥测

- **ForwardPassMetrics**: 每调度迭代通过 ZMQ PUB 发布指标（供 Dynamo 等外部消费）
- **Request Metrics Export**: 按请求导出详细指标到文件（`--export-metrics-to-file-dir`）

## 17. 扩展机制总览

| 机制 | 接口 | 用途 |
|------|------|------|
| **插件系统** | `load_plugins()` hook | 覆盖 scheduler/server_args/模型行为 |
| **模型注册** | `EntryClass` 导出 | 添加新模型架构 |
| **Radix 缓存后端** | `mem_cache/registry.py` | 自定义前缀缓存实现 |
| **注意力后端** | `@register_attention_backend` | 新增/替换注意力 kernel |
| **硬件后端** | `srt/hardware_backend/` | NPU/XPU/MUSA/MLX 适配 |
| **Engine 子类化** | 覆盖 `run_scheduler_process_func` | 自定义部署（如 Ray） |
| **外部模型包** | `SGLANG_EXTERNAL_MODEL_PACKAGE` env | 从外部包注册模型 |
| **DP 负载均衡** | `LoadBalanceMethod` 枚举 | 自定义请求分发策略 |
| **PD 传输后端** | `srt/disaggregation/` 模块 | NIXL/Mooncake/gRPC 传输 |
| **结构化输出后端** | `--grammar-backend` | xgrammar/outlines/llguidance |
| **推测解码算法** | `@SpeculativeAlgorithm.register()` | 自定义推测算法 |
| **LoRA 后端** | `lora/backend/` | Triton/Torch/Chunked/Ascend |

## 18. 关键结论与证据表

| 断言 | 证据 | 源码位置 |
|------|------|----------|
| 多进程架构（非多线程） | `mp.Process(run_scheduler_process)`, ZMQ IPC | `entrypoints/engine.py:_launch_subprocesses` |
| 零开销调度器（无 async/await） | 同步 `while True` + `zmq.PULL` | `managers/scheduler.py:1426` |
| 前缀缓存基于 radix 树（非哈希表） | `TreeNode` with children dict, prefix matching | `mem_cache/radix_cache.py:198-289` |
| KV 缓存是 paged 的 | 三级内存池 + page_size 对齐 | `mem_cache/memory_pool.py`, `allocator/` |
| 模型从 HF config 自动发现 | `pkgutil.iter_modules` + `EntryClass` | `models/registry.py` |
| CUDA Graph 用于 decode（非 prefill） | `CUDAGraphRunner` 捕获固定 decode batch shape | `model_executor/cuda_graph_runner.py` |
| 支持 overlap 和 non-overlap 调度 | `event_loop_normal` vs `event_loop_overlap` | `managers/scheduler.py:1426-1505` |
| PD 分离通过 mixin 组合实现 | `SchedulerDisaggregation{Decode,Prefill}Mixin` | `managers/scheduler.py:286-294` |
| 推测解码通过单一分发键统一 | `spec_algorithm.create_worker()` | `speculative/spec_info.py:161-235` |
| 结构化输出异步编译不阻塞推理 | `grammar_queue` + `ThreadPoolExecutor` | `constrained/grammar_manager.py` |
| Multi-LoRA 基于分段 GEMM | Triton `sgemm_lora_a/b_fwd` | `lora/backend/triton_backend.py` |
| 外部路由器用 Rust 实现 | `sgl-model-gateway/` Python bindings | `sgl-model-gateway/bindings/python/` |

## 19. 源码阅读路线

按以下顺序深入学习，从整体到细节：

### 第一轮：入口与生命周期
1. `python/sglang/launch_server.py` — 启动模式分发
2. `srt/entrypoints/engine.py` — 子进程编排逻辑
3. `srt/entrypoints/http_server.py` — FastAPI 路由注册

### 第二轮：请求路径
4. `srt/entrypoints/openai/serving_chat.py` — OpenAI 兼容层
5. `srt/managers/tokenizer_manager.py` — 分词 + 路由
6. `srt/managers/io_struct.py` — IPC 消息类型定义

### 第三轮：调度核心
7. `srt/managers/scheduler.py` — 重点看 `event_loop_normal`, `get_next_batch_to_run`
8. `srt/managers/schedule_policy.py` — 调度策略实现
9. `srt/managers/schedule_batch.py` — Batch 数据结构

### 第四轮：缓存与内存
10. `srt/mem_cache/radix_cache.py` — 树操作
11. `srt/mem_cache/memory_pool.py` — 物理存储
12. `srt/mem_cache/allocator/` — 分配器变体

### 第五轮：模型执行
13. `srt/managers/tp_worker.py` — Worker 接口
14. `srt/model_executor/model_runner.py` — 前向逻辑
15. `srt/model_executor/cuda_graph_runner.py` — Graph 捕获/重放

### 第六轮：模型实现
16. `srt/models/registry.py` — 注册机制
17. `srt/models/llama.py` — 参考实现（看层组合）

### 进阶专题
18. `srt/speculative/` — 推测解码（从 `spec_info.py` 开始）
19. `srt/constrained/` — 结构化输出（从 `grammar_manager.py` 开始）
20. `srt/disaggregation/` — PD 分离
21. `srt/lora/lora_manager.py` — LoRA 管理
22. `srt/layers/attention/` — 注意力后端
23. `srt/layers/moe/` — Expert 并行
