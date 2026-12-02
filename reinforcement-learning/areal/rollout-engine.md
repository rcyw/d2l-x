# Rollout Engine 轨迹生产架构解析

目标：从 Agentic RL 的轨迹生产问题出发，理解 AReaL 里的 rollout engine 是什么、它支持哪些推理后端，以及它如何把 dataset、agent workflow、SGLang/vLLM 推理服务和最终训练轨迹串起来。

本文基于本地 `external/areal` 源码整理。`external/` 是本仓库忽略目录，下面的源码路径用于本地阅读定位，不作为稳定的仓库链接。

## 1. 轨迹生产要解决什么问题

在 Agentic RL 里，训练数据不是静态样本，而是模型在任务、工具和环境里实时生成的 episode。rollout engine 要解决的是“如何稳定、高吞吐、可训练地生产轨迹”。

这里的难点不只是调用一次 `generate()`：

| 设计问题 | 为什么需要独立 rollout 架构 |
|---|---|
| agent episode 可能多轮 | 一条训练样本可能包含多次模型调用、工具调用和环境反馈 |
| 推理吞吐和训练节奏不同 | rollout 适合异步并发，actor update 是按 batch 同步推进 |
| 轨迹必须可训练 | 需要 token、logprob、loss mask、reward、version，而不只是文本 |
| reward 来自外部逻辑 | agent harness 负责判断任务成败，rollout 层要把 reward 绑定回 interaction |
| 推理后端要高效 | SGLang/vLLM 更适合 serving，FSDP/Megatron 更适合训练 |
| 权重会不断变化 | rollout 必须加载 actor 新权重，并记录样本来自哪个版本 |
| 异步会引入 off-policy | 需要 staleness 控制，避免大量旧策略样本污染更新 |
| agent 代码要低侵入 | 最好让用户继续写 OpenAI-compatible agent，而不是改写底层推理协议 |

所以 rollout engine 是 Agentic RL 框架中的“样本生产系统”，不是一个普通推理 client。

## 2. AReaL 的轨迹生产答案

rollout engine 是 AReaL 训练闭环里负责“产生可训练轨迹”的推理侧系统。

它不负责更新 actor 权重。它负责：

1. 从 dataloader 取 prompt / task data。
2. 调用 workflow 或 agent harness 生成 episode。
3. 通过 SGLang 或 vLLM 等推理服务完成模型生成和打分。
4. 把多轮交互、token、logprob、reward、mask 等整理成 trajectory。
5. 用并发队列和 staleness 约束控制生产速度。
6. 在 actor 更新后接收新权重，让后续 rollout 使用更新后的策略。

一句话：

```text
PPOTrainer 负责编排训练闭环；
actor engine 负责更新策略模型；
rollout engine 负责用当前策略生成训练轨迹。
```

从设计上看，AReaL 把 rollout 拆成四层：

| 层次 | 解决的问题 |
|---|---|
| workflow / agent layer | 用户任务逻辑如何运行，reward 如何返回 |
| proxy / interaction layer | OpenAI-compatible 调用如何被记录成 interaction |
| inference backend layer | SGLang/vLLM 如何生成 token、返回 logprob、加载新权重 |
| async control layer | 并发、队列、staleness、worker RPC、版本如何管理 |

## 3. 推荐阅读位置

| 入口 | 本地路径 | 读什么 |
|---|---|---|
| trainer 组装 rollout | `external/areal/areal/trainer/rl_trainer.py` | `_init_rollout()` 如何选择 SGLang/vLLM，`train()` 如何调用 rollout |
| 远端 rollout 控制器 | `external/areal/areal/infra/controller/rollout_controller.py` | 单控制器模式下如何调度多个 rollout worker |
| 远端推理引擎基类 | `external/areal/areal/infra/remote_inf_engine.py` | HTTP 推理适配、workflow executor、weight update、pause/resume |
| workflow executor | `external/areal/areal/infra/workflow_executor.py` | 异步任务、staleness、轨迹校验、过滤和 batch 准备 |
| SGLang backend | `external/areal/areal/engine/sglang_remote.py` | SGLang 的 generate、score、weight update 请求格式 |
| vLLM backend | `external/areal/areal/engine/vllm_remote.py` | vLLM 的 OpenAI-compatible 请求、logprob 解析和权重同步 |
| workflow API | `external/areal/areal/api/workflow_api.py` | `RolloutWorkflow` 的接口边界 |
| GSM8K 配置 | `external/areal/examples/math/gsm8k_grpo.yaml` | rollout backend、并发、staleness、SGLang/vLLM 参数 |

## 4. rollout engine 到底指什么

AReaL 里“rollout engine”不是一个单独类名，而是一组对象组合出来的推理侧能力。

| 层次 | 代表对象 | 作用 |
|---|---|---|
| 编排入口 | `PPOTrainer` | 在初始化阶段创建 rollout，在训练循环中请求新轨迹 |
| 单控制器调度 | `RolloutController` | 把 rollout task 分发给多个远端 inference worker |
| 推理引擎 | `RemoteInfEngine` | 连接推理服务，执行 workflow，提供 `generate` / `score` / `prepare_batch` |
| 后端适配 | `SGLangBackend` / `VLLMBackend` | 把 AReaL 请求翻译成 SGLang/vLLM HTTP 请求 |
| workflow 执行 | `WorkflowExecutor` | 异步执行 `workflow.arun_episode()`，产出 trajectory |
| 并发队列 | `BatchTaskDispatcher` | 提交任务、收集结果、配合 staleness 管理容量 |
| 版本控制 | `StalenessManager` | 限制旧权重产生的 rollout 数量，控制 off-policy 程度 |

可以把它理解成：

```text
rollout engine = controller / remote engine / backend / workflow executor 的组合
```

它和 actor engine 的边界非常清楚：

| 对比项 | rollout engine | actor engine |
|---|---|---|
| 主要目标 | 生成训练轨迹 | 更新 actor 权重 |
| 主要计算 | 推理、采样、打分、轨迹组装 | forward、loss、backward、optimizer step |
| 主要后端 | SGLang、vLLM | FSDP、Megatron |
| 输入 | dataset item、workflow、采样参数 | rollout batch、advantage、old logprob |
| 输出 | trajectory dict | 新模型权重、训练统计 |

## 5. 当前支持哪些 rollout engine

从 `PPOTrainer._init_rollout()` 看，当前 rollout backend 分支是：

| `rollout.backend` 前缀 | 引擎封装 | 后端适配 | 适合场景 | 备注 |
|---|---|---|---|---|
| `sglang` | `RemoteSGLangEngine` | `SGLangBackend` | 高吞吐采样、SGLang 原生 serving、支持部分 AReaL 扩展能力 | `return_routed_experts` 只支持 SGLang |
| `vllm` | `RemotevLLMEngine` | `VLLMBackend` | OpenAI-compatible serving、vLLM 生态、LoRA 请求模式 | `return_routed_experts` 不支持 vLLM |

如果配置成其他 backend，源码会直接报错：

```text
Invalid backend: ..., expected sglang or vllm
```

注意，`fsdp` 和 `megatron` 是训练侧 actor backend，不是 rollout backend。GSM8K GRPO 案例里常见组合是：

```yaml
rollout:
  backend: "sglang:d4p1t1"

actor:
  backend: "fsdp:d4p1t1"
```

这表示：rollout 用 SGLang 产生轨迹，actor 用 FSDP 更新权重。

## 6. 配置先从 `rollout.backend` 看起

GSM8K GRPO 的 rollout 配置：

```yaml
rollout:
  backend: "sglang:d4p1t1"
  experiment_name: ${experiment_name}
  trial_name: ${trial_name}
  max_concurrent_rollouts: 256
  queue_size: null
  consumer_batch_size: ${train_dataset.batch_size}
  max_head_offpolicyness: 2
  enable_rollout_tracing: false
  scheduling_spec: ${actor.scheduling_spec}
  fileroot: ${cluster.fileroot}
  tokenizer_path: ${tokenizer_path}
  dump_to_file: false
  agent:
    mode: inline
    export_style: individual
    turn_discount: 1.0
```

这里最先理解四组字段。

| 字段 | 含义 | 直觉 |
|---|---|---|
| `backend` | rollout 推理后端和并行切分 | `sglang:d4p1t1` 表示 SGLang，DP=4、PP=1、TP=1 |
| `max_concurrent_rollouts` | 最大并发 rollout 数 | 控制异步生产轨迹的上限 |
| `consumer_batch_size` | actor 每次消费多少条轨迹 | 通常等于 train dataloader batch size |
| `max_head_offpolicyness` | 允许的最大权重版本滞后 | 防止 rollout 过度使用旧策略 |

采样参数在 `gconfig`：

```yaml
gconfig:
  n_samples: 4
  min_new_tokens: 0
  max_new_tokens: 1024
  max_tokens: 2048
  greedy: false
  temperature: 1.0
```

如果使用 SGLang，还会看 `sglang` 配置：

```yaml
sglang:
  model_path: ${actor.path}
  dtype: bfloat16
  context_length: ${gconfig.max_tokens}
  mem_fraction_static: 0.8
```

如果切到 vLLM，则对应看 `vllm` 配置：

```yaml
vllm:
  model: ${actor.path}
  dtype: bfloat16
  max_model_len: ${gconfig.max_tokens}
  gpu_memory_utilization: 0.8
```

## 7. 初始化阶段：从配置到推理服务

`PPOTrainer._init_rollout()` 会读取 `self.rollout_alloc.backend`：

```text
sglang -> RemoteSGLangEngine + SGLangConfig.build_args(...)
vllm    -> RemotevLLMEngine + vLLMConfig.build_args(...)
```

随后有两种运行路径。

| 模式 | 主要对象 | 说明 |
|---|---|---|
| 非 single-controller | `RemoteSGLangEngine` / `RemotevLLMEngine` | 当前进程直接创建 engine，engine 内部持有 `WorkflowExecutor` |
| single-controller | `RolloutController` | controller 通过 scheduler 创建/调用远端 worker 上的 engine |

整体结构如下：

```mermaid
flowchart LR
    T["PPOTrainer._init_rollout()"] --> B{"rollout.backend"}
    B -->|"sglang"| S["RemoteSGLangEngine"]
    B -->|"vllm"| V["RemotevLLMEngine"]
    S --> SB["SGLangBackend"]
    V --> VB["VLLMBackend"]
    SB --> RS["SGLang HTTP Server"]
    VB --> RV["vLLM HTTP Server"]

    T --> M{"controller mode"}
    M -->|"single-controller"| RC["RolloutController"]
    M -->|"multi-process/direct"| RE["RemoteInfEngine"]
    RC --> RW["remote rollout workers"]
    RW --> RE
    RE --> WE["WorkflowExecutor"]
    WE --> BD["BatchTaskDispatcher"]
    BD --> SM["StalenessManager"]
```

`RemoteInfEngine.initialize()` 会做几件事：

1. 找到推理服务地址：显式 `addr`、本地子进程、name resolve 或 `AREAL_LLM_SERVER_ADDRS`。
2. 等待所有 server health check 通过。
3. 创建 `WorkflowExecutor(config, inference_engine=self)`。
4. 初始化 executor 内部的 `BatchTaskDispatcher` 和 `StalenessManager`。

`RolloutController.initialize()` 则多一层调度：

1. 根据 `rollout.backend` 解析 DP/PP/TP。
2. 通过 scheduler 创建 rollout worker。
3. 在每个 worker 上创建远端 inference engine。
4. 创建 controller 侧的 `BatchTaskDispatcher`。
5. 后续用 RPC 把 `submit()` / `wait_for_task()` 派到具体 worker。

## 8. 训练阶段：`prepare_batch()` 怎么产出轨迹

在训练循环中，`PPOTrainer.train()` 会让 actor controller 请求 rollout batch：

```text
rollout_batch = self.actor.prepare_batch(...)
```

actor controller 已经通过 `connect_engine()` 连接到 rollout engine，所以这里实际会进入 rollout engine 的 `prepare_batch()`。

`prepare_batch()` 的核心语义是：

```text
持续从 dataloader 取数据 -> 提交 rollout task -> 等待已接受结果 -> 凑够一个训练 batch
```

不是简单同步调用：

```text
for item in batch:
    generate(item)
```

而是一个异步生产-消费过程。

```mermaid
sequenceDiagram
    participant Trainer as "PPOTrainer.train()"
    participant ActorCtrl as "Actor TrainController"
    participant Rollout as "RolloutController or RemoteInfEngine"
    participant Dispatcher as "BatchTaskDispatcher"
    participant Executor as "WorkflowExecutor"
    participant Workflow as "RolloutWorkflow / AgentWorkflow"
    participant Backend as "SGLang/vLLM backend"
    participant Server as "Inference server"

    Trainer->>ActorCtrl: prepare_batch(dataloader, workflow)
    ActorCtrl->>Rollout: prepare_batch(...)
    Rollout->>Dispatcher: active_submit_and_wait(generator, batch_size)
    loop "until enough accepted trajectories"
        Dispatcher->>Executor: submit rollout task
        Executor->>Workflow: arun_episode(inference_engine, data)
        Workflow->>Backend: generate / score request
        Backend->>Server: HTTP /generate or /v1/completions
        Server-->>Backend: tokens + logprobs
        Backend-->>Workflow: ModelResponse
        Workflow-->>Executor: trajectory dict
        Executor->>Executor: check / convert / filter trajectory
        Executor-->>Dispatcher: accepted trajectory
    end
    Dispatcher-->>Rollout: list[trajectory]
    Rollout-->>ActorCtrl: rollout_batch
    ActorCtrl-->>Trainer: rollout_batch
```

这也是为什么 rollout 配置会有并发、队列和 off-policy 控制。rollout 生产太慢，actor 等数据；rollout 生产太快，可能大量轨迹来自旧权重。

## 9. `WorkflowExecutor` 做了什么

`WorkflowExecutor` 是把“一个 workflow episode”变成 AReaL trajectory 的核心位置。

它的主路径在 `_create_workflow_task()`：

```text
pending_task.workflow.arun_episode(self.inference_engine, pending_task.data)
  -> trajectory
  -> check_trajectory_format()
  -> InteractionWithTokenLogpReward 转 tensor dict
  -> should_accept_fn 过滤
  -> 可选 dump_to_file
  -> StalenessManager.on_rollout_accepted/rejected
```

关键点：

| 步骤 | 说明 |
|---|---|
| 设置 task context | 每个 rollout task 有 `task_id`，用于 tracing 和 dump |
| 调用 workflow | 用户自定义 agent/workflow 在这里真正执行 |
| 轨迹格式校验 | 可检查 `input_ids`、`rewards`、`loss_mask` 等 key 是否稳定 |
| interaction 转 tensor | 多个 `InteractionWithTokenLogpReward` 会 concat 成 batch tensor |
| 过滤 | `should_accept_fn` 或 workflow 返回 `None` 可以丢弃样本 |
| 记录 staleness | accepted/rejected 都会反馈给 `StalenessManager` |

trajectory 最终通常包含：

| 字段 | 作用 |
|---|---|
| `input_ids` | prompt + completion token |
| `attention_mask` | 有效 token mask |
| `loss_mask` | 哪些 token 属于模型生成、需要训练 |
| `rewards` | episode 或 token 级 reward |
| `logprobs` | rollout 时策略给生成 token 的 logprob |
| `versions` | 每段生成使用的模型权重版本 |

这些字段后续会进入 actor engine 的 `compute_logp()`、`compute_advantages()` 和 `ppo_update()`。

## 10. `BatchTaskDispatcher` 和 staleness

`BatchTaskDispatcher` 是 rollout engine 的异步生产-消费队列。

它内部有三类角色：

| 角色 | 作用 |
|---|---|
| 主线程 | 调用 `submit_task_input()` 或 `active_submit_and_wait()` |
| producer thread | 检查容量，把 pending input 提交给 `AsyncTaskRunner` |
| consumer thread | 从 runner 收集完成结果，放进 pending results |

容量判断里会看：

```text
runner not paused
staleness_manager.get_capacity() > 0
runner input queue not full
```

`StalenessManager` 的直觉是：rollout 使用的是某个版本的 actor 权重，actor 训练更新会推进版本号。如果旧版本 rollout 堆积太多，就应该暂停提交新任务，避免训练 batch 过于 off-policy。

三个配置要一起看：

| 配置 | 影响 |
|---|---|
| `max_concurrent_rollouts` | 一次最多在路上的 rollout 数 |
| `consumer_batch_size` | actor 消费一个 batch 需要多少 accepted trajectory |
| `max_head_offpolicyness` | 允许 rollout 版本落后当前 head 多少 |

更直观的关系：

```mermaid
flowchart TD
    I["pending rollout inputs"] --> P["producer thread"]
    P --> C{"capacity available?"}
    C -->|"yes"| R["AsyncTaskRunner"]
    C -->|"no"| W["wait"]
    W --> C
    R --> F["consumer thread"]
    F --> O["pending rollout results"]

    SM["StalenessManager"] --> C
    V["rollout weight version"] --> SM
    A["actor update advances version"] --> SM
```

## 11. SGLang backend 怎么接入

SGLang 的适配在 `SGLangBackend`。

生成请求大致是：

| 项 | SGLang |
|---|---|
| endpoint | `/generate` |
| 输入 | `input_ids`、可选 `image_data` |
| 采样参数 | `sampling_params` |
| logprob | `return_logprob=True` |
| 流式 | `stream=False` |

响应解析会读取：

```text
meta_info["output_token_logprobs"]
```

然后转成 AReaL 的：

```text
output_tokens
output_logprobs
```

SGLang 打分也走 `/generate`，但会设置类似 `logprob_start_len` 的参数，用来得到 prompt/completion 上的 logprob。

权重更新相关 endpoint 包括：

| 能力 | SGLang 侧 endpoint |
|---|---|
| 从磁盘更新 | `/update_weights_from_disk` |
| 分布式更新 | `/update_weights_from_distributed` |
| 暂停生成 | `/pause_generation` |
| 恢复显存占用/生成 | `/resume_memory_occupation` |
| LoRA 加载/卸载 | backend 中对应 LoRA request builder |

## 12. vLLM backend 怎么接入

vLLM 的适配在 `VLLMBackend`。

生成请求走 OpenAI-compatible 接口：

| 项 | vLLM |
|---|---|
| 文本 endpoint | `/v1/completions` |
| 视觉/聊天 endpoint | `/v1/chat/completions` |
| 输入 | `prompt` 或 chat messages |
| logprob | `logprobs` / `prompt_logprobs` |
| LoRA | 通过 model name 或 adapter 参数选择 |

响应解析主要看：

```text
choices[0].logprobs
```

打分请求通常使用：

```text
/v1/completions + prompt_logprobs + echo
```

权重更新相关 endpoint 包括：

| 能力 | vLLM 侧 endpoint |
|---|---|
| 普通权重更新 | `/areal_update_weights` |
| XCCL 分布式更新 | `/areal_update_weights_xccl` |
| 暂停生成 | `/areal_pause_generation` |
| 恢复生成 | backend 中对应 resume request |
| LoRA 加载 | `/v1/load_lora_adapter` |

## 13. agent harness 是如何接进来的

使用 AReaL 做 agent RL 时，通常需要实现一个 agent harness 或 workflow：它拿到题目、调用模型、执行工具或环境、计算 reward，然后返回 AReaL 能训练的 trajectory。

在 AReaL 里有两条常见路径：

| 路径 | 说明 |
|---|---|
| `RolloutWorkflow` | 直接实现 `arun_episode(inference_engine, data)`，在方法里调用 engine 生成并返回 trajectory |
| OpenAI proxy workflow | agent 用 OpenAI-compatible client 调用模型，AReaL 的 proxy 把请求路由到 rollout engine，并记录 interaction |

之前讨论的“实现 agent harness，返回 reward，AReaL 采集轨迹”主要对应第二条路径。此时 agent 代码可以像调用 OpenAI API 一样调用模型，但请求会通过 AReaL proxy 进入 SGLang/vLLM rollout server。

```mermaid
sequenceDiagram
    participant Trainer as "PPOTrainer"
    participant Rollout as "RolloutController"
    participant Proxy as "OpenAI Proxy"
    participant Agent as "Agent Harness"
    participant Engine as "RemoteInfEngine"
    participant Server as "SGLang/vLLM"
    participant Cache as "Interaction Cache"

    Trainer->>Rollout: start_proxy()
    Rollout->>Proxy: create proxy workers
    Trainer->>Rollout: prepare_batch(workflow=agent)
    Rollout->>Agent: run episode with proxy address
    Agent->>Proxy: OpenAI-compatible chat/completions
    Proxy->>Engine: route generate request
    Engine->>Server: backend HTTP request
    Server-->>Engine: tokens + logprobs
    Engine-->>Proxy: response
    Proxy->>Cache: record tokens/logprobs/reward context
    Proxy-->>Agent: model response
    Agent-->>Rollout: final answer + reward
    Rollout->>Cache: export interactions as trajectory
```

这样做的好处是：agent harness 可以保持相对独立，AReaL 在 proxy/workflow 层补齐 token、logprob、mask、reward 和版本信息。

## 14. 权重更新和 rollout 版本

rollout engine 生成轨迹时需要使用当前 actor 策略。actor engine 每次 PPO/GRPO 更新后，权重需要同步到 rollout inference server。

训练主线可以理解为：

```mermaid
sequenceDiagram
    participant Rollout as "Rollout Engine"
    participant Policy as "Actor Engine"
    participant Trainer as "PPOTrainer"

    Trainer->>Rollout: prepare_batch()
    Rollout-->>Trainer: rollout_batch(version=N)
    Trainer->>Policy: compute_logp / compute_advantages
    Trainer->>Policy: ppo_update()
    Policy-->>Trainer: weights updated
    Trainer->>Policy: update_weights(rollout)
    Policy->>Rollout: push or expose new weights
    Rollout->>Rollout: set_version(N+1)
```

常见权重同步模式：

| 模式 | 直觉 |
|---|---|
| `disk` | actor 保存权重，rollout server 从磁盘加载 |
| `xccl` / distributed | actor 和 rollout 通过通信组直接同步 |
| LoRA | rollout server 加载/切换不同版本 adapter |

如果 actor 和 rollout colocate，源码会要求一些更保守的设置，例如 `weight_update_mode=disk`。如果使用 Megatron actor + LoRA + SGLang rollout，也有不兼容校验。

## 15. `compute_logp()` 在 rollout engine 里的位置

一般训练更新前，actor engine 会重新计算当前策略 logprob，这是 PPO ratio 的关键。但 rollout engine 也提供 `compute_logp()`：

| 调用者 | 用途 |
|---|---|
| rollout engine | 通过推理 server 对已有轨迹做 scoring |
| ref / teacher rollout | 如果 teacher 使用 rollout engine，可以对轨迹计算 teacher logprob |
| actor engine | 训练侧重新计算当前 actor logprob，用于更新 |

因此不要把所有 `compute_logp()` 都理解成“actor 训练”。在 rollout engine 中，它更像是推理服务的 scoring API。

## 16. single-controller 和 direct engine 的差异

两种路径的核心差异是：`WorkflowExecutor` 在哪里运行。

| 模式 | `WorkflowExecutor` 所在位置 | 任务如何到达推理 server |
|---|---|---|
| direct / non single-controller | `RemoteInfEngine` 当前进程内 | workflow 直接调用当前 engine 的 backend |
| single-controller | rollout worker 的 `RemoteInfEngine` 内 | `RolloutController` 通过 scheduler RPC 提交任务 |

单控制器路径多了这几步：

1. `RolloutController` round-robin 选择 worker。
2. 调用 worker engine 的 `submit()`。
3. worker 完成后回调 controller 的 callback server。
4. controller 再调用 `wait_for_task()` 取回结果。

这就是为什么 `RolloutController` 里会看到 callback server、proxy worker、scheduler RPC 等逻辑；而 `RemoteInfEngine` 更关注 HTTP inference backend。

## 17. 一个完整训练 step 的位置图

把 rollout engine 放回全局训练 step：

```mermaid
flowchart TD
    D["Dataset / StatefulDataLoader"] --> R["Rollout Engine"]
    R --> W["Workflow / Agent Harness"]
    W --> I["SGLang or vLLM Server"]
    I --> T["Trajectory: tokens, logprobs, rewards, masks, versions"]
    T --> A1["Actor compute_logp()"]
    A1 --> A2["Actor compute_advantages()"]
    A2 --> A3["Actor ppo_update()"]
    A3 --> U["Actor update_weights()"]
    U --> R

    Ref["Ref / Teacher / Critic optional"] --> T
```

其中 rollout engine 的输出不是“最终 loss”，而是 actor 更新所需的数据原料。

## 18. 关键设计取舍

### 18.1 为什么 rollout engine 要和 actor engine 分离

actor engine 和 rollout engine 的优化目标不同：

| 维度 | actor engine | rollout engine |
|---|---|---|
| 主要目标 | 稳定训练、反向传播、optimizer step | 高吞吐生成、低延迟 serving、持续采样 |
| 常用后端 | FSDP、Megatron、Archon | SGLang、vLLM |
| 关键资源 | 训练显存、梯度通信、optimizer state | KV cache、batching、请求调度 |
| 输出 | 更新后的策略权重 | 可训练 trajectory |

如果强行用同一个后端同时做训练和 serving，系统会在吞吐、显存和工程复杂度上互相牵制。AReaL 选择把二者拆开，再用 weight update 把它们闭合。

### 18.2 为什么需要 OpenAI proxy 路径

很多 agent harness 已经是 OpenAI-compatible 形态：

```text
client.chat.completions.create(...)
```

如果要求用户重写成底层 token API，会提高接入成本，也不利于多轮工具调用。OpenAI proxy 的设计价值是：

1. agent 代码保持普通应用形态。
2. AReaL 在 proxy 层记录 token、logprob、版本和 reward。
3. workflow 可以把 interaction 导出为训练张量。
4. 多轮 agent 和单轮 RLVR 可以共存。

换句话说，proxy 是“应用层 agent”和“训练层 trajectory”之间的适配层。

### 18.3 为什么要有 staleness / version

rollout 和训练异步重叠时，一部分样本一定来自旧权重。完全禁止旧样本会让 rollout 吞吐很差，完全放开旧样本又会让 PPO/GRPO 变得过于 off-policy。

AReaL 的折中是：

```text
允许异步生产
记录每个 token 的版本
用 max_head_offpolicyness 限制落后程度
```

这使 rollout engine 可以持续工作，同时 actor update 仍然知道样本来自哪个策略版本。

### 18.4 为什么 backend 抽象成 SGLang / vLLM adapter

SGLang 和 vLLM 的 HTTP API、logprob 返回格式、权重更新 endpoint 都不一样。AReaL 用 `RemoteInfBackendProtocol` 把差异收敛到几个动作：

| 抽象动作 | SGLang / vLLM 具体差异 |
|---|---|
| build generation request | `/generate` vs `/v1/completions` / chat completions |
| parse generation response | `meta_info` vs `choices[0].logprobs` |
| build score request | SGLang logprob 参数 vs vLLM prompt_logprobs/echo |
| update weights | `/update_weights...` vs `/areal_update_weights...` |
| pause/resume/offload | backend-specific endpoint |

这样 rollout engine 的上层逻辑不需要关心 serving backend 细节。

## 19. 从设计到源码的阅读路线

建议按这条线读：

1. 先看 `examples/math/gsm8k_grpo.yaml` 的 `rollout`、`gconfig`、`sglang` / `vllm` 配置。
2. 看 `PPOTrainer._init_rollout()`，确认 `sglang` 和 `vllm` 怎么被选择。
3. 看 `RemoteInfEngine.initialize()`，理解 server address 和 `WorkflowExecutor`。
4. 看 `WorkflowExecutor._create_workflow_task()`，理解 workflow 如何变成 trajectory。
5. 看 `BatchTaskDispatcher`，理解为什么 rollout 是异步生产。
6. 看 `SGLangBackend` 或 `VLLMBackend`，理解 generate/score 请求如何落到服务端。
7. 最后看 `RolloutController`，理解 single-controller 模式下的远端 worker、callback 和 proxy。

读完这条线，再回到 `PPOTrainer.train()`，就能看清楚：

```text
rollout_batch -> actor logprob -> advantage -> PPO/GRPO update -> weight sync -> next rollout
```

## 20. 和系列文档的关系

| 文档 | 关注点 |
|---|---|
| `architecture-overview.md` | Agentic RL 框架整体如何分层 |
| `agent-workflow-and-interaction.md` | 用户 agent 如何接入，并如何被采集成 trajectory |
| `trajectory-data-model.md` | trajectory / rollout batch / adv batch 字段如何演化 |
| `reward-and-advantage.md` | reward 如何变成 token-level advantages |
| `ppo-trainer.md` | 训练闭环由谁编排，rollout/update/sync 如何串起来 |
| `rollout-engine.md` | agent episode 如何变成可训练 trajectory |
| `actor-engine.md` | reward/advantage 如何真正更新策略模型 |
| `scheduler.md` | worker、engine、资源和远程调用如何被管理 |
| `logprobs-rl-training.md` | PPO/GRPO 为什么离不开 logprob 信号 |

把这一组文档串起来，可以形成一个完整心智模型：

```text
agent/workflow 产生 reward 与交互
OpenAI proxy 把模型调用采集成 interaction
rollout engine 收集轨迹
PPOTrainer 编排训练 step
actor engine 更新策略权重
rollout engine 加载新权重继续采样
scheduler 管理 worker / engine / RPC / 资源放置
logprob / reward / advantage 约束策略如何被优化
```
