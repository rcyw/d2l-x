# AReaL 设计与架构原理总览

目标：从 Agentic RL 框架设计问题出发，结合 AReaL 本地源码和 GSM8K GRPO 配置，建立一张“agent harness、rollout 推理、trajectory 采集、reward、logprob、advantage、actor 更新、权重同步、资源调度”之间的系统地图。

本文基于本地 `external/areal` 源码整理。`external/` 是本仓库忽略目录，下面的源码路径用于本地阅读定位，不作为稳定的仓库链接。

## 1. 先从框架设计问题出发

Agentic RL 和普通 SFT / DPO 不一样。训练样本不是一开始就静态存在的，而是模型在任务、工具、环境和 reward function 中实时跑出来的。

一个 Agentic RL 框架至少要回答这些问题：

| 设计问题 | 为什么难 |
|---|---|
| agent 代码如何接入 | 使用者希望写普通 Python agent，而不是重写底层分布式推理逻辑 |
| rollout 如何高吞吐 | agent episode 可能多轮、慢、异步，还要持续调用大模型 |
| 轨迹如何可训练 | 训练不仅需要文本，还需要 token、logprob、loss mask、reward、版本号 |
| reward 如何绑定 | reward 来自任务逻辑、环境、工具或验证器，需要准确挂到 interaction 上 |
| policy 如何稳定更新 | PPO/GRPO 需要 old logprob、prox logprob、advantage、KL/reference 等信号 |
| actor 和 rollout 如何解耦 | 训练后端适合 FSDP/Megatron，推理后端适合 SGLang/vLLM |
| 权重如何同步 | actor 更新后，rollout 服务必须加载新权重继续采样 |
| 分布式如何管理 | worker、engine、GPU、端口、RPC、colocation 都需要控制面 |

AReaL 的价值不只是“提供一个训练脚本”，而是给出了一套 Agentic RL 系统分层方案。

## 2. AReaL 的设计答案

AReaL 是一个面向大模型 reasoning 和 Agentic RL 的异步分布式训练系统。

它让我们可以写一个普通的 agent harness：读取任务、调用模型或工具、计算 reward。训练时，AReaL 会把 agent 里的 OpenAI API 调用接到自己管控的 SGLang/vLLM 推理服务，采集 token、logprob、版本号和 reward，再用 PPO/GRPO 等算法更新 actor 模型，并把新权重同步回推理服务继续 rollout。

可以先记住五层分工：

```text
agent harness
  负责：执行任务、调用模型/工具/环境、返回 reward

AReaL rollout / proxy 层
  负责：路由模型调用、采集 token/logprob/version/reward、导出 trajectory

AReaL trainer / controller 层
  负责：编排 rollout、logprob、advantage、policy update、eval/save/log

AReaL actor / rollout engine 层
  负责：用训练后端更新权重，用推理后端高吞吐生成

AReaL scheduler / worker 层
  负责：创建 worker、放置资源、创建 engine、提供远程 RPC
```

从设计上看，AReaL 把 Agentic RL 拆成了两条相互闭环的生产线：

```text
trajectory production:
  dataset -> agent workflow -> rollout inference -> interaction cache -> trajectory

policy optimization:
  trajectory -> logprob / advantage -> PPO/GRPO loss -> actor update -> weight sync
```

## 3. 源码与案例锚点

当前上游推荐从 Quickstart 的 GSM8K GRPO 例子开始：

| 入口 | 本地路径 | 作用 |
|---|---|---|
| 项目说明 | `external/areal/README.md` | AReaL 定位、安装、示例和支持矩阵 |
| 快速开始 | `external/areal/docs/en/tutorial/quickstart.md` | 如何启动 GSM8K GRPO 训练 |
| 代码 walkthrough | `external/areal/docs/en/tutorial/gsm8k_grpo.md` | 单控制器、rollout、训练和权重同步解释 |
| 训练脚本 | `external/areal/examples/math/gsm8k_rl.py` | 加载配置、数据集、workflow，并调用 `PPOTrainer.train()` |
| 训练配置 | `external/areal/examples/math/gsm8k_grpo.yaml` | 定义 actor、rollout、SGLang、数据集和日志等配置 |
| agent workflow | `external/areal/areal/workflow/openai/math_agent.py` | 当前 GSM8K 例子使用的 OpenAI 兼容 MathAgent |
| 训练主循环 | `external/areal/areal/trainer/rl_trainer.py` | `PPOTrainer` 总控 rollout、advantage、update 和 sync |
| PPO/GRPO actor | `external/areal/areal/trainer/ppo/actor.py` | logp、advantage、GRPO/PPO loss 和优化步骤 |
| OpenAI proxy workflow | `external/areal/areal/experimental/openai/proxy/workflow.py` | 把普通 agent 包装为可采集轨迹的 rollout workflow |
| interaction 数据结构 | `external/areal/areal/experimental/openai/types.py` | 把模型调用记录转换为训练张量 |

本目录已有专题笔记：[Logprob 训练信号设计解析](logprobs-rl-training.md)。

## 4. 关键抽象与设计边界

### 4.1 Agent harness / workflow

agent harness 是使用者最常写的部分。它的输入是一条任务数据，输出通常是 reward。

当前 GSM8K 例子使用 `areal.workflow.openai.math_agent.MathAgent`：

```python
class MathAgent:
    async def run(self, data: dict, **extra_kwargs):
        client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            http_client=http_client,
            max_retries=0,
        )
        comp = await client.chat.completions.create(
            messages=data["messages"],
            model="default",
            **self.kwargs,
        )
        return await self._reward_fn(
            completions=comp.choices[0].message.content,
            answer=data["answer"],
        )
```

这里的重点是：agent 代码看起来只是调用 OpenAI SDK 并返回 reward。训练时 `base_url` 会被 AReaL 注入为 proxy 地址，因此这次调用实际进入 AReaL 管控的 rollout 推理服务。

### 4.2 Rollout

rollout 是“用当前策略模型执行任务并采样轨迹”。在 AReaL 里，rollout 可以异步并发地跑许多 agent 任务。

配置示例：

```yaml
rollout:
  backend: "sglang:d4p1t1"
  max_concurrent_rollouts: 256
  consumer_batch_size: ${train_dataset.batch_size}
  max_head_offpolicyness: 2
  agent:
    mode: inline
    export_style: individual
    turn_discount: 1.0
```

含义：

| 字段 | 直觉 |
|---|---|
| `backend: "sglang:d4p1t1"` | rollout 使用 SGLang 推理后端，占用 4 个 data-parallel worker |
| `max_concurrent_rollouts` | 同时允许多少条 rollout 在飞 |
| `consumer_batch_size` | 训练侧每次消费多少条 rollout 结果 |
| `max_head_offpolicyness` | 异步场景下允许样本比当前模型旧多少个版本 |
| `agent.mode: inline` | agent 在 rollout worker 进程内直接执行 |
| `export_style: individual` | 每次模型 interaction 独立导出为训练样本 |

### 4.3 SGLang / vLLM inference backend

SGLang 或 vLLM 负责高吞吐生成。AReaL 不把 rollout 简化成一次普通 `generate()`，而是将推理后端包装为可远程调用、可暂停、可更新权重、可返回 token logprob 的 inference engine。

当前配置中 SGLang 相关部分：

```yaml
sglang:
  model_path: ${actor.path}
  random_seed: ${seed}
  skip_tokenizer_init: true
  dtype: ${actor.dtype}
  context_length: 32768
  mem_fraction_static: 0.8
```

`model_path` 与 actor 模型一致。训练开始时，rollout backend 使用 actor 初始权重；每个训练 step 更新 actor 后，AReaL 会把新权重同步给 SGLang rollout backend。

### 4.4 Actor

actor 是正在被 RL 更新的策略模型。

```yaml
actor:
  backend: "fsdp:d4p1t1"
  path: Qwen/Qwen2.5-1.5B-Instruct
  recompute_logprob: true
  use_decoupled_loss: true
  eps_clip: 0.4
  reward_scaling: 10.0
  reward_bias: -0.5
```

含义：

| 字段 | 直觉 |
|---|---|
| `backend: "fsdp:d4p1t1"` | actor 使用 FSDP 训练，占用 4 个 data-parallel worker |
| `path` | 初始模型 |
| `recompute_logprob` | 训练前重新计算 proximal logprob |
| `use_decoupled_loss` | 使用 decoupled PPO/GRPO 风格的 proximal baseline |
| `eps_clip` | PPO ratio 裁剪范围 |
| `reward_scaling/reward_bias` | 将任务 reward 映射到训练尺度 |

可以把 actor 先理解成“当前要被训练的 policy model”。它是真正承接 reward/advantage 信号并更新权重的模型角色：对 rollout batch 重新计算 logprob，计算 advantage 和 PPO/GRPO loss，执行反向传播，然后把更新后的权重同步给 SGLang/vLLM rollout backend。

源码里还要区分两个名字相近的层次：

| 名称 | 作用 |
|---|---|
| actor model / actor engine | 真正持有模型参数，执行 forward、backward 和 optimizer step |
| Actor `TrainController` | 控制器，负责远程调度 actor worker，并不等同于模型参数本身 |

当前 GSM8K 例子虽然使用 `GRPOConfig`，训练入口仍然是 `PPOTrainer`。这是 AReaL 的实现复用：`PPOTrainer` 承载 PPO/GRPO/GSPO 等一组 policy optimization 流程，具体差异由 actor 配置、reward/advantage 归一化、importance sampling 级别和 loss 函数参数控制。GSM8K GRPO 默认没有 critic，主要依赖 group 内多样本 reward 归一化来形成 advantage 信号。

### 4.5 Scheduler / controller / engine

AReaL 的源码里经常同时出现 scheduler、controller 和 engine。可以先这样区分：

| 概念 | 作用 | 典型位置 |
|---|---|---|
| `Scheduler` | 决定 worker 如何启动和放置，例如 local、Ray、Slurm | `areal/infra` |
| `PPOTrainer` | 单控制器进程里的总编排者，负责训练循环 | `areal/trainer/rl_trainer.py` |
| `TrainController` | 训练侧远程调用封装，调度 actor/ref/critic worker | `areal/infra/controller/train_controller.py` |
| `RolloutController` | rollout 侧远程调用封装，管理异步采样、proxy 和推理 worker | `areal/infra/controller/rollout_controller.py` |
| `Engine` | 具体执行模型推理或训练的后端，例如 SGLang、vLLM、FSDP、Megatron | `areal/engine` |

一个容易迷惑的点是：`PPOTrainer.train()` 里调用 `self.actor.prepare_batch(...)`，但 `actor` 是 `TrainController`，它会把请求委托给已经通过 `connect_engine()` 绑定的 `RolloutController.prepare_batch()`。这样训练侧 controller 同时知道 rollout engine，后续 `update_weights()` 也能把 actor 权重同步给 rollout backend。

### 4.6 两种 workflow 路径

AReaL 里至少有两条常见的 rollout workflow 路径：

| 路径 | 适合场景 | 数据采集方式 |
|---|---|---|
| `RLVRWorkflow` | 直接控制 token ids、单轮 RLVR、想贴近底层 inference API | workflow 调 `engine.agenerate()`，自己构造 `input_ids/loss_mask/logprobs/rewards` |
| OpenAI proxy agent | 复用普通 agent harness、OpenAI SDK、工具调用、多轮应用代码 | agent 调 OpenAI 兼容接口，AReaL proxy 记录 interaction 并导出训练张量 |

当前 `examples/math/gsm8k_rl.py` 走的是第二条：`MathAgent` 只负责调 OpenAI SDK 和返回 reward，`OpenAIProxyWorkflow` 负责启动 session、注入 `base_url/api_key`、导出 interaction。

### 4.7 Trajectory / interaction

agent 执行过程中，每次模型调用会形成一个 interaction。AReaL 记录的训练字段大致是：

| 字段 | 作用 |
|---|---|
| `input_ids` | prompt + response 的 token 序列 |
| `loss_mask` | prompt 位置为 0，response 位置为 1 |
| `logprobs` | rollout 当时生成 response token 的 logprob |
| `versions` | 每个 response token 来自哪个 actor 权重版本 |
| `attention_mask` | 有效 token 位置 |
| `rewards` | agent 或 reward function 给出的任务分数 |

OpenAI agent 路径中，核心结构是 `InteractionWithTokenLogpReward`。它会通过 `to_tensor_dict()` 导出训练张量。

### 4.8 Reward

reward 是业务逻辑最强的部分。AReaL 不替你判断任务成功与否，它负责把你的 reward 绑定到 trajectory。

GSM8K 中的 reward 是数学答案是否可验证正确：

```python
def math_reward_fn(completions: str, answer: str) -> float:
    ans = parse(completions)
    gold = parse(answer)
    return float(verify(ans, gold))
```

对其他 agent 任务，reward 可以来自单元测试、环境状态、规则检查、人工偏好模型或外部评测器。

### 4.9 Logprob / advantage / PPO ratio

AReaL 中常见的概率信号：

| 信号 | 含义 |
|---|---|
| `old_logp` / rollout `logprobs` | rollout 生成 token 时，行为策略留下的概率记录 |
| `prox_logp` | 本次训练更新前，actor 对同一批 token 重新计算的概率 |
| `ref_logp` | reference model 对同一批 token 的概率，用于 KL 约束 |
| current `logprobs` | actor 更新时 forward 得到的当前概率 |
| `advantages` | 每个可训练 token 应该被鼓励还是抑制 |

PPO/GRPO 的关键不是只看 reward，而是看“当前模型相对基准策略想把同一个 token 的概率改多少”：

```text
ratio = exp(current_logp - proximal_logp)
```

ratio 太大或太小会被 clip，避免一次更新过猛。

### 4.10 Version / staleness

AReaL 的 rollout 和 training 可以异步重叠，因此训练样本可能来自较旧的 actor 权重。`versions` 记录 token 是哪个权重版本生成的，`max_head_offpolicyness` 控制可接受的版本滞后。

这是一种吞吐与稳定性的折中：更强异步带来更高 GPU 利用率，但需要限制 off-policy 程度。

### 4.11 Group sampling

GSM8K GRPO 配置里还有一个关键字段：

```yaml
gconfig:
  n_samples: 4

actor:
  reward_norm:
    mean_level: group
    std_level: group
    group_size: ${gconfig.n_samples}
```

含义是：同一道题会采样多条回答，然后在 group 内做 reward 归一化。GRPO 类方法常用这种方式减少对 critic/value model 的依赖：同一 prompt 下更好的回答得到正向优势，更差的回答得到负向或较低优势。

## 5. 全局架构图

```mermaid
flowchart LR
    Dataset["Dataset<br/>GSM8K samples"] --> Trainer["PPOTrainer<br/>controller"]
    Trainer --> TrainCtl["Actor TrainController<br/>prepare_batch/update"]
    TrainCtl --> Rollout["RolloutController<br/>async rollout"]
    Rollout --> Workflow["OpenAIProxyWorkflow<br/>run episode"]
    Workflow --> Agent["Agent harness<br/>MathAgent.run()"]
    Workflow --> Proxy["OpenAI proxy<br/>session/cache"]
    Agent --> Proxy
    Proxy --> Infer["SGLang/vLLM<br/>inference backend"]
    Infer --> Proxy
    Proxy --> Cache["InteractionCache<br/>tokens/logprobs/reward"]
    Cache --> Batch["Trajectory tensors<br/>input_ids/loss_mask/logprobs/rewards"]
    Batch --> TrainCtl
    TrainCtl --> Actor["Actor engine<br/>FSDP/Megatron"]
    Actor --> Loss["Advantage + GRPO/PPO loss"]
    Loss --> Weights["Updated actor weights"]
    Weights --> Infer
```

## 6. 一次训练 step 的 sequence

```mermaid
sequenceDiagram
    autonumber
    participant T as PPOTrainer
    participant D as Dataloader
    participant ACT as Actor TrainController
    participant R as RolloutController
    participant W as OpenAIProxyWorkflow
    participant A as Agent Harness
    participant P as OpenAI Proxy
    participant I as SGLang Engine
    participant C as InteractionCache

    T->>D: fetch task batch
    T->>ACT: prepare_batch(dataloader, workflow, group_size)
    ACT->>R: delegate to connected RolloutController
    R->>W: run workflow episode
    W->>P: start session / grant capacity
    W->>A: run(data, base_url=proxy_addr)
    A->>P: chat.completions.create(messages)
    P->>I: agenerate / score request
    I-->>P: output tokens + token logprobs + versions
    P->>C: store interaction
    A-->>W: return reward
    W->>P: set_last_reward(reward)
    P->>C: set reward on interaction
    W->>P: export_interactions(style, discount)
    P-->>W: interactions
    W-->>R: trajectory interactions
    R-->>ACT: trajectory tensor batch
    ACT-->>T: return rollout batch
    T->>ACT: optional compute ref/prox logp
    T->>ACT: compute_advantages(batch)
    T->>ACT: ppo_update(adv_batch)
    ACT-->>T: metrics / updated actor
    T->>R: pause rollout
    T->>ACT: update_weights(weight_update_meta)
    ACT-->>I: sync actor weights to inference backend
    T->>R: resume rollout
```

## 7. GSM8K GRPO 案例如何连起来

训练脚本非常薄：

```python
config, _ = load_expr_config(args, GRPOConfig)
tokenizer = load_hf_tokenizer(config.tokenizer_path)

train_dataset = get_custom_dataset(
    split="train",
    dataset_config=config.train_dataset,
    tokenizer=tokenizer,
)

with PPOTrainer(config, train_dataset=train_dataset, valid_dataset=valid_dataset) as trainer:
    trainer.train(
        workflow="areal.workflow.openai.math_agent.MathAgent",
        workflow_kwargs=workflow_kwargs,
        eval_workflow="areal.workflow.openai.math_agent.MathAgent",
        eval_workflow_kwargs=eval_workflow_kwargs,
    )
```

它只做四件事：

1. 读取 YAML 和 CLI override，得到 `GRPOConfig`。
2. 加载 tokenizer 和 GSM8K 数据集。
3. 准备 generation 参数，如 `temperature`、`top_p`、`max_completion_tokens`。
4. 把 workflow 字符串交给 `PPOTrainer.train()`。

复杂性都被配置和 trainer 接管：

```text
gsm8k_rl.py
  -> load_expr_config()
  -> get_custom_dataset()
  -> PPOTrainer(...)
  -> trainer.train(workflow=MathAgent)

PPOTrainer.train()
  -> actor.prepare_batch(...)
  -> rollout/proxy/agent/SGLang collect trajectories
  -> ref/prox logp
  -> actor.compute_advantages()
  -> actor.ppo_update()
  -> actor.update_weights()
  -> save/eval/log/resume
```

源码里第一步写作 `self.actor.prepare_batch(...)`，看起来像 actor 在采样。实际是 `TrainController.prepare_batch()` 委托到已经通过 `connect_engine()` 绑定的 `RolloutController.prepare_batch()`。这样 actor controller 同时知道训练侧和 rollout 侧，后续也能统一处理权重同步。

最小启动命令如下：

```bash
python3 examples/math/gsm8k_rl.py \
  --config examples/math/gsm8k_grpo.yaml \
  scheduler.type=local
```

如果使用多节点 Ray 或 Slurm，通常还需要覆盖 `cluster.n_nodes`、`cluster.n_gpus_per_node`、`rollout.backend`、`actor.backend` 和共享存储路径。

## 8. 配置视角的资源分工

当前 `gsm8k_grpo.yaml` 默认把 8 张 GPU 分成两组：

```yaml
cluster:
  n_nodes: 1
  n_gpus_per_node: 8

rollout:
  backend: "sglang:d4p1t1"

actor:
  backend: "fsdp:d4p1t1"
```

概念上的资源分工：

```text
4 张 GPU: SGLang rollout / inference
4 张 GPU: FSDP actor training
```

rollout 负责持续产出训练样本，actor 负责消费样本并做梯度更新。二者通过 AReaL 的 controller、RPC、RTensor 和 weight update 机制连接。这里的 RTensor 可以先理解为 AReaL 在分布式 worker 间传递训练张量和 batch 元数据的抽象。实际物理 GPU 编号由 scheduler 和资源分配决定，不一定是固定的 `0-3`、`4-7`。

## 9. 使用 AReaL 时通常要实现什么

对一个新任务，通常需要实现或配置：

| 你负责 | 说明 |
|---|---|
| dataset | 每条样本包含 agent 需要的输入，例如 `messages`、`answer`、环境参数 |
| agent harness / workflow | 定义如何调用模型、工具和环境 |
| reward | 判断这条轨迹是否成功，返回 float 或 interaction 到 reward 的映射 |
| YAML config | 选择模型、rollout backend、actor backend、batch size、算法超参 |

AReaL 负责：

| AReaL 负责 | 说明 |
|---|---|
| OpenAI proxy | 将 agent 的 OpenAI API 调用路由到训练中的模型 |
| token/logprob 采集 | 记录 response token、logprob 和版本 |
| interaction cache | 将多轮 agent 交互整理成可训练轨迹 |
| distributed rollout | 并发执行大量 agent 任务 |
| advantage/loss | 计算 GRPO/PPO 所需训练信号 |
| distributed training | FSDP、Megatron、Archon 等训练后端 |
| weight sync | 把 actor 新权重同步给 SGLang/vLLM |
| save/eval/log | checkpoint、评测、指标追踪 |

## 10. 从全局到细节的解析路线

这组文档建议按“先设计问题，再实现锚点”的顺序阅读：

| 阅读顺序 | 文档 | 回答的问题 |
|---|---|---|
| 1 | `architecture-overview.md` | 一个 Agentic RL 框架整体应该如何分层 |
| 2 | `agent-workflow-and-interaction.md` | 用户 agent 如何接入，并如何被采集成 trajectory |
| 3 | `trajectory-data-model.md` | trajectory / rollout batch / adv batch 字段如何演化 |
| 4 | `reward-and-advantage.md` | reward 如何变成 token-level advantages |
| 5 | `ppo-trainer.md` | 训练闭环由谁编排，rollout/update/sync 如何串起来 |
| 6 | `rollout-engine.md` | agent episode 如何变成可训练 trajectory |
| 7 | `actor-engine.md` | reward/advantage 如何真正更新策略模型 |
| 8 | `scheduler.md` | worker、engine、RPC 和资源放置如何被控制 |
| 9 | `logprobs-rl-training.md` | PPO/GRPO 为什么离不开 logprob 信号 |

如果回到源码，可以按下面路径验证全局链路：

1. `external/areal/examples/math/gsm8k_rl.py`
2. `external/areal/examples/math/gsm8k_grpo.yaml`
3. `external/areal/areal/workflow/openai/math_agent.py`
4. `external/areal/areal/experimental/openai/proxy/workflow.py`
5. `external/areal/areal/experimental/openai/types.py`
6. `external/areal/areal/trainer/rl_trainer.py`
7. `external/areal/areal/trainer/ppo/actor.py`

先抓住“agent 返回 reward，AReaL 采集轨迹并训练 actor”这条主线，再去看 proxy、logprob 对齐、advantage、loss 和 scheduler，会轻松很多。
