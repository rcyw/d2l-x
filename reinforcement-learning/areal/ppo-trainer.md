# PPOTrainer 训练编排设计解析

目标：从 Agentic RL 训练编排问题出发，理解 AReaL 里的 `PPOTrainer` 到底负责什么、它如何把配置、数据集、rollout、actor 更新和权重同步串成一个 RL 训练闭环，并用源码路径验证这些设计。

本文基于本地 `external/areal` 源码整理。`external/` 是本仓库忽略目录，下面的源码路径用于本地阅读定位，不作为稳定的仓库链接。

## 1. 训练编排要解决什么问题

在 Agentic RL 里，训练循环不是简单的：

```text
batch -> forward -> loss -> backward -> optimizer.step()
```

它更像一个持续运行的系统闭环：

```text
dataset / environment
  -> agent rollout
  -> trajectory collection
  -> logprob / reward / advantage
  -> policy update
  -> weight sync
  -> next rollout
```

因此训练编排器至少要解决这些问题：

| 设计问题 | 为什么需要编排层 |
|---|---|
| 多角色创建 | actor、rollout、ref、critic、teacher、data service 都可能是独立 worker |
| 异步轨迹生产 | rollout 要持续并发采样，训练侧要按 batch 消费 accepted trajectory |
| 训练信号补齐 | PPO/GRPO 需要 prox logp、ref logp、teacher logp、value、advantage 等 |
| 策略更新 | actor engine 才真正更新权重，但更新时机由训练闭环决定 |
| 权重同步 | actor 更新后必须把新权重同步给 SGLang/vLLM rollout backend |
| 工程闭环 | checkpoint、recover、eval、stats、offload、memory profile 都要插入正确位置 |
| 模式兼容 | single-controller、SPMD、online agent、OpenAI proxy workflow 都要复用同一主线 |

`PPOTrainer` 的设计价值就在这里：它不是一个 loss function，而是 Agentic RL 系统的训练编排器。

## 2. AReaL 的编排答案

`PPOTrainer` 是 AReaL RL 训练流程的总控器。

它不是 PPO loss 本身，也不是真正持有大模型权重的 actor engine。它更像一个单控制器进程里的编排层，负责：

1. 读取配置后创建 scheduler、actor、rollout、ref、critic、teacher 等角色。
2. 创建 dataloader、saver、recover、evaluator、stats logger 等训练基础设施。
3. 把 actor train engine 和 rollout inference engine 连接起来，准备后续权重同步。
4. 在 `train()` 循环里调度 rollout、logprob、advantage、PPO/GRPO update、权重同步、保存、评估和日志。

可以先记住一句话：

```text
PPOTrainer 负责训练闭环编排；actor engine 负责真正更新权重；rollout engine 负责产生轨迹。
```

虽然名字叫 `PPOTrainer`，但在 AReaL 当前实现里，它承载的是 PPO/GRPO/GSPO 等 policy optimization 系列流程。GSM8K GRPO 例子使用 `GRPOConfig`，入口仍然是 `PPOTrainer`。

从设计上看，它把一轮训练 step 切成两条流水线：

| 流水线 | 主要对象 | 输出 |
|---|---|---|
| trajectory production | rollout engine、workflow、agent、proxy | 带 token/logprob/reward/mask/version 的 rollout batch |
| policy optimization | actor/ref/critic/teacher engine | advantage、policy loss、更新后的 actor 权重 |

然后用 weight update 把两条流水线闭合起来：

```text
updated actor weights -> rollout inference backend -> next trajectories
```

## 3. 推荐阅读位置

| 入口 | 本地路径 | 读什么 |
|---|---|---|
| trainer 定义 | `external/areal/areal/trainer/rl_trainer.py` | `PPOTrainer.__init__()` 和 `PPOTrainer.train()` |
| actor 算法实现 | `external/areal/areal/trainer/ppo/actor.py` | `compute_logp()`、`compute_advantages()`、`ppo_update()`、`grpo_loss_fn()` |
| 训练控制器 | `external/areal/areal/infra/controller/train_controller.py` | `connect_engine()`、`prepare_batch()`、`update_weights()` |
| rollout 控制器 | `external/areal/areal/infra/controller/rollout_controller.py` | `prepare_batch()`、proxy 启动、异步 rollout |
| OpenAI proxy workflow | `external/areal/areal/experimental/openai/proxy/workflow.py` | agent harness 如何被包装成 rollout workflow |
| GSM8K 脚本 | `external/areal/examples/math/gsm8k_rl.py` | 如何调用 `PPOTrainer` |
| GSM8K 配置 | `external/areal/examples/math/gsm8k_grpo.yaml` | actor、rollout、SGLang、数据集、保存和日志配置 |

## 4. 从案例入口看设计边界

GSM8K 训练脚本很薄：

```python
with PPOTrainer(
    config,
    train_dataset=train_dataset,
    valid_dataset=valid_dataset,
) as trainer:
    trainer.train(
        workflow="areal.workflow.openai.math_agent.MathAgent",
        workflow_kwargs=workflow_kwargs,
        eval_workflow="areal.workflow.openai.math_agent.MathAgent",
        eval_workflow_kwargs=eval_workflow_kwargs,
    )
```

这段代码说明两个边界：

1. 使用者准备 `config`、dataset、workflow。
2. `PPOTrainer` 接管分布式训练闭环。

因此学习 `PPOTrainer` 时，不要把它看成“一个算法函数”，而要看成“一个把许多子系统接起来的容器”。

## 5. 初始化阶段：把配置变成角色图

`PPOTrainer.__init__()` 的工作可以拆成几组。

### 5.1 保存配置并初始化环境

```text
self.config = config
load tokenizer / processor
init scheduler
set random seed
parse actor/rollout allocation
validate config
```

相关配置：

```yaml
experiment_name: gsm8k-grpo
trial_name: trial0
seed: 1
tokenizer_path: ${actor.path}

cluster:
  n_nodes: 1
  n_gpus_per_node: 8

scheduler:
  type: null
```

这里 `scheduler.type` 会影响 worker 如何启动。Quickstart 运行时常覆盖为：

```bash
python3 examples/math/gsm8k_rl.py \
  --config examples/math/gsm8k_grpo.yaml \
  scheduler.type=local
```

### 5.2 根据 backend 字段拆分资源

```yaml
rollout:
  backend: "sglang:d4p1t1"

actor:
  backend: "fsdp:d4p1t1"
```

`PPOTrainer` 会把这些字符串解析成 `ModelAllocation`：

```text
self.actor_alloc = ModelAllocation.from_str(config.actor.backend, name="actor")
self.rollout_alloc = ModelAllocation.from_str(config.rollout.backend, name="rollout")
```

直觉上，这个例子把 8 张 GPU 概念性分成两组：

```text
4 张 GPU: SGLang rollout / inference
4 张 GPU: FSDP actor training
```

实际物理 GPU 编号由 scheduler 和资源分配决定。

### 5.3 创建训练侧角色

```text
self.actor = self._create_train_engine(config.actor, self.actor_alloc)
self.critic = self._create_critic(...)    # 如果配置 critic
self.ref = self._create_train_engine(...) # 如果 kl_ctl > 0 且配置 ref
self.teacher = ...                        # 如果配置 teacher/distillation
```

GSM8K GRPO 默认重点是 actor：

```yaml
actor:
  backend: "fsdp:d4p1t1"
  path: Qwen/Qwen2.5-1.5B-Instruct
  dtype: bfloat16
  gradient_checkpointing: true
  optimizer:
    type: adam
    lr: 1.70e-5
```

`actor` 是被 RL 更新的策略模型角色。`PPOTrainer` 创建和调度 actor，但真正 forward/backward/optimizer step 发生在 actor engine 和 worker 里。

### 5.4 创建 dataloader

非 online 模式下，`PPOTrainer` 要求传入 `train_dataset`：

```text
if not online_mode and train_dataset is None:
    raise ValueError(...)
```

然后创建训练 dataloader：

```text
self.train_dataloader = self._create_dataloader(
    train_dataset,
    dataset_config=config.train_dataset,
    rank=self.actor.data_parallel_rank,
    world_size=self.actor.data_parallel_world_size,
)
```

相关配置：

```yaml
train_dataset:
  batch_size: 256
  shuffle: true
  path: openai/gsm8k
  type: rl
  max_length: 1024

valid_dataset:
  batch_size: 256
  path: openai/gsm8k
  type: rl
```

这里的 `batch_size` 后续也会成为 rollout 消费 batch 的大小：

```yaml
rollout:
  consumer_batch_size: ${train_dataset.batch_size}
```

### 5.5 初始化训练 engine 与 rollout engine

训练侧初始化：

```text
self.actor.initialize(..., role="actor")
self.critic.initialize(..., role="critic")
self.ref.initialize(..., role="ref")
```

rollout 侧初始化：

```text
self.rollout = self._init_rollout(config.rollout, is_eval=False)
self.eval_rollout = self._init_rollout(config.rollout, is_eval=True)
```

相关配置：

```yaml
rollout:
  backend: "sglang:d4p1t1"
  max_concurrent_rollouts: 256
  max_head_offpolicyness: 2
  agent:
    mode: inline
    export_style: individual

sglang:
  model_path: ${actor.path}
  dtype: ${actor.dtype}
  context_length: 32768
```

### 5.6 准备权重同步并连接 actor 和 rollout

GSM8K 配置中：

```yaml
actor:
  weight_update_mode: xccl
```

`PPOTrainer` 会创建 `WeightUpdateMeta`，然后调用：

```text
self.actor.connect_engine(self.rollout, self.weight_update_meta)
```

这一步很关键：从这里开始，actor controller 知道自己连接了哪个 rollout engine。后面 `self.actor.prepare_batch(...)` 会委托给 rollout，`self.actor.update_weights(...)` 会把 actor 新权重同步给 rollout backend。

### 5.7 创建保存、恢复、评估和日志组件

```text
self.evaluator = Evaluator(...)
self.saver = Saver(...)
self.recover_handler = RecoverHandler(...)
self.stats_logger = StatsLogger(...)
self.recover_info = self.recover_handler.load(...)
```

对应配置：

```yaml
saver:
  freq_epochs: 1

recover:
  mode: disabled

evaluator:
  freq_epochs: 1

stats_logger:
  wandb:
    mode: disabled
```

这些不是 PPO 算法本身，但是真实训练不可缺少的工程能力。

## 6. 初始化阶段总图

```mermaid
flowchart TD
    Config["GRPOConfig / YAML"] --> Trainer["PPOTrainer.__init__"]
    Dataset["train_dataset / valid_dataset"] --> Trainer
    Trainer --> Scheduler["Scheduler<br/>local / ray / slurm"]
    Trainer --> ActorCtl["Actor TrainController"]
    ActorCtl --> ActorEngine["Actor engine<br/>FSDP/Megatron"]
    Trainer --> Rollout["RolloutController"]
    Rollout --> InfEngine["Inference engine<br/>SGLang/vLLM"]
    Trainer --> Dataloader["StatefulDataLoader"]
    Trainer --> Infra["Saver / Recover / Evaluator / StatsLogger"]
    ActorCtl --> Connect["connect_engine(rollout, weight_update_meta)"]
    Rollout --> Connect
    Connect --> Ready["ready for train()"]
```

## 7. `train()` 主循环：把轨迹生产和策略更新串成闭环

`PPOTrainer.train()` 的主线如下：

```text
for global_step in range(start_step, max_steps):
    rollout_batch = self.actor.prepare_batch(...)
    ref_logp / teacher_logp / prox_logp
    adv_batch = self.actor.compute_advantages(rollout_batch)
    self.actor.ppo_update(adv_batch)
    self.rollout.pause()
    self.actor.update_weights(...)
    save / recover checkpoint / eval / clear batches / log stats
    self.rollout.resume()
```

### 7.1 启动 proxy worker

如果 workflow 是普通 agent harness，而不是直接继承 `RolloutWorkflow` 的低层 workflow，`PPOTrainer` 会先启动 proxy：

```text
elif self._requires_proxy_workflow(workflow):
    self._ensure_proxy_started()
```

当前 GSM8K 例子传入：

```python
workflow="areal.workflow.openai.math_agent.MathAgent"
```

所以它会走 OpenAI proxy agent 路径：`MathAgent` 只负责调用 OpenAI SDK 和返回 reward，AReaL proxy 负责采集 interaction。

### 7.2 rollout 阶段：采样轨迹

源码中第一步是：

```text
rollout_batch = self.actor.prepare_batch(
    self.train_dataloader,
    workflow=workflow,
    workflow_kwargs=workflow_kwargs,
    group_size=config.gconfig.n_samples,
)
```

这里容易误会：看起来是 actor 在 prepare batch，实际是 `TrainController.prepare_batch()` 委托到已经连接的 `RolloutController.prepare_batch()`。

关键配置：

```yaml
gconfig:
  n_samples: 4
  max_new_tokens: 1024
  max_tokens: 2048
  temperature: 1.0

rollout:
  max_concurrent_rollouts: 256
  max_head_offpolicyness: 2
```

`n_samples: 4` 表示同一道题采样多条回答，后续 GRPO 可以在 group 内比较 reward。

### 7.3 可选 ref / teacher / critic 信号

`PPOTrainer` 会根据配置决定是否计算额外信号：

```text
critic values      # 如果配置 critic
ref_logp           # 如果 actor.kl_ctl > 0 且配置 ref
teacher_logp       # 如果配置 teacher/distillation
```

GSM8K GRPO 配置里虽然有 `ref` 段，但：

```yaml
actor:
  kl_ctl: 0.0
```

所以默认不会创建 ref train engine，也不会计算 `ref_logp`。

### 7.4 prox logp：训练前重算概率

配置：

```yaml
actor:
  recompute_logprob: true
  use_decoupled_loss: true
```

主循环中：

```text
prox_logps = self.actor.compute_logp(rollout_batch)
traj["prox_logp"] = logp
```

`prox_logp` 是 actor 在本次更新前，对 rollout 轨迹里同一批 token 重新计算的概率。后续 PPO/GRPO ratio 常用它作为 proximal baseline。

### 7.5 advantage：把 reward 变成训练信号

主循环中：

```text
adv_batch = self.actor.compute_advantages(rollout_batch)
```

GSM8K GRPO 重点配置：

```yaml
gconfig:
  n_samples: 4

actor:
  reward_scaling: 10.0
  reward_bias: -0.5
  reward_norm:
    mean_level: group
    std_level: group
    group_size: ${gconfig.n_samples}
  adv_norm:
    mean_level: batch
    std_level: batch
```

直觉：

1. rollout 得到每条回答的 reward。
2. 同一题的多条回答组成 group。
3. group 内 reward 归一化，让相对更好的回答得到更高优势。
4. batch 层面再做 advantage 归一化，稳定训练。

### 7.6 ppo_update：真正更新 actor 权重

主循环中：

```text
self.actor.ppo_update(adv_batch)
self.actor.step_lr_scheduler()
```

注意：方法名叫 `ppo_update`，但对于 GRPO/GSPO 等变体，实际 loss 由 actor 配置和 `grpo_loss_fn()` 中的参数决定。

关键配置：

```yaml
actor:
  eps_clip: 0.4
  ppo_n_minibatches: 1
  rejection_sampling:
    metric: ratio
    upper: 5.0
  optimizer:
    lr: 1.70e-5
    gradient_clipping: 1.0
```

这里开始才是真正的参数更新：actor engine 做 forward、loss、backward、optimizer step。

### 7.7 暂停 rollout 并同步新权重

更新完 actor 后：

```text
self.rollout.pause()
self.actor.update_weights(versioned_meta)
self.actor.set_version(new_version)
self.rollout.set_version(new_version)
```

这一步把训练后的 actor 权重同步给 SGLang/vLLM。`version` 用来标记样本来自哪个权重版本，配合 `max_head_offpolicyness` 控制异步训练中的 stale sample。

### 7.8 保存、评估、清理和日志

主循环最后还会做：

```text
self._save_hf(...)
self._save_recover_checkpoint(...)
self._evaluate(...)
self.actor.clear_batches(...)
self._export_and_commit_stats(...)
self.rollout.resume()
```

这些是训练工程闭环：

| 阶段 | 作用 |
|---|---|
| save | 导出 HuggingFace 格式 checkpoint |
| recover checkpoint | 保存可恢复训练状态 |
| eval | 用 eval workflow 跑验证集 |
| clear_batches | 清理跨 worker batch 缓存 |
| log_stats | 提交 rollout、actor、timing 等指标 |
| resume rollout | 让 rollout backend 继续接收采样任务 |

## 8. `train()` sequenceDiagram

```mermaid
sequenceDiagram
    autonumber
    participant U as User Script
    participant T as PPOTrainer
    participant A as Actor TrainController
    participant R as RolloutController
    participant W as OpenAIProxyWorkflow
    participant AG as Agent Harness
    participant P as OpenAI Proxy
    participant I as SGLang/vLLM
    participant E as Actor Engine
    participant L as Logger/Saver/Evaluator

    U->>T: trainer.train(workflow, workflow_kwargs)
    T->>T: ensure proxy if workflow is agent harness
    T->>A: prepare_batch(dataloader, workflow, n_samples)
    A->>R: delegate rollout prepare_batch
    R->>W: run workflow episodes
    W->>AG: run(data, base_url=proxy_addr)
    AG->>P: chat.completions.create(messages)
    P->>I: generate / score
    I-->>P: tokens + logprobs + versions
    P-->>AG: OpenAI-compatible completion
    AG-->>W: reward
    W->>P: export_interactions(style, discount)
    P-->>W: interactions + rewards
    W-->>R: trajectory interactions
    R-->>A: trajectory tensors
    A-->>T: rollout_batch
    T->>A: compute_logp(rollout_batch) as prox_logp
    T->>A: compute_advantages(rollout_batch)
    T->>A: ppo_update(adv_batch)
    A->>E: forward / backward / optimizer step
    T->>R: pause()
    T->>A: update_weights(versioned_meta)
    A->>I: sync updated actor weights
    T->>L: save / eval / log stats
    T->>R: resume()
```

## 9. 关键设计取舍

### 9.1 为什么 `PPOTrainer` 不直接调用 rollout

源码里 rollout 阶段写作：

```text
self.actor.prepare_batch(...)
```

这看起来像 actor 在采样，但实际是 `Actor TrainController` 委托给已连接的 rollout engine。

这种设计的好处是：actor controller 成为训练侧和 rollout 侧之间的桥。它既能拿 rollout batch，也能在 actor 更新后执行 `update_weights()`，把新权重同步给同一个 rollout backend。

```text
actor controller
  -> prepare_batch(): 向 rollout 要数据
  -> compute_logp(): 调 actor engine 重算概率
  -> ppo_update(): 调 actor engine 更新权重
  -> update_weights(): 把 actor 权重同步给 rollout
```

### 9.2 为什么要先 pause rollout 再同步权重

actor 更新权重时，rollout backend 可能还在生成。AReaL 在主循环中先：

```text
self.rollout.pause()
self.actor.update_weights(versioned_meta)
self.rollout.set_version(new_version)
self.rollout.resume()
```

这不是为了追求完全同步训练，而是为了控制异步边界：正在飞的 rollout 可以被 staleness 管理，新的 rollout 应该尽快使用新版本权重。`version` 和 `max_head_offpolicyness` 共同约束“训练样本最多落后当前策略多少版本”。

### 9.3 为什么 trainer 不实现 PPO/GRPO loss

`PPOTrainer` 只决定什么时候计算 advantage、什么时候调用 update。真正的 loss 在 actor 侧：

```text
PPOTrainer
  -> Actor TrainController.ppo_update()
  -> actor engine
  -> PPOActor / grpo_loss_fn()
```

这样做让编排层和算法层解耦：同一个训练闭环可以承载 PPO、GRPO、GSPO、teacher distillation、critic value 等变体，而不用把所有 loss 逻辑塞进 trainer。

### 9.4 为什么 save / eval / recover 也在 trainer 里

Agentic RL 训练不是只要 optimizer step 成功就结束。真实系统还需要：

| 工程动作 | 为什么由 trainer 编排 |
|---|---|
| save | 需要在权重更新后保存一致版本 |
| recover checkpoint | 需要记录 trainer、dataloader、actor、rollout version 等状态 |
| eval | 需要暂停或隔离训练 rollout，避免评估和训练互相污染 |
| stats logging | 需要把 rollout、actor、critic、timing 指标统一提交 |
| clear batches | single-controller 下跨 worker 缓存需要统一清理 |

所以 `PPOTrainer` 的边界不是“算法”，而是“一次可恢复、可评估、可观测的训练 step”。

## 10. 配置字段如何驱动 PPOTrainer

| 配置段 | PPOTrainer 中的用途 |
|---|---|
| `cluster` | 决定集群规模、共享存储、name resolve |
| `scheduler` | 决定 worker 由 local、Ray 还是 Slurm 启动 |
| `rollout` | 创建 rollout controller 和 inference engine，控制并发、staleness、agent proxy |
| `sglang` / `vllm` | 具体推理后端参数 |
| `actor` | 创建训练 actor，控制 optimizer、loss、logprob、权重同步 |
| `ref` | 当 `kl_ctl > 0` 时创建 reference model 计算 KL |
| `critic` | 如果配置 critic，则计算 values 并更新 critic |
| `teacher` | 如果配置 teacher，则可做 distillation 或 teacher-guided loss |
| `gconfig` | generation 参数和 `n_samples` group sampling |
| `train_dataset` / `valid_dataset` | 创建 dataloader，决定 rollout 消费 batch |
| `saver` / `recover` / `evaluator` / `stats_logger` | 保存、恢复、评估、日志 |

## 11. PPOTrainer 不负责什么

为了避免边界混淆，可以反过来看：

| 不属于 PPOTrainer 本体的职责 | 真正发生在哪里 |
|---|---|
| 具体 token 生成 | SGLang/vLLM rollout engine |
| agent 任务执行和 reward 返回 | workflow / agent harness |
| OpenAI API interaction 采集 | OpenAI proxy、`InteractionCache` |
| 模型 forward/backward/optimizer step | actor engine / training workers |
| PPO/GRPO loss 公式 | `areal/trainer/ppo/actor.py` 和 `areal/utils/functional/functional.py` |
| 分布式 worker 进程服务 | scheduler、RPC server、controller |

`PPOTrainer` 的价值在于把这些分散职责组成一个可恢复、可评估、可异步 rollout、可同步权重的训练系统。

## 12. 从设计到源码的阅读路线

建议按这个顺序读源码：

1. `external/areal/examples/math/gsm8k_rl.py`
2. `external/areal/examples/math/gsm8k_grpo.yaml`
3. `external/areal/areal/trainer/rl_trainer.py` 的 `PPOTrainer.__init__()`
4. `external/areal/areal/trainer/rl_trainer.py` 的 `PPOTrainer.train()`
5. `external/areal/areal/infra/controller/train_controller.py` 的 `prepare_batch()` 和 `update_weights()`
6. `external/areal/areal/experimental/openai/proxy/workflow.py`
7. `external/areal/areal/trainer/ppo/actor.py`

读的时候一直带着这条线：

```text
配置创建角色 -> rollout 产生轨迹 -> actor 计算训练信号并更新 -> 权重同步回 rollout
```
