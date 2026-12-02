# Actor Engine 策略训练引擎设计解析

目标：从策略模型更新的设计问题出发，理解 AReaL 里的 actor engine 是什么、它和 `PPOTrainer` / `TrainController` 的区别，以及模型权重到底如何通过 logprob、advantage 和 PPO/GRPO loss 被更新。

本文基于本地 `external/areal` 源码整理。`external/` 是本仓库忽略目录，下面的源码路径用于本地阅读定位，不作为稳定的仓库链接。

## 1. 策略训练引擎要解决什么问题

rollout engine 产出的 trajectory 还不是“可以直接 optimizer step 的 loss”。actor engine 要解决的是：如何把 agent reward、token logprob、mask、版本和可选 value/reference/teacher 信号，变成一次稳定的策略模型参数更新。

这里的难点包括：

| 设计问题 | 为什么需要 actor engine |
|---|---|
| rollout 只给出行为轨迹 | 训练还要重新计算当前策略概率、构造 PPO/GRPO ratio |
| reward 是 episode 级或稀疏的 | 需要映射成 token 级 advantage / return |
| token 位置要对齐 | causal LM 在位置 `t` 预测 `t+1`，loss mask/logprob 必须 next-token 对齐 |
| 训练后端很复杂 | FSDP/Megatron 需要处理 sharding、microbatch、grad sync、optimizer state |
| 算法变体很多 | PPO、GRPO、GSPO、SAPO、CISPO、distillation 需要复用同一训练后端 |
| rollout 可能 off-policy | 需要区分 behavior logprob、proximal logprob、current logprob |
| 更新后要继续采样 | actor 新权重必须同步给 SGLang/vLLM rollout backend |

所以 actor engine 是 Agentic RL 框架里的“策略优化执行层”：它承接 trajectory，产出更新后的 policy。

## 2. AReaL 的 actor 设计答案

actor engine 是真正持有 actor 模型参数并执行训练计算的角色。

它负责：

1. 对 rollout 轨迹重新计算 logprob。
2. 把 reward、KL、mask、value 等信号整理成 advantage。
3. 把 batch 切成 minibatch / microbatch。
4. 调用 GRPO/PPO loss 做 forward、backward 和 optimizer step。
5. 把更新后的权重同步给 rollout inference backend。

一句话：

```text
PPOTrainer 负责调度训练闭环；
Actor TrainController 负责远程调用 actor worker；
actor engine 负责真正持有模型并更新权重。
```

从设计上看，AReaL 把 actor 训练拆成两层：

| 层次 | 代表对象 | 解决的问题 |
|---|---|---|
| RL 语义层 | `PPOActor` | logprob、reward shaping、advantage、policy loss、统计 |
| 训练后端层 | `FSDPEngine` / `MegatronEngine` | 分布式模型、forward/backward、microbatch、optimizer、weight sync |

这种拆分让 PPO/GRPO 语义不用关心 FSDP/Megatron 的细节，也让训练后端可以复用不同算法封装。

## 3. 推荐阅读位置

| 入口 | 本地路径 | 读什么 |
|---|---|---|
| actor 算法封装 | `external/areal/areal/trainer/ppo/actor.py` | `PPOActor`、`compute_logp()`、`compute_advantages()`、`ppo_update()`、`grpo_loss_fn()` |
| FSDP actor engine | `external/areal/areal/engine/fsdp_engine.py` | `FSDPPPOActor` 如何包装 `PPOActor`，以及 `connect_engine()`、`update_weights()` |
| Megatron actor engine | `external/areal/areal/engine/megatron_engine.py` | Megatron 后端的同类 actor engine |
| 训练控制器 | `external/areal/areal/infra/controller/train_controller.py` | controller 如何远程调用 actor engine |
| loss 函数 | `external/areal/areal/utils/functional/functional.py` | `ppo_actor_loss_fn()`、rejection sampling、SAPO/CISPO 等 |
| 配置 | `external/areal/examples/math/gsm8k_grpo.yaml` | actor backend、optimizer、loss 和归一化参数 |

## 4. 三个容易混淆的 actor

AReaL 里常看到 `actor`，但它可能指三个层次：

| 名称 | 是什么 | 作用 |
|---|---|---|
| actor model | 策略模型参数本身 | 被 RL 更新的 LLM |
| actor engine | 承载 actor model 的训练执行后端 | forward、backward、optimizer step、save/load、weight sync |
| Actor `TrainController` | 控制器 | 远程调度 actor worker，汇总/分发 RPC 调用 |

GSM8K GRPO 配置里的 actor：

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

表示：用 FSDP actor engine 承载 `Qwen/Qwen2.5-1.5B-Instruct`，并用配置里的 optimizer 更新它。

## 5. Actor engine 在源码中怎么组装

以 FSDP 后端为例，`FSDPPPOActor` 继承自 `FSDPEngine`，并在内部创建 `PPOActor`：

```python
class FSDPPPOActor(FSDPEngine):
    def __init__(self, config: PPOActorConfig):
        super().__init__(config)
        self.actor = PPOActor(config, self)

    def compute_logp(self, *args, **kwargs):
        return self.actor.compute_logp(*args, **kwargs)

    def compute_advantages(self, *args, **kwargs):
        return self.actor.compute_advantages(*args, **kwargs)

    def ppo_update(self, *args, **kwargs):
        self.actor.ppo_update(*args, **kwargs)
```

这说明 actor engine 有两层：

```text
FSDPEngine / MegatronEngine
  负责：模型加载、分布式并行、forward、train_batch、optimizer、save/load、weight sync

PPOActor
  负责：把 RL 语义组织起来，包括 logprob、advantage、loss 调用和统计
```

## 6. FSDP actor engine 内部负责什么

以 `FSDPEngine` 为例，它承担的是“训练后端”职责，而不是 RL 算法语义本身。

| 职责 | 关键源码位置 | 说明 |
|---|---|---|
| 加载模型 | `_create_device_model()` | 根据 `actor.path` 加载 HF causal LM 或 VLM |
| 启用训练技巧 | `_create_device_model()` | disable dropout、gradient checkpointing、kernels 等 |
| 创建 optimizer | `_create_optimizer()` | AdamW、Adam bf16、SGD 和 lr scheduler |
| 准备 microbatch | `_prepare_mb_list()` | 根据 `attention_mask`、`mb_spec`、packing 策略拆分 |
| 训练一个 batch | `train_batch()` | zero grad、forward/backward、clip grad、optimizer step |
| 推理式 forward | `forward_batch()` | 用于 `compute_logp()` 这类无梯度 logprob 计算 |
| 权重同步 | `update_weights()` | 通过 XCCL/NCCL 或 disk 同步给 rollout engine |

GSM8K 配置里这些字段会直接影响 FSDP actor engine：

```yaml
actor:
  dtype: bfloat16
  gradient_checkpointing: true
  disable_dropout: true
  mb_spec:
    max_tokens_per_mb: 10240
    packing_algorithm: ffd
  optimizer:
    type: adam
    lr: 1.70e-5
    gradient_clipping: 1.0
    lr_scheduler_type: constant
```

直觉上：

```text
PPOActor 决定“用什么 RL 目标训练”；
FSDPEngine 决定“如何在分布式模型上执行这次训练”。
```

## 7. Actor engine 的主流程

```mermaid
flowchart TD
    Batch["rollout_batch<br/>input_ids/logprobs/rewards/loss_mask"] --> Logp["compute_logp<br/>prox_logp"]
    Batch --> Adv["compute_advantages"]
    Logp --> Adv
    Adv --> Update["ppo_update"]
    Update --> Split["split into minibatches"]
    Split --> TrainBatch["engine.train_batch"]
    TrainBatch --> Loss["grpo_loss_fn / ppo_actor_loss_fn"]
    Loss --> Backward["backward + optimizer step"]
    Backward --> Weights["updated actor weights"]
    Weights --> Sync["update_weights to SGLang/vLLM"]
```

## 8. rollout batch 里有哪些字段

actor engine 接收到的 batch 已经不是自然语言文本，而是 trajectory tensor dict。OpenAI proxy 或 `RLVRWorkflow` 会把轨迹整理成类似字段：

| 字段 | 形状直觉 | 初始来源 | 作用 |
|---|---|---|---|
| `input_ids` | `[bs, seq_len]` | prompt + response token | 模型 forward 输入 |
| `attention_mask` | `[bs, seq_len]` | padding 后的有效位置 | 控制有效序列长度 |
| `loss_mask` | `[bs, seq_len]` | response token 位置 | 指定哪些 token 参与 policy loss |
| `logprobs` | `[bs, seq_len]` | rollout inference backend | 行为策略 logprob |
| `versions` | `[bs, seq_len]` | rollout inference backend | token 来自哪个 actor 版本 |
| `rewards` | `[bs]` 或可 broadcast | agent/reward function | 任务结果分数 |
| `prox_logp` | `[bs, seq_len]` | actor `compute_logp()` 后加入 | proximal policy baseline |
| `advantages` | `[bs, seq_len]` | actor `compute_advantages()` 后加入 | policy gradient 权重 |
| `returns` | `[bs, seq_len]` | actor `compute_advantages()` 后加入 | critic/value 相关训练目标 |

字段会随着训练阶段变化：

```text
rollout_batch:
  input_ids / attention_mask / loss_mask / logprobs / versions / rewards

after compute_logp:
  + prox_logp

after compute_advantages:
  + advantages / returns / tot_rewards / kl_rewards
  logprobs 和 loss_mask 已做 next-token 对齐

inside ppo_update:
  删除 rewards / tot_rewards / kl_rewards
  切 microbatch
  train_batch() 重新 forward 得到 current logprobs
```

## 9. compute_logp：重新计算 token 概率

`PPOActor.compute_logp()` 用来让 actor 当前权重对 rollout batch 里的 token 重新算 logprob：

```python
@torch.no_grad()
def compute_logp(self, data):
    return batched_call(self._compute_logp, data)

def _compute_logp(self, data):
    self.engine.eval()
    return self.engine.forward(
        input_=data,
        aggregate_fn=lambda xs: torch.cat(xs, dim=-1),
    )
```

在 GSM8K 配置中：

```yaml
actor:
  recompute_logprob: true
  use_decoupled_loss: true
```

因此 `PPOTrainer.train()` 会调用：

```text
prox_logps = self.actor.compute_logp(rollout_batch)
traj["prox_logp"] = logp
```

直觉：

| 信号 | 来源 | 作用 |
|---|---|---|
| rollout `logprobs` | SGLang/vLLM 生成时记录 | 行为策略概率，表示当时怎么采样 |
| `prox_logp` | actor 更新前重新 forward | 本轮更新的 proximal baseline |
| current `logprobs` | `ppo_update()` 内训练 forward | 当前待优化策略概率 |

PPO/GRPO ratio 通常比较 current `logprobs` 和 `prox_logp`。

这一步走的是 engine 的 `forward_batch()` / `forward()` 路径，通常是 no-grad eval forward。它不会更新参数，只是给后续 loss 准备 `prox_logp`。

## 10. compute_advantages：把 reward 变成 token 级训练信号

`PPOActor.compute_advantages()` 的核心工作：

1. 读取 `data["rewards"]`。
2. 执行 `reward_bias`、`reward_scaling`、`reward_clip`。
3. 如果配置了 `reward_norm`，做 reward 归一化。
4. 将 `loss_mask` 和 `logprobs` 做 next-token 对齐。
5. 可选加入 KL reward。
6. 用 GAE 风格递推得到 `advantages` 和 `returns`。
7. 如果配置了 `adv_norm`，做 advantage 归一化。

GSM8K GRPO 关键配置：

```yaml
gconfig:
  n_samples: 4

actor:
  reward_scaling: 10.0
  reward_bias: -0.5
  kl_ctl: 0.0
  reward_norm:
    mean_level: group
    std_level: group
    group_size: ${gconfig.n_samples}
  adv_norm:
    mean_level: batch
    std_level: batch
```

直觉：

```text
原始 reward
  -> bias/scaling/clip
  -> group reward norm
  -> 放到 response 末尾附近作为 token reward
  -> GAE/return 传播
  -> batch advantage norm
  -> advantages
```

GSM8K 默认 `kl_ctl: 0.0`，所以没有 KL penalty；如果 `kl_ctl > 0`，actor 会结合 `ref_logp` 生成 KL-regularized rewards。

`compute_advantages()` 完成后，关键字段语义会变成：

| 字段 | 变化 |
|---|---|
| `loss_mask` | 被 `torch.roll(..., -1)` 移到预测目标 token 的位置 |
| `logprobs` | 变成 next-token 对齐后的 behavior/old logprob |
| `advantages` | 每个参与训练位置的优势值 |
| `returns` | value/critic 训练可用的 return |
| `kl_rewards` / `tot_rewards` | 统计和调试用的 reward 分解 |

这个函数虽然名字叫 `compute_advantages`，但它也负责把 reward、KL、mask、old logprob 对齐到 policy loss 需要的格式。

## 11. next-token 对齐为什么重要

模型训练时，第 `t` 个位置的 hidden state 预测下一个 token。因此 rollout 导出的数组里，`input_ids`、`loss_mask`、`logprobs` 的下标语义需要对齐到“预测下一个 token”的事件。

源码里有两处关键滚动：

```python
loss_mask = torch.roll(loss_mask, shifts=-1, dims=-1)
old_logp = torch.roll(data["logprobs"], shifts=-1, dims=-1)
```

直觉上是把 response token 的训练信号移动到负责预测它的位置。否则 loss 可能会对错 token 位置。

这部分可以和 [Trajectory 数据模型与 Batch 字段设计解析](trajectory-data-model.md)、[Reward、KL 与 Advantage 训练信号设计解析](reward-and-advantage.md) 以及 [Logprob 训练信号设计解析](logprobs-rl-training.md) 一起读。

## 12. ppo_update：真正更新 actor 权重

`PPOActor.ppo_update()` 是模型参数发生变化的核心入口：

```python
def ppo_update(self, data):
    batched_call(self._ppo_update, data, unpack=False)
```

`_ppo_update()` 里最关键的是：

```python
self.engine.train()
mb_inputs = split_padded_tensor_dict_into_mb_list(
    data,
    mb_spec=MicroBatchSpec(n_mbs=self.config.ppo_n_minibatches),
)

for mb in mb_inputs.mbs:
    train_stat = self.engine.train_batch(
        mb,
        loss_fn=functools.partial(grpo_loss_fn, ...),
        loss_weight_fn=lambda x: x["loss_mask"].count_nonzero(),
    )
```

这里才进入真正训练：

```text
engine.train_batch()
  -> actor model forward
  -> gather current logprobs / entropy
  -> grpo_loss_fn()
  -> backward
  -> optimizer step / grad sync
```

相关配置：

```yaml
actor:
  ppo_n_minibatches: 1
  eps_clip: 0.4
  eps_clip_higher: null
  c_clip: null
  rejection_sampling:
    metric: ratio
    upper: 5.0
  optimizer:
    lr: 1.70e-5
    gradient_clipping: 1.0
```

## 13. train_batch 内部发生了什么

`PPOActor.ppo_update()` 最后会调用 `engine.train_batch()`。以 FSDP engine 为例，内部流程是：

```text
train_batch(input, loss_fn, loss_weight_fn)
  -> _ensure_ready()
  -> optimizer_zero_grad()
  -> _normalize_batch_input()
  -> _prepare_mb_list()
  -> compute_total_loss_weight()
  -> forward_backward_batch()
       -> model(**inputs)
       -> _compute_logprobs_and_loss()
          -> gather_logprobs_entropy()
          -> loss_fn(logprobs, entropy, mb_input)
       -> loss.backward()
  -> optimizer_step()
       -> grad clipping
       -> optimizer.step()
```

这里有两个细节很重要：

1. `loss_fn` 是 `functools.partial(grpo_loss_fn, ...)`，所以 RL loss 逻辑由 `PPOActor` 注入到 engine。
2. `loss_weight_fn=lambda x: x["loss_mask"].count_nonzero()`，所以每个 microbatch 的 loss 会按有效训练 token 数归一化。

`_compute_logprobs_and_loss()` 会从模型 logits 中 gather 出“实际 token 的 logprob”，并计算 entropy：

```text
model logits
  -> gather_logprobs_entropy(logits, labels)
  -> current logprobs + entropy
  -> grpo_loss_fn(current logprobs, entropy, mb_input)
```

如果启用 tensor parallel 或 vocab parallel，`gather_logprobs_entropy()` 会避免把完整 vocab logits 全量聚合到单卡，降低通信和显存压力。

## 14. grpo_loss_fn：把概率变化变成 policy loss

`grpo_loss_fn()` 读取这些输入：

| 输入 | 含义 |
|---|---|
| `logprobs` | 当前 actor forward 得到的新 logprob |
| `old_logprobs` / `input_data["logprobs"]` | rollout 行为策略 logprob，已做 next-token 对齐 |
| `prox_logp` | proximal baseline |
| `advantages` | token 级优势 |
| `loss_mask` | 哪些 token 参与 loss |
| `versions` | rollout token 来自哪个模型版本 |

核心思想：

```text
ratio = exp(current_logp - proximal_logp)
policy_loss = clipped PPO/GRPO surrogate using ratio and advantage
```

如果开启 rejection sampling，会基于 `prox_logp` 和 behavior `old_logp` 的差异过滤或截断太 off-policy 的 token/sequence。

如果配置开启 SAPO、CISPO、teacher distillation 等，`grpo_loss_fn()` 会分支到对应 loss 逻辑。

### 两类 ratio 不要混在一起

actor loss 里有两类容易混淆的比值：

| 比值 | 公式直觉 | 用途 |
|---|---|---|
| training ratio | `exp(current_logp - prox_logp)` | PPO/GRPO surrogate，决定当前策略怎么更新 |
| behavior ratio | `exp(prox_logp - old_logp)` | rejection sampling，判断 rollout 样本是否太 off-policy |

源码注释里也强调：`importance_sampling_level` 控制的是 training ratio 的 token/sequence 聚合；`rejection_sampling.level` 控制的是 behavior/proximal 偏差过滤粒度。

GSM8K 配置：

```yaml
actor:
  use_decoupled_loss: true
  rejection_sampling:
    metric: ratio
    upper: 5.0
```

这表示：

```text
训练目标使用 current vs proximal；
样本过滤使用 proximal vs behavior；
当 proximal/behavior ratio 过大时，认为样本太 stale 或太 off-policy。
```

## 15. update_weights：把训练后的 actor 同步给 rollout

`ppo_update()` 更新的是 actor engine 本地训练权重。rollout backend 还在 SGLang/vLLM 上，需要同步。

`PPOTrainer.train()` 更新完成后会调用：

```text
self.rollout.pause()
self.actor.update_weights(versioned_meta)
self.actor.set_version(new_version)
self.rollout.set_version(new_version)
self.rollout.resume()
```

对于 FSDP engine：

```python
def update_weights(self, meta):
    if meta.type == "xccl":
        self._update_weights_from_distributed(meta)
    elif meta.type == "disk":
        self._update_weights_from_disk(meta)
```

GSM8K 配置：

```yaml
actor:
  weight_update_mode: xccl
```

这表示使用 XCCL/NCCL 类通信路径把训练后的权重同步给 rollout inference backend。同步后，SGLang/vLLM 用新版本 actor 继续产生下一批 rollout。

## 16. 配置项到 actor engine 行为的映射

| 配置 | 影响的行为 |
|---|---|
| `actor.backend` | 选择 FSDP、Megatron、Archon 等训练后端和并行策略 |
| `actor.path` | 初始化 actor model 的 HF 路径 |
| `actor.dtype` | forward/backward 计算 dtype |
| `actor.optimizer` | optimizer、learning rate、weight decay、gradient clipping、scheduler |
| `actor.mb_spec` | microbatch 切分、packing 和每个 microbatch 最大 token 数 |
| `actor.recompute_logprob` | 是否在 update 前计算 `prox_logp` |
| `actor.use_decoupled_loss` | 是否区分 behavior logprob 和 proximal logprob |
| `actor.prox_logp_method` | proximal logprob 是重算、近似还是复用训练 logprob |
| `actor.reward_norm` | reward 如何在 group/batch 级别归一化 |
| `actor.adv_norm` | advantage 如何归一化 |
| `actor.eps_clip` / `eps_clip_higher` | PPO ratio clip 范围 |
| `actor.rejection_sampling` | 对太 off-policy 的样本做 mask 或 clamp |
| `actor.weight_update_mode` | actor 新权重如何同步到 rollout backend |

## 17. controller 到 engine 的调用链

```mermaid
sequenceDiagram
    autonumber
    participant T as PPOTrainer
    participant C as Actor TrainController
    participant E as FSDPPPOActor Engine
    participant P as PPOActor
    participant M as Actor Model
    participant R as Rollout Engine

    T->>C: compute_logp(rollout_batch)
    C->>E: RPC compute_logp
    E->>P: compute_logp
    P->>M: eval forward
    M-->>P: token logprobs
    P-->>E: prox_logp
    E-->>C: prox_logp
    C-->>T: prox_logp

    T->>C: compute_advantages(rollout_batch)
    C->>E: RPC compute_advantages
    E->>P: compute_advantages
    P-->>E: adv_batch
    E-->>C: adv_batch
    C-->>T: adv_batch

    T->>C: ppo_update(adv_batch)
    C->>E: RPC ppo_update
    E->>P: ppo_update
    P->>E: engine.train_batch(loss_fn=grpo_loss_fn)
    E->>M: forward / backward / optimizer step

    T->>C: update_weights(versioned_meta)
    C->>E: RPC update_weights
    E->>R: sync updated weights
```

## 18. Actor engine 不负责什么

| 不属于 actor engine 的职责 | 真正发生在哪里 |
|---|---|
| 创建训练总循环 | `PPOTrainer` |
| 执行 agent harness | workflow / OpenAI proxy workflow |
| 采样 rollout 轨迹 | `RolloutController` + SGLang/vLLM |
| 判断任务 reward | reward function / agent harness / environment |
| 管理实验级日志、评估、恢复 | `PPOTrainer` 的 saver、evaluator、recover、stats logger |
| 决定 worker 如何启动 | scheduler |

actor engine 只关心一件核心事情：**给定已经采集好的训练 batch，如何计算训练信号并更新 actor 模型权重。**

## 19. 关键设计取舍

### 19.1 为什么要区分 behavior / proximal / current logprob

Agentic RL 的 rollout 往往异步产生，样本可能来自旧版本 actor。因此 AReaL 不把所有 logprob 都混成一个概念：

| 概率 | 代表策略 | 用途 |
|---|---|---|
| behavior `logprobs` | rollout 当时的生成策略 | 记录样本是怎么被采出来的 |
| `prox_logp` | 本轮更新前的 proximal 策略 | 作为 PPO/GRPO ratio 的基准 |
| current `logprobs` | 正在训练的当前策略 | 参与 loss，产生梯度 |

这让训练可以同时处理两个问题：

```text
current vs proximal: 这次更新应该怎么改策略
proximal vs behavior: 这个样本是不是太 off-policy
```

### 19.2 为什么 advantage 计算里要做 next-token 对齐

rollout 数据天然按 token 序列记录，但 causal LM 的训练事件是“当前位置预测下一个 token”。所以 actor engine 必须把 `loss_mask` 和 `logprobs` 滚动到预测位置。

如果不做这一步，reward 和 logprob 会落在错误 token 上，policy gradient 会鼓励或抑制错位的预测事件。

这也是 actor engine 不能只是“拿 reward 调 loss”的原因：它必须理解语言模型训练的时序语义。

### 19.3 为什么 RL loss 由 `PPOActor` 注入给 engine

`FSDPEngine.train_batch()` 负责通用训练后端：

```text
prepare microbatch -> model forward -> gather token logprob -> backward -> optimizer step
```

但它不应该内置 PPO/GRPO 算法。AReaL 让 `PPOActor.ppo_update()` 把 `grpo_loss_fn` 作为 `loss_fn` 注入：

```text
engine.train_batch(mb, loss_fn=partial(grpo_loss_fn, ...))
```

这样训练后端可以保持通用，算法语义集中在 `PPOActor` 和 functional loss 中。

### 19.4 为什么权重同步由 actor engine 发起

更新后的权重首先存在 actor engine 里。rollout backend 只是消费这些权重继续生成。所以同步方向是：

```text
actor engine -> rollout inference backend
```

`PPOTrainer` 决定同步时机，actor controller/engine 执行同步动作，SGLang/vLLM backend 接收并加载权重。这样可以保证策略更新完成后，再推进版本号并恢复 rollout。

## 20. 从设计到源码的阅读路线

建议按下面顺序读：

1. `external/areal/areal/engine/fsdp_engine.py` 的 `FSDPPPOActor`
2. `external/areal/areal/trainer/ppo/actor.py` 的 `PPOActor.__init__()`
3. `PPOActor.compute_logp()`
4. `PPOActor.compute_advantages()`
5. `PPOActor.ppo_update()`
6. `grpo_loss_fn()`
7. `external/areal/areal/utils/functional/functional.py` 的 `ppo_actor_loss_fn()`
8. `FSDPEngine.update_weights()`

读的时候带着这条主线：

```text
rollout batch -> prox logp -> advantages -> train_batch(loss_fn) -> optimizer step -> sync weights
```
