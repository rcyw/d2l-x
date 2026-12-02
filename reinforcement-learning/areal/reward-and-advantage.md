# Reward、KL 与 Advantage 训练信号设计解析

目标：从 AReaL 的训练信号设计出发，理解 agent 返回的 sequence-level reward 如何经过 scaling、clipping、normalization、KL reward、GAE 和 advantage normalization，最终变成 actor loss 使用的 token-level `advantages`。

本文基于本地 `external/areal` 源码整理。`external/` 是本仓库忽略目录，下面的源码路径用于本地阅读定位，不作为稳定的仓库链接。

## 1. 为什么 Reward 不能直接拿来更新 Actor

agent harness 返回的 reward 通常是一个标量：

```text
这道题答对了吗？1.0 或 0.0
这个 episode 成功了吗？success 或 fail
这个工具调用任务完成了吗？score
```

但 actor loss 发生在 token 级别：

```text
模型在每个 response token 上应该更倾向还是更不倾向？
策略概率这次应该改多少？
哪些 token 应该被 mask 掉？
```

所以 AReaL 必须把 sequence-level reward 转成 token-level training signal。这个转换至少要回答：

| 设计问题 | 对应机制 |
|---|---|
| 原始 reward 数值是否稳定 | `reward_bias`、`reward_scaling`、`reward_clip` |
| 同一道题多条采样如何比较 | `reward_norm`、group normalization |
| 模型是否过度偏离 reference | `ref_logp`、`kl_ctl`、`KLEstimator` |
| 稀疏 reward 放到哪个 token 上 | EOS / sequence length / `loss_mask` 对齐 |
| 有无 critic 时如何估计优势 | `values`、GAE、zero-value fallback |
| 最终哪些 token 参与 policy gradient | shifted `loss_mask`、`advantages` |

一句话：

```text
reward 不是 actor loss 本身；
reward 要先变成每个可训练 token 的 advantage。
```

## 2. AReaL 的设计答案

AReaL 把 reward 到 advantage 的转换集中在 `PPOActor._compute_advantages()`。

核心流水线：

```text
raw rewards
  -> overlong penalty
  -> reward bias / scaling / clip
  -> reward normalization
  -> next-token mask alignment
  -> KL reward
  -> sparse task reward injection
  -> GAE
  -> advantage normalization
  -> advantages / returns
```

对应源码位置：

| 步骤 | 源码 |
|---|---|
| 主流程 | `external/areal/areal/trainer/ppo/actor.py` 的 `_compute_advantages()` |
| reward config | `external/areal/areal/api/cli_args.py` 的 `PPOActorConfig` |
| reward/adv norm | `external/areal/areal/utils/data.py` 的 `Normalization` |
| KL estimator | `external/areal/areal/utils/data.py` 的 `KLEstimator` |
| overlong penalty | `external/areal/areal/utils/functional/functional.py` 的 `reward_overlong_penalty()` |
| actor loss | `external/areal/areal/trainer/ppo/actor.py` 的 `grpo_loss_fn()` |

## 3. 全局数据流

```mermaid
flowchart TD
    Raw["raw rewards from trajectory"] --> Penalty["optional overlong penalty"]
    Penalty --> Scale["bias / scaling / clip"]
    Scale --> Norm["reward normalization"]
    Norm --> Sparse["inject task reward near final response token"]

    Old["old logp"] --> KL["KL estimator"]
    Ref["ref logp"] --> KL
    KL --> KLR["KL reward"]

    Sparse --> Tot["token-level total rewards"]
    KLR --> Tot
    Values["critic values or zeros"] --> GAE["GAE / returns"]
    Tot --> GAE
    GAE --> Adv["advantages"]
    Adv --> AdvNorm["optional advantage normalization"]
    AdvNorm --> Loss["PPO / GRPO actor loss"]
```

这张图里最关键的转折是：

```text
sequence reward
  -> token-level rewards
  -> token-level advantages
```

actor loss 不直接看“这条回答得了几分”，而是看“在这个 token 预测事件上，当前策略应该被鼓励还是抑制”。

## 4. GSM8K GRPO 配置先看哪里

GSM8K GRPO 默认配置里，reward/advantage 相关字段集中在 actor 段：

```yaml
actor:
  reward_scaling: 10.0
  reward_bias: -0.5
  kl_ctl: 0.0
  recompute_logprob: true
  use_decoupled_loss: true
  rejection_sampling:
    metric: ratio
    upper: 5.0
  reward_norm:
    mean_level: group
    std_level: group
    group_size: ${gconfig.n_samples}
  adv_norm:
    mean_level: batch
    std_level: batch
```

以及 generation 侧：

```yaml
gconfig:
  n_samples: 4
```

这组配置表达的是：

| 配置 | 含义 |
|---|---|
| `n_samples: 4` | 同一个 prompt 采样 4 条回答，用组内比较形成 GRPO 信号 |
| `reward_bias: -0.5` | 把 0/1 reward 居中到 -0.5/0.5 |
| `reward_scaling: 10.0` | 把居中后的 reward 放大到 -5/5 |
| `reward_norm.mean/std_level: group` | 在同 prompt 的多条采样内归一化 reward |
| `adv_norm.mean/std_level: batch` | 对最终 advantages 做 batch 级归一化 |
| `kl_ctl: 0.0` | 当前 GSM8K GRPO 默认不启用 reference KL 惩罚 |

所以这个例子虽然配置了 `ref`，但默认 `kl_ctl: 0.0` 时，advantage 主信号主要来自 task reward 和 group normalization。

## 5. 第一步：可选 Overlong Penalty

在 reward scaling 之前，AReaL 可以先对过长 response 加惩罚：

```text
if overlong_reward_penalty:
  reward += overlong_reward
```

源码逻辑大致是：

```text
response_length = loss_mask.sum()
expected_len = max_response_length - overlong_tokens
exceed_len = response_length - expected_len
overlong_reward = min(-exceed_len / overlong_tokens * factor, 0)
```

设计意图是：如果回答接近或超过长度上限，就降低 reward，避免模型为了试探答案而无限延长输出。

GSM8K GRPO 默认不一定启用这个机制，但它解释了 AReaL 的 reward pipeline 是可插拔的：原始 task reward 进入 advantage 前，可以先经过任务无关的 shaping。

## 6. 第二步：Reward Bias、Scaling 与 Clip

`_compute_advantages()` 中最核心的 reward 预处理是：

```text
reward_score = data["rewards"]
reward_score = (reward_score + reward_bias) * reward_scaling
reward_score = clip(reward_score, -reward_clip, reward_clip)
```

对 GSM8K 常见 0/1 reward：

```text
raw reward = 1
(1 - 0.5) * 10 = 5

raw reward = 0
(0 - 0.5) * 10 = -5
```

这比直接使用 0/1 更适合 policy gradient：

| 原始 reward | bias/scaling 后 | 直觉 |
|---|---|---|
| 1 | 正数 | 鼓励这条回答 |
| 0 | 负数 | 抑制这条回答 |

`reward_clip` 则防止外部 reward 或 reward model 给出极端值，导致 advantage 过大。

## 7. 第三步：Reward Normalization

如果配置了 `reward_norm`，AReaL 会继续归一化 reward：

```text
reward_score = self.reward_norm(reward_score, group_sizes=group_sizes)
```

`Normalization` 支持两个维度：

| 配置 | 含义 |
|---|---|
| `mean_level` | 均值按 batch、group 或 none 计算 |
| `std_level` | 标准差按 batch、group 或 none 计算 |

GSM8K GRPO 使用：

```yaml
reward_norm:
  mean_level: group
  std_level: group
  group_size: ${gconfig.n_samples}
```

这意味着 reward 会在同 prompt 的采样组内比较，而不是和整个 batch 的其他题混在一起。

## 8. Group Normalization 的直觉

假设同一道题采样 4 条回答：

```text
raw reward: [1, 0, 0, 1]
after bias/scaling: [5, -5, -5, 5]
```

组内均值为 0，标准差取决于是否使用无偏估计。AReaL 的 `NormConfig.std_unbiased` 默认是 `true`，所以这类 4 样本组会按无偏标准差归一化；归一化后得到类似：

```text
positive samples -> positive reward score
negative samples -> negative reward score
```

这就是 GRPO 的核心直觉：**不一定需要 critic，也可以通过同 prompt 多样本之间的相对好坏形成 advantage 信号。**

如果某些 rollout 失败或被过滤，实际 group size 可能不是固定的 `n_samples`。AReaL 通过 `TrajBatchMeta.traj_group_sizes` 把真实组大小传给 `Normalization`，避免归一化时跨 prompt 切错边界。

## 9. 第四步：Next-token 对齐

reward 要作用到 token 预测事件上，而不是 response token 的原始位置上。

`_compute_advantages()` 会先做：

```text
loss_mask = roll(loss_mask, shifts=-1)
old_logp = roll(data["logprobs"], shifts=-1)
```

直觉：

```text
token:
  [prompt, prompt, y1, y2]

原始 loss_mask:
  [0,      0,      1,  1]

shift 后 loss_mask:
  [0,      1,      1,  0]
```

shift 后的有效位置表示：

```text
这个位置的 logits 预测了下一个 response token
```

后续 KL reward、GAE、actor loss 都以这个对齐后的 `loss_mask` 为准。

## 10. 第五步：KL Reward

AReaL 用 reference logprob 形成 KL 惩罚：

```text
rewards = -kl_ctl * KLEstimator(old_logp, ref_logp)
kl_rewards = rewards.clone()
```

其中：

| 字段 | 含义 |
|---|---|
| `old_logp` | rollout / behavior policy 对 token 的 logprob |
| `ref_logp` | reference model 对同一 token 的 logprob |
| `kl_ctl` | KL 惩罚强度 |

如果 `kl_ctl = 0.0`，KL reward 全部为 0。GSM8K GRPO 默认就是这个状态。

如果 `kl_ctl > 0`，KL reward 会分布在有效 response token 上，用来提醒 actor：不要为了 task reward 过度偏离 reference。

## 11. KLEstimator 的 k1/k2/k3

`KLEstimator` 支持三种近似：

| estimator | 公式直觉 | 特点 |
|---|---|---|
| `k1` | `old_logp - ref_logp` | 最直接，可能有正负 |
| `k2` | `(old_logp - ref_logp)^2 / 2` | 非负近似 |
| `k3` | `exp(ref_logp - old_logp) - 1 - (ref_logp - old_logp)` | 非负近似 |

AReaL 最终使用：

```text
kl_reward = -kl_ctl * kl_estimator(old_logp, ref_logp)
```

以 `k1` 为例：

```text
kl_reward = -kl_ctl * (old_logp - ref_logp)
```

如果 rollout policy 比 reference 更偏向某个 token，也就是 `old_logp > ref_logp`，那么 KL reward 为负，会降低该 token 的总 reward。

## 12. 第六步：把 Task Reward 注入 Token 序列

KL reward 是 token 级的，但 task reward 仍然是 sequence 级的 `reward_score`。

AReaL 会把 task reward 加到接近 response 末尾的位置：

```text
rewards[batch_indices, seqlens - 1] = 0
indices = clip(seqlens - 2, min=0)
rewards[batch_indices, indices] += reward_score
```

为什么是 `seqlens - 2` 附近？因为经过 next-token 对齐后，最后一个可训练预测事件位于序列末尾前一个位置；而 `seqlens - 1` 对应“没有下一个 token 可预测”的边界，被显式置 0。

可以先用这个心智模型理解：

```text
KL reward:
  分布到所有 response token 的预测事件上

task reward:
  加到 episode 结束附近的最后一个有效预测事件上
```

## 13. `mask_no_eos_with_zero`

如果生成没有 EOS，`seqlens == attention_mask.shape[1]`，说明序列可能是被 max length 截断的。

配置：

```yaml
mask_no_eos_with_zero: true
```

会让这类 no-EOS 样本的 task reward 不被加进去：

```text
reward_score -> 0 for no-EOS sequence
```

设计意图是：如果模型没正常结束，不把截断回答当成完整成功 trajectory 奖励。

## 14. 第七步：GAE 把 Token Reward 变成 Advantage

现在已经有 token-level reward：

```text
tot_rewards = task reward + KL reward
```

接下来用 GAE 计算 advantage：

```text
delta_t = reward_t + discount * value_{t+1} - value_t
advantage_t = delta_t + discount * gae_lambda * advantage_{t+1}
returns = advantages + values
```

源码里如果没有 critic：

```text
values = zeros_like(rewards)
```

如果有 critic：

```text
values = critic.compute_values(rollout_batch)
```

所以：

| 模式 | `values` | 直觉 |
|---|---|---|
| GRPO / no critic | 0 | advantage 主要来自 reward 本身和 group normalization |
| PPO / critic enabled | critic 预测 | advantage 是实际 return 相对 value baseline 的超额收益 |

## 15. `loss_mask` 如何控制 GAE

GAE 递推会从后往前走，但只在有效 token 上推进：

```text
mask = loss_mask[:, t]
nextvalues = nextvalues * (1 - mask) + values[:, t] * mask
lastgaelam = lastgaelam * (1 - mask) + newgaelam * mask
```

这意味着：

| 位置 | 行为 |
|---|---|
| prompt token | 不推进 policy gradient |
| padding token | 不推进 |
| response 预测事件 | 参与 reward/advantage 传播 |

这也是为什么 `loss_mask` 是 reward-to-advantage 链路中的核心字段。它不仅影响 loss，也影响 advantage 的传播路径。

## 16. 第八步：Advantage Normalization

GAE 得到 `advantages` 后，AReaL 还可以做归一化：

```text
advantages = self.adv_norm(advantages, loss_mask, group_sizes=group_sizes)
```

GSM8K GRPO 默认：

```yaml
adv_norm:
  mean_level: batch
  std_level: batch
```

它会在有效 token 上做 batch 级中心化和标准化。

reward norm 和 advantage norm 的区别：

| 机制 | 作用对象 | 发生时机 |
|---|---|---|
| `reward_norm` | sequence-level `reward_score` | task reward 注入 token 前 |
| `adv_norm` | token-level `advantages` | GAE 之后 |

这两个 normalization 不重复：一个处理原始任务分数的相对尺度，一个处理最终 policy gradient 权重的尺度。

## 17. 输出字段

`_compute_advantages()` 最后写回：

| 字段 | 含义 |
|---|---|
| `advantages` | actor loss 的 policy gradient 权重 |
| `returns` | critic loss 的 target value |
| `kl_rewards` | KL 惩罚项，用于统计和理解 |
| `tot_rewards` | task reward + KL reward 后的 token-level reward |
| `loss_mask` | next-token 对齐后的有效训练 mask |
| `logprobs` | next-token 对齐后的 old/behavior logprob |

这些字段组成 `adv_batch`，随后进入：

```text
PPOActor.ppo_update(adv_batch)
```

## 18. Advantage 如何进入 Actor Loss

在 `grpo_loss_fn()` 中：

```text
old_logp = input_data["logprobs"]
advantages = input_data["advantages"]
loss_mask = input_data["loss_mask"]
prox_logp = resolve(input_data.get("prox_logp"), ...)
current_logp = actor forward output
```

PPO/GRPO loss 的主线是先计算 current policy 相对 proximal policy 的重要性采样比例：

```text
ratio = exp(current_logp - prox_logp)
clipped_ratio = clip(ratio, 1 - eps_clip, 1 + eps_clip_higher)
pg_loss1 = -advantages * ratio
pg_loss2 = -advantages * clipped_ratio
pg_loss = max(pg_loss1, pg_loss2)
```

所以 advantage 的符号直接决定方向：

| advantage | actor 应该做什么 |
|---|---|
| `> 0` | 提高这些 token 的概率 |
| `< 0` | 降低这些 token 的概率 |
| `= 0` | 不提供方向信号 |

而 ratio/clip 决定更新幅度，防止一次把策略推太远。如果配置了 `c_clip`，AReaL 还会在这个基础上应用 dual clipping；如果 `importance_sampling_level` 是 `sequence`，ratio 会先聚合成 sequence-level 几何平均，再进入同一类 surrogate 计算。

## 19. End-to-end Sequence

```mermaid
sequenceDiagram
    autonumber
    participant W as "Workflow / Agent"
    participant B as "Rollout Batch"
    participant T as "PPOTrainer"
    participant R as "Reference / Critic"
    participant A as "PPOActor"
    participant L as "Actor Loss"

    W-->>B: rewards + logprobs + loss_mask + versions
    T->>R: optional compute ref_logp / values
    R-->>T: ref_logp / values
    T->>A: compute_advantages(rollout_batch)
    A->>A: reward scaling and normalization
    A->>A: next-token mask/logp alignment
    A->>A: KL reward + task reward
    A->>A: GAE and advantage normalization
    A-->>T: adv_batch
    T->>A: ppo_update(adv_batch)
    A->>L: current logp + old/prox logp + advantages
    L-->>A: policy gradient loss
```

## 20. 和前后文档的关系

| 文档 | 关注点 |
|---|---|
| `trajectory-data-model.md` | `rewards/logprobs/loss_mask/ref_logp/values` 等字段如何进入 batch |
| `reward-and-advantage.md` | reward 如何变成 token-level advantages |
| `actor-engine.md` | actor engine 如何用 advantages 更新模型 |
| `logprobs-rl-training.md` | old/prox/current logprob 和 PPO ratio 为什么重要 |
| `ppo-trainer.md` | trainer 如何调度 rollout、补信号、计算 advantage 和 update |

这篇文档补上的就是中间这段：

```text
raw reward
  -> token reward
  -> advantage
  -> policy gradient direction
```

## 21. 底层源码阅读路径

建议按训练信号生成顺序读源码：

1. `external/areal/areal/trainer/ppo/actor.py` 的 `_compute_advantages()`
2. `external/areal/areal/api/cli_args.py` 的 reward / advantage / KL 配置
3. `external/areal/areal/utils/data.py` 的 `Normalization`
4. `external/areal/areal/utils/data.py` 的 `KLEstimator`
5. `external/areal/areal/utils/functional/functional.py` 的 `reward_overlong_penalty()`
6. `external/areal/areal/trainer/ppo/actor.py` 的 `grpo_loss_fn()`

抓住一句话：

```text
AReaL 不是把最终 reward 直接塞进 loss，而是把它和 KL、value、mask、normalization 一起加工成 token-level advantage。
```
