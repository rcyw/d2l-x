# Trajectory 数据模型与 Batch 字段设计解析

目标：从 AReaL 的训练数据结构出发，理解一次 agent interaction 如何变成 rollout batch，`PPOTrainer` 如何继续补齐 `ref_logp`、`values` 和可选 `prox_logp`，actor engine 如何把 reward 变成 `advantages` / `returns`，以及这些字段最终如何进入 PPO/GRPO loss。

本文基于本地 `external/areal` 源码整理。`external/` 是本仓库忽略目录，下面的源码路径用于本地阅读定位，不作为稳定的仓库链接。

## 1. 为什么需要单独理解 Trajectory 数据模型

在 Agentic RL 里，训练样本不是一行静态文本。一次可训练 trajectory 至少要同时回答这些问题：

| 训练问题 | 需要的字段 |
|---|---|
| 模型看到了什么上下文 | `input_ids`、`attention_mask` |
| 哪些 token 是模型生成的动作 | `loss_mask` |
| 这些动作当时的行为策略概率是多少 | `logprobs` |
| 这些动作来自哪个模型版本 | `versions` |
| 这个 episode 或 interaction 得了多少分 | `rewards` |
| 当前/参考/近端策略如何评价同一批 token | `prox_logp`、`ref_logp`、`teacher_logp` |
| 哪些 token 应该被鼓励或抑制 | `advantages` |
| value/critic 要拟合什么目标 | `returns` |

所以 trajectory 数据模型是 AReaL 训练闭环里的中间契约：

```text
agent interaction
  -> rollout tensor fields
  -> trainer enrich fields
  -> advantage fields
  -> actor loss fields
```

如果不理解这些字段的生命周期，很容易把 `logprobs`、`prox_logp`、actor forward 的 `logprobs` 混在一起，也容易忽略 `loss_mask` 的 next-token 对齐。

## 2. AReaL 的设计答案

AReaL 没有让 agent harness 直接返回 PPO 训练所需的所有字段，而是把字段生产拆成几层：

| 阶段 | 主要对象 | 产生或修改的字段 |
|---|---|---|
| interaction 采集 | `InteractionWithTokenLogpReward.to_tensor_dict()` | `input_ids`、`attention_mask`、`loss_mask`、`logprobs`、`versions`、`rewards` |
| trajectory 拼 batch | `WorkflowExecutor`、`concat_padded_tensors()` | 把多条 interaction pad/concat 成一个 batch |
| trainer 补信号 | `PPOTrainer.train()` | `values`、`ref_logp`、`teacher_logp`、可选 `prox_logp` |
| advantage 计算 | `PPOActor.compute_advantages()` | 对齐后的 `loss_mask/logprobs`、`kl_rewards`、`tot_rewards`、`returns`、`advantages` |
| policy update | `PPOActor.ppo_update()`、`grpo_loss_fn()` | 当前 actor forward 的 `logprobs`、PPO ratio、clip、loss stats |
| microbatch 训练 | `split_padded_tensor_dict_into_mb_list()` | 按 token 长度切 minibatch / microbatch |

这说明 trajectory 不是一个一次性固定结构，而是一组逐步被补齐、对齐和消费的字段。

## 3. 推荐阅读位置

| 入口 | 本地路径 | 读什么 |
|---|---|---|
| interaction 张量化 | `external/areal/areal/experimental/openai/types.py` | `InteractionWithTokenLogpReward.to_tensor_dict()` |
| workflow 转 batch | `external/areal/areal/infra/workflow_executor.py` | interaction 如何转成 padded tensor batch |
| batch 工具 | `external/areal/areal/utils/data.py` | `concat_padded_tensors()`、`batched_call()`、`split_padded_tensor_dict_into_mb_list()` |
| trainer 主循环 | `external/areal/areal/trainer/rl_trainer.py` | `rollout_batch` 如何补 `values/ref_logp` 以及可选 `prox_logp` |
| actor 算法 | `external/areal/areal/trainer/ppo/actor.py` | `compute_logp()`、`compute_advantages()`、`ppo_update()`、`grpo_loss_fn()` |
| PPO loss | `external/areal/areal/utils/functional/functional.py` | `ppo_actor_loss_fn()`、rejection sampling、importance ratio |
| 推理侧 score | `external/areal/areal/infra/remote_inf_engine.py` | rollout engine 的 `compute_logp()` 如何按 `loss_mask` 写回 logprob |

## 4. 总体数据流

```mermaid
flowchart TD
    I["InteractionWithTokenLogpReward"] --> T["to_tensor_dict"]
    T --> Base["base trajectory fields"]
    Base --> WE["WorkflowExecutor"]
    WE --> Pad["concat_padded_tensors"]
    Pad --> RB["rollout_batch: list of dict"]

    RB --> Trainer["PPOTrainer.train"]
    Trainer --> Ref["ref / critic / teacher / actor compute_logp"]
    Ref --> Enriched["enriched rollout_batch"]
    Enriched --> Adv["actor.compute_advantages"]
    Adv --> AB["adv_batch"]
    AB --> Update["actor.ppo_update"]
    Update --> MB["split into minibatches"]
    MB --> Loss["grpo_loss_fn / ppo_actor_loss_fn"]
```

从字段角度看：

```text
base:
  input_ids, attention_mask, loss_mask, logprobs, versions, rewards

trainer enrich:
  values, ref_logp, teacher_logp, optional prox_logp

advantage:
  shifted loss_mask/logprobs, kl_rewards, tot_rewards, returns, advantages

loss:
  current logprobs from actor forward + old/prox/advantage fields
```

## 5. 第一层：Interaction 转 Tensor

`InteractionWithTokenLogpReward.to_tensor_dict()` 是 OpenAI-compatible interaction 到训练 tensor 的第一道门。

普通单轮 interaction 的核心逻辑是：

```text
seq = input_tokens + output_tokens
logprobs = [0.0] * input_len + output_logprobs
loss_mask = [0] * input_len + [1] * output_len
versions = [-1] * input_len + output_versions
rewards = [reward]
```

输出字段：

| 字段 | shape 直觉 | 含义 |
|---|---|---|
| `input_ids` | `[1, seq_len]` | prompt token 和 response token 拼接后的完整序列 |
| `attention_mask` | `[1, seq_len]` | 当前序列哪些位置有效 |
| `loss_mask` | `[1, seq_len]` | 哪些位置属于模型输出，应参与 RL loss |
| `logprobs` | `[1, seq_len]` | rollout 行为策略对已生成 token 的 logprob |
| `versions` | `[1, seq_len]` | 每个输出 token 由哪个 actor 版本生成 |
| `rewards` | `[1]` | 该 interaction 的标量 reward |

这里有三个关键点。

第一，prompt 区域的 `logprobs = 0.0` 只是占位，不代表概率为 1。真正控制训练的是 `loss_mask = 0`。

第二，prompt 区域的 `versions = -1` 表示“不是模型生成动作”，它不参与 version staleness 统计。

第三，初始 `loss_mask` 标的是 response token 位置，但 actor 训练时会再做 next-token 对齐。

## 6. 一个最小例子

假设一次交互中：

```text
input_tokens  = [10, 11, 12]
output_tokens = [20, 21]
output_logprobs = [-0.3, -0.7]
output_versions = [5, 5]
reward = 1.0
```

`to_tensor_dict()` 之后大致是：

```text
input_ids      = [[10, 11, 12, 20, 21]]
attention_mask = [[ 1,  1,  1,  1,  1]]
loss_mask      = [[ 0,  0,  0,  1,  1]]
logprobs       = [[0.0,0.0,0.0,-0.3,-0.7]]
versions       = [[-1, -1, -1,  5,  5]]
rewards        = [1.0]
```

这还是“按生成 token 位置记录”的 rollout 数据。进入 actor advantage 计算时，`loss_mask` 和 `logprobs` 会被 `torch.roll(..., shifts=-1, dims=-1)` 左移一位，使其对齐到“预测该 token 的位置”。

## 7. 第二层：多条 Interaction 拼成 Rollout Batch

`WorkflowExecutor` 拿到 workflow 返回值后，会处理三种情况：

| workflow 返回 | 处理方式 |
|---|---|
| `None` | trajectory rejected |
| `dict[str, torch.Tensor]` | 直接作为 tensor trajectory |
| `dict[str, InteractionWithTokenLogpReward]` | 有 tensor data 时调用 `to_tensor_dict()`，再拼成 padded batch |

agent proxy 路径一般走第三种：

```text
interactions.values()
  -> [v.to_tensor_dict() for v in traj.values()]
  -> concat_padded_tensors(...)
  -> trajectory dict
```

如果一次 episode 导出了多个 interaction，`concat_padded_tensors()` 会把它们沿 batch 维拼起来，并按最大序列长度 pad。

## 8. `concat_padded_tensors()` 的语义

`concat_padded_tensors()` 的核心规则：

| 值类型 | 合并方式 |
|---|---|
| tensor | 非 batch 维右侧 pad 到最大长度，然后沿 dim 0 concat |
| `attention_mask` | 总是用 0 pad |
| list | flat concat |
| multimodal key | 按 batch 展开并合并 |
| 其他值 | 保留第一个值 |

例如两条 trajectory：

```text
traj A seq_len = 5
traj B seq_len = 3
```

拼接后：

```text
input_ids.shape      = [2, 5]
attention_mask.shape = [2, 5]
loss_mask.shape      = [2, 5]
logprobs.shape       = [2, 5]
versions.shape       = [2, 5]
rewards.shape        = [2]
```

第二条较短的序列会被 pad 到长度 5，`attention_mask` 在 pad 区域为 0。后续计算 sequence length、microbatch token 数、prompt length 都依赖这个字段。

## 9. `rollout_batch` 为什么是 `list[dict]`

在 `PPOTrainer.train()` 里，`prepare_batch()` 返回的是：

```text
rollout_batch: list[dict[str, Any]]
```

每个 dict 通常是一组同 prompt 的 `n_samples` 或一个 workflow task 产生的 trajectory batch。

这和 actor 内部计算的 batched dict 不同：

```text
trainer / controller 层:
  list[dict]，方便按 task / group / worker 拆分和回收

actor engine 内部:
  dict[str, tensor]，方便一次 forward / advantage / update
```

AReaL 用 `batched_call()` 在两种表示之间转换：

```text
list[dict] -> concat_batch() -> dict[str, tensor] -> fn(batched) -> split_batch()
```

这就是为什么 `PPOActor.compute_advantages()` 可以接收 `list[dict]`，但内部 `_compute_advantages()` 看到的是一个合并后的 batch dict。

## 10. 第三层：PPOTrainer 补齐训练信号

`PPOTrainer.train()` 拿到 `rollout_batch` 后，会按配置继续补字段。

```mermaid
sequenceDiagram
    autonumber
    participant T as "PPOTrainer"
    participant RB as "rollout_batch"
    participant C as "Critic"
    participant Ref as "Reference"
    participant Teacher as "Teacher"
    participant A as "Actor"

    T->>RB: prepare_batch result
    opt "critic enabled"
        T->>C: compute_values(rollout_batch)
        C-->>T: values
        T->>RB: traj['values'] = values
    end
    opt "ref enabled"
        T->>Ref: compute_logp(rollout_batch)
        Ref-->>T: ref_logp
        T->>RB: traj['ref_logp'] = ref_logp
    end
    opt "teacher enabled"
        T->>Teacher: compute_logp(rollout_batch)
        Teacher-->>T: teacher_logp
        T->>RB: teacher_logp and distill weights
    end
    opt "actor should compute prox logp"
        T->>A: compute_logp(rollout_batch)
        A-->>T: prox_logp
        T->>RB: traj['prox_logp'] = prox_logp
    end
```

补齐后的字段：

| 字段 | 谁产生 | 作用 |
|---|---|---|
| `values` | critic | GAE / returns 计算 |
| `ref_logp` | reference model | KL reward 计算 |
| `teacher_logp` | teacher model | distillation 或 teacher-guided loss |
| `rl_loss_weight` | trainer config | teacher joint loss 中 RL 部分权重 |
| `distill_loss_weight` | trainer config | teacher joint loss 中 distill 部分权重 |
| `prox_logp` | actor recompute 时写入；也可能留空 | PPO ratio 的 ground-truth 分母基准，留空时由 loss 阶段按 `prox_logp_method` resolve |

基础 rollout 字段不会在 trainer 这里全部变成最终训练字段，而是继续交给 actor engine 做 reward shaping 和 advantage。

## 11. `compute_logp()` 输出写在哪里

AReaL 里多个角色都有 `compute_logp()`，但语义取决于调用者：

| 调用位置 | 写入字段 | 含义 |
|---|---|---|
| `self.ref.compute_logp(rollout_batch)` | `ref_logp` | reference policy 对同一 token 的 logprob |
| `self.teacher.compute_logp(rollout_batch)` | `teacher_logp` | teacher policy 对同一 token 的 logprob |
| `self.actor.compute_logp(rollout_batch)` | `prox_logp` | actor update 前的 proximal policy logprob |
| rollout engine `compute_logp()` | 返回 score 结果 | 推理后端按 `loss_mask` scoring |

这些结果形状通常和 `loss_mask` 对齐，都是 `[batch, seq_len]`。

`prox_logp` 是容易混淆的字段。它不是 rollout 时采集的 behavior logprob；rollout behavior logprob 存在 `logprobs` 里。`prox_logp` 字段如果存在，表示本轮 PPO 更新用于分母的近端策略 logprob ground truth，通常来自 actor 重新 forward。如果配置选择跳过这个 forward pass，batch 里可能没有 `prox_logp` 字段，后续 loss 会根据 `prox_logp_method`、`versions`、old/current logprob 进行 resolve 或近似。

## 12. 第四层：Advantage 计算会做 Next-token 对齐

`PPOActor.compute_advantages()` 是字段生命周期里最容易被忽略的一步。

在 `to_tensor_dict()` 阶段，`loss_mask` 标记的是“哪些位置是 response token”。但 causal LM 训练时，位置 `t` 的 logits 预测的是位置 `t+1` 的 token。

因此 actor advantage 计算会先做：

```text
loss_mask = roll(loss_mask, shifts=-1)
old_logp = roll(logprobs, shifts=-1)
```

这里被 roll 的 `logprobs` 指 rollout 阶段记录在 batch 里的 behavior logprob。actor/ref/teacher 通过训练 engine forward 重新计算出来的 logp，本身就是用 next-token label 收集的结果，因此源码不会再对 `ref_logp` 或 recompute 得到的 `prox_logp` 做同样的 roll。

直觉上：

```text
原始 token 位置:
  [prompt, prompt, prompt, y1, y2]
原始 loss_mask:
  [0,      0,      0,      1,  1]

训练预测位置:
  [预测下一个 prompt, 预测下一个 prompt, 预测 y1, 预测 y2, 无下一个 token]
shift 后 loss_mask:
  [0,              0,              1,       1,       0]
```

这一步之后，下游 loss 消费的 `loss_mask/logprobs/ref_logp/prox_logp/values` 都要站在“预测事件”的坐标系里理解：rollout 采集字段通过 shift 对齐，训练 engine forward 字段天然按 next-token label 对齐。

## 13. Advantage 计算会改写哪些字段

`_compute_advantages()` 会读取：

| 输入字段 | 作用 |
|---|---|
| `input_ids` | batch size 和 max sequence length |
| `attention_mask` | 计算有效序列长度和 EOS/no-EOS 位置 |
| `loss_mask` | 标记 response 预测事件 |
| `logprobs` | behavior logprob，可能被 recompute 配置覆盖 |
| `rewards` | task reward |
| `ref_logp` | KL reward |
| `values` | GAE baseline，可选 |
| `prox_logp` | 可选近端策略 logprob ground truth，用于 PPO ratio 分母 |

它会写入或改写：

| 输出字段 | 含义 |
|---|---|
| `loss_mask` | 已经 next-token 对齐后的 mask |
| `logprobs` | 已经 next-token 对齐后的 old/behavior logprob |
| `prox_logp` | 非 decoupled 且不重算时可能填成 old logp；重算路径保留 trainer 写入的值；decoupled 且跳过 forward 时可能留空 |
| `kl_rewards` | KL 惩罚项 |
| `tot_rewards` | task reward + KL reward 后的 token 级 reward |
| `returns` | critic 训练目标，等于 `advantages + values` |
| `advantages` | actor policy gradient 使用的优势值 |

这也是为什么 `adv_batch` 和原始 `rollout_batch` 不是同一个语义阶段。`adv_batch` 已经是“训练坐标系”里的数据。

## 14. Reward 如何变成 Token 级信号

task reward 初始是 sequence / interaction 级别的：

```text
rewards: [batch]
```

`compute_advantages()` 先做 reward scaling：

```text
reward_score = (rewards + reward_bias) * reward_scaling
reward_score = clip(reward_score, [-reward_clip, reward_clip])
```

如果配置了 `reward_norm`，还会按 batch 或 group 做归一化。

然后构造 token 级 reward：

```text
kl_rewards = -kl_ctl * KL(old_logp, ref_logp)
tot_rewards = kl_rewards
tot_rewards[last_response_token] += reward_score
```

也就是说：

| reward 类型 | 位置 |
|---|---|
| KL reward | 分布在 `loss_mask` 有效的 token 上 |
| task reward | 通常加到最后一个有效 response token 附近 |

这解释了为什么 actor loss 能做 token 级 policy gradient：sequence reward 会经过 GAE / return 传播成每个 token 的 `advantages`。

## 15. Group Sampling 和 Group Normalization

GSM8K GRPO 配置里：

```yaml
gconfig:
  n_samples: 4

actor:
  reward_norm:
    mean_level: group
    std_level: group
    group_size: ${gconfig.n_samples}
```

同一个 prompt 会采样多条回答。reward normalization 希望在同一组回答内比较好坏：

```text
同一道题:
  sample 1 reward = 1
  sample 2 reward = 0
  sample 3 reward = 0
  sample 4 reward = 1
```

归一化后，回答更好的样本得到更高 advantage，回答更差的样本得到更低 advantage。

源码里还通过 `TrajBatchMeta.traj_group_sizes` 支持实际 group size。这样即使某些 rollout 失败或被 dynamic filter 拒绝，group-level normalization 也不会错误跨 prompt 切片。

## 16. GAE、Returns 与 Advantages

如果没有 critic，`values` 会被设为 0；如果有 critic，则来自 `critic.compute_values()`。

GAE 的核心递推是：

```text
delta_t = reward_t + gamma * value_{t+1} - value_t
advantage_t = delta_t + gamma * lambda * advantage_{t+1}
returns = advantages + values
```

在 AReaL 中，这个递推只在 `loss_mask` 有效位置推进。非 response 预测事件不会贡献 actor loss。

输出字段：

| 字段 | 消费者 |
|---|---|
| `advantages` | actor PPO/GRPO loss |
| `returns` | critic update，如果启用 critic |
| `tot_rewards` | 训练统计和调试 |
| `kl_rewards` | 训练统计和 KL 调试 |

## 17. 第五层：PPO Update 消费哪些字段

`PPOActor.ppo_update()` 接收的是 `adv_batch`。

进入 `_ppo_update()` 后，它会先做统计，然后把一部分不再训练 loss 直接需要的字段移除：

```text
pop: rewards, tot_rewards, kl_rewards
keep: input_ids, attention_mask, loss_mask, logprobs, advantages, returns, versions, optional prox_logp, ...
```

随后调用：

```text
split_padded_tensor_dict_into_mb_list(...)
engine.train_batch(mb, loss_fn=grpo_loss_fn)
```

`grpo_loss_fn()` 里关键输入：

| 字段 | 在 loss 里的名字 | 作用 |
|---|---|---|
| actor forward output | `logprobs` | 当前策略 logprob，PPO ratio 分子 |
| `input_data["logprobs"]` | `old_logp` | rollout / behavior / old logprob |
| `input_data["prox_logp"]` | `prox_logp_gt` | proximal logprob ground truth；可能不存在或为 `None` |
| `input_data["advantages"]` | `advantages` | policy gradient 权重 |
| `input_data["loss_mask"]` | `loss_mask` | 哪些 token 参与 loss |
| `input_data["versions"]` | `versions` | version-aware prox logp 近似和 staleness stats |
| `input_data["teacher_logp"]` | `teacher_logp` | 可选 distillation loss |

PPO ratio 的核心是：

```text
ratio = exp(current_logp - proximal_logp)
```

这里的 `current_logp` 不是 batch 字段里原有的 `logprobs`，而是 actor 当前 forward 产生的输出。batch 里的 `logprobs` 在 loss 中被叫做 `old_logp`。

## 18. `logprobs` 这个名字为什么容易混

AReaL 中至少有三种 logprob：

| 名称 | 字段或变量 | 来源 | 用途 |
|---|---|---|---|
| behavior / old logprob | batch `logprobs` | rollout 推理服务采集 | 记录样本怎么被生成 |
| proximal logprob | batch `prox_logp` 或 loss-time resolved value | actor recompute，或 loss 阶段按 `prox_logp_method` resolve | PPO ratio 分母 |
| current logprob | loss 函数参数 `logprobs` | actor 当前 forward | PPO ratio 分子 |
| reference logprob | batch `ref_logp` | reference model | KL reward |
| teacher logprob | batch `teacher_logp` | teacher model | distillation |

最容易错的是最后进入 `grpo_loss_fn()` 时：

```python
old_logp = input_data["logprobs"]
...
def grpo_loss_fn(logprobs, entropy, input_data, ...):
    ...
```

函数参数 `logprobs` 是当前 actor forward 的结果；`input_data["logprobs"]` 才是 batch 里保存的 old/behavior logprob。

## 19. Versions 字段的作用

如果 `prox_logp_gt` 不存在，`grpo_loss_fn()` 会调用 `_resolve_proximal_logp()`。例如 `prox_logp_method=loglinear` 时，会使用 `versions` 在 behavior old logprob 和 current actor logprob 之间做近似。

`versions` 初始来自 rollout backend：

```text
prompt token: -1
generated token: actor weight version
```

它主要有两个用途：

| 用途 | 解释 |
|---|---|
| staleness 统计 | 记录样本来自哪个 actor 版本，衡量离当前版本多远 |
| proximal logp 近似 | 当 `prox_logp` ground truth 被跳过时，loglinear 等方法会用 `versions` 在 behavior 和 current policy 之间插值 |

在 `compute_prox_logp_approximations()` 中，prompt token 会被排除：

```text
generated_tokens_mask = versions >= 0
```

所以 `versions = -1` 不是随便填的 padding，而是明确表示“这个位置不是生成动作”。

## 20. Microbatch 和 Packing

训练时不能把一个大 padded batch 原样塞进模型。`ppo_update()` 会调用：

```text
split_padded_tensor_dict_into_mb_list(data, mb_spec)
```

它会根据 `attention_mask` 计算每条序列长度，再按 `max_tokens_per_mb`、`n_mbs`、`packing_algorithm` 把序列分配到 microbatch。

配置示例：

```yaml
actor:
  mb_spec:
    max_tokens_per_mb: 10240
    packing_algorithm: ffd
  ppo_n_minibatches: 1
```

关键设计：

| 机制 | 作用 |
|---|---|
| `attention_mask.sum(1)` | 得到每条序列真实长度 |
| `allocate_balanced_mbs_synced()` | 尽量让每个 microbatch token 数均衡 |
| `forward_indices/backward_indices` | 记录重排顺序，方便前后向还原 |
| `loss_weight_fn=lambda x: x["loss_mask"].count_nonzero()` | loss 按有效训练 token 归一 |

所以 `attention_mask` 不是只为了 transformer attention，也是 batch/microbatch 资源分配的基础。

## 21. 字段生命周期总表

| 字段 | 初始来源 | 何时变化 | 最终用途 |
|---|---|---|---|
| `input_ids` | `to_tensor_dict()` | pad / microbatch split | 模型 forward 输入 |
| `attention_mask` | `to_tensor_dict()` / concat pad | pad / microbatch split | 有效长度、packing、attention |
| `loss_mask` | `to_tensor_dict()` | `compute_advantages()` next-token shift；rejection sampling 可能再改 | actor loss mask |
| `logprobs` | rollout backend | `compute_advantages()` next-token shift；某些配置下被 `prox_logp` 覆盖 | old/behavior logprob |
| `versions` | rollout backend | 通常保持 | staleness / prox approximation |
| `rewards` | agent reward binding | reward scaling 前读取；`ppo_update()` 前统计后 pop | task reward |
| `values` | critic | 通常保持 | GAE / returns |
| `ref_logp` | ref model | `compute_advantages()` 中参与 KL | KL reward |
| `teacher_logp` | teacher model | 通常保持 | distillation |
| `prox_logp` | actor compute_logp 可选写入 | 非 decoupled 且不重算时可能由 `compute_advantages()` 填充；否则可能留空交给 loss resolve | PPO ratio 分母 ground truth 或可选基准 |
| `kl_rewards` | `compute_advantages()` | `ppo_update()` 统计后 pop | KL 统计 |
| `tot_rewards` | `compute_advantages()` | `ppo_update()` 统计后 pop | token reward 统计 |
| `returns` | `compute_advantages()` | critic update 使用 | value target |
| `advantages` | `compute_advantages()` | loss 中 detach 使用 | policy gradient 权重 |

## 22. End-to-end Sequence

```mermaid
sequenceDiagram
    autonumber
    participant I as "Interaction"
    participant WE as "WorkflowExecutor"
    participant T as "PPOTrainer"
    participant Ref as "Ref/Critic/Teacher"
    participant A as "Actor"
    participant L as "Loss"

    I->>WE: to_tensor_dict()
    WE->>WE: concat_padded_tensors()
    WE-->>T: rollout_batch
    T->>Ref: compute values / ref_logp / teacher_logp
    Ref-->>T: enriched fields
    T->>A: compute_logp if needed
    A-->>T: prox_logp
    T->>A: compute_advantages(rollout_batch)
    A-->>T: adv_batch
    T->>A: ppo_update(adv_batch)
    A->>A: split_padded_tensor_dict_into_mb_list()
    A->>L: current forward logprobs + batch fields
    L-->>A: PPO/GRPO loss
```

## 23. 和前后文档的关系

| 文档 | 关注点 |
|---|---|
| `agent-workflow-and-interaction.md` | interaction 如何被采集并导出 |
| `trajectory-data-model.md` | interaction 导出后，训练 batch 字段如何演化 |
| `reward-and-advantage.md` | reward 如何变成 token-level advantages |
| `actor-engine.md` | actor engine 如何消费这些字段并更新模型 |
| `logprobs-rl-training.md` | logprob / ratio / KL 信号为什么重要 |
| `ppo-trainer.md` | trainer 如何编排字段补齐和 update |

这篇文档可以看作一座桥：

```text
agent 产生 interaction
  -> trajectory data model 定义训练字段
  -> actor engine 用字段计算 advantage 和 loss
```

## 24. 源码阅读建议

建议按字段生命周期读源码：

1. `external/areal/areal/experimental/openai/types.py` 的 `to_tensor_dict()`
2. `external/areal/areal/infra/workflow_executor.py` 中 interaction 转 tensor 的逻辑
3. `external/areal/areal/utils/data.py` 的 `concat_padded_tensors()` 和 `batched_call()`
4. `external/areal/areal/trainer/rl_trainer.py` 中 `rollout_batch` 补字段流程
5. `external/areal/areal/trainer/ppo/actor.py` 的 `_compute_advantages()`
6. `external/areal/areal/trainer/ppo/actor.py` 的 `_ppo_update()` 和 `grpo_loss_fn()`

抓住一句话：

```text
trajectory 数据模型不是“文本样本”，而是把行为概率、reward、mask、版本和训练目标都对齐到 token 预测事件上的字段契约。
```
