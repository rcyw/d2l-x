# GRPO / Agentic RL 训练指标解读：Reward、Rollout Logprob Diff 与 Grad Norm

> 本文用于记录和解释 RL 训练平台中常见的几个核心看板指标：
>
> - `grpo_actor/task_reward/avg`
> - `grpo_actor/train/rollout_logp_abs_diff_mean`
> - `grpo_actor/train/grad_norm`
>
> 文档目标不是只解释“指标是什么”，而是帮助判断：**一个 GRPO / Agentic RL 任务在健康训练时，这些指标应该如何变化；异常走势意味着什么；应该如何排查。**

---

## 1. 背景：这些指标处在 RL 训练链路的哪个位置

在前面的 Agent Service / 训练端数据契约中，我们已经把链路拆成了：

```text
Agent Service / Rollout Side
  ├── 执行任务：SWE / Math / Code / Tool / Sandbox
  ├── 生成 trajectory.jsonl
  │     ├── prompt / observation / action / response
  │     ├── input tokens
  │     ├── output tokens
  │     ├── old logprobs
  │     ├── loss mask
  │     └── 可选：MoE routed experts / R3 routing info
  └── 生成 result.json
        ├── reward
        ├── resolved / pass / fail
        ├── error
        └── task metadata

Training Side / GRPO Actor
  ├── 消费 trajectory + result
  ├── 按 group 计算 reward normalization / advantage
  ├── 当前 actor forward 得到 new logprobs
  ├── old logprobs 与 new logprobs 计算 policy ratio
  ├── 计算 GRPO / PPO-style loss
  ├── backward 得到 grad
  └── optimizer step 更新模型权重
```

这三个指标分别对应三个不同层次：

```text
任务层效果：
  grpo_actor/task_reward/avg

策略一致性 / off-policy / logprob 对齐：
  grpo_actor/train/rollout_logp_abs_diff_mean

训练数值稳定性：
  grpo_actor/train/grad_norm
```

可以简单理解为：

```text
reward 说明“模型做得好不好”
logp diff 说明“训练消费的轨迹和当前/旧策略是否对得上”
grad norm 说明“这一步更新是否数值健康”
```

---

## 2. 指标一：`grpo_actor/task_reward/avg`

### 2.1 这个指标是什么

`grpo_actor/task_reward/avg` 通常表示一个训练窗口内，GRPO actor 消费到的任务 reward 的平均值。

在 SWE Agent RL 场景里，reward 可能来自：

```text
resolved 是否为 true
测试是否通过
patch 是否正确
是否超时
是否报错
规则 reward
模型 reward
人工/Verifier reward
混合 reward
```

如果 reward 是二值的，例如：

```text
成功：1
失败：0
```

那么：

```text
task_reward/avg ≈ 当前 batch 或窗口内的平均成功率
```

如果 reward 是连续值，例如：

```text
成功：1.0
部分成功：0.3
失败：0.0
格式错误：-0.2
超时：-1.0
```

那么 `task_reward/avg` 表示综合任务质量平均分。

---

### 2.2 健康情况下应该如何变化

理想情况下，`task_reward/avg` 应该呈现：

```text
早期：低、波动大
中期：逐渐上升
后期：上升变慢，进入平台期
```

示意：

```text
reward
  ^
1 |                         ________
  |                    ____/
  |                ___/
  |            ___/
  |        ___/
0 |_______/
  +----------------------------------> train step
      early       improving    plateau
```

这说明：

```text
模型从一开始不太会做任务
逐渐学到有效策略
最终在当前数据/奖励/模型容量下接近上限
```

---

### 2.3 在 GRPO 中，reward 曲线为什么会比较抖

GRPO 常常按 group 采样，例如：

```text
一个 prompt 采样 n 条 response / trajectory
例如 n_samples = 8
```

然后在组内做相对 reward normalization / advantage 计算。

所以 reward 曲线会受这些因素影响：

```text
任务难度分布
每组采样数量 n_samples
reward 是否稀疏
是否混入新任务
是否有 curriculum / data refresh
agent sandbox 是否稳定
verifier 是否稳定
temperature / top_p 采样波动
```

对于 SWE Agent RL，reward 往往比 Math RL 更抖，因为每条轨迹涉及：

```text
多轮 agent turn
shell 命令
文件修改
测试执行
sandbox 状态
超时
外部 service
```

因此不能要求 `task_reward/avg` 每一步都严格上升，应该看移动平均。

建议同时观察：

```text
reward raw curve
reward moving average
success/pass/resolved rate
error rate
timeout rate
平均 turn 数
平均 trajectory length
```

---

### 2.4 健康信号

健康的 `task_reward/avg` 通常有这些特征：

```text
整体趋势向上
短期允许抖动
没有长期塌陷
和 eval / heldout pass rate 同方向改善
不同任务 bucket 下都至少不退化
reward 上升不是由异常短输出或格式 hack 导致
```

更具体一点：

```text
训练集 reward 上升
验证集 reward / pass rate 也上升
error / timeout 没有同步上升
输出长度没有异常缩短或异常膨胀
```

---

### 2.5 异常走势与含义

#### 情况 A：reward 长期不变

```text
reward
  ^
1 |
  |
  |
0 |-------------------------------
  +-------------------------------> step
```

可能原因：

```text
reward 太稀疏，绝大多数都是 0
任务太难，模型没有正样本
采样温度不合适，探索不足或过噪
数据质量差
verifier 过严或有 bug
trajectory 没有正确进入训练
loss mask 错误，模型实际没学到关键 action tokens
学习率太低
梯度被 clip 或 grad 过小
```

排查：

```text
看 reward 分布，而不是只看 avg
看 group 内 reward 是否有差异
看 advantage 是否全 0
看非零 reward 样本比例
抽样检查成功/失败 trajectory
确认 loss mask 覆盖的是 assistant/action tokens
```

---

#### 情况 B：reward 突然大幅下降

可能原因：

```text
模型更新过猛
学习率过高
KL / clip 约束不足
off-policy 太严重
rollout 权重和 train 权重不同步
reward service / verifier 异常
数据分布突然变化
sandbox / agent service 故障
R3 / routing replay 或 logprob 对齐异常
```

排查：

```text
同一时间看 grad_norm 是否 spike
同一时间看 rollout_logp_abs_diff_mean 是否 spike
同一时间看 error / timeout 是否 spike
看最近是否发生 checkpoint sync / weight update / data refresh
看是否某个任务类型 reward 掉得特别明显
```

---

#### 情况 C：reward 上升很快，但 eval 不涨

可能原因：

```text
训练 reward 被 hack
reward model / rule reward 有漏洞
模型学会了格式捷径
训练集数据泄漏或过拟合
task bucket 过窄
rollout result.json 和真实 verifier 不一致
```

排查：

```text
用 heldout eval 验证
人工抽样 trajectory
看输出是否出现模板化/投机行为
看 resolved/pass 与 reward 是否一致
看 reward 的组成项
```

---

## 3. 指标二：`grpo_actor/train/rollout_logp_abs_diff_mean`

### 3.1 这个指标是什么

这个指标的名字可以拆成：

```text
rollout_logp：rollout 阶段记录的 old logprob
abs_diff：绝对差值
mean：平均值
```

因此它通常表示：

```text
训练端某个 logprob 与 rollout old logprob 之间的平均绝对差
```

不过它的精确定义要看平台实现。常见有两种语义。

---

### 3.2 语义 A：logprob 一致性校验

第一种语义是：训练端用相同模型或等价模型重新计算 rollout token 的 logprob，然后和 trajectory 里记录的 old logprob 对比。

```text
rollout old_logp
  vs
training recomputed old_logp
```

指标近似为：

```text
mean(abs(recomputed_old_logp - rollout_old_logp))
```

如果是这种语义，那么健康情况下应该非常接近 0。

```text
rollout_logp_abs_diff_mean
  ^
  |
  |   occasional tiny noise
  |     .   .
  |  .    .   .
0 +-------------------------------> step
```

非零可能来自：

```text
数值精度差异
不同 attention backend
不同并行切分
不同 dtype
tokenizer / chat template 差异
temperature 或 logits processor 差异
mask 对齐问题
MoE router 不一致
R3 / routing replay 未生效
```

如果这个值很大，说明：

```text
训练端以为自己在训练 rollout 轨迹
但实际前向出来的概率和 rollout 记录的不一致
```

这会直接影响 GRPO / PPO loss 的可信度。

---

### 3.3 语义 B：policy staleness / off-policy 差异

第二种语义是：用当前 actor 模型对 rollout token 重新 forward，得到 `new_logp`，然后和 rollout 时的 `old_logp` 比较。

```text
rollout old_logp
  vs
current actor new_logp
```

指标近似为：

```text
mean(abs(new_logp - old_logp))
```

如果是这种语义，它不一定要接近 0。

因为异步 RL 中，rollout 生成样本时用的是旧权重，而训练时 actor 可能已经更新了一次或多次。

AReaL 这类异步 RL 系统的核心就是把 rollout generation 和 training update 解耦，因此会天然存在一定 staleness。它需要通过系统调度和算法策略控制 stale sample 的影响。

健康情况下，这个值应该是：

```text
非零
但稳定在一个可控范围
不持续单边上升
不频繁 spike
和 reward / grad_norm 没有明显负相关
```

示意：

```text
logp_abs_diff
  ^
  |      __      __       _
  |  ___/  \____/  \_____/ \___
  |
0 +--------------------------------> step
       bounded fluctuations
```

---

### 3.4 为什么这个指标对 PPO / GRPO 很重要

PPO / GRPO 风格的 loss 会使用 old logprob 和 new logprob 计算概率比值：

```text
ratio = exp(new_logp - old_logp)
```

然后结合 advantage 做 policy update：

```text
advantage > 0：提高这类 token/action 的概率
advantage < 0：降低这类 token/action 的概率
```

如果 `new_logp - old_logp` 太大，ratio 会偏离正常范围。

这会导致：

```text
policy update 过猛
clip ratio 大量触发
梯度变大或不稳定
reward 可能突然下降
KL 变大
训练进入 off-policy 风险区
```

所以 `rollout_logp_abs_diff_mean` 是一个非常关键的训练健康度指标。

---

### 3.5 健康情况下应该如何变化

如果它是 **一致性校验指标**：

```text
越接近 0 越好
长期应该稳定很低
突然升高就是 bug / 对齐问题
```

如果它是 **当前 actor 与 rollout actor 的差异指标**：

```text
可以非零
应该有上界
不能持续上升
不能频繁大 spike
随着训练稳定可能略有下降或维持平台
```

比较健康的走势：

```text
step 0-100：可能略高，因为模型变化快
step 100+：进入稳定区间
偶尔波动：可以接受
持续上升：危险
突然 spike：需要排查
```

---

### 3.6 异常走势与含义

#### 情况 A：长期很高

可能原因：

```text
rollout 权重和 actor 权重差距太大
off-policy staleness 太高
weight sync 不及时
max_head_offpolicyness 控制无效
学习率太高
actor 每步变化过大
old_logprobs 记录错误
token 对齐错误
mask 对齐错误
chat template 不一致
```

---

#### 情况 B：突然 spike

可能原因：

```text
某次 checkpoint sync 异常
rollout engine 没有及时加载新权重
训练端加载了错误版本权重
某个 batch 混入旧轨迹
R3 routing replay 失效
MoE router 前后不一致
logits processor / temperature 设置不一致
```

---

#### 情况 C：接近 0，但 reward 不涨

这说明 logprob 对齐可能没有问题，问题可能在：

```text
reward 稀疏
advantage 全 0
学习率太低
loss mask 错误
数据太难
采样探索不足
模型容量或初始化问题
```

---

## 4. 指标三：`grpo_actor/train/grad_norm`

### 4.1 这个指标是什么

`grad_norm` 是当前 actor 模型在一次 backward 后的梯度范数。

通常它是所有参数梯度的 L2 norm，或者经过分布式聚合后的全局梯度范数。

可以理解为：

```text
grad_norm 衡量这一步模型参数想要更新得有多猛烈
```

如果 grad_norm 很小：

```text
模型几乎没有学习信号
```

如果 grad_norm 很大：

```text
这一步更新可能过猛，存在不稳定风险
```

如果 grad_norm 是 NaN / Inf：

```text
训练已经出现数值异常
```

---

### 4.2 健康情况下应该如何变化

健康的 grad_norm 通常是：

```text
早期较高
中期逐渐稳定
后期在一个范围内波动
偶尔小 spike 可以接受
不能频繁大 spike
不能 NaN / Inf
```

示意：

```text
grad_norm
  ^
  |\
  | \       __      _       __
  |  \_____/  \____/ \_____/  \__
  |
0 +----------------------------------> step
     early high      stable range
```

---

### 4.3 在 GRPO 中，grad_norm 为什么会抖

GRPO / Agent RL 的 grad_norm 会比普通 SFT 更抖，原因是：

```text
reward 稀疏
任务难度波动
group 内 reward 方差变化
advantage 归一化带来放大效应
长序列 token 数变化大
loss mask token 数变化大
采样输出质量变化大
agent 环境成功/失败差异大
```

如果是 MoE 模型，还会额外受到：

```text
expert load imbalance
router bias 更新
routing mismatch
R3 replay
expert parallel communication
DeepEP / all-to-all 稳定性
```

影响。

---

### 4.4 健康信号

健康的 `grad_norm` 应该满足：

```text
有限值，不是 NaN / Inf
没有持续指数级上升
没有频繁触发 clipping
和 reward 上升不冲突
和 loss / logp diff 没有同步异常 spike
不同 rank / pp / tp / ep 间没有明显异常分裂
```

如果平台有 gradient clipping，例如：

```yaml
clip_grad: 1.0
```

那还应该看：

```text
clip 前 grad_norm
clip 后 grad_norm
clip 触发比例
```

如果每一步都被严重 clip，说明实际学习率、advantage scale 或 loss scale 可能太激进。

---

### 4.5 异常走势与含义

#### 情况 A：grad_norm 变成 NaN / Inf

这是最高优先级故障。

可能原因：

```text
学习率过高
loss 爆炸
logprob ratio 爆炸
reward / advantage 数值异常
除以接近 0 的 std
bf16/fp8 数值不稳定
MoE router logits 异常
attention logits 异常
梯度累积中某个 micro batch 出错
输入 token / mask 异常
```

排查：

```text
同步看 reward 是否有异常值
看 advantage max/min/std
看 logp_abs_diff 是否 spike
看 ratio max/min
看 loss 是否 NaN
看是否某个 batch 的 seq_len 特别长
看是否某个 rank 首先 NaN
打开 anomaly / tensor inspector / nan detection
```

---

#### 情况 B：grad_norm 长期接近 0

可能原因：

```text
advantage 接近 0
reward 全一样
loss mask 为空或几乎为空
模型输出 token 没被纳入 loss
学习率过低
clip / scale 配置错误
optimizer 没有实际 step
参数 freeze
```

排查：

```text
看 effective loss token 数
看 advantage 分布
看 reward group std
看 optimizer step 是否执行
看参数 norm 是否变化
看 learning rate 是否为 0
```

---

#### 情况 C：grad_norm 持续升高

可能原因：

```text
学习率过高
KL / clip 约束太弱
old/new logprob 差异越来越大
off-policy 越来越严重
reward scale 太大
advantage scale 太大
模型进入不稳定区域
```

排查：

```text
看 rollout_logp_abs_diff_mean 是否同步升高
看 ratio 是否超出 clip 区间
看 clip fraction
看 reward scale
看 learning rate schedule
看 recent checkpoint / data refresh
```

---

## 5. 三个指标应该如何联合解读

单看一个指标很容易误判。更可靠的方法是联合观察。

---

### 5.1 健康训练的典型组合

```text
task_reward/avg：整体上升，短期波动
rollout_logp_abs_diff_mean：低且稳定，或非零但有界
grad_norm：有限、稳定、没有频繁大 spike
```

这说明：

```text
模型在变好
训练样本和策略差异可控
每一步更新数值稳定
```

---

### 5.2 reward 上升 + logp diff 稳定 + grad_norm 稳定

这是最理想的状态。

```text
结论：训练健康，可以继续跑
```

需要继续关注：

```text
eval 是否同步提升
是否过拟合训练 reward
输出长度是否异常变化
错误率/超时率是否稳定
```

---

### 5.3 reward 不涨 + logp diff 稳定 + grad_norm 很小

可能是学习信号不足。

```text
可能问题：
  reward 太稀疏
  group 内 reward 方差太小
  advantage 接近 0
  loss mask 错
  学习率低
```

优先看：

```text
reward distribution
advantage distribution
effective loss tokens
non-zero reward ratio
group reward std
```

---

### 5.4 reward 下降 + logp diff spike + grad_norm spike

这是危险状态。

```text
可能问题：
  policy drift
  off-policy staleness
  weight sync 异常
  old/new logprob 对齐异常
  R3 / routing replay 异常
  学习率过高
```

优先动作：

```text
暂停或回滚 checkpoint
降低学习率
降低异步 staleness
检查 rollout 权重版本
检查 logprob 对齐
检查 R3 routing replay
```

---

### 5.5 reward 上升 + grad_norm 持续升高

短期可能是模型正在学习，但长期危险。

可能原因：

```text
reward scale 变大
advantage scale 变大
clip 没有限制住 update
KL 不受控
学习率偏高
```

建议：

```text
看 clip fraction
看 ratio max/min
看 KL
看 advantage std
看是否频繁 gradient clipping
```

---

### 5.6 logp diff 接近 0，但 grad_norm NaN

说明 logprob 对齐未必是主因，问题可能在：

```text
reward / advantage 数值
loss reduction
除零
fp8/bf16 数值
某个 rank 输入异常
attention/router 数值异常
```

---

## 6. 在你当前 SGLang + AReaL + MoE + Agent RL 配置下的特别说明

结合之前的生产配置，几个背景会放大这些指标的波动：

```text
SWE Agent 任务，不是单轮问答
n_samples = 8
group_size = 8
batch_size = 64
128K context
MoE：512 experts，top-k=8，约 40 个 MoE layer
async_training = true
enable_offpolicy = true
max_head_offpolicyness = 1
可能存在 R3 / router replay
```

这意味着：

```text
reward 会比普通 Math RL 更抖
logp diff 对 weight sync / staleness / routing replay 更敏感
grad_norm 会受长序列、reward 稀疏、MoE router、agent 失败率影响
```

因此看这些指标时，不应该只看单 step，而应该看：

```text
moving average
percentile
异常 spike 的时间点
和系统事件的对应关系
和数据 bucket 的对应关系
```

---

## 7. 建议额外补充的指标

只看这三个指标还不够。建议平台同时记录：

### 7.1 Reward 相关

```text
task_reward/min
task_reward/max
task_reward/std
resolved_rate
pass_rate
error_rate
timeout_rate
non_zero_reward_ratio
group_reward_std
```

### 7.2 Logprob / Ratio 相关

```text
old_logp_mean
new_logp_mean
logp_diff_mean
logp_diff_abs_mean
ratio_mean
ratio_max
ratio_min
clip_fraction
approx_kl
entropy
```

### 7.3 Advantage / Loss 相关

```text
advantage_mean
advantage_std
advantage_max
advantage_min
policy_loss
entropy_loss
kl_loss
loss_nan_count
```

### 7.4 Token / Mask 相关

```text
seq_len_mean
response_len_mean
effective_loss_tokens
loss_mask_ratio
prompt_tokens
completion_tokens
truncated_ratio
no_eos_ratio
```

### 7.5 Agent / Sandbox 相关

```text
turn_count_mean
tool_call_count
sandbox_error_rate
sandbox_timeout_rate
agent_retry_count
trajectory_duration
verifier_duration
```

### 7.6 MoE / R3 相关

```text
routed_experts_nbytes
router_replay_enabled
router_replay_missing_rate
expert_load_balance_loss
tokens_per_expert
expert_overflow_rate
routing_mismatch_rate
```

### 7.7 系统吞吐相关

```text
rollout_tokens_per_second
rollout_episodes_per_hour
queue_wait_time
actor_step_time
compute_logp_time
backward_time
optimizer_step_time
weight_sync_time
GPU utilization
Ray object store memory
```

---

## 8. 最小排查 Checklist

当你看到这三个指标异常时，可以按下面顺序排查。

### 8.1 先看 Reward 是否真实有效

```text
result.json 里的 reward 是否正确
resolved/pass/fail 是否和 reward 一致
是否有大量 error / timeout
reward 是否被异常值污染
训练 reward 和 eval reward 是否同向
```

---

### 8.2 再看 Trajectory 是否可训练

```text
trajectory.jsonl 是否包含完整 tokens
old_logprobs 是否存在
old_logprobs 长度是否和 output tokens 对齐
loss mask 是否覆盖 assistant/action tokens
tool observation 是否被错误纳入 loss
truncation 是否过多
```

---

### 8.3 再看 Logprob 对齐

```text
rollout_logp_abs_diff_mean 是否稳定
tokenizer 是否一致
chat template 是否一致
sampling config 是否一致
rollout 权重版本是否正确
actor 权重版本是否正确
R3 / routed experts 是否完整
```

---

### 8.4 最后看训练数值

```text
grad_norm 是否 finite
loss 是否 finite
ratio 是否爆炸
advantage 是否异常
clip fraction 是否过高
学习率是否过高
optimizer 是否正常 step
```

---

## 9. 一句话总结

这三个指标可以形成一个非常实用的 RL 训练健康判断框架：

```text
grpo_actor/task_reward/avg
  看任务效果是否变好

grpo_actor/train/rollout_logp_abs_diff_mean
  看 rollout 轨迹和训练策略是否对齐、off-policy 是否可控

grpo_actor/train/grad_norm
  看当前模型更新是否数值稳定
```

健康训练通常表现为：

```text
reward 逐渐上升
logp diff 低且稳定，或非零但有界
grad norm 有限且稳定
```

危险训练通常表现为：

```text
reward 下降或长期不涨
logp diff 持续上升或 spike
grad norm spike / NaN / Inf
```

在 SGLang + AReaL + MoE + Agent RL 场景下，尤其要注意：

```text
异步训练导致的 policy staleness
R3 / router replay 导致的 routing 对齐问题
长上下文导致的 token/mask/logprob 对齐问题
SWE Agent 任务导致的 reward 稀疏和环境波动
```

---

## 10. 相关论文与项目引用

### PPO

- Schulman et al., **Proximal Policy Optimization Algorithms**, 2017.  
  https://arxiv.org/abs/1707.06347

PPO 提出了使用 old policy 和 new policy 的概率比值，并通过 clipping 控制 policy update 幅度。GRPO 可以看作在 LLM reasoning 场景下对 PPO 思路的一种变体。

### GRPO / DeepSeekMath

- Shao et al., **DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models**, 2024.  
  https://arxiv.org/abs/2402.03300

DeepSeekMath 引入了 Group Relative Policy Optimization（GRPO），它是 PPO 的一种变体，用组内相对 reward 替代传统 value critic，从而降低训练资源开销。

### AReaL

- Fu et al., **AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning**, 2025.  
  https://arxiv.org/abs/2505.24298

AReaL 是面向大规模 LLM reasoning / agentic RL 的异步训练系统。它将 rollout generation 与 training update 解耦，提高 GPU 利用率，但也需要控制 staleness / off-policy 问题。

- AReaL GitHub:  
  https://github.com/areal-project/AReaL

### AReaL Agentic RL 文档

- AReaL Agentic RL Tutorial:  
  https://github.com/inclusionAI/AReaL/blob/main/docs/en/tutorial/agentic_rl.md

该文档说明了 AReaL 如何通过 proxy model client 跟踪 token-level 信息，并支持 trajectory-level reward assignment 与 propagation。

### verl GRPO 文档

- verl Documentation, **Group Relative Policy Optimization (GRPO)**.  
  https://verl.readthedocs.io/en/latest/algo/grpo.html

verl 的 GRPO 文档解释了 GRPO 如何使用 group 内 reward normalization，而不是传统 PPO 中的 critic value model。

### GRPO 理论后续研究

- Zhou et al., **Demystifying Group Relative Policy Optimization: Its Policy Gradient is a U-Statistic**, 2026.  
  https://arxiv.org/abs/2603.01162

该论文从 U-statistics 角度分析 GRPO policy gradient，并讨论 group size 对训练效果的影响。

### 多约束 / 稳定化 GRPO 后续工作

- Salmani-Zarchi et al., **MDP-GRPO: Stabilized Group Relative Policy Optimization for Multi-Constraint Instruction Following**, 2026.  
  https://arxiv.org/abs/2606.06058

该论文讨论了标准 GRPO 在离散、低方差 reward 场景下可能出现的稳定性问题，并提出稳定化改进。

