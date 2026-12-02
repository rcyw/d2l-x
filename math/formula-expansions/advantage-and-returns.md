# Advantage 与 Returns

目标：理解 RL 训练里的 reward、return、baseline 和 advantage 是什么，以及 advantage 为什么能告诉策略更新应该往哪个方向走。

这篇文档是 PPO Ratio 与 Clip 的前置基础。PPO 公式里经常出现 $A_t$，它不是凭空来的，而是从 reward 和 return 里加工出来的信号。简单说：reward 是某一步拿到的分数，return 是从某一步往后累计能拿到多少分，advantage 是“这次结果比基准预期好多少”。

## 1. Reward 与 Return

学习时可以这样理解：reward 像每一步收到的小分数，return 像从当前位置往后把未来分数打包算成一个总成绩。策略更新通常不只关心当前一步，而是关心这个动作之后带来的整体结果。

### 1.1 Reward

单步 reward 通常记作：

$$
r_t
$$

它表示第 $t$ 步得到的即时奖励。在 LLM/RL 里，reward 可能来自规则、reward model、人工偏好模型，也可能包含 KL 惩罚后的 token reward。

### 1.2 Return

从第 $t$ 步开始的折扣 return 常写作：

$$
G_t
=
\sum_{k=0}^{T-t}
\gamma^k r_{t+k}
$$

这里 $\gamma$ 是折扣因子，范围通常在 $[0,1]$。如果 $\gamma$ 越接近 $1$，未来 reward 的权重越大；如果 $\gamma$ 越小，训练更重视眼前 reward。

### 1.3 符号含义

| 符号 | 含义 |
|---|---|
| $r_t$ | 第 $t$ 步的即时 reward |
| $G_t$ | 从第 $t$ 步开始累计的 return |
| $\gamma$ | 折扣因子 |
| $T$ | 序列或轨迹的最后一步 |

### 1.4 数值例子

假设一个 response 有 3 个有效 token，对应 reward 是：

$$
[1.0,\;0.5,\;2.0]
$$

如果 $\gamma=1$，那么：

$$
G_1 = 1.0 + 0.5 + 2.0 = 3.5
$$

$$
G_2 = 0.5 + 2.0 = 2.5
$$

$$
G_3 = 2.0
$$

如果 $\gamma=0.9$，那么：

$$
G_1 = 1.0 + 0.9 \times 0.5 + 0.9^2 \times 2.0 = 3.07
$$

折扣的作用是：未来 reward 仍然重要，但离当前越远，权重越小。

## 2. Baseline 与 Advantage

学习时可以这样理解：return 只告诉我们“这次得了多少分”，advantage 还会问“这个分数比原本预期高还是低”。如果只是 8 分，无法判断好不好；如果平均水平是 5 分，那 8 分就是好结果；如果平均水平是 9 分，那 8 分反而偏差。

### 2.1 Baseline

baseline 是一个用来比较的基准，常记作：

$$
b_t
$$

在 actor-critic 方法里，baseline 经常来自 value model：

$$
V(s_t)
$$

它表示“在状态 $s_t$ 下，模型预期未来大概能拿到多少 return”。

### 2.2 Advantage

最直观的 advantage 可以写成：

$$
A_t
=
G_t - b_t
$$

如果 baseline 使用 value model，就常写作：

$$
A_t
=
G_t - V(s_t)
$$

这里的 $A_t$ 表示这一步的结果相对预期有多好。

### 2.3 数值例子

假设：

$$
G_t = 3.5,\quad b_t = 2.0
$$

那么：

$$
A_t = 3.5 - 2.0 = 1.5
$$

这表示这次结果比基准预期好，策略应该更倾向于重复相关动作或 token。

如果：

$$
G_t = 1.0,\quad b_t = 2.0
$$

那么：

$$
A_t = 1.0 - 2.0 = -1.0
$$

这表示这次结果低于预期，策略应该降低相关动作或 token 的概率。

## 3. Advantage 如何指导策略更新

学习时可以这样理解：logprob 表示模型“有多愿意做这个动作”，advantage 表示“这个动作结果好不好”。两者乘起来，就能告诉训练应该把这个动作推高还是压低。

### 3.1 常见形式

策略梯度里经常会看到类似项：

$$
\log \pi_\theta(a_t \mid s_t) A_t
$$

在 LLM 里，动作 $a_t$ 可以理解为生成的 token $y_t$：

$$
\log \pi_\theta(y_t \mid s_t) A_t
$$

### 3.2 方向直觉

| 情况 | 含义 | 更新倾向 |
|---|---|---|
| $A_t > 0$ | 结果比预期好 | 提高这个 token 的概率 |
| $A_t < 0$ | 结果比预期差 | 降低这个 token 的概率 |
| $A_t = 0$ | 和预期差不多 | 不明显推动 |

注意 advantage 本身不是概率，也不是 reward。它是一个相对信号：比基准好多少或差多少。

### 3.3 为什么需要 baseline

如果没有 baseline，策略只能看 return 的绝对值。这样在 reward 普遍偏高或偏低时，更新会很不稳定。

baseline 的作用像“考试平均分”：同样是 80 分，如果平均分是 60，说明这次不错；如果平均分是 95，说明这次其实不好。减去 baseline 后，advantage 更关注“相对好坏”，而不是分数本身的大小。

## 4. 在 LLM/RL 里的实践

学习时可以这样理解：LLM/RL 训练里，reward、return、advantage 最后都会变成 token 级或序列级张量。读源码时要确认这些值是按 response token、整段 response，还是 group 内样本计算出来的。

### 4.1 常见张量形态

在 token 级 PPO 或类似训练里，常见形态是：

| 张量 | shape | 含义 |
|---|---|---|
| `rewards` | `[batch, seq]` | 每个 token 的 reward |
| `returns` | `[batch, seq]` | 从当前位置开始的累计 return |
| `values` | `[batch, seq]` | value model 预测的 baseline |
| `advantages` | `[batch, seq]` | `returns - values` |
| `loss_mask` | `[batch, seq]` | 哪些 token 参与训练 |

### 4.2 代码形态

最简化的写法可以是：

```python
returns = discounted_cumsum(rewards, gamma)
advantages = returns - values
advantages = advantages * loss_mask
```

再进入 PPO 时：

```python
log_ratio = current_logprob - old_logprob
ratio = torch.exp(log_ratio)
objective = ratio * advantages
loss = -(objective * loss_mask).sum() / loss_mask.sum().clamp_min(1)
```

实际实现通常还会做 advantage normalization，例如：

```python
valid_advantages = advantages[loss_mask.bool()]
valid_advantages = (valid_advantages - valid_advantages.mean()) / (valid_advantages.std() + 1e-8)
advantages = torch.zeros_like(advantages)
advantages[loss_mask.bool()] = valid_advantages
```

这样可以让 advantage 的尺度更稳定，避免某个 batch 的 reward 尺度过大导致更新太猛。注意 normalization 通常应该只在有效 token 或有效样本上做，不要把 prompt、padding 位置的 $0$ 混进均值和方差里。

### 4.3 序列级 reward

很多 LLM/RL 任务不是每个 token 都有一个人工定义的 reward，而是整段 response 最后得到一个分数。例如 reward model 只给整段回答打分：

```text
prompt + response -> reward model -> sequence reward
```

实现里可能会把这个 sequence reward 放到最后一个 response token 上，也可能结合 KL reward 后变成 token 级 rewards。读源码时需要确认 reward 是如何从“整段回答的分数”变成 `[batch, seq]` 张量的。

### 4.4 源码阅读检查点

读 LLM/RL 训练代码时，可以检查：

1. reward 是 token 级，还是只在 response 末尾给一个分数。
2. return 是否使用折扣因子 $\gamma$。
3. baseline 来自 value model，还是 group mean、batch mean 等统计量。
4. advantage 是否做了 normalization。
5. prompt 和 padding 是否通过 mask 排除。

这些点确认清楚后，再看 PPO、GRPO 或 RLHF loss 会容易很多。
