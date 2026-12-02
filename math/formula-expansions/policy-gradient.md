# Policy Gradient

目标：理解为什么策略梯度里会出现 $\log \pi_\theta(a_t \mid s_t) A_t$，以及它在 LLM/RL 训练里如何变成 `logprob * advantage`。

这篇文档接在 [Advantage 与 Returns](advantage-and-returns.md) 后面。前一篇说明了 advantage 表示“这次结果比预期好多少”，本文解释为什么这个信号可以乘到动作的 logprob 上，用来更新策略。

## 1. 策略梯度要解决什么

学习时可以这样理解：策略 $\pi_\theta$ 是一个会做选择的模型。它在状态 $s$ 下给每个动作 $a$ 一个概率。策略梯度想做的是：如果某个动作带来了好结果，就提高它以后被选中的概率；如果带来了坏结果，就降低它的概率。

### 1.1 策略是什么

策略通常写作：

$$
\pi_\theta(a \mid s)
$$

它表示在状态 $s$ 下，参数为 $\theta$ 的策略选择动作 $a$ 的概率。

在 LLM 里，状态可以理解为当前上下文，动作就是下一个 token：

$$
\pi_\theta(y_t \mid x, y_{<t})
$$

### 1.2 训练目标

策略训练的目标可以写成最大化期望 return：

$$
J(\theta)
=
\mathbb{E}_{\tau \sim \pi_\theta}
\left[
R(\tau)
\right]
$$

这里 $\tau$ 表示一条采样轨迹，在 LLM 里可以理解为一段生成出来的 response；$R(\tau)$ 是这段轨迹得到的总回报。

### 1.3 为什么有点麻烦

麻烦在于：动作是从策略里采样出来的。采样动作本身不是一个普通的连续函数，不能像普通神经网络回归那样直接对“选中了哪个 token”求导。

策略梯度的核心技巧是：不直接对采样动作求导，而是对“这个动作被采样出来的概率”求导。也就是更新 $\pi_\theta(a \mid s)$，让好动作的概率变高，坏动作的概率变低。

## 2. Log-Derivative Trick

学习时可以这样理解：我们想调整概率 $\pi_\theta(a \mid s)$，但训练代码更常拿到 logprob。log-derivative trick 说明，对概率求导可以改写成“概率乘以 logprob 的梯度”。

### 2.1 核心恒等式

对于一个正的概率函数 $\pi_\theta(a \mid s)$，有：

$$
\nabla_\theta \pi_\theta(a \mid s)
=
\pi_\theta(a \mid s)
\nabla_\theta \log \pi_\theta(a \mid s)
$$

这个式子来自链式法则。因为：

$$
\nabla_\theta \log \pi_\theta(a \mid s)
=
\frac{1}{\pi_\theta(a \mid s)}
\nabla_\theta \pi_\theta(a \mid s)
$$

两边乘以 $\pi_\theta(a \mid s)$，就得到：

$$
\pi_\theta(a \mid s)
\nabla_\theta \log \pi_\theta(a \mid s)
=
\nabla_\theta \pi_\theta(a \mid s)
$$

### 2.2 为什么它有用

期望里本来有策略概率：

$$
\sum_a \pi_\theta(a \mid s) R(a)
$$

对它求梯度：

$$
\nabla_\theta
\sum_a \pi_\theta(a \mid s) R(a)
=
\sum_a
\nabla_\theta \pi_\theta(a \mid s) R(a)
$$

用上面的恒等式替换 $\nabla_\theta \pi_\theta$：

$$
=
\sum_a
\pi_\theta(a \mid s)
\nabla_\theta \log \pi_\theta(a \mid s)
R(a)
$$

这就可以重新写成期望形式：

$$
\mathbb{E}_{a \sim \pi_\theta}
\left[
\nabla_\theta \log \pi_\theta(a \mid s) R(a)
\right]
$$

也就是说，只要我们按当前策略采样动作，就可以用采样到的动作的 logprob 梯度乘上 reward 或 advantage 来估计更新方向。

## 3. 从 Return 到 Advantage

学习时可以这样理解：return 可以告诉我们动作结果好不好，但 advantage 更像“相对成绩”。实际训练通常用 advantage 替代原始 return，让更新更稳定。

### 3.1 基本形式

最朴素的策略梯度可以写成：

$$
\nabla_\theta J(\theta)
\approx
\nabla_\theta \log \pi_\theta(a_t \mid s_t) G_t
$$

其中 $G_t$ 是从第 $t$ 步开始的 return。

引入 baseline 后，用 advantage：

$$
A_t
=
G_t - b_t
$$

于是得到常见形式：

$$
\nabla_\theta J(\theta)
\approx
\nabla_\theta \log \pi_\theta(a_t \mid s_t) A_t
$$

### 3.2 方向直觉

| $A_t$ | 训练含义 | 更新方向 |
|---:|---|---|
| 正数 | 这个动作比预期好 | 增大它的 logprob |
| 负数 | 这个动作比预期差 | 减小它的 logprob |
| 接近 0 | 和预期差不多 | 更新很弱 |

注意这里真正参与求导的是 $\log \pi_\theta(a_t \mid s_t)$。$A_t$ 通常被当作权重，告诉这次更新有多强、方向是什么。

### 3.3 Loss 写法

优化器通常最小化 loss，而策略梯度目标是最大化：

$$
\log \pi_\theta(a_t \mid s_t) A_t
$$

所以代码里常写成负号：

$$
\mathcal{L}_{\mathrm{PG}}
=
-
\log \pi_\theta(a_t \mid s_t) A_t
$$

如果 $A_t > 0$，最小化这个 loss 会推动 logprob 变大；如果 $A_t < 0$，最小化这个 loss 会推动 logprob 变小。

## 4. 在 LLM/RL 里的代码形态

学习时可以这样理解：LLM 里每个 response token 都是一次动作。策略梯度会拿这些 token 的 logprob，乘上对应 advantage，再用 mask 排除 prompt 和 padding。

### 4.1 Token 级形态

常见张量形态是：

| 张量 | shape | 含义 |
|---|---|---|
| `logprobs` | `[batch, seq]` | 当前策略对已生成 token 的 logprob |
| `advantages` | `[batch, seq]` | 每个 token 或 response 位置的 advantage |
| `loss_mask` | `[batch, seq]` | 哪些 token 参与 loss |

### 4.2 最简代码

```python
objective = logprobs * advantages
loss = -(objective * loss_mask).sum() / loss_mask.sum().clamp_min(1)
```

如果 advantage 是序列级分数，也可能先 broadcast 到 response token：

```python
advantages = sequence_advantage.unsqueeze(-1).expand_as(logprobs)
advantages = advantages * loss_mask
```

### 4.3 和 PPO 的关系

PPO 可以理解为在 policy gradient 的基础上增加了一层 old/current policy 的比值控制：

```text
Policy Gradient:
logprob * advantage

PPO:
ratio * advantage
其中 ratio = exp(current_logprob - old_logprob)
```

也就是说，policy gradient 解释了“为什么 advantage 能指导 logprob 更新”；PPO 进一步解决“当前策略相对采样时的旧策略不要变化太猛”。

### 4.4 源码阅读检查点

读 LLM/RL 训练代码时，可以检查：

1. 使用的是 `logprob * advantage`，还是 PPO 的 `ratio * advantage`。
2. advantage 是否 `detach`，避免把 policy loss 的梯度传回 reward/value 计算路径。
3. loss 是否只在 response token 上计算。
4. 最终是最大化 objective，还是取负号后最小化 loss。

这些点确认清楚后，策略梯度和 PPO loss 的代码会更容易连接起来。
