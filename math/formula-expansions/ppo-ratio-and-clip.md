# PPO Ratio 与 Clip

目标：理解 PPO 里的概率比值、advantage 和 clip 如何一起限制策略更新幅度，以及为什么代码里经常用 logprob 差值再 `exp` 得到 ratio。

PPO 要解决的实际问题是：数据通常是旧策略采样出来的，但训练时参数已经更新成当前策略。也就是说，我们手上的 token 是 $\pi_{\mathrm{old}}$ 生成的，而我们想更新的是 $\pi_\theta$。PPO ratio 就是在同一个上下文、同一个 token 上比较“当前策略”和“旧策略”的概率变化。

这篇文档主要推导三件事：

1. 为什么 ratio 可以用 logprob 差值再 `exp` 得到。
2. advantage 如何决定应该提高还是降低某个 token 的概率。
3. clip 如何避免当前策略相对旧策略变化太猛。

## 1. Ratio 衡量什么

学习时可以这样理解：ratio 是在问“当前策略比旧策略更想生成这个 token 多少倍”。它不是概率，而是两个概率之间的倍数。

在 LLM/RL 训练里，可以把一次训练样本想成：

```text
old policy 生成 response
-> 记录每个 response token 的 old_logprob
-> 训练时 current policy 重新计算同一批 token 的 current_logprob
-> 用 current / old 得到 ratio
```

注意这里比较的是“同一个 token 在两个策略下的概率”，不是拿两个不同 token 做比较。

### 1.1 常见公式

PPO 里常见的 ratio 写作：

$$
\rho_t
=
\frac{\pi_\theta(y_t \mid s_t)}
{\pi_{\mathrm{old}}(y_t \mid s_t)}
$$

在 LLM 训练里，$s_t$ 可以理解为当前位置之前的上下文，$y_t$ 是实际采样或训练到的 token。

这里的 $\pi_\theta(y_t \mid s_t)$ 和 $\pi_{\mathrm{old}}(y_t \mid s_t)$ 都是普通概率值，范围在 $[0,1]$。但它们的比值 $\rho_t$ 不是概率，可以大于 $1$。

### 1.2 符号含义

| 符号 | 含义 |
|---|---|
| $\pi_\theta$ | 当前正在训练的策略，也可以理解为 current actor |
| $\pi_{\mathrm{old}}$ | 采样时使用的旧策略，也可能叫 old、proximal 或 rollout policy |
| $y_t$ | 当前 token |
| $s_t$ | 当前 token 之前的状态或上下文 |
| $\rho_t$ | 当前策略相对旧策略的概率倍数 |

如果 $\rho_t = 1$，说明当前策略和旧策略给这个 token 的概率一样。如果 $\rho_t = 1.2$，说明当前策略给这个 token 的概率是旧策略的 $1.2$ 倍。

### 1.3 logprob 写法

实际代码里通常拿到的是 logprob，而不是概率本身：

$$
\log \pi_\theta(y_t \mid s_t),\quad
\log \pi_{\mathrm{old}}(y_t \mid s_t)
$$

所以 ratio 经常写成：

$$
\rho_t
=
\exp(
\log \pi_\theta(y_t \mid s_t)
-
\log \pi_{\mathrm{old}}(y_t \mid s_t)
)
$$

这和直接做概率比值是一样的：

$$
\exp(\log a - \log b)
=
\frac{a}{b}
$$

更细地展开就是：

$$
\log a - \log b
=
\log \frac{a}{b}
$$

所以：

$$
\exp(\log a - \log b)
=
\exp\left(\log \frac{a}{b}\right)
=
\frac{a}{b}
$$

这也是为什么训练代码通常不会先把 logprob 变回概率再相除，而是直接在 log 空间里相减，最后用 `exp` 得到 ratio。

### 1.4 数值例子

假设：

$$
p_{\mathrm{current}} = 0.72,\quad
p_{\mathrm{old}} = 0.60
$$

那么：

$$
\rho_t
=
\frac{0.72}{0.60}
=
1.2
$$

也可以从 logprob 差值还原：

$$
\log 0.72 - \log 0.60
\approx
0.182
$$

$$
\exp(0.182) \approx 1.2
$$

这里的 $1.2$ 是倍数，不是概率。

## 2. Advantage 决定更新方向

学习时可以这样理解：ratio 只告诉我们“概率变了多少”，advantage 告诉我们“这个 token 的结果比预期好还是差”。PPO 更新需要同时看这两件事。

### 2.1 Advantage 的含义

Advantage 可以理解为“这次结果比基准预期好多少”。一个常见直觉写法是：

$$
A_t
\approx
\text{return}_t - \text{baseline}_t
$$

其中 `return` 表示从这个位置往后得到的回报，`baseline` 可以理解为模型原本预期的平均水平。在 LLM RL 里，reward 可能来自 reward model、规则打分或人工偏好；实现里还经常会对 advantage 做归一化。

| 情况 | 直觉 | 更新倾向 |
|---|---|---|
| $A_t > 0$ | 这个 token 的结果比预期好 | 倾向于提高它的概率 |
| $A_t < 0$ | 这个 token 的结果比预期差 | 倾向于降低它的概率 |
| $A_t = 0$ | 和预期差不多 | 不需要明显推动 |

如果只看未裁剪目标，PPO 的一项可以写作：

$$
\rho_t A_t
$$

当 $A_t > 0$ 时，增大 $\rho_t$ 会让目标变大；当 $A_t < 0$ 时，减小 $\rho_t$ 会让目标变大。也就是说，advantage 的正负决定了 ratio 应该往哪个方向动。

### 2.2 数值例子

如果 $A_t = 2$ 且 $\rho_t = 1.2$：

$$
\rho_t A_t = 1.2 \times 2 = 2.4
$$

这表示“这个 token 表现不错，并且当前策略已经更偏向它”。

如果 $A_t = -2$ 且 $\rho_t = 0.8$：

$$
\rho_t A_t = 0.8 \times (-2) = -1.6
$$

因为优化时会最大化目标，降低坏 token 的概率通常会比继续提高它更合理。

## 3. Clip 如何限制更新幅度

学习时可以这样理解：PPO 不是只说“好 token 多生成、坏 token 少生成”，还会说“可以调整，但一次不要改太猛”。clip 就是给 ratio 加护栏。

### 3.1 Clip 区间

如果 clip 参数是 $\epsilon = 0.2$，PPO 会把 ratio 限制在：

$$
[1-\epsilon, 1+\epsilon]
=
[0.8, 1.2]
$$

更准确地说，PPO 不是强行保证真实 ratio 一定落在这个区间里，而是在计算 objective 时使用 clipped ratio。这样即使当前策略已经把某个 token 的概率改得很多，目标函数也不会继续奖励这种过大的变化。

### 3.2 Clipped objective

PPO clipped objective 的常见形式是：

$$
L_t^{\mathrm{clip}}
=
\min
\left(
\rho_t A_t,
\mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A_t
\right)
$$

这个目标通常被最大化。很多深度学习代码会把它取负号，变成需要最小化的 loss。

这里的 `min` 可以理解为“取更保守的那个收益”。如果未裁剪项因为 ratio 变化太大而显得更有利，PPO 会用裁剪后的项挡住它，避免一次更新把策略推得太远。

### 3.3 正 advantage 的情况

当 $A_t > 0$ 时，模型会倾向于提高这个 token 的概率，也就是让 $\rho_t$ 变大。但如果 $\rho_t$ 超过 $1+\epsilon$，clip 后的项不会继续变大。

例如 $A_t = 2$，$\epsilon = 0.2$：

| ratio | clipped ratio | unclipped | clipped objective |
|---:|---:|---:|---:|
| 1.0 | 1.0 | 2.0 | 2.0 |
| 1.2 | 1.2 | 2.4 | 2.4 |
| 1.5 | 1.2 | 3.0 | 2.4 |

当 ratio 从 $1.2$ 继续涨到 $1.5$ 时，目标不再给更多收益，避免策略一步改得太大。

### 3.4 负 advantage 的情况

当 $A_t < 0$ 时，模型会倾向于降低这个 token 的概率，也就是让 $\rho_t$ 变小。但如果 $\rho_t$ 低于 $1-\epsilon$，clip 会让目标变得更保守，避免模型过度打压这个 token。

例如 $A_t = -2$，$\epsilon = 0.2$：

| ratio | clipped ratio | unclipped | clipped objective |
|---:|---:|---:|---:|
| 1.0 | 1.0 | -2.0 | -2.0 |
| 0.8 | 0.8 | -1.6 | -1.6 |
| 0.5 | 0.8 | -1.0 | -1.6 |

注意这里取的是 `min`。当 ratio 太低时，PPO 使用更保守的 clipped objective，使继续降低概率不再带来额外好处。

## 4. 在 LLM/RL 里的代码形态

学习时可以这样理解：PPO ratio 和 clip 是训练时的“步幅控制器”。reward/advantage 指方向，ratio 衡量策略变了多少，clip 限制这一步不要走太远。

### 4.1 常见代码

代码里经常会写成：

```python
log_ratio = current_logprob - old_logprob
ratio = torch.exp(log_ratio)
clipped_ratio = torch.clamp(ratio, 1 - eps, 1 + eps)

unclipped = ratio * advantage
clipped = clipped_ratio * advantage
objective = torch.minimum(unclipped, clipped)
loss = -objective.mean()
```

这里的 `torch.exp` 负责把 log 空间里的差值还原成普通空间里的概率倍数。`torch.clamp` 负责限制 ratio 的范围。最后的负号是因为优化器通常最小化 loss，而 PPO objective 本身是要最大化的。

### 4.2 序列和 mask 形态

在 LLM 里，`current_logprob`、`old_logprob`、`advantage` 通常都是 token 级张量：

```text
[batch, seq]
```

因此 PPO objective 也会先得到每个 token 的值，再用 response mask 排除 prompt 和 padding：

```python
log_ratio = current_logprob - old_logprob
ratio = torch.exp(log_ratio)
clipped_ratio = torch.clamp(ratio, 1 - eps, 1 + eps)

unclipped = ratio * advantage
clipped = clipped_ratio * advantage
objective = torch.minimum(unclipped, clipped)

loss = -(objective * loss_mask).sum() / loss_mask.sum().clamp_min(1)
```

读源码时要重点确认三件事：

1. `old_logprob` 是不是 rollout/采样时保存下来的。
2. `current_logprob` 是否是当前 actor 对同一批 token 重新计算的。
3. `loss_mask` 是否只保留 response token，并排除 padding。

### 4.3 和前面公式的关系

这篇文档用到了几个前置公式：

| 公式 | 在 PPO 里的作用 |
|---|---|
| $\exp(\log a - \log b) = a / b$ | 从 logprob 差值得到 ratio |
| $-\log p$ | 语言模型训练里常见的 token loss |
| KL penalty | 和 clip 一起限制策略不要偏离太远 |

所以 PPO clipped objective 可以理解为：在 reward 指引下更新策略，但用 ratio clip 和 KL 等机制控制更新不要过猛。
