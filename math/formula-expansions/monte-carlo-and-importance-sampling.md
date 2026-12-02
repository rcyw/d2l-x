# Monte Carlo 与 Importance Sampling

目标：理解如何用采样估计期望，以及当样本来自旧分布时，为什么可以用 importance ratio 修正估计。这是理解 policy gradient、PPO ratio 和 off-policy 程度的基础。

学习时可以这样理解：Monte Carlo 是“抽样做平均”，importance sampling 是“样本不是从目标分布抽来的，于是给每个样本补一个权重”。

## 1. 从期望开始

离散随机变量 $X$ 的期望是：

$$
\mathbb{E}_{x \sim P}[f(x)]
=
\sum_x P(x) f(x)
$$

这里：

| 符号 | 含义 |
|---|---|
| $P(x)$ | 事件 $x$ 出现的概率 |
| $f(x)$ | 事件 $x$ 对应的数值，例如 reward 或 loss |
| $\mathbb{E}_{x\sim P}[f(x)]$ | 按分布 $P$ 对 $f(x)$ 做加权平均 |

如果所有事件都能枚举，直接求和就可以。但在 RL 和 LLM 里，可能的回答序列极多，无法枚举所有轨迹。

于是我们用采样估计期望。

## 2. Monte Carlo 估计

如果我们能从分布 $P$ 中采样：

$$
x_1,x_2,\dots,x_N \sim P
$$

那么期望可以用样本平均估计：

$$
\mathbb{E}_{x \sim P}[f(x)]
\approx
\frac{1}{N}
\sum_{i=1}^{N}
f(x_i)
$$

这就是 Monte Carlo 估计。

生活化例子：想知道一个城市餐厅的平均评分，不可能吃遍所有餐厅，于是随机抽一些餐厅，取平均评分。抽样越多，估计通常越稳定。

## 3. 数值例子

假设一个模型回答同一道题有三种可能：

| 回答 $x$ | 概率 $P(x)$ | reward $f(x)$ |
|---|---:|---:|
| A | $0.5$ | $1.0$ |
| B | $0.3$ | $0.4$ |
| C | $0.2$ | $0.0$ |

真实期望 reward 是：

$$
\mathbb{E}_{x\sim P}[f(x)]
=
0.5 \times 1.0
+
0.3 \times 0.4
+
0.2 \times 0.0
=
0.62
$$

如果我们按 $P$ 抽到 $5$ 个样本：

```text
A, B, A, C, A
```

Monte Carlo 估计为：

$$
\frac{1}{5}
(1.0+0.4+1.0+0.0+1.0)
=
0.68
$$

它不一定等于真实值 $0.62$，但随着样本数增大，通常会更接近真实期望。

## 4. 为什么 RL 依赖 Monte Carlo

强化学习的目标常写成：

$$
J(\theta)
=
\mathbb{E}_{\tau\sim \pi_\theta}[R(\tau)]
$$

这里 $\tau$ 是一整条轨迹，$R(\tau)$ 是这条轨迹的回报。

轨迹空间通常巨大，无法直接枚举：

$$
\sum_\tau P_\theta(\tau)R(\tau)
$$

所以实际训练会让当前策略生成一批样本轨迹：

$$
\tau_1,\tau_2,\dots,\tau_N \sim \pi_\theta
$$

再用样本平均估计：

$$
J(\theta)
\approx
\frac{1}{N}
\sum_{i=1}^{N}
R(\tau_i)
$$

LLM RL 中的 rollout，本质上就是采样轨迹；reward model 或规则打分后，就可以用这些样本估计训练目标。

## 5. 当样本来自另一个分布

Monte Carlo 估计最自然的前提是：样本来自目标分布 $P$。

但 PPO 中常见情况是：

1. rollout 时用旧策略 $\pi_{\mathrm{old}}$ 采样。
2. 训练时想评估或优化当前策略 $\pi_\theta$。

也就是说，样本来自旧分布 $Q$，但我们关心目标分布 $P$。

如果直接把旧分布样本当成新分布样本，估计会有偏差。importance sampling 的作用就是修正这个差异。

## 6. Importance Sampling 推导

目标期望是：

$$
\mathbb{E}_{x\sim P}[f(x)]
=
\sum_x P(x)f(x)
$$

假设样本来自另一个分布 $Q$，并且只要 $P(x)>0$，就有 $Q(x)>0$。这个条件很重要：如果目标分布可能采到某事件，但采样分布永远采不到它，就无法靠重加权恢复。

在求和式里乘除同一个 $Q(x)$：

$$
\sum_x P(x)f(x)
=
\sum_x Q(x)
\frac{P(x)}{Q(x)}
f(x)
$$

于是：

$$
\mathbb{E}_{x\sim P}[f(x)]
=
\mathbb{E}_{x\sim Q}
\left[
\frac{P(x)}{Q(x)}
f(x)
\right]
$$

其中：

$$
w(x)
=
\frac{P(x)}{Q(x)}
$$

叫 importance weight，也叫 importance ratio。

## 7. 结论：用带权平均修正分布差异

如果样本来自 $Q$：

$$
x_1,x_2,\dots,x_N \sim Q
$$

那么目标分布 $P$ 下的期望可以估计为：

$$
\mathbb{E}_{x\sim P}[f(x)]
\approx
\frac{1}{N}
\sum_{i=1}^{N}
\frac{P(x_i)}{Q(x_i)}
f(x_i)
$$

直觉：

| 情况 | 权重 $\frac{P(x)}{Q(x)}$ | 含义 |
|---|---:|---|
| $P(x)>Q(x)$ | 大于 $1$ | 目标分布比采样分布更重视这个样本，需要放大 |
| $P(x)=Q(x)$ | 等于 $1$ | 两个分布一致，不需要修正 |
| $P(x)<Q(x)$ | 小于 $1$ | 采样分布过多采到了这个样本，需要缩小 |

## 8. 和 PPO ratio 的关系

PPO 里，样本 token 是旧策略生成的：

$$
a_t \sim \pi_{\mathrm{old}}(\cdot \mid s_t)
$$

训练时想更新当前策略 $\pi_\theta$，所以使用 ratio：

$$
\rho_t(\theta)
=
\frac{
\pi_\theta(a_t \mid s_t)
}{
\pi_{\mathrm{old}}(a_t \mid s_t)
}
$$

这正是 importance ratio：

| Importance Sampling | PPO |
|---|---|
| 目标分布 $P(x)$ | 当前策略 $\pi_\theta(a_t\mid s_t)$ |
| 采样分布 $Q(x)$ | 旧策略 $\pi_{\mathrm{old}}(a_t\mid s_t)$ |
| 样本 $x$ | rollout 生成的动作/token $a_t$ |
| 权重 $\frac{P(x)}{Q(x)}$ | PPO ratio $\rho_t(\theta)$ |

需要稍微严谨一点：上表对应的是“在同一个状态 $s_t$ 下，同一个动作/token $a_t$ 的条件概率比”。如果要对整条轨迹做完整 importance sampling，权重会涉及整条轨迹概率之比，通常会包含多个时间步 ratio 的乘积，还会受到新旧策略访问到的状态分布差异影响。PPO 使用 per-token/per-action ratio 构造 surrogate objective，是一种适合近端小步更新的实用近似，而不是对任意旧数据的无偏万能修正。

因为训练里通常拿到 logprob，所以 ratio 会写成：

$$
\rho_t(\theta)
=
\exp
\left(
\log \pi_\theta(a_t \mid s_t)
-
\log \pi_{\mathrm{old}}(a_t \mid s_t)
\right)
$$

这个值不是概率，而是概率倍数。它可以大于 $1$。

## 9. 为什么 ratio 不能太极端

Importance sampling 虽然数学上正确，但如果 $P(x)/Q(x)$ 非常大，估计方差会很高。

生活化地说：如果你只采访了很少数人，却给其中某个人特别大的权重，那么平均结果会被这个人严重左右。

PPO clipping 就是在这个背景下出现的。它不让 ratio 带来的目标收益无限放大：

$$
\operatorname{clip}
\left(
\rho_t(\theta),
1-\epsilon,
1+\epsilon
\right)
$$

所以 PPO 可以理解成：使用 importance ratio 修正新旧策略差异，但用 clip 控制修正幅度，不让训练被极端 ratio 主导。

更完整地说，clip 控制的是 surrogate objective 中单步 ratio 对目标的影响；它不能消除所有 off-policy 偏差，也不能保证完整轨迹分布已经被精确修正。因此 PPO 实践中仍然强调使用较新的 rollout、限制 staleness，并监控 KL、clip fraction 等指标。

## 10. 常见误区

### 10.1 误区：Monte Carlo 估计一定等于真实期望

错误。Monte Carlo 是采样估计，有随机误差。样本越多通常越稳定，但单次估计不保证等于真实值。

### 10.2 误区：importance ratio 是概率

错误。ratio 是两个概率的比值，是倍数，不是概率。它可以大于 $1$。

### 10.3 误区：只要有 importance sampling，就可以随便用很旧的数据

不准确。理论上可以重加权，但新旧分布差太远时，ratio 会非常不稳定。PPO 的 on-policy 倾向、staleness 控制、KL 和 clip 都是在降低这个风险。

### 10.4 误区：PPO clip 会改变采样分布

错误。clip 作用在训练 objective 中，不会改变已经采样出来的数据分布。它只是限制 ratio 对 loss 的影响。

## 11. 和后续文档的连接

读完这篇后，可以继续读：

1. [Policy Gradient](policy-gradient.md)：理解为什么采样出来的动作可以用 `logprob * advantage` 更新。
2. [PPO Ratio 与 Clip](ppo-ratio-and-clip.md)：理解 importance ratio 如何进入 PPO clipped objective。
3. [PPO 数学基础](../../reinforcement-learning/policy-optimization/ppo-math.md)：把 Monte Carlo、policy gradient、advantage、ratio 和 KL 串成完整 PPO/GRPO 路径。
