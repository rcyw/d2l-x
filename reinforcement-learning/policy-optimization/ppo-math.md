# PPO 数学基础

目标：从基础开始理解 PPO 及其在 LLM RL/RLHF 中常见的数学对象，包括 policy、reward、return、advantage、logprob、importance ratio、clipped objective、KL，以及 GRPO 为什么可以不显式训练 critic。

本文不预设读者已经掌握强化学习。我们会先建立直觉，再写公式；复杂公式会把推导过程和结论分开。

## 0. 前置阅读

如果希望先补齐数学地基，可以按下面顺序阅读 `math/formula-expansions/` 中的基础文档：

1. [公式阅读方法](../../math/formula-expansions/reading-formulas.md)：先学会拆符号、下标、求和、期望和张量形态。
2. [概率分布与期望](../../math/formula-expansions/probability-and-expectation.md)：理解概率分布、采样、期望和加权平均。
3. [条件概率与链式法则](../../math/formula-expansions/conditional-probability-and-chain-rule.md)：理解序列概率和 next-token prediction。
4. [Log 与 Exp](../../math/formula-expansions/log-and-exp.md)：理解 logprob、概率连乘和 log ratio。
5. [Softmax 与 Logits](../../math/formula-expansions/softmax-and-logits.md)：理解 logits 如何变成 token 概率。
6. [LogSumExp 与 LogSoftmax](../../math/formula-expansions/logsumexp-and-log-softmax.md)：理解训练中为什么常用 `log_softmax`。
7. [梯度、链式法则与优化方向](../../math/formula-expansions/gradient-basics.md)：理解导数、梯度下降、梯度上升和 loss 负号。
8. [Monte Carlo 与 Importance Sampling](../../math/formula-expansions/monte-carlo-and-importance-sampling.md)：理解用采样估计期望，以及 PPO ratio 的重要性采样来源。
9. [Advantage 与 Returns](../../math/formula-expansions/advantage-and-returns.md)：理解 reward、return、baseline 和 advantage。
10. [Policy Gradient](../../math/formula-expansions/policy-gradient.md)：理解为什么 `logprob * advantage` 可以更新策略。
11. [PPO Ratio 与 Clip](../../math/formula-expansions/ppo-ratio-and-clip.md)：理解 PPO clipped objective 的局部公式。

这篇文档会把这些基础串成一条完整 PPO/GRPO 认知路径。如果某个公式读起来卡住，可以回到对应前置文档做局部展开。

## 1. 先建立整体地图

可以把 LLM 强化学习想成“做题、批改、订正”。

| 生活化比喻 | RL 术语 | LLM RL 中的对应 |
|---|---|---|
| 学生 | policy $\pi_\theta$ | 当前待训练的大模型 |
| 做题过程 | trajectory / episode | prompt 后连续生成回答，可能包含工具调用 |
| 每一步填答案 | action $a_t$ | 生成一个 token 或一次 agent action |
| 题目状态 | state $s_t$ | prompt + 已生成上下文 |
| 批改分数 | reward $r_t$ | rule reward、reward model 分数、环境反馈 |
| 订正建议 | advantage $A_t$ | 这个动作比平均水平更好还是更差 |
| 订正幅度限制 | PPO clipping | 防止模型一次更新改得太猛 |

PPO 的核心问题是：

> 如果某次回答得分不错，我们应该提高模型生成这些 token 的概率；如果得分差，就降低这些 token 的概率。但每次更新不能离生成数据时的旧模型太远。

这句话背后对应三类数学对象：

1. **方向**：由 advantage 决定，$A_t > 0$ 鼓励，$A_t < 0$ 抑制。
2. **幅度**：由概率比值 $r_t(\theta)$ 决定，表示当前模型相对旧模型变了多少。
3. **约束**：由 clip 或 KL 控制，避免一次更新破坏模型。

## 2. 最小 RL 记号

我们先定义最常用的符号。

| 符号 | 含义 |
|---|---|
| $s_t$ | 第 $t$ 步的状态 |
| $a_t$ | 第 $t$ 步采取的动作 |
| $\pi_\theta(a_t \mid s_t)$ | 参数为 $\theta$ 的策略在状态 $s_t$ 下选择动作 $a_t$ 的概率 |
| $r_t$ | 第 $t$ 步奖励 |
| $\gamma$ | 折扣因子，范围通常是 $0 \le \gamma \le 1$ |
| $\tau$ | 一整条轨迹，$\tau=(s_0,a_0,r_0,s_1,a_1,r_1,\dots)$ |

在 LLM 里，可以粗略对应为：

$$
s_t = \text{prompt + 已生成 token } y_{<t}
$$

$$
a_t = y_t
$$

也就是第 $t$ 步的动作就是生成第 $t$ 个 token。

## 3. 训练目标：最大化期望回报

一条轨迹的折扣回报可以写成：

$$
R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_t
$$

如果只在最终答案处给一个 reward，例如答对得 $1$、答错得 $0$，那么很多中间 $r_t$ 可能都是 $0$，最后一步才有分数。公式仍然成立。

我们的目标是最大化当前策略下的期望回报：

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]
$$

这里 $\tau \sim \pi_\theta$ 表示轨迹由当前策略 $\pi_\theta$ 采样得到。

直觉上，$J(\theta)$ 是“这个学生用当前做题方式，平均能拿多少分”。训练就是调整 $\theta$，让平均分更高。

## 4. 为什么需要 policy gradient

如果我们可以直接对 $J(\theta)$ 求梯度，就能用梯度上升：

$$
\theta \leftarrow \theta + \alpha \nabla_\theta J(\theta)
$$

但麻烦在于：reward 往往来自环境或规则，可能不可导。例如数学题答对答错、代码执行通过与否、工具调用成功与否，都很难直接对模型参数求导。

Policy gradient 的技巧是：不要求 reward 对 $\theta$ 可导，只要求策略概率 $\pi_\theta(a_t \mid s_t)$ 对 $\theta$ 可导。

### 4.1 推导过程

先把期望写成对所有轨迹求和：

$$
J(\theta) =
\sum_{\tau} P_\theta(\tau) R(\tau)
$$

其中 $P_\theta(\tau)$ 是策略 $\pi_\theta$ 生成整条轨迹 $\tau$ 的概率。

对 $\theta$ 求梯度：

$$
\nabla_\theta J(\theta)
=
\sum_{\tau} \nabla_\theta P_\theta(\tau) R(\tau)
$$

使用一个常用恒等式：

$$
\nabla_\theta P_\theta(\tau)
=
P_\theta(\tau) \nabla_\theta \log P_\theta(\tau)
$$

这个恒等式来自：

$$
\nabla_\theta \log P_\theta(\tau)
=
\frac{\nabla_\theta P_\theta(\tau)}{P_\theta(\tau)}
$$

两边乘上 $P_\theta(\tau)$，就得到：

$$
\nabla_\theta P_\theta(\tau)
=
P_\theta(\tau) \nabla_\theta \log P_\theta(\tau)
$$

代回原式：

$$
\nabla_\theta J(\theta)
=
\sum_{\tau} P_\theta(\tau)
\nabla_\theta \log P_\theta(\tau)
R(\tau)
$$

这可以重新写成期望形式：

$$
\nabla_\theta J(\theta)
=
\mathbb{E}_{\tau \sim \pi_\theta}
\left[
\nabla_\theta \log P_\theta(\tau) R(\tau)
\right]
$$

如果环境转移概率不依赖模型参数，那么轨迹概率里和 $\theta$ 有关的部分主要是每一步策略概率：

$$
P_\theta(\tau)
\propto
\prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t)
$$

取对数后，乘法变成加法：

$$
\log P_\theta(\tau)
=
\text{与 }\theta\text{ 无关的项}
+
\sum_{t=0}^{T-1}
\log \pi_\theta(a_t \mid s_t)
$$

因此：

$$
\nabla_\theta \log P_\theta(\tau)
=
\sum_{t=0}^{T-1}
\nabla_\theta \log \pi_\theta(a_t \mid s_t)
$$

### 4.2 结论

Policy gradient 的基础形式是：

$$
\nabla_\theta J(\theta)
=
\mathbb{E}_{\tau \sim \pi_\theta}
\left[
\sum_{t=0}^{T-1}
\nabla_\theta \log \pi_\theta(a_t \mid s_t)
R(\tau)
\right]
$$

这说明：如果一条轨迹回报高，就提高这条轨迹里动作的 logprob；如果回报低，就降低这些动作的 logprob。

但这个公式还很粗糙，因为它把整条轨迹的总分 $R(\tau)$ 平均分给每个动作。现实中，某个 token 可能关键，另一个 token 只是普通连接词。于是我们需要更细的信号：return、value 和 advantage。

## 5. Return、Value、Advantage

### 5.1 Return：从某一步往后看还能拿多少分

从第 $t$ 步开始的 return 定义为：

$$
G_t =
\sum_{k=t}^{T-1}
\gamma^{k-t} r_k
$$

这表示“已经走到 $s_t$ 后，从现在开始到结束还能拿到的折扣总分”。

如果 $\gamma = 1$，就是后续 reward 直接相加：

$$
G_t = r_t + r_{t+1} + \cdots + r_{T-1}
$$

如果 $\gamma < 1$，越远的奖励权重越小。

### 5.2 Value：平均情况下这个状态值多少分

状态价值函数定义为：

$$
V^\pi(s_t)
=
\mathbb{E}_{\pi}[G_t \mid s_t]
$$

它表示：从状态 $s_t$ 出发，如果之后继续按策略 $\pi$ 行动，平均还能拿多少分。

生活化地说，$V^\pi(s_t)$ 是“这道题做到当前这一步，按平时水平大概还能拿几分”。

### 5.3 Advantage：这一步动作比平均水平好多少

动作价值函数：

$$
Q^\pi(s_t,a_t)
=
\mathbb{E}_{\pi}[G_t \mid s_t,a_t]
$$

Advantage 定义为：

$$
A^\pi(s_t,a_t)
=
Q^\pi(s_t,a_t) - V^\pi(s_t)
$$

它回答的问题是：

> 在状态 $s_t$ 下，选择动作 $a_t$，比这个状态下的平均表现好多少？

如果 $A_t > 0$，说明这个动作比平均更好，应该提高概率。

如果 $A_t < 0$，说明这个动作比平均更差，应该降低概率。

### 5.4 用样本估计 advantage

如果我们没有精确的 $Q^\pi$，常见近似是：

$$
\hat{A}_t = G_t - V_\phi(s_t)
$$

这里 $V_\phi$ 是 critic，也就是用参数 $\phi$ 训练出来的价值模型。

注意，advantage 不是 reward 本身。reward 是批改分数，advantage 是“这次表现相对预期好不好”。同样得 $0.8$ 分，如果题目很难且平均只能 $0.2$，advantage 可能为正；如果题目很简单且平均 $0.95$，advantage 可能为负。

## 6. Logprob 为什么重要

LLM 每一步会输出全词表 logits：

$$
z_t \in \mathbb{R}^{V}
$$

经过 softmax 得到 token 概率：

$$
\pi_\theta(y_t=i \mid x_{<t})
=
\frac{\exp(z_{t,i})}
{\sum_{j=1}^{V}\exp(z_{t,j})}
$$

实际生成的 token 是 $y_t$，训练时通常记录它的 logprob：

$$
\log \pi_\theta(y_t \mid x_{<t})
$$

为什么不直接记录概率？

因为一段文本的概率是每个 token 概率连乘：

$$
\pi_\theta(y_{1:T} \mid x)
=
\prod_{t=1}^{T}
\pi_\theta(y_t \mid x,y_{<t})
$$

很多小数连乘会非常接近 $0$，数值不稳定。取对数后：

$$
\log \pi_\theta(y_{1:T} \mid x)
=
\sum_{t=1}^{T}
\log \pi_\theta(y_t \mid x,y_{<t})
$$

乘法变加法，计算更稳定。

更重要的是，PPO 的概率比值可以用 logprob 差值计算：

$$
\frac{\pi_\theta(a_t \mid s_t)}
{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}
=
\exp
\left(
\log \pi_\theta(a_t \mid s_t)
-
\log \pi_{\theta_{\text{old}}}(a_t \mid s_t)
\right)
$$

这也是为什么 rollout 阶段要记录 old logprob。训练时模型参数已经变了，如果不保存“当时模型有多想生成这个 token”，就无法知道当前模型相对旧模型改了多少。

## 7. On-policy、Off-policy 和 Importance Ratio

PPO 通常被认为是 on-policy 方法：用当前或近似当前的 policy 生成数据，再用这些数据更新 policy。

但实践中有一个时间差：

1. rollout 时用旧参数 $\theta_{\text{old}}$ 生成数据。
2. 训练时使用新参数 $\theta$ 计算 loss。

我们希望用旧策略采样来的数据，估计新策略的目标。这就引入 importance sampling。

这里先讲最核心的一步 ratio 直觉。严格来说，如果要把“旧策略采样到的整条轨迹分布”完整改写成“新策略轨迹分布”，需要考虑整条轨迹概率之比，通常会出现多个时间步动作概率比值的乘积，并且还会受到状态访问分布变化的影响。PPO 实际使用的是每个 token/action 条件概率上的 ratio，构造一个近端更新的 surrogate objective，再配合 clipping、KL 监控和较新的 rollout 数据降低更新风险。

### 7.1 推导过程

假设我们想计算新策略分布下的期望：

$$
\mathbb{E}_{a \sim \pi_\theta}[f(a)]
=
\sum_a \pi_\theta(a) f(a)
$$

但样本实际来自旧策略 $\pi_{\theta_{\text{old}}}$。我们可以乘除同一个旧策略概率：

$$
\sum_a \pi_\theta(a) f(a)
=
\sum_a
\pi_{\theta_{\text{old}}}(a)
\frac{\pi_\theta(a)}
{\pi_{\theta_{\text{old}}}(a)}
f(a)
$$

于是：

$$
\mathbb{E}_{a \sim \pi_\theta}[f(a)]
=
\mathbb{E}_{a \sim \pi_{\theta_{\text{old}}}}
\left[
\frac{\pi_\theta(a)}
{\pi_{\theta_{\text{old}}}(a)}
f(a)
\right]
$$

### 7.2 结论

PPO 中的 importance ratio 是：

$$
r_t(\theta)
=
\frac{\pi_\theta(a_t \mid s_t)}
{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}
$$

更准确地说，这是同一个状态 $s_t$、同一个已采样动作 $a_t$ 上的单步条件概率比。它不是完整 trajectory importance weight。PPO 之所以使用这个局部 ratio，是因为完整轨迹比值容易随序列长度快速变得极端，导致方差很高；而 PPO 的目标是做小步、近端的策略改进。

使用 logprob 计算就是：

$$
r_t(\theta)
=
\exp
\left(
\log \pi_\theta(a_t \mid s_t)
-
\log \pi_{\theta_{\text{old}}}(a_t \mid s_t)
\right)
$$

直觉：

| $r_t(\theta)$ | 含义 |
|---|---|
| $r_t(\theta) = 1$ | 当前模型和旧模型一样倾向这个动作 |
| $r_t(\theta) > 1$ | 当前模型更倾向这个动作 |
| $r_t(\theta) < 1$ | 当前模型更不倾向这个动作 |

如果 $A_t > 0$，我们希望 $r_t(\theta)$ 变大一点，因为这个动作值得鼓励。

如果 $A_t < 0$，我们希望 $r_t(\theta)$ 变小一点，因为这个动作应该被抑制。

问题是：如果 $r_t(\theta)$ 一次变得太大或太小，模型可能崩。PPO 的 clipping 就是为了解决这个问题。

## 8. PPO 的 unclipped objective

最朴素的 surrogate objective 是：

$$
L^{\text{PG}}(\theta)
=
\mathbb{E}_t
\left[
r_t(\theta) \hat{A}_t
\right]
$$

其中：

$$
r_t(\theta)
=
\frac{\pi_\theta(a_t \mid s_t)}
{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}
$$

如果我们最大化 $L^{\text{PG}}(\theta)$：

| 情况 | 最大化时会发生什么 |
|---|---|
| $\hat{A}_t > 0$ | 增大 $r_t(\theta)$，提高好动作概率 |
| $\hat{A}_t < 0$ | 减小 $r_t(\theta)$，降低坏动作概率 |

这个目标方向是对的，但没有刹车。就像学生订正时把一处经验无限放大，下次遇到类似题可能完全过拟合。

## 9. PPO Clipped Objective

PPO 引入 clipped objective：

$$
L^{\text{CLIP}}(\theta)
=
\mathbb{E}_t
\left[
\min
\left(
r_t(\theta)\hat{A}_t,
\operatorname{clip}
\left(
r_t(\theta),
1-\epsilon,
1+\epsilon
\right)
\hat{A}_t
\right)
\right]
$$

这里 $\epsilon$ 是裁剪范围，例如 $\epsilon=0.2$ 表示 ratio 通常被限制在 $[0.8,1.2]$ 的有效收益范围内。

### 9.1 分情况理解

先定义：

$$
\bar{r}_t(\theta)
=
\operatorname{clip}
\left(
r_t(\theta),
1-\epsilon,
1+\epsilon
\right)
$$

也就是：

$$
\bar{r}_t(\theta)
=
\begin{cases}
1-\epsilon, & r_t(\theta) < 1-\epsilon \\
r_t(\theta), & 1-\epsilon \le r_t(\theta) \le 1+\epsilon \\
1+\epsilon, & r_t(\theta) > 1+\epsilon
\end{cases}
$$

#### 当 $\hat{A}_t > 0$

动作是好的，我们希望提高它的概率，也就是增大 $r_t(\theta)$。

如果 $r_t(\theta) > 1+\epsilon$，说明已经提高太多。此时：

$$
\bar{r}_t(\theta) = 1+\epsilon
$$

因为 $\hat{A}_t > 0$，有：

$$
(1+\epsilon)\hat{A}_t
<
r_t(\theta)\hat{A}_t
$$

`min` 会选择较小的 clipped 项：

$$
\min
\left(
r_t(\theta)\hat{A}_t,
\bar{r}_t(\theta)\hat{A}_t
\right)
=
(1+\epsilon)\hat{A}_t
$$

结论：好动作可以被鼓励，但超过上限后，继续提高概率不会带来更多目标收益。

#### 当 $\hat{A}_t < 0$

动作是坏的，我们希望降低它的概率，也就是减小 $r_t(\theta)$。

如果 $r_t(\theta) < 1-\epsilon$，说明已经降低太多。此时：

$$
\bar{r}_t(\theta) = 1-\epsilon
$$

因为 $\hat{A}_t < 0$，乘以负数会改变大小关系：

$$
(1-\epsilon)\hat{A}_t
<
r_t(\theta)\hat{A}_t
$$

`min` 会选择更小的 clipped 项：

$$
\min
\left(
r_t(\theta)\hat{A}_t,
\bar{r}_t(\theta)\hat{A}_t
\right)
=
(1-\epsilon)\hat{A}_t
$$

结论：坏动作可以被抑制，但超过下限后，继续降低概率不会带来更多目标收益。

### 9.2 结论

PPO clipping 的本质是：

> 允许模型朝 advantage 指示的方向更新，但不给“过度更新”额外奖励。

这不是硬性保证 KL 一定小，而是一种简单有效的近端约束近似。实际训练里常常还会监控 KL、clip fraction、entropy 等指标。

## 10. Loss 符号：为什么代码里常常是负号

上面写的是要最大化的 objective：

$$
L^{\text{CLIP}}(\theta)
$$

但深度学习框架通常执行梯度下降，最小化 loss。因此代码里常写成：

$$
\mathcal{L}_{\text{actor}}(\theta)
=
-
L^{\text{CLIP}}(\theta)
$$

如果再加 KL penalty，可能是：

$$
\mathcal{L}_{\text{actor}}(\theta)
=
-
\mathbb{E}_t
\left[
\min
\left(
r_t(\theta)\hat{A}_t,
\operatorname{clip}
\left(
r_t(\theta),
1-\epsilon,
1+\epsilon
\right)
\hat{A}_t
\right)
\right]
+
\beta \, \mathbb{E}_t
\left[
D_{\mathrm{KL}}
\left(
\pi_\theta(\cdot \mid s_t)
\Vert
\pi_{\text{ref}}(\cdot \mid s_t)
\right)
\right]
$$

这里 $\beta$ 控制 KL 惩罚强度，$\pi_{\text{ref}}$ 通常是参考模型，例如 SFT 模型。

## 11. KL 是什么，为什么 RLHF 常用它

KL divergence 衡量两个分布的差异：

$$
D_{\mathrm{KL}}(P \Vert Q)
=
\sum_x P(x)
\log
\frac{P(x)}{Q(x)}
$$

在 RLHF 中，经常希望训练后的 policy 不要离参考模型太远：

$$
D_{\mathrm{KL}}
\left(
\pi_\theta(\cdot \mid s_t)
\Vert
\pi_{\text{ref}}(\cdot \mid s_t)
\right)
$$

生活化地说，reward 会鼓励模型“为了拿分改变行为”，KL 则提醒模型“不要为了拿分把基础语言能力和安全边界改坏”。

### 11.1 token 级近似

LLM 中有时会对实际生成 token 使用近似 KL 项，例如比较当前策略和 ref 策略在生成 token 上的 logprob：

$$
\log \pi_\theta(a_t \mid s_t)
-
\log \pi_{\text{ref}}(a_t \mid s_t)
$$

严格的全分布 KL 需要对整个词表求和，而采样 token 上的估计更便宜。不同框架可能使用不同的 KL 估计形式，阅读代码时要确认具体实现，不要只凭变量名判断。

## 12. Entropy 和 Temperature

Entropy 衡量策略分布的随机性：

$$
H(\pi_\theta(\cdot \mid s_t))
=
-
\sum_a
\pi_\theta(a \mid s_t)
\log \pi_\theta(a \mid s_t)
$$

entropy 越高，说明选择更分散；entropy 越低，说明模型更确定。

Temperature 会改变采样分布。给定 logits $z_i$，温度采样通常是：

$$
p_i
=
\frac{\exp(z_i / T)}
{\sum_j \exp(z_j / T)}
$$

| 温度 $T$ | 影响 |
|---|---|
| $T < 1$ | 分布更尖锐，更保守 |
| $T = 1$ | 原始 softmax |
| $T > 1$ | 分布更平，更随机 |

注意：temperature 影响 rollout 采样数据分布，也会影响 logprob 的解释。训练代码里通常需要确保 rollout、logprob 重算、loss 中的 temperature 处理方式一致。

## 13. PPO 在 LLM 中的 token 级写法

对 LLM 来说，一条 response 有多个 token。通常只对模型生成部分计算 actor loss，prompt 部分不训练。

设 `loss_mask` 为：

$$
m_t =
\begin{cases}
1, & \text{第 } t \text{ 个 token 属于需要训练的生成部分} \\
0, & \text{第 } t \text{ 个 token 属于 prompt 或不参与训练}
\end{cases}
$$

token 级 PPO objective 可以写成：

$$
L^{\text{CLIP}}(\theta)
=
\frac{
\sum_t
m_t
\min
\left(
r_t(\theta)\hat{A}_t,
\operatorname{clip}
\left(
r_t(\theta),
1-\epsilon,
1+\epsilon
\right)
\hat{A}_t
\right)
}{
\sum_t m_t
}
$$

这个式子表示：只在 `loss_mask=1` 的 token 上平均。

如果一个 response 只有最终 reward，有些实现会把同一个 episode-level advantage 分配给所有生成 token；也有实现会按 turn、token 或其他规则分配。阅读框架代码时要看清楚 advantage 的 shape 和广播方式。

## 14. 从 PPO 到 GRPO

PPO 常见形式依赖 critic 估计 $V_\phi(s_t)$：

$$
\hat{A}_t = G_t - V_\phi(s_t)
$$

GRPO 的一个核心动机是：在 LLM 任务中，可以对同一个 prompt 采样一组回答，用组内相对分数来估计 advantage，从而减少或去掉显式 critic。

假设同一个 prompt 采样 $K$ 个回答，得到 reward：

$$
R_1, R_2, \dots, R_K
$$

组内均值：

$$
\mu_R =
\frac{1}{K}
\sum_{i=1}^{K} R_i
$$

组内标准差：

$$
\sigma_R =
\sqrt{
\frac{1}{K}
\sum_{i=1}^{K}
(R_i-\mu_R)^2
}
$$

GRPO 常见的组内 advantage 估计可以写成：

$$
\hat{A}_i =
\frac{R_i - \mu_R}
{\sigma_R + \varepsilon}
$$

其中 $\varepsilon$ 是一个很小的正数，用于避免 $\sigma_R=0$ 时除零。

### 14.1 直觉

同一道题让模型做 $K$ 次：

| 回答 | reward | 相对表现 |
|---|---:|---|
| 第 1 个回答 | $0.9$ | 高于组内平均，advantage 为正 |
| 第 2 个回答 | $0.2$ | 低于组内平均，advantage 为负 |
| 第 3 个回答 | $0.6$ | 接近平均，advantage 接近 $0$ |

这像是同一个学生对同一类题做了多种解法，老师不只看绝对分，还看“哪种解法相对更值得保留”。

### 14.2 GRPO 和 PPO 的关系

GRPO 仍然可以使用 PPO 风格的 ratio 和 clipping：

$$
L^{\text{GRPO}}(\theta)
=
\mathbb{E}_{i,t}
\left[
\min
\left(
r_{i,t}(\theta)\hat{A}_i,
\operatorname{clip}
\left(
r_{i,t}(\theta),
1-\epsilon,
1+\epsilon
\right)
\hat{A}_i
\right)
\right]
$$

区别主要在 advantage 的来源：

| 方法 | advantage 来源 |
|---|---|
| PPO + critic | $\hat{A}_t = G_t - V_\phi(s_t)$ |
| GRPO | 同 prompt 多个样本的组内归一化 reward |

因此，GRPO 不是“不需要 advantage”，而是用组内相对 reward 构造 advantage。

## 15. 常见变量和代码字段映射

不同框架命名不同，但常见映射如下。

| 数学符号 | 常见字段 | 含义 |
|---|---|---|
| $a_t$ | `input_ids[t]` 中的生成 token | 实际训练的动作 |
| $m_t$ | `loss_mask[t]` | 是否参与 actor loss |
| $\log \pi_{\theta_{\text{old}}}(a_t \mid s_t)$ | `old_logp` / rollout `logprobs` | 生成数据时的策略 logprob |
| $\log \pi_\theta(a_t \mid s_t)$ | actor recompute `logprobs` | 当前训练策略 logprob |
| $\log \pi_{\text{ref}}(a_t \mid s_t)$ | `ref_logp` | 参考模型 logprob |
| $\hat{A}_t$ | `advantages` | 鼓励或抑制该 token 的信号 |
| $r_t(\theta)$ | `ratio` | 当前策略和基准策略的概率比 |
| $\epsilon$ | `eps_clip` | PPO clip 范围 |
| $\beta$ | `kl_ctl` / KL coefficient | KL 惩罚系数 |

需要特别注意：有些实现中 PPO ratio 的分母不一定直接是 rollout `old_logp`，也可能是某种 proximal policy logprob。变量名不同，含义可能不同，阅读代码时要确认公式里的分母到底是谁。

## 16. 常见误区与更正

### 16.1 误区：reward 就是 advantage

错误。reward 是环境或规则给出的分数；advantage 是相对基线后的训练信号。

正确理解：

$$
\hat{A}_t = G_t - V_\phi(s_t)
$$

或者在 GRPO 中：

$$
\hat{A}_i =
\frac{R_i-\mu_R}
{\sigma_R+\varepsilon}
$$

### 16.2 误区：PPO clipping 会严格限制模型 KL

错误。PPO clipping 限制的是 sampled action 上的 ratio 收益，不是严格约束全分布 KL。

正确理解：clipping 是一种近端更新的实用近似。实际训练仍需要监控 KL。

### 16.3 误区：只要回答得分高，所有 token 都应该无条件提高概率

不完全正确。训练通常只作用在 `loss_mask=1` 的生成 token 上，并且提高幅度会受 ratio、clip、KL、advantage normalization 等约束。

### 16.4 误区：GRPO 没有 critic，所以没有 baseline

不准确。GRPO 可以不训练显式 critic，但组内均值 $\mu_R$ 本身就扮演了一种 baseline。

### 16.5 误区：logprob 越大越好

不总是。logprob 只是模型对某个 token 的倾向程度。训练时是否提高它，要看 advantage。如果一个 token 对应负 advantage，当前模型越倾向它，反而越需要被纠正。

## 17. 一条从基础到 PPO 的认知路径

可以按这个顺序复习：

1. 策略 $\pi_\theta(a \mid s)$ 是“在当前状态下选择动作的概率”。
2. 强化学习目标 $J(\theta)$ 是最大化平均回报。
3. Policy gradient 用 $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ 绕过 reward 不可导的问题。
4. Return $G_t$ 表示从当前步往后的总收益。
5. Value $V(s_t)$ 表示当前状态的平均预期收益。
6. Advantage $A_t$ 表示当前动作相对平均水平好不好。
7. rollout 记录 old logprob，训练时重算 current logprob。
8. importance ratio $r_t(\theta)$ 表示当前模型相对旧模型变化了多少。
9. PPO clipping 限制过度变化带来的收益。
10. KL 约束模型不要远离参考策略。
11. GRPO 用同 prompt 的多样本组内比较来估计 advantage。

## 18. 最后用一句话串起来

PPO/GRPO 的核心不是简单地“高 reward 就更新模型”，而是：

```text
先看这次生成比预期好还是差，
再看当前模型相对生成时的模型已经改了多少，
最后只允许模型在受控范围内提高好动作概率、降低坏动作概率。
```

对应数学上就是：

$$
\text{direction} = \hat{A}_t
$$

$$
\text{change size} = r_t(\theta)
=
\exp
\left(
\log \pi_\theta(a_t \mid s_t)
-
\log \pi_{\theta_{\text{old}}}(a_t \mid s_t)
\right)
$$

$$
\text{control} =
\operatorname{clip}
\left(
r_t(\theta),
1-\epsilon,
1+\epsilon
\right)
$$

理解这三个对象，就抓住了 PPO 数学的主干。
