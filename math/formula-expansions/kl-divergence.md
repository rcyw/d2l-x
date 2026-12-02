# KL 散度与 KL 惩罚

目标：理解 KL 散度如何衡量两个概率分布的差异，以及 RLHF、PPO、GRPO 中常见的 KL penalty 为什么能限制策略偏移。

## 1. KL 散度衡量什么

学习时可以这样理解：KL 散度是在问“如果真实习惯是分布 $P$，但我用分布 $Q$ 来描述它，会多付出多少代价”。在模型训练里，它常用来衡量一个新策略和参考策略有多不一样。

如果对“概率分布”或“期望展开成求和”还不熟悉，可以先读：[概率分布与期望](probability-and-expectation.md)。

### 1.1 KL 的定义式

离散分布上的 KL 散度通常定义为：

$$
D_{\mathrm{KL}}(P \parallel Q)
=
\sum_i P(i) \log \frac{P(i)}{Q(i)}
$$

这里的 $D_{\mathrm{KL}}(P \parallel Q)$ 是 KL 散度的记号，可以读作“$P$ 相对于 $Q$ 的 KL 散度”。它不是从条件概率推导出来的新概率，而是一个专门用来表示“两个分布差异”的函数名。

也就是说，KL 散度本身是一个被定义出来的度量。后面看到的“期望形式”“求和形式”“log 差值形式”，是在解释这个定义、展开这个定义，或者把它改写成更方便计算的等价形式。

中间的 $\parallel$ 不是除法，也不是条件概率，而是在强调方向：前面是被衡量的分布，后面是参照分布。条件概率通常写作 $P(y \mid x)$，中间是单竖线，表示“给定 $x$ 时 $y$ 的概率”；KL 写作 $D_{\mathrm{KL}}(P \parallel Q)$，比较的是两整个分布 $P$ 和 $Q$。

所以可以先把这个公式分成两层看：

| 层次 | 表达 | 含义 |
|---|---|---|
| 记号 | $D_{\mathrm{KL}}(P \parallel Q)$ | KL 散度的名字和方向 |
| 定义式 | $\sum_i P(i)\log \frac{P(i)}{Q(i)}$ | 离散分布下的计算方式 |

### 1.2 这些概率是什么

这里的 $P$ 和 $Q$ 都是一整组概率分布，不是单个概率值。它们必须在同一组事件上比较。

例如词表里只有两个 token：`A` 和 `B`。

| token | $P$ | $Q$ |
|---|---:|---:|
| A | 0.8 | 0.5 |
| B | 0.2 | 0.5 |
| 总和 | 1.0 | 1.0 |

这表示：

```text
P 更偏向 A
Q 对 A 和 B 一样看待
```

所以 $P(A) = 0.8$、$Q(A) = 0.5$，它们是在比较“同一个 token 在两个分布下分别有多大概率”。

在 LLM 里，可以把 $P$ 理解成一个模型在某个上下文下给整个词表的概率分布，把 $Q$ 理解成另一个模型在同一个上下文下给整个词表的概率分布：

```text
同一个上下文
-> policy model 给出一整张 token 概率表 P
-> reference model 给出一整张 token 概率表 Q
-> KL 比较这两张概率表有多不一样
```

### 1.3 符号含义

| 符号 | 含义 |
|---|---|
| $P$ | 被衡量的目标分布，通常是当前策略或数据分布 |
| $Q$ | 用来对比的参考分布 |
| $P(i)$ | 分布 $P$ 对第 $i$ 个事件给出的概率 |
| $Q(i)$ | 分布 $Q$ 对同一个事件给出的概率 |
| $\log \frac{P(i)}{Q(i)}$ | 第 $i$ 个事件上的 log 概率比值 |
| $\sum_i$ | 对所有可能事件求和，例如对整个词表求和 |

注意 $D_{\mathrm{KL}}(P \parallel Q)$ 一般不等于 $D_{\mathrm{KL}}(Q \parallel P)$。它不是普通距离，而是带方向的差异度量。

### 1.4 期望形式和定义式

KL 的定义式也经常写成期望形式。它表示一个按 $P$ 加权的平均值：

$$
D_{\mathrm{KL}}(P \parallel Q)
=
\mathbb{E}_{i \sim P}
\left[
\log \frac{P(i)}{Q(i)}
\right]
$$

这句话可以读作：

```text
如果事件 i 按照 P 的概率出现，
那么平均来看，
P 和 Q 在这些事件上的 log 概率比值有多大？
```

把期望 $\mathbb{E}_{i \sim P}$ 按离散分布的定义展开成求和，就得到：

$$
\mathbb{E}_{i \sim P}[f(i)]
=
\sum_i P(i) f(i)
$$

这里：

$$
f(i) = \log \frac{P(i)}{Q(i)}
$$

所以：

$$
D_{\mathrm{KL}}(P \parallel Q)
=
\sum_i P(i) \log \frac{P(i)}{Q(i)}
$$

也就是说，KL 不是简单地把每个 token 的差异平均一下，而是按 $P(i)$ 加权：$P$ 认为更常出现的事件，在 KL 里权重更大。

### 1.5 等价写法

根据 log 差值公式，KL 的定义式还可以改写成另一种等价形式：

$$
\log \frac{P(i)}{Q(i)}
=
\log P(i) - \log Q(i)
$$

所以 KL 也可以写成：

$$
D_{\mathrm{KL}}(P \parallel Q)
=
\sum_i P(i)(\log P(i) - \log Q(i))
$$

也就是说，KL 看的是每个事件上的 logprob 差值，再用 $P(i)$ 做加权平均。

### 1.6 数值例子

假设只有两个 token：`A` 和 `B`。

| token | $P$ | $Q$ |
|---|---:|---:|
| A | 0.8 | 0.5 |
| B | 0.2 | 0.5 |

则：

$$
D_{\mathrm{KL}}(P \parallel Q)
=
0.8 \log \frac{0.8}{0.5}
+
0.2 \log \frac{0.2}{0.5}
$$

展开为：

$$
0.8 \log 1.6 + 0.2 \log 0.4
\approx
0.8 \times 0.470 + 0.2 \times (-0.916)
=
0.193
$$

这个值越大，表示 $P$ 相比 $Q$ 偏移越明显。

## 2. KL 惩罚如何进入 reward

学习时可以这样理解：任务 reward 像是鼓励模型把题做对，KL 惩罚像是一根弹性绳，提醒模型“不要为了得分把说话方式改得离 reference 太远”。

### 2.1 Token 级近似

在 RLHF、PPO、GRPO 里，训练代码经常不直接计算完整分布上的 KL，而是对实际采样出来的 token 使用 logprob 差值：

$$
r_t^{\mathrm{KL}}
=
-\beta(\log p_{\mathrm{policy}}(y_t) - \log p_{\mathrm{ref}}(y_t))
$$

这里：

| 符号 | 含义 |
|---|---|
| $y_t$ | 当前序列第 $t$ 个 token |
| $p_{\mathrm{policy}}(y_t)$ | 当前策略对这个 token 的概率 |
| $p_{\mathrm{ref}}(y_t)$ | reference model 对同一个 token 的概率 |
| $\beta$ | KL 惩罚系数 |
| $r_t^{\mathrm{KL}}$ | 加到 token reward 上的 KL 惩罚项 |

不同代码里可能把 $p_{\mathrm{policy}}$ 命名为 actor、current、old 或 rollout policy，核心都是拿同一个 token 在两个模型下的 logprob 做比较。

### 2.2 数值例子

假设：

$$
\log p_{\mathrm{policy}}(y_t) = -0.2,\quad
\log p_{\mathrm{ref}}(y_t) = -0.8,\quad
\beta = 0.1
$$

logprob 差值是：

$$
\log p_{\mathrm{policy}}(y_t) - \log p_{\mathrm{ref}}(y_t)
=
-0.2 - (-0.8)
=
0.6
$$

KL reward 是：

$$
r_t^{\mathrm{KL}}
=
-0.1 \times 0.6
=
-0.06
$$

这个值是负的，表示当前策略比 reference 更偏向这个 token，因此要扣一点 reward，避免策略离 reference 太远。

### 2.3 与概率比值的关系

这个 logprob 差值也可以还原成概率比值：

$$
\exp(0.6) \approx 1.82
$$

也就是说，当前策略给这个 token 的概率大约是 reference 的 $1.82$ 倍。KL 惩罚看到这种偏移后，会给 reward 加上负项。

### 2.4 序列级计算

在真实训练里，模型生成的是一段 response，而不是单个 token。每个 response token 都可以计算一个 logprob 差值：

$$
\Delta_t
=
\log p_{\mathrm{policy}}(y_t \mid x, y_{<t})
-
\log p_{\mathrm{ref}}(y_t \mid x, y_{<t})
$$

如果只对 response token 计算 KL 惩罚，就会继续用上一章里的 loss mask：

$$
r^{\mathrm{KL}}
=
-\beta
\sum_{t=1}^{T}
m_t \Delta_t
$$

这里的 $m_t$ 仍然是开关：prompt 和 padding 的位置通常是 $0$，真正参与 response 训练的位置是 $1$。所以 KL 惩罚和序列 loss 一样，也要关心“哪些 token 参与计算”。

不同实现里可能把这个惩罚逐 token 加到 reward 上，也可能先在 response 上求和或求平均。读源码时需要确认具体口径，但共同点都是：先拿同一个 token 的 policy logprob 和 reference logprob 做差，再用 mask 控制哪些位置参与。

例如：

$$
\Delta = [0.1, 0.2, 0.6, -0.3, 0.0],\quad
m = [0,0,1,1,0],\quad
\beta = 0.1
$$

只保留 response token：

$$
\sum_t m_t\Delta_t
=
0.6 + (-0.3)
=
0.3
$$

所以：

$$
r^{\mathrm{KL}}
=
-0.1 \times 0.3
=
-0.03
$$

这表示这段 response 整体比 reference 更偏向当前 policy 的说法，因此 reward 会被扣一点。

## 3. 在 LLM/RL 里的实践直觉

学习时可以这样理解：没有 KL 惩罚时，模型可能为了最大化 reward 走向非常偏的表达或策略；有了 KL 惩罚，模型既要拿高分，也要保持和 reference 的行为不要差太远。

### 3.1 训练目标中的拉扯

常见直觉是：

```text
任务 reward 拉着模型往高分答案走
KL penalty 拉着模型不要离 reference 太远
```

如果 $\beta$ 太小，模型可能偏移太快；如果 $\beta$ 太大，模型又可能过于保守，学不到 reward signal。很多 RLHF 实现会同时观察 reward、KL 和最终生成质量，就是为了平衡这两股力量。

### 3.2 代码形态

对应到代码里通常是：

```python
logprob_diff = policy_logprob - ref_logprob
kl_reward = -beta * logprob_diff
token_reward = task_reward + kl_reward
```

这里 `logprob_diff` 是 log 空间里的差值，`kl_reward` 是 reward 里的惩罚项。它不是完整 KL 散度本身，而是沿着已采样 token 计算出来的 token 级 KL 惩罚。
