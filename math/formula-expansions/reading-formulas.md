# 公式阅读方法

目标：提供一个通用方法，帮助你先读懂数学符号，再把公式连接到 LLM/RL 文章、训练代码和源码实现。

这篇是本目录的入口。它不要求你先理解 PPO、KL 或 policy gradient，而是先建立一个阅读习惯：看到公式时，先问“它在算什么”，再拆符号、下标、操作和张量形态。后面的文章会不断复用这套方法。

## 1. 先读懂常见符号

学习时可以这样理解：公式像压缩包，符号就是压缩包里的文件名。先知道常见符号大概指什么，后面看到新公式就不会完全陌生。

### 1.1 变量和序列

| 符号 | 常见读法 | 直觉 |
|---|---|---|
| $x$ | 输入、prompt、上下文 | 模型已经看到的内容 |
| $y$ | 输出、目标、label | 模型需要生成或预测的内容 |
| $y_t$ | 第 $t$ 个 token | 序列中某一个位置 |
| $y_{1:T}$ | 从第 1 到第 $T$ 个 token | 整段输出序列 |
| $y_{<t}$ | 第 $t$ 个 token 之前的 token | 自回归生成时已经出现的上下文 |
| $T$ | 序列长度 | token 总数或有效长度 |
| $i,j,t$ | 下标 | 常用来表示类别、样本或时间位置 |

例如：

$$
y_{1:T} = [y_1, y_2, \ldots, y_T]
$$

可以读作“从第 1 个 token 到第 $T$ 个 token 组成的序列”。

### 1.2 概率和 logprob

| 符号 | 常见读法 | 直觉 |
|---|---|---|
| $p(y)$ | $y$ 的概率 | 事件发生的可能性 |
| $p_\theta(y)$ | 参数为 $\theta$ 的模型给 $y$ 的概率 | 模型当前认为 $y$ 有多可能 |
| $p_\theta(y_t \mid x, y_{<t})$ | 给定上下文后生成第 $t$ 个 token 的概率 | next-token probability |
| $\log p_\theta(y_t \mid x, y_{<t})$ | 目标 token 的 logprob | 概率取 log 后的值 |

这里的竖线 $\mid$ 读作“给定”。例如：

$$
p_\theta(y_t \mid x, y_{<t})
$$

可以读作：

```text
参数为 theta 的模型，
在给定 prompt x 和之前 token y_<t 的情况下，
生成当前 token y_t 的概率。
```

## 2. 再读懂常见操作

学习时可以这样理解：公式里的操作符告诉你“怎么把一堆数字合成一个结果”。先把操作符读懂，就能把复杂公式拆成几步小计算。

### 2.1 操作符表

| 操作 | 读法 | 常见用途 |
|---|---|---|
| $\sum_i a_i$ | 对 $i$ 求和 | 累加多个 token、类别或样本 |
| $\prod_i a_i$ | 对 $i$ 连乘 | 计算一串独立或条件概率的乘积 |
| $\mathbb{E}_{i\sim P}[f(i)]$ | 按分布 $P$ 对 $f(i)$ 求平均 | 期望、加权平均 |
| $\log a$ | 对 $a$ 取 log | 把连乘变求和，稳定小概率计算 |
| $\exp(a)$ | 对 $a$ 取指数 | 从 log 空间回到普通空间 |
| $\max(a,b)$ / $\min(a,b)$ | 取较大/较小值 | 选择更保守或更强的目标 |
| $\mathrm{clip}(a,l,u)$ | 把 $a$ 限制在 $[l,u]$ | 限制更新幅度 |

### 2.2 求和例子

如果每个 token 的 loss 是：

$$
\ell = [0.2,\;0.5,\;1.0]
$$

那么：

$$
\sum_{t=1}^{3}\ell_t
=
0.2 + 0.5 + 1.0
=
1.7
$$

这个公式只是在说“把第 1 到第 3 个位置的 loss 加起来”。

### 2.3 期望例子

期望经常可以先理解成“按概率加权平均”。如果：

| token | 概率 $P(i)$ | 分数 $f(i)$ |
|---|---:|---:|
| A | 0.8 | 2.0 |
| B | 0.2 | 5.0 |

那么：

$$
\mathbb{E}_{i\sim P}[f(i)]
=
0.8 \times 2.0 + 0.2 \times 5.0
=
2.6
$$

也就是说，概率更大的事件在平均里权重更大。

## 3. 把公式翻译成一句话

学习时可以这样理解：不要一上来背公式，先把它翻译成一句人话。公式通常是在回答一个具体问题，例如“这段序列的概率是多少”“哪些 token 参与 loss”“当前策略和旧策略差多少”。

### 3.1 简单例子：token logprob

看到：

$$
\log p_\theta(y_t \mid x, y_{<t})
$$

可以先翻译成：

```text
模型在当前上下文下，对正确 token y_t 给出的 log 概率。
```

然后再拆：

| 部分 | 含义 |
|---|---|
| $\theta$ | 模型参数 |
| $x$ | prompt 或输入 |
| $y_{<t}$ | 当前 token 之前的输出 |
| $y_t$ | 当前要预测的 token |
| $\log$ | 把概率转到 log 空间 |

### 3.2 稍复杂例子：序列 logprob

看到：

$$
\sum_{t=1}^{T}
\log p_\theta(y_t \mid x, y_{<t})
$$

可以先翻译成：

```text
把整段输出中每个 token 的 logprob 加起来，
得到这段序列的总 logprob。
```

它不是新概念，只是把单个 token 的 logprob 对所有位置求和。

### 3.3 带开关的平均

有些公式不是把所有位置都算进去，而是先用一个开关决定“这个位置要不要参与”。这个开关在训练代码里经常叫 mask。

先不把它想复杂。可以把 $m_t$ 理解成第 $t$ 个位置的开关：

| $m_t$ | 含义 |
|---:|---|
| 1 | 这个位置参与计算 |
| 0 | 这个位置忽略 |

如果第 $t$ 个 token 的 loss 是 $\ell_t$，开关是 $m_t$，那么 $m_t\ell_t$ 的意思就是：

```text
开关是 1：保留这个 loss
开关是 0：把这个 loss 乘成 0
```

所以看到：

$$
\frac{\sum_{t=1}^{T} m_t \ell_t}
{\sum_{t=1}^{T} m_t}
$$

可以先翻译成：

```text
只平均 mask 为 1 的 token loss。
```

这里 $\ell_t$ 是第 $t$ 个 token 的 loss，$m_t$ 是这个位置是否参与计算。分子 $\sum_t m_t\ell_t$ 是“只加被保留的位置”，分母 $\sum_t m_t$ 是“被保留的位置数量”。所以它不是除以总长度，而是除以有效 token 数。

例如：

$$
\ell = [0.2,0.5,1.0,0.7,3.0],\quad
m = [0,0,1,1,0]
$$

只有第 3、4 个位置参与计算：

$$
\frac{1.0 + 0.7}{2}
=
0.85
$$

后面单独的 [Mask 与序列 Loss 平均](masking-and-sequence-loss.md) 会更系统地解释 prompt、response 和 padding 为什么需要这样的开关。

## 4. 最后回到代码张量

学习时可以这样理解：公式是压缩后的说明，代码是展开后的实现。读源码时不要只看变量名，要确认这个张量来自哪里、对应哪个 token、是否经过 mask。

### 4.1 常见变量名

| 公式含义 | 代码里可能的名字 |
|---|---|
| logits | `logits`、`scores` |
| logprob | `logprob`、`logprobs`、`actor_logprob` |
| old policy logprob | `old_logprob`、`rollout_logprob`、`proximal_logprobs` |
| reference logprob | `ref_logprob`、`reference_logprobs` |
| token loss | `token_loss`、`nll_loss` |
| mask | `loss_mask`、`response_mask`、`attention_mask` |
| advantage | `advantages`、`adv` |

同一个公式在不同项目里变量名可能不同。最重要的是确认它来自哪个模型、哪个 token、哪个阶段。

### 4.2 源码阅读检查表

读源码时可以逐项确认：

1. 这个张量对应 prompt 还是 response。
2. 它对应哪个 token 位置，是否做过 shift。
3. 它来自 current actor、old policy、reference model、reward model 还是 value model。
4. 它的 shape 是 `[batch, seq]`、`[batch, seq, vocab]` 还是已经 flatten。
5. 它是否经过 attention mask、loss mask 或 padding mask。
6. 它最终用于 reward、advantage、KL、ratio 还是 actor loss。

### 4.3 从公式到代码

公式：

$$
\frac{\sum_t m_t \ell_t}{\sum_t m_t}
$$

代码里通常是：

```python
loss = (token_loss * loss_mask).sum() / loss_mask.sum().clamp_min(1)
```

这样读公式会更稳：先知道它在问什么，再知道每个符号是谁，最后确认代码张量是不是和公式一致。

后面遇到 PPO ratio、KL penalty、policy gradient 等更复杂公式时，也可以沿用同样步骤：先翻译成人话，再拆符号和操作，最后回到代码张量。
