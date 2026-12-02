# 负对数似然

目标：理解为什么语言模型训练常用 $-\log p$ 作为 loss，以及它和 logprob、cross entropy、SFT loss 的关系。

如果想先理解 cross entropy 的整体概念，可以读：[熵与交叉熵](entropy-and-cross-entropy.md)。

如果想理解序列训练里哪些 token 参与 loss、loss 如何求平均，可以继续读：[Mask 与序列 Loss 平均](masking-and-sequence-loss.md)。

## 1. 单个 token 的 NLL

学习时可以这样理解：NLL 是在问“模型给正确答案的信心有多低”。模型越相信正确 token，惩罚越小；模型越不相信正确 token，惩罚越大。

### 1.1 常见公式

单个样本或单个 token 的负对数似然通常写作：

$$
\mathcal{L}
=
-\log p_\theta(y \mid x)
$$

### 1.2 符号含义

| 符号 | 含义 |
|---|---|
| $x$ | 输入上下文或 prompt |
| $y$ | 正确答案，或当前位置的正确 token |
| $p_\theta(y \mid x)$ | 参数为 $\theta$ 的模型在输入 $x$ 下给正确答案 $y$ 的概率 |
| $\log p_\theta(y \mid x)$ | 正确答案的 logprob |
| $-\log p_\theta(y \mid x)$ | 负 logprob，也就是 loss |

### 1.3 数值例子

| 正确 token 概率 | logprob | NLL loss |
|---:|---:|---:|
| $0.9$ | $\log 0.9 \approx -0.105$ | $0.105$ |
| $0.5$ | $\log 0.5 \approx -0.693$ | $0.693$ |
| $0.1$ | $\log 0.1 \approx -2.303$ | $2.303$ |

概率越接近 $1$，$\log p$ 越接近 $0$，所以 $-\log p$ 越小。概率越小，$\log p$ 越负，取负号之后 loss 就越大。

## 2. 为什么要取负号

学习时可以这样理解：logprob 通常小于等于 $0$，因为概率 $p \le 1$。训练 loss 通常希望是“越小越好”的非负数，所以会给 logprob 加一个负号。

### 2.1 logprob 的范围

当 $0 < p \le 1$ 时：

$$
\log p \le 0
$$

例如：

$$
\log 1 = 0,\quad
\log 0.5 \approx -0.693,\quad
\log 0.1 \approx -2.303
$$

如果直接最大化 logprob，目标是让 $\log p$ 越大越好；在常见深度学习框架里，我们通常最小化 loss，所以写成：

$$
\min -\log p_\theta(y \mid x)
$$

### 2.2 和最大似然的关系

最大似然训练想最大化正确答案的概率：

$$
\max p_\theta(y \mid x)
$$

等价地，也可以最大化 logprob：

$$
\max \log p_\theta(y \mid x)
$$

再换成最小化形式，就是最小化负 logprob：

$$
\min -\log p_\theta(y \mid x)
$$

所以 NLL 不是一个凭空出现的 loss，而是最大似然目标的最小化写法。

## 3. 序列上的 NLL

学习时可以这样理解：语言模型不是只猜一个 token，而是在每个位置都猜下一个 token。整段文本的 loss，就是每一步“猜正确 token”的惩罚累加或平均。

### 3.1 序列公式

给定一段目标序列 $y_{1:T}$，语言模型通常建模为：

$$
p_\theta(y_{1:T} \mid x)
=
\prod_{t=1}^{T}
p_\theta(y_t \mid x, y_{<t})
$$

取 log 后，连乘变成求和：

$$
\log p_\theta(y_{1:T} \mid x)
=
\sum_{t=1}^{T}
\log p_\theta(y_t \mid x, y_{<t})
$$

因此序列 NLL 是：

$$
\mathcal{L}
=
-\sum_{t=1}^{T}
\log p_\theta(y_t \mid x, y_{<t})
$$

实际训练中也经常除以 token 数，得到平均 loss：

$$
\bar{\mathcal{L}}
=
-\frac{1}{T}
\sum_{t=1}^{T}
\log p_\theta(y_t \mid x, y_{<t})
$$

### 3.2 数值例子

假设三个位置上，模型给正确 token 的概率分别是：

$$
[0.8, 0.5, 0.25]
$$

总 NLL 是：

$$
-(\log 0.8 + \log 0.5 + \log 0.25)
\approx
2.303
$$

平均 NLL 是：

$$
\frac{2.303}{3}
\approx
0.768
$$

这里总 loss 会随序列长度变大，平均 loss 更适合比较不同长度样本的训练难度。

## 4. 和 LLM 训练的关系

学习时可以这样理解：SFT 训练就是让模型在每个位置更相信数据里的正确下一个 token。NLL/cross entropy 是这件事最常见的数学表达。

### 4.1 Cross entropy 的常见形态

分类问题里的 cross entropy 可以写作：

$$
\mathcal{L}
=
-\sum_i q_i \log p_i
$$

如果标签是 one-hot，正确 token 的 $q_i = 1$，其他 token 的 $q_i = 0$，公式就只剩正确 token 那一项：

$$
\mathcal{L}
=
-\log p_{\text{correct}}
$$

所以在 one-hot 标签下，cross entropy 和 NLL 是同一个训练目标的两种说法。

### 4.2 代码形态

对应到 PyTorch 里，常见做法是直接使用 logits 和 target token id：

```python
loss = torch.nn.functional.cross_entropy(
    logits.view(-1, vocab_size),
    target_ids.view(-1),
)
```

`cross_entropy` 内部会做 `log_softmax` 和 NLL 计算。也就是说，训练代码里虽然经常只看到 cross entropy，但它背后仍然是在惩罚正确 token 的负 logprob。
