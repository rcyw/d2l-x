# 熵与交叉熵

目标：优先从 LLM 训练里的“正确 token loss”出发，理解交叉熵为什么会变成负 logprob，最后再补充熵如何衡量分布的不确定性。

如果想先理解 logits 如何变成 logprob，可以读：[LogSumExp 与 LogSoftmax](logsumexp-and-log-softmax.md)。如果想继续理解 KL 散度，会在后面的 [KL 散度与 KL 惩罚](kl-divergence.md) 中单独展开。

## 1. 从一个 token 的训练目标开始

学习时可以这样理解：语言模型训练时，某个位置的正确答案通常已经确定。模型要做的是：在给定上下文时，把正确 token 的概率变高。

假设当前上下文是：

```text
x, y_<t
```

正确的下一个 token 是：

```text
y_t
```

模型会给整个词表一个概率分布，例如只有三个候选 token：

| token | 模型概率 $Q(i)$ |
|---|---:|
| A | 0.7 |
| B | 0.2 |
| C | 0.1 |

如果正确 token 是 `A`，训练希望 $Q(A)$ 越大越好。常见 loss 是：

$$
-\log Q(A)
$$

为什么不是直接用 $Q(A)$？可以分三步理解：

1. 训练目标本来是让正确 token 的概率 $Q(A)$ 越大越好。
2. $\log$ 是单调递增函数，$Q(A)$ 越大，$\log Q(A)$ 也越大，所以最大化 $Q(A)$ 可以换成最大化 $\log Q(A)$。
3. 深度学习训练里通常最小化 loss，所以把最大化 $\log Q(A)$ 改写成最小化 $-\log Q(A)$。

所以 $-\log Q(A)$ 不是一个随便选出来的公式，而是“让正确 token 概率更高”这个目标的最小化写法。它也有一个很直观的效果：模型越相信正确 token，loss 越小；模型越不相信正确 token，loss 越大。

这就是正确 token 的负 logprob，也叫 NLL。

## 2. One-hot 标签下的交叉熵

学习时可以这样理解：交叉熵是“真实标签分布”和“模型预测分布”之间的训练代价。在 LLM/SFT 里，真实 token 通常是确定的，所以标签分布是 one-hot。

### 2.1 One-hot 标签是什么

one-hot 可以理解为“只把正确答案对应的位置打开”。如果词表里只有 `A/B/C` 三个 token，那么标签不是写成一个普通数字概率，而是写成一个和词表一样长的向量。

如果正确 token 是 `A`，真实标签分布 $P$ 可以写成：

| token | $P(i)$ |
|---|---:|
| A | 1 |
| B | 0 |
| C | 0 |

这表示：真实答案只认为 `A` 是正确的。

如果正确 token 换成 `B`，one-hot 标签就会变成：

| token | $P(i)$ |
|---|---:|
| A | 0 |
| B | 1 |
| C | 0 |

所以 one-hot 不是模型预测出来的分布，而是训练数据给出的“标准答案分布”。模型预测分布是 $Q$，例如 `[0.7, 0.2, 0.1]`；真实标签分布是 $P$，例如 `[1, 0, 0]`。

在 PyTorch 代码里，通常不需要真的手动构造 one-hot 向量。很多 loss 函数会直接接收正确 token 的位置编号，例如：

```python
target_id = 0  # 表示正确 token 是 A
```

`cross_entropy` 内部会把这个 target id 当成“正确位置是 1，其他位置是 0”的 one-hot 标签来理解。

### 2.2 交叉熵公式

交叉熵通常定义为：

$$
H(P,Q)
=
-\sum_i P(i)\log Q(i)
$$

这里：

| 符号 | 含义 |
|---|---|
| $P$ | 真实标签分布 |
| $Q$ | 模型预测分布 |
| $P(i)$ | 第 $i$ 个 token 是否是真实答案，或真实分布给它的权重 |
| $Q(i)$ | 模型给第 $i$ 个 token 的预测概率 |
| $-\log Q(i)$ | 模型对第 $i$ 个 token 的预测代价 |

如果 $P(i)=0$，这一项不会贡献交叉熵。直观上说，真实标签认为这个 token 不是答案，所以它不会参与这次 loss。

反过来，如果真实标签认为某个 token 是答案，也就是 $P(i)>0$，但模型给它的概率 $Q(i)$ 非常小，那么 $-\log Q(i)$ 会变得很大。极端情况下，如果 $Q(i)=0$，loss 会趋向无穷大；实际模型通常通过 softmax 得到概率，所以一般不会给出精确的 $0$。

### 2.3 为什么 one-hot 会变成 NLL

如果正确 token 是 `A`，则：

$$
P(A)=1,\quad P(B)=0,\quad P(C)=0
$$

代入交叉熵：

$$
H(P,Q)
=
-\left(
1\cdot\log Q(A)
+0\cdot\log Q(B)
+0\cdot\log Q(C)
\right)
$$

只剩正确 token 那一项：

$$
H(P,Q)
=
-\log Q(A)
$$

所以在 one-hot 标签下：

```text
cross entropy = 正确 token 的负 logprob = NLL
```

### 2.4 数值例子

如果模型给正确 token `A` 的概率是：

$$
Q(A)=0.7
$$

那么：

$$
H(P,Q)
=
-\log 0.7
\approx
0.357
$$

如果模型只给正确 token 概率 $0.2$：

$$
-\log 0.2
\approx
1.609
$$

模型越相信正确 token，交叉熵越小。

## 3. 序列训练里的交叉熵

学习时可以这样理解：语言模型不是只预测一个 token，而是在每个位置预测下一个 token。每个位置都有一个“正确 token 的负 logprob”，整段序列再求和或平均。

前面为了容易看，用 $Q(A)$ 表示“模型给正确 token `A` 的概率”。到了语言模型训练里，这个概率通常会写成更完整的条件概率形式：

在第 $t$ 个位置，模型预测：

$$
p_\theta(y_t \mid x, y_{<t})
$$

对应的 token loss 是：

$$
\ell_t
=
-\log p_\theta(y_t \mid x, y_{<t})
$$

如果整段 response 有 $T$ 个参与训练的 token，平均 loss 可以写成：

$$
\mathcal{L}
=
\frac{1}{T}
\sum_{t=1}^{T}
\ell_t
=
-\frac{1}{T}
\sum_{t=1}^{T}
\log p_\theta(y_t \mid x, y_{<t})
$$

如果有 prompt 或 padding 不参与训练，后面会用 mask 来控制哪些 token 参与平均；这部分可以继续读：[Mask 与序列 Loss 平均](masking-and-sequence-loss.md)。

## 4. 代码里的形态

学习时可以这样理解：PyTorch 的 `cross_entropy` 不是先显式算 softmax 概率再取 log，而是内部走更稳定的 `log_softmax + NLL` 路径。

常见代码：

```python
loss = torch.nn.functional.cross_entropy(logits, target_ids)
```

这里是概念写法。实际 LLM 代码里，`logits` 常见 shape 是 `[batch, seq, vocab]`，`target_ids` 是 `[batch, seq]`，调用 `cross_entropy` 前通常需要把维度调整成 PyTorch 期望的形态，或者先 flatten 成 token 列表。

可以理解为：

```text
logits
-> log_softmax
-> gather 正确 token 的 logprob
-> 取负号
-> 按 reduction 求平均或求和
```

如果手写出来，大致是：

```python
logprobs = torch.log_softmax(logits, dim=-1)
target_logprob = logprobs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
token_loss = -target_logprob
```

所以当你在 LLM/SFT 代码里看到 `cross_entropy`，可以先理解为：

```text
让模型在每个位置更相信数据里的正确下一个 token。
```

## 5. 熵衡量什么

学习时可以这样理解：交叉熵用于比较“真实标签”和“模型预测”；熵只看一个分布本身，衡量这个分布有多不确定。

### 5.1 熵公式

离散分布 $P$ 的熵定义为：

$$
H(P)
=
-\sum_i P(i)\log P(i)
$$

这里 $H(P)$ 是 entropy，也就是熵。本文里的 $\log$ 默认使用自然对数，因此数值单位可以理解为 nats。

当某个结果的概率是 $0$ 时，信息论里通常约定：

$$
0\log 0 = 0
$$

它的意思不是 $\log 0$ 可以直接计算，而是“概率为 $0$ 的结果不会贡献平均不确定性”。这个约定也能帮助理解 one-hot 标签：非正确 token 的权重是 $0$，所以不会贡献交叉熵。

### 5.2 数值例子

如果分布很确定：

| token | $P(i)$ |
|---|---:|
| A | 0.99 |
| B | 0.01 |

熵大约是：

$$
-0.99\log 0.99 - 0.01\log 0.01
\approx
0.056
$$

如果分布更平均：

| token | $P(i)$ |
|---|---:|
| A | 0.5 |
| B | 0.5 |

熵是：

$$
-0.5\log 0.5 - 0.5\log 0.5
\approx
0.693
$$

第二个分布更不确定，所以熵更大。

## 6. 和 KL 的关系

交叉熵、熵和 KL 散度之间确实有一个重要关系：

$$
H(P,Q)
=
H(P) + D_{\mathrm{KL}}(P \parallel Q)
$$

但如果现在还不理解 KL，不需要在这里硬记。当前只要先记住：

```text
one-hot 标签下，cross entropy 就是正确 token 的 -logprob。
```

KL 会在 [KL 散度与 KL 惩罚](kl-divergence.md) 里单独解释。
