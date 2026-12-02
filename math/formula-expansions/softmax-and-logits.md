# Softmax 与 Logits

目标：理解模型输出的 logits 如何变成概率，以及为什么 softmax、temperature 和 logprob 会频繁出现在 LLM token 预测里。

如果想继续理解稳定的 logprob 计算，可以读：[LogSumExp 与 LogSoftmax](logsumexp-and-log-softmax.md)。

## 1. Logits 是什么

学习时可以这样理解：logit 是模型给每个候选 token 打的“原始分数”。它还不是概率，可以是任意实数；softmax 的工作就是把这些分数转换成一组总和为 $1$ 的概率。

### 1.1 从 hidden state 到 logits

LLM 生成下一个 token 时，最后一层通常会输出一个词表大小的 logits 向量：

```text
hidden state -> logits -> softmax -> token probabilities
```

如果词表大小是 $V$，logits 可以写成：

$$
z = [z_1, z_2, \ldots, z_V]
$$

其中 $z_i$ 表示模型给第 $i$ 个候选 token 的原始分数。分数越高，softmax 后的概率通常越高。

### 1.2 符号含义

| 符号 | 含义 |
|---|---|
| $z_i$ | 第 $i$ 个 token 的 logit |
| $V$ | 候选 token 数量，也就是词表大小 |
| $p_i$ | 第 $i$ 个 token 的概率 |
| $\sum_i p_i = 1$ | softmax 输出是一组概率分布 |

## 2. Softmax 如何把分数变成概率

学习时可以这样理解：softmax 先把每个分数用 `exp` 变成正数，再除以所有正数的总和。这样每个结果都大于 $0$，并且所有结果加起来正好是 $1$。

### 2.1 常见公式

$$
p_i =
\frac{\exp(z_i)}
{\sum_{j=1}^{V} \exp(z_j)}
$$

这里 $\exp(z_i)$ 会把 logit 转成正数，分母负责归一化。

### 2.2 展开推导

假设只有三个候选 token：

$$
z = [2, 1, 0]
$$

先取指数：

$$
\exp(2) \approx 7.389,\quad
\exp(1) \approx 2.718,\quad
\exp(0) = 1
$$

总和是：

$$
7.389 + 2.718 + 1 = 11.107
$$

所以三个概率分别是：

$$
p_1 \approx \frac{7.389}{11.107} \approx 0.665
$$

$$
p_2 \approx \frac{2.718}{11.107} \approx 0.245
$$

$$
p_3 \approx \frac{1}{11.107} \approx 0.090
$$

这三个概率加起来约等于 $1$。

### 2.3 数值稳定写法

实际代码里通常不会直接对原始 logits 做 `exp`，而是先减去最大 logit：

$$
p_i =
\frac{\exp(z_i - \max(z))}
{\sum_{j=1}^{V} \exp(z_j - \max(z))}
$$

这个操作不会改变 softmax 结果，因为每一项都同时乘上了同一个常数：

$$
\frac{\exp(z_i - c)}
{\sum_j \exp(z_j - c)}
=
\frac{\exp(z_i)\exp(-c)}
{\sum_j \exp(z_j)\exp(-c)}
=
\frac{\exp(z_i)}
{\sum_j \exp(z_j)}
$$

这样做的好处是避免 `exp` 里面的数太大，导致数值上溢。

### 2.4 数值例子

如果 logits 是：

$$
[1002, 1001, 1000]
$$

直接计算 $\exp(1002)$ 很容易上溢。但减去最大值后：

$$
[1002, 1001, 1000] - 1002 = [0, -1, -2]
$$

softmax 结果和 $[2, 1, 0]$ 是一样的：

$$
[0.665, 0.245, 0.090]
$$

原因是 $[1002,1001,1000]$ 和 $[2,1,0]$ 只差一个整体平移：

$$
[1002,1001,1000]
=
[2,1,0] + 1000
$$

softmax 对“所有 logits 同时加上同一个常数”不敏感，因为分子和分母会同时乘上同一个因子，最后抵消掉。

这说明 softmax 关心的是 logits 之间的相对差距，而不是它们的绝对大小。

## 3. Temperature 如何改变分布

学习时可以这样理解：temperature 像是调节“选择坚定程度”的旋钮。温度低时，模型更偏向高分 token；温度高时，概率分布更平，低分 token 也更有机会被采样。

### 3.1 常见公式

带 temperature 的 softmax 通常写作：

$$
p_i =
\frac{\exp(z_i / \tau)}
{\sum_{j=1}^{V} \exp(z_j / \tau)}
$$

其中 $\tau > 0$。这里用 $\tau$ 表示 temperature，是为了避免和前面常用来表示序列长度的 $T$ 混淆。

### 3.2 数值例子

仍然使用 logits：

$$
z = [2, 1, 0]
$$

不同 temperature 下的概率大致是：

| temperature | token 1 | token 2 | token 3 |
|---:|---:|---:|---:|
| $\tau = 0.5$ | 0.867 | 0.117 | 0.016 |
| $\tau = 1.0$ | 0.665 | 0.245 | 0.090 |
| $\tau = 2.0$ | 0.506 | 0.307 | 0.186 |

$\tau$ 越小，分布越尖锐；$\tau$ 越大，分布越平。

## 4. 在 LLM 训练里的实践

学习时可以这样理解：训练和 RL 更新通常不需要保存整张概率表，而是取“实际 token”的概率或 logprob，继续计算 loss、KL 或 PPO ratio。

### 4.1 目标 token 的 logprob

如果真实下一个 token 是 $y_t$，模型会从 softmax 结果里取出对应概率：

$$
p(y_t \mid x, y_{<t})
$$

然后通常转成 logprob：

$$
\log p(y_t \mid x, y_{<t})
$$

这里 $x$ 表示 prompt 或输入，$y_{<t}$ 表示第 $t$ 个 token 之前已经生成的内容，$p(y_t \mid x, y_{<t})$ 表示模型在这些上下文下生成当前 token 的概率。

### 4.2 代码形态

对应到 PyTorch 里常见写法是：

```python
logprobs = torch.log_softmax(logits, dim=-1)
target_logprob = logprobs.gather(dim=-1, index=target_token_id.unsqueeze(-1))
target_logprob = target_logprob.squeeze(-1)
```

`torch.log_softmax` 会把 softmax 和 log 合在一起做，通常比先 `softmax` 再 `log` 更稳定。后续的交叉熵、KL penalty、PPO ratio 都会频繁使用这些 token logprob。
