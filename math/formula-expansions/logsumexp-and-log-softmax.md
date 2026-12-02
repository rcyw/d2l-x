# LogSumExp 与 LogSoftmax

目标：理解为什么训练代码里常用 `log_softmax`，以及 LogSumExp 如何稳定地计算 $\log \sum_i \exp(z_i)$。

这篇文档实际在推导两个公式：

1. **LogSumExp 稳定公式**：把 $\log \sum_i \exp(z_i)$ 改写成不会数值上溢的形式。
2. **LogSoftmax 公式**：把 $\log \mathrm{softmax}(z)_i$ 改写成 $z_i-\mathrm{LSE}(z)$。

它们看起来像数学变形，但目的非常工程化：语言模型输出的是 logits，训练时通常需要目标 token 的 logprob，再用它计算 NLL、cross entropy、SFT loss、KL reward 或 PPO ratio。如果直接先算 softmax 概率再取 log，容易遇到上溢、下溢和 `-inf`。所以训练框架通常会直接使用 `log_softmax`，而 `log_softmax` 的核心就是稳定的 LogSumExp。

上一篇 [Softmax 与 Logits](softmax-and-logits.md) 已经说明 softmax 的分母是 $\sum_i \exp(z_i)$。这一篇继续往前走一步：训练里经常需要这个分母的 log，也就是 $\log \sum_i \exp(z_i)$，这正是 LogSumExp。

## 1. 为什么需要 LogSumExp

学习时可以这样理解：softmax 会先对 logits 做 `exp`，再做归一化；但如果 logit 很大，`exp(logit)` 可能直接上溢。LogSumExp 是把“先 exp 再 sum 再 log”这件事稳定地算出来。

先回忆 softmax 公式：

$$
p_i
=
\frac{\exp(z_i)}
{\sum_j \exp(z_j)}
$$

这里分母 $\sum_j \exp(z_j)$ 负责把所有 token 的正数分数归一化成概率。LogSumExp 关注的就是这个分母的 log：

$$
\log \sum_j \exp(z_j)
$$

问题在于，直接按 softmax 公式计算时会先做 $\exp(z_j)$。如果某个 logit 很大，例如 $z_j=1002$，那么 $\exp(1002)$ 可能直接超过浮点数能表示的范围，变成 `inf`。一旦分母里出现 `inf`，后面的 softmax 概率和 logprob 计算都会变得不可靠。

所以这篇文章要解决的问题不是“重新定义 softmax”，而是：**如何在数学结果不变的情况下，稳定地算出 softmax 分母的 log**。

### 1.1 先看一个上溢例子

假设 logits 是：

$$
z = [1002,1001,1000]
$$

softmax 会先计算每个 logit 的指数：

$$
\exp(1002),\quad
\exp(1001),\quad
\exp(1000)
$$

这些值非常大，直接算很容易变成 `inf`。如果继续计算 softmax 分母：

$$
\sum_i \exp(z_i)
=
\exp(1002)+\exp(1001)+\exp(1000)
$$

就可能得到 `inf`。如果再取 log：

$$
\log(\mathrm{inf})
=
\mathrm{inf}
$$

这就不是我们想要的结果。数学上，下面这个值应该是一个有限数：

$$
\log \sum_i \exp(z_i)
$$

LogSumExp 要解决的就是：在不直接算爆 $\exp(1002)$ 的情况下，稳定地得到这个有限值。

### 1.2 常见公式

LogSumExp 之所以重要，是因为 softmax 的分母本来就是：

$$
\sum_i \exp(z_i)
$$

而训练里又经常需要这个分母的 log：

$$
\log \sum_i \exp(z_i)
$$

比如从 logits 计算某个目标 token 的 logprob 时，最终会出现：

$$
\log p_i
=
z_i
-
\log \sum_j \exp(z_j)
$$

后面减掉的这一项就是 LogSumExp。因此，只要我们想稳定地算 logprob，就绕不开稳定地算 LogSumExp。

LogSumExp 通常写作：

$$
\mathrm{LSE}(z)
=
\log \sum_{i=1}^{V} \exp(z_i)
$$

这里 $z=[z_1,\ldots,z_V]$ 是 logits，$V$ 是候选 token 数量。

本文里的 $\log$ 默认使用自然对数。

### 1.3 符号含义

| 符号 | 含义 |
|---|---|
| $z_i$ | 第 $i$ 个 token 的 logit |
| $\exp(z_i)$ | 把 logit 转成正数 |
| $\sum_i \exp(z_i)$ | softmax 分母 |
| $\log \sum_i \exp(z_i)$ | softmax 分母的 log |

LogSumExp 可以看成 softmax 归一化分母在 log 空间里的形式。

## 2. 稳定 LogSumExp 写法

学习时可以这样理解：稳定计算时，先把 logits 平移到更安全的范围里，再把平移量加回来。这样既保留了原始 LogSumExp 的值，又避免 `exp` 爆掉。

### 2.1 稳定公式

令：

$$
m = \max_i z_i
$$

则：

$$
\log \sum_i \exp(z_i)
=
m + \log \sum_i \exp(z_i - m)
$$

### 2.2 为什么等价

因为：

$$
\exp(z_i)
=
\exp(m)\exp(z_i - m)
$$

所以：

$$
\sum_i \exp(z_i)
=
\exp(m)\sum_i \exp(z_i - m)
$$

两边取 log：

$$
\log \sum_i \exp(z_i)
=
\log\left(\exp(m)\sum_i \exp(z_i - m)\right)
$$

根据 $\log(ab)=\log a+\log b$：

$$
=
m + \log \sum_i \exp(z_i - m)
$$

### 2.3 数值例子

对于：

$$
z=[1002,1001,1000]
$$

最大值是：

$$
m=1002
$$

减去最大值：

$$
z-m=[0,-1,-2]
$$

稳定计算是：

$$
\mathrm{LSE}(z)
=
1002 + \log(\exp(0)+\exp(-1)+\exp(-2))
$$

这样所有 `exp` 的输入都不大于 $0$，不会上溢。

注意这里不是说 $\mathrm{LSE}(z)$ 本身只看相对差距。实际上，如果所有 logits 都加上同一个常数 $c$，LogSumExp 也会整体增加 $c$：

$$
\mathrm{LSE}(z+c)
=
c+\mathrm{LSE}(z)
$$

真正只关心相对差距的是 softmax 分布；LogSumExp 会保留这个整体平移量。

## 3. LogSoftmax 是什么

学习时可以这样理解：softmax 给出概率，log_softmax 直接给出每个 token 的 logprob。训练里经常需要 logprob，所以直接算 log_softmax 更稳定。

这里要先区分两个空间：

| 表达 | 所在空间 | 含义 |
|---|---|---|
| $p_i$ | 概率空间 | 第 $i$ 个 token 的概率，占比在 $0$ 到 $1$ 之间 |
| $\log p_i$ | log 空间 | 同一个概率的 log 表示，通常是小于等于 $0$ 的数 |

所以 `log_softmax` 输出的每一个值不是概率，而是 logprob：

$$
\mathrm{log\_softmax}(z)_i
=
\log p_i
$$

如果真的需要回到概率空间，再取指数：

$$
p_i
=
\exp(\log p_i)
$$

这章的目的不是重新定义 softmax，而是说明：我们可以不先显式算出 $p_i$，而是直接、稳定地算出每个 token 的 $\log p_i$。

这里推导的目的不是为了多记一个公式，而是为了看懂训练代码里为什么经常写：

```python
logprobs = torch.log_softmax(logits, dim=-1)
```

模型前向传播输出的是 logits，不是概率。我们想要某个 token 的 logprob，最直觉的写法可能是：

```python
probs = torch.softmax(logits, dim=-1)
logprobs = torch.log(probs)
```

但这会先进入普通概率空间，再回到 log 空间。概率非常小时可能下溢成 `0.0`，再取 log 就会变成 `-inf`。`log_softmax` 的推导说明：我们其实不需要先显式算出概率，而是可以直接在 log 空间里得到同一个结果。

### 3.1 从 softmax 到 log_softmax

softmax 是：

$$
p_i
=
\frac{\exp(z_i)}
{\sum_j \exp(z_j)}
$$

对两边取 log：

$$
\log p_i
=
\log \frac{\exp(z_i)}
{\sum_j \exp(z_j)}
$$

这里容易卡住的点是：右边是“一个分数的 log”。可以先用对数除法公式：

$$
\log\frac{a}{b}
=
\log a - \log b
$$

把它套进去：

$$
\log \frac{\exp(z_i)}
{\sum_j \exp(z_j)}
=
\log \exp(z_i)
-
\log \sum_j \exp(z_j)
$$

其中第一项还能继续简化，因为 $\log$ 和 $\exp$ 是互相抵消的反函数：

$$
\log \exp(z_i)
=
z_i
$$

所以：

$$
\log p_i
=
z_i - \log \sum_j \exp(z_j)
$$

也就是：

$$
\mathrm{log\_softmax}(z)_i
=
z_i - \mathrm{LSE}(z)
$$

### 3.2 数值例子

如果：

$$
z=[2,1,0]
$$

那么：

$$
\mathrm{LSE}(z)
=
\log(\exp(2)+\exp(1)+\exp(0))
\approx
2.408
$$

所以：

$$
\mathrm{log\_softmax}(z)
\approx
[2-2.408,\;1-2.408,\;0-2.408]
$$

即：

$$
[-0.408,\;-1.408,\;-2.408]
$$

这些值就是每个 token 的 logprob。

logprob 不是概率本身。把这些 logprob 再取 `exp`，才会回到普通概率空间，并且概率总和为 $1$。

## 4. 为什么不用 softmax 再 log

学习时可以这样理解：`softmax + log` 会先进入普通概率空间，再回到 log 空间；`log_softmax` 则一直在更稳定的 log 空间里计算。

### 4.1 不稳定写法

不推荐：

```python
probs = torch.softmax(logits, dim=-1)
logprobs = torch.log(probs)
```

如果某个概率因为下溢变成 `0.0`，再取 log 就会得到 `-inf`。

### 4.2 推荐写法

推荐：

```python
logprobs = torch.log_softmax(logits, dim=-1)
```

它会使用稳定的 LogSumExp 思路：

```text
log_softmax(z)_i = z_i - logsumexp(z)
```

这样可以避免先算出极小概率，再对它取 log。

## 5. 在 LLM/SFT 里的实践

学习时可以这样理解：语言模型训练通常从 logits 出发，最后只需要正确 token 的 logprob。`log_softmax + gather` 是从 logits 到 token loss 的关键路径。

### 5.1 目标 token 的 logprob

给定 logits 和目标 token id：

```python
logprobs = torch.log_softmax(logits, dim=-1)
target_logprob = logprobs.gather(dim=-1, index=target_ids.unsqueeze(-1))
target_logprob = target_logprob.squeeze(-1)
```

然后 NLL 是：

```python
token_loss = -target_logprob
```

这里通常假设 `logits` 的形状是 `[batch, seq, vocab]`，`target_ids` 的形状是 `[batch, seq]`。`gather` 需要 index 在最后一维上对齐，所以先用 `unsqueeze(-1)` 变成 `[batch, seq, 1]`。

### 5.2 和 cross entropy 的关系

`torch.nn.functional.cross_entropy` 内部本质上会做：

```text
logits
-> log_softmax
-> 取正确 token 的负 logprob
```

所以理解 LogSumExp 和 log_softmax，可以帮助你看懂 NLL、cross entropy、SFT loss 以及后续 PPO/RL 里的 token logprob 计算。
