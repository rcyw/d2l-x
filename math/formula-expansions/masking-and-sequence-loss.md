# Mask 与序列 Loss 平均

目标：理解 LLM/SFT/RL 训练中为什么需要 mask，以及序列 loss 平均时到底应该除以哪些 token。

## 1. 为什么需要 mask

学习时可以这样理解：训练样本里不是每个 token 都应该参与 loss。mask 就像一个开关，告诉训练代码“这个位置要不要算进去”。

### 1.1 常见场景

| mask 类型 | 作用 |
|---|---|
| attention mask | 区分真实 token 和 padding token，避免 padding 参与注意力计算 |
| loss mask | 控制哪些 token 参与 loss |
| response mask | SFT/RL 里只让 response 部分参与 loss |
| padding mask | 忽略补齐长度用的 pad token |

不同代码里名字可能不同，但核心问题都是：**哪些 token 应该参与当前目标的计算**。

### 1.2 数值例子

假设一个样本由 prompt、response 和 padding 组成：

| position | token type | should train? | mask |
|---:|---|---|---:|
| 1 | prompt | no | 0 |
| 2 | prompt | no | 0 |
| 3 | response | yes | 1 |
| 4 | response | yes | 1 |
| 5 | padding | no | 0 |

如果只训练 response，那么 loss mask 就是：

$$
m = [0,0,1,1,0]
$$

## 2. Masked loss 公式

学习时可以这样理解：每个 token 都有一个 token loss，但只有 mask 为 $1$ 的位置会被保留下来；mask 为 $0$ 的位置会被乘成 $0$。

### 2.1 常见公式

给定每个位置的 token loss：

$$
\ell_t = -\log p_\theta(y_t \mid x, y_{<t})
$$

以及 mask：

$$
m_t \in \{0,1\}
$$

masked mean loss 通常写成：

$$
\mathcal{L}
=
\frac{\sum_{t=1}^{T} m_t \ell_t}
{\sum_{t=1}^{T} m_t}
$$

### 2.2 符号含义

| 符号 | 含义 |
|---|---|
| $\ell_t$ | 第 $t$ 个 token 的 loss |
| $m_t$ | 第 $t$ 个位置是否参与 loss，$1$ 表示参与，$0$ 表示忽略 |
| $\sum_t m_t\ell_t$ | 只累加被选中的 token loss |
| $\sum_t m_t$ | 实际参与 loss 的 token 数量 |

分母不是总序列长度 $T$，而是参与训练的 token 数。

### 2.3 数值例子

假设：

$$
\ell = [0.2, 0.5, 1.0, 0.7, 3.0]
$$

mask 是：

$$
m = [0,0,1,1,0]
$$

那么：

$$
\sum_t m_t\ell_t
=
1.0 + 0.7
=
1.7
$$

参与 loss 的 token 数是：

$$
\sum_t m_t = 2
$$

所以平均 loss 是：

$$
\mathcal{L}
=
\frac{1.7}{2}
=
0.85
$$

注意最后一个 padding token 的 loss 是 $3.0$，但它的 mask 是 $0$，所以不会影响结果。

## 3. 为什么分母很重要

学习时可以这样理解：分母决定了 loss 的尺度。如果分母用错，模型看到的 loss 大小会被 prompt 长度或 padding 长度影响。

### 3.1 错误分母：除以总长度

如果上面的例子错误地除以总长度 $T=5$：

$$
\frac{1.7}{5}
=
0.34
$$

这会让 loss 看起来更小，但只是因为 prompt 和 padding 被算进了分母。

### 3.2 正确分母：除以有效 token 数

正确做法是除以：

$$
\sum_t m_t
$$

也就是实际参与训练的 token 数。这样不同样本即使 prompt 长度、padding 长度不同，loss 尺度也更可比。

### 3.3 防止除以 0

如果某个样本没有任何 token 参与 loss，那么：

$$
\sum_t m_t = 0
$$

代码里通常会加一个很小的 $\epsilon$，或者在 batch 级别保证至少有一个有效 token：

```python
loss = (token_loss * mask).sum() / mask.sum().clamp_min(1)
```

这里的 `clamp_min(1)` 只是防止分母为 $0$ 造成 `NaN` 的工程兜底。如果某个样本的 mask 全是 $0$，它本身并没有提供有效训练信号；更理想的做法是在数据构造或 batch 过滤阶段避免这种样本进入 loss 计算。

## 4. Prompt、Response 与 Padding

学习时可以这样理解：SFT 通常希望模型学习“如何回答”，而不是学习“把 prompt 也背出来”。因此很多训练会只在 response 上计算 loss。

### 4.1 Response-only loss

一个样本可以看成：

```text
[prompt tokens][response tokens][padding tokens]
```

如果只训练 response：

```text
prompt   -> mask 0
response -> mask 1
padding  -> mask 0
```

### 4.2 Attention mask 和 loss mask 的区别

attention mask 和 loss mask 不一定一样：

| mask | 控制什么 |
|---|---|
| attention mask | 这个位置是不是有效输入，padding 是否参与注意力计算 |
| loss mask | 这个位置要不要贡献 loss |

prompt token 通常可以被模型看到，所以 attention mask 是 $1$；但如果只训练 response，prompt token 的 loss mask 是 $0$。

在 decoder-only LLM 里，还会有 causal mask 控制“当前位置不能看未来 token”。它和这里说的 attention mask 不是一回事：causal mask 处理自回归方向，attention mask 通常处理 padding 是否有效。

## 5. 在代码里的形态

学习时可以这样理解：大多数训练代码最后都会把 token loss、mask 和平均分母组合起来。读源码时要重点确认 mask 来自哪里、shape 是什么、分母除的是什么。

### 5.1 常见代码

```python
logprobs = torch.log_softmax(logits, dim=-1)
target_logprobs = logprobs.gather(
    dim=-1,
    index=target_ids.unsqueeze(-1),
).squeeze(-1)

token_loss = -target_logprobs
masked_loss = token_loss * loss_mask
loss = masked_loss.sum() / loss_mask.sum().clamp_min(1)
```

这里通常假设：

| 张量 | shape |
|---|---|
| `logits` | `[batch, seq, vocab]` |
| `target_ids` | `[batch, seq]` |
| `target_logprobs` | `[batch, seq]` |
| `loss_mask` | `[batch, seq]` |

### 5.2 源码阅读检查点

读 SFT/RL 训练代码时，可以检查：

1. mask 是 response mask、loss mask 还是 attention mask。
2. prompt token 是否参与 loss。
3. padding token 是否被排除。
4. 分母是总 token 数，还是有效 token 数。
5. batch 内不同样本长度不同时，loss 是否仍然按有效 token 平均。
6. mask 全为 $0$ 的样本是被过滤掉，还是只靠 `clamp_min` 兜底。

只要这几个点清楚，很多 SFT/RL 里的 loss 计算就会变得非常直观。

### 5.3 两种 batch 平均口径

实际代码里常见两种平均方式。

第一种是按全 batch 的有效 token 平均：

```python
loss = (token_loss * loss_mask).sum() / loss_mask.sum().clamp_min(1)
```

这种写法让每个有效 token 的权重一样。response 更长的样本会贡献更多 token。

第二种是先算每个样本自己的平均 loss，再对 batch 求平均：

```python
per_sample_loss = (token_loss * loss_mask).sum(dim=1) / loss_mask.sum(dim=1).clamp_min(1)
loss = per_sample_loss.mean()
```

这种写法让每个样本的权重一样，不管 response 长短。读源码时需要确认采用的是哪一种口径，因为它会影响不同长度样本对训练目标的贡献。
