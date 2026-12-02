# Leaky ReLU

目标：理解 Leaky ReLU 如何在保留 ReLU 简单分段结构的同时，让负区间也保留一条很小的梯度通道，从而缓解 dead ReLU 问题。

Leaky ReLU 可以先理解成“漏一点的 ReLU”：正数仍然原样通过，负数不再直接变成 $0$，而是乘上一个很小的斜率。这个小斜率通常记作 $\alpha$，例如 $\alpha=0.01$。

## 1. 核心直觉和符号

学习 Leaky ReLU 时，可以把它和 ReLU 放在一起看。ReLU 的负区间输出和梯度都是 $0$；Leaky ReLU 的负区间输出是一个很小的负值，梯度也是一个很小的正数。

| 符号 | 含义 |
|---|---|
| $x$ | 激活函数的输入，可以是一个标量或张量里的某个元素 |
| $\operatorname{LeakyReLU}(x)$ | Leaky ReLU 处理后的输出 |
| $\alpha$ | 负区间斜率，通常满足 $0 < \alpha < 1$，常见取值如 $0.01$ 或 $0.1$ |

直觉上：

```text
pre-activation x -> Leaky ReLU -> activation a
```

当 $x>0$ 时，它像 ReLU；当 $x<0$ 时，它不是完全关掉，而是保留一条很窄的通道。

## 2. 它解决什么问题

ReLU 的一个问题是：负区间梯度为 $0$。如果某个神经元长期落在负区间，它可能几乎收不到更新信号，变成 dead ReLU。

看一个很小的例子。假设某个神经元当前的 pre-activation 是：

$$
x=-2
$$

用 ReLU：

$$
\operatorname{ReLU}(-2)=0
$$

反向传播时，这个位置的局部梯度也是：

$$
\frac{d}{dx}\operatorname{ReLU}(x)=0
$$

这意味着上游梯度会在这里被乘成 $0$。

如果使用 $\alpha=0.1$ 的 Leaky ReLU：

$$
\operatorname{LeakyReLU}(-2)=0.1 \times (-2)=-0.2
$$

局部梯度是：

$$
\frac{d}{dx}\operatorname{LeakyReLU}(x)=0.1
$$

如果上游梯度是 $5$，那么传给前一层的梯度分别是：

| 激活函数 | 局部梯度 | 传回前一层的梯度 |
|---|---:|---:|
| ReLU | $0$ | $5 \times 0 = 0$ |
| Leaky ReLU, $\alpha=0.1$ | $0.1$ | $5 \times 0.1 = 0.5$ |

这个 $0.5$ 虽然比 $5$ 小，但至少不是 $0$。它给参数留下了继续调整、把神经元拉回有效区域的机会。

## 3. 公式和分段展开

Leaky ReLU 的常见写法是：

$$
\operatorname{LeakyReLU}(x)
=
\max(\alpha x, x)
$$

展开成分段函数：

$$
\operatorname{LeakyReLU}(x)
=
\begin{cases}
x, & x > 0 \\
\alpha x, & x \le 0
\end{cases}
$$

其中 $\alpha$ 通常是一个小于 $1$ 的正数。$\alpha=0$ 时，Leaky ReLU 就退化成 ReLU。

## 4. 数值例子

使用 $\alpha=0.1$，把几个输入代入公式：

| $x$ | $\operatorname{ReLU}(x)$ | $\operatorname{LeakyReLU}(x)$ | 解释 |
|---:|---:|---:|---|
| $-2$ | $0$ | $-0.2$ | 负数保留小斜率 |
| $-0.5$ | $0$ | $-0.05$ | 仍然不是完全截断 |
| $0$ | $0$ | $0$ | 位于分段边界 |
| $1.5$ | $1.5$ | $1.5$ | 正数原样通过 |

如果输入是一个向量：

$$
x=[-2,\,-0.5,\,0,\,1.5]
$$

那么：

$$
\operatorname{LeakyReLU}(x)=[-0.2,\,-0.05,\,0,\,1.5]
$$

## 5. 导数与梯度传播

Leaky ReLU 的导数也很简单。

在 $x > 0$ 的区域：

$$
\frac{d}{dx}\operatorname{LeakyReLU}(x) = 1
$$

在 $x < 0$ 的区域：

$$
\frac{d}{dx}\operatorname{LeakyReLU}(x) = \alpha
$$

$x=0$ 处严格来说不可导，实践中框架会取一个约定值。例如 PyTorch 的 `leaky_relu` 在这个点会使用负区间斜率 `negative_slope`。

梯度传播直觉：

| 输入区域 | 前向输出 | 反向梯度 |
|---|---:|---:|
| $x > 0$ | $x$ | 原样传过，乘以 $1$ |
| $x < 0$ | $\alpha x$ | 保留小梯度，乘以 $\alpha$ |

这就是 Leaky ReLU 相比 ReLU 的主要差别：它仍然是分段线性函数，但负区间不再完全静音。

## 6. 在神经网络里的实践

Leaky ReLU 常用于担心 dead ReLU 的隐藏层，尤其是较深的 MLP 或卷积网络。它的输出不再像 ReLU 那样完全非负，因此下一层会看到少量负激活。

PyTorch 里常见写法：

```python
import torch
import torch.nn.functional as F

x = torch.tensor([-2.0, -0.5, 0.0, 1.5])
y = F.leaky_relu(x, negative_slope=0.1)
```

`negative_slope` 就是公式里的 $\alpha$。如果设得太小，它接近 ReLU；如果设得太大，负区间保留太多线性信号，截断效果会变弱。实践里可以从 `0.01` 或 `0.1` 开始尝试。

一个常见案例是卷积网络里的隐藏层。如果某些通道在训练早期经常输出负响应，ReLU 会把这些响应和梯度都压成 $0$；Leaky ReLU 则保留小的负响应和小梯度，让这些通道仍有机会继续调整。

配套演示：[leaky-relu.ipynb](leaky-relu.ipynb)。
