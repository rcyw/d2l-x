# ELU

目标：理解 ELU 如何在负区间使用平滑指数曲线，既保留非零梯度，又让负输出逐渐饱和到一个有限下界。

ELU 可以先理解成“负区间会弯下去并逐渐变平的 ReLU 变体”。ReLU 把负数直接截断为 $0$，Leaky ReLU 给负数保留一条固定小斜率；ELU 则让负区间输出平滑地接近 $-\alpha$。

## 1. 核心直觉和符号

ELU 的正区间和 ReLU 一样，输入大于 $0$ 时原样通过；区别在负区间。

| 符号 | 含义 |
|---|---|
| $x$ | 激活函数的输入，可以是一个标量或张量里的某个元素 |
| $\operatorname{ELU}(x)$ | ELU 处理后的输出 |
| $\alpha$ | 负区间饱和下界的尺度，常见取值是 $1.0$ |

直觉上：

```text
positive x -> pass through
negative x -> smooth negative value approaching -alpha
```

当 $x$ 很负时，ELU 不会继续线性下降，而是逐渐接近 $-\alpha$。

## 2. 它解决什么问题

ReLU 的负区间输出和梯度都是 $0$，可能带来 dead ReLU 问题。Leaky ReLU 通过小斜率缓解这个问题，但负区间仍然是一条直线，会随着输入变得更负而无限下降。

ELU 的目标是：负区间既保留梯度，又有一个平滑的有限下界。

使用 $\alpha=1$，比较几个输入：

| $x$ | ReLU 输出 | Leaky ReLU, $\alpha=0.1$ | ELU, $\alpha=1$ |
|---:|---:|---:|---:|
| $-3$ | $0$ | $-0.3$ | $\approx -0.950$ |
| $-1$ | $0$ | $-0.1$ | $\approx -0.632$ |
| $0$ | $0$ | $0$ | $0$ |
| $1$ | $1$ | $1$ | $1$ |

这里 ELU 的负输出不是全部压成 $0$，也不是一直线性下降，而是逐渐接近 $-1$。这让激活值可以有负输出，整体分布更容易靠近 $0$，同时避免负区间无限变小。

## 3. 公式和分段展开

ELU 的常见公式是：

$$
\operatorname{ELU}(x)
=
\begin{cases}
x, & x > 0 \\
\alpha(\exp(x)-1), & x \le 0
\end{cases}
$$

当 $x=0$ 时：

$$
\alpha(\exp(0)-1)=\alpha(1-1)=0
$$

所以两段在 $0$ 处是连续的。

当 $x$ 很小时，$\exp(x)$ 接近 $0$，因此：

$$
\alpha(\exp(x)-1)
\approx
\alpha(0-1)
=
-\alpha
$$

这就是 ELU 负区间有下界的原因。

## 4. 数值例子

使用 $\alpha=1$，把几个输入代入 ELU：

| $x$ | $\operatorname{ELU}(x)$ | 解释 |
|---:|---:|---|
| $-3$ | $\approx -0.950$ | 接近负饱和下界 $-1$ |
| $-1$ | $\approx -0.632$ | 负区间仍有变化 |
| $0$ | $0$ | 两段连接点 |
| $1$ | $1$ | 正数原样通过 |
| $3$ | $3$ | 正数原样通过 |

可以看到，ELU 的负区间不是硬截断，而是平滑地压到一个有限范围。

## 5. 导数与梯度传播

ELU 的导数也是分段的。

在 $x > 0$ 的区域：

$$
\frac{d}{dx}\operatorname{ELU}(x)=1
$$

在 $x < 0$ 的区域：

$$
\frac{d}{dx}\operatorname{ELU}(x)=\alpha\exp(x)
$$

当 $x=0$ 且 $\alpha=1$ 时，左导数和右导数都是 $1$，曲线在连接处比较平滑。如果 $\alpha \ne 1$，$0$ 点左右导数不同，实践中框架会采用一个约定值；例如 PyTorch 在这个点使用负区间一侧的梯度 $\alpha$。

几个位置的梯度大致是：

| $x$ | ELU 输出 | ELU 导数 |
|---:|---:|---:|
| $-3$ | $\approx -0.950$ | $\approx 0.050$ |
| $-1$ | $\approx -0.632$ | $\approx 0.368$ |
| $0$ | $0$ | $1$ |
| $1$ | $1$ | $1$ |

越靠近负饱和区，梯度越小；但在 $0$ 附近，负区间仍然有明显梯度。

## 6. 在神经网络里的实践

ELU 常用于希望保留负激活、缓解 dead ReLU，并让激活分布更接近零中心的隐藏层。它比 ReLU 和 Leaky ReLU 计算稍复杂，因为负区间需要计算 `exp`。

PyTorch 里常见写法：

```python
import torch
import torch.nn.functional as F

x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
y = F.elu(x, alpha=1.0)
```

模块形式：

```python
activation = torch.nn.ELU(alpha=1.0)
y = activation(x)
```

一个常见案例是 MLP 或卷积网络的隐藏层：如果 ReLU 让大量负响应变成 $0$，ELU 可以保留负响应的差异，并让这些负响应逐渐饱和到有限范围。这样下一层看到的激活分布可能更接近零中心，但代价是计算比 ReLU 略重。

配套演示：[elu.ipynb](elu.ipynb)。
