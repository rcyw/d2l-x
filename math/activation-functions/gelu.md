# GELU

目标：理解 GELU 如何把 ReLU 的硬阈值变成平滑门控，以及为什么它常出现在 Transformer 和 LLM 的前馈网络中。

GELU 可以先理解成“按输入大小决定保留多少”的激活函数。ReLU 是 $x>0$ 就全部通过、$x\le0$ 就截断；GELU 则用标准正态 CDF 计算出的平滑权重乘回输入，让小负数、小正数附近的变化更柔和。这里的权重不是模型预测概率，而是由输入 $x$ 决定的固定函数值。

## 1. 核心直觉和符号

学习 GELU 时，可以把它看成一个输入相关的门控函数：

```text
pre-activation x -> smooth gate Phi(x) -> x * Phi(x)
```

| 符号 | 含义 |
|---|---|
| $x$ | 激活函数的输入，可以是一个标量或张量里的某个元素 |
| $\operatorname{GELU}(x)$ | GELU 处理后的输出 |
| $\Phi(x)$ | 标准正态分布的累积分布函数，也就是 $P(Z \le x)$ |
| $Z$ | 标准正态随机变量，$Z \sim \mathcal{N}(0,1)$ |

直觉上，$\Phi(x)$ 是一个从 $0$ 平滑增加到 $1$ 的门。$x$ 越大，门越接近完全打开；$x$ 越小，门越接近关闭。它借用了概率分布的 CDF 形状，但在激活函数里只是一个确定性的门控权重。

## 2. 它解决什么问题

ReLU 在 $0$ 附近是一个硬切换：

$$
\operatorname{ReLU}(-0.1)=0
$$

$$
\operatorname{ReLU}(0.1)=0.1
$$

输入只差 $0.2$，一个被完全截断，一个被完全保留。这个硬阈值很简单有效，但在 Transformer 的前馈网络里，实践中常使用更平滑的激活函数，让靠近边界的信号以更柔和的方式进入下一层。

GELU 的做法是给输入乘上一个平滑门：

| $x$ | ReLU 输出 | GELU 门 $\Phi(x)$ | GELU 输出 $x\Phi(x)$ |
|---:|---:|---:|---:|
| $-0.1$ | $0$ | $\approx 0.460$ | $\approx -0.046$ |
| $0$ | $0$ | $0.500$ | $0$ |
| $0.1$ | $0.1$ | $\approx 0.540$ | $\approx 0.054$ |

这说明 GELU 不是简单地问“输入是否大于 $0$”，而是用一个平滑函数决定“这个输入保留多少”。在 $0$ 附近，它更像一个软门。

## 3. 公式和近似写法

GELU 的常见定义是：

$$
\operatorname{GELU}(x)
=
x\Phi(x)
$$

其中：

$$
\Phi(x)
=
P(Z \le x),
\quad
Z \sim \mathcal{N}(0,1)
$$

实际实现里也常见 tanh 近似：

$$
\operatorname{GELU}(x)
\approx
\frac{1}{2}x
\left[
1+
\tanh\left(
\sqrt{\frac{2}{\pi}}
\left(x+0.044715x^3\right)
\right)
\right]
$$

这个近似避免直接计算正态分布 CDF，工程上更方便。PyTorch 的 `torch.nn.functional.gelu` 可以通过 `approximate="tanh"` 使用这个近似。

## 4. 数值例子

把几个输入代入 GELU：

| $x$ | $\Phi(x)$ | $\operatorname{GELU}(x)$ | ReLU 输出 |
|---:|---:|---:|---:|
| $-3$ | $\approx 0.001$ | $\approx -0.004$ | $0$ |
| $-1$ | $\approx 0.159$ | $\approx -0.159$ | $0$ |
| $0$ | $0.500$ | $0$ | $0$ |
| $1$ | $\approx 0.841$ | $\approx 0.841$ | $1$ |
| $3$ | $\approx 0.999$ | $\approx 2.996$ | $3$ |

可以看到：很大的正数几乎原样通过，很大的负数几乎被压到 $0$ 附近，而中间区域是平滑过渡。

## 5. 导数与梯度传播

GELU 的导数比 ReLU 和 Leaky ReLU 稍复杂。因为：

$$
\operatorname{GELU}(x)=x\Phi(x)
$$

根据乘法法则：

$$
\frac{d}{dx}\operatorname{GELU}(x)
=
\Phi(x) + x\phi(x)
$$

其中 $\phi(x)$ 是标准正态分布的概率密度函数。

几个位置的梯度大致是：

| $x$ | GELU 输出 | GELU 导数 |
|---:|---:|---:|
| $-1$ | $\approx -0.159$ | $\approx -0.083$ |
| $0$ | $0$ | $0.5$ |
| $1$ | $\approx 0.841$ | $\approx 1.083$ |

这和 ReLU 很不同：GELU 在 $0$ 附近不是从 $0$ 突然跳到 $1$，而是平滑变化。因为 GELU 的曲线在负区间有一个很浅的下凹区域，所以某些负输入处导数可能略小于 $0$；这属于 GELU 曲线形状的一部分。

## 6. 在神经网络里的实践

GELU 常用于 Transformer 的前馈网络。一个典型结构是：

```text
hidden state -> linear up-projection -> GELU -> linear down-projection
```

PyTorch 里常见写法：

```python
import torch
import torch.nn.functional as F

x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
y = F.gelu(x)
```

如果想使用 tanh 近似：

```python
y = F.gelu(x, approximate="tanh")
```

一个常见案例是 Transformer FFN：线性层先把 hidden state 映射到更高维空间，GELU 再对每个中间特征做平滑门控。相比 ReLU 的硬截断，GELU 让接近 $0$ 的特征有更细腻的过渡，这也是 BERT、GPT-2 等 Transformer 模型中常见的激活选择之一。

配套演示：[gelu.ipynb](gelu.ipynb)。
