# SiLU / Swish

目标：理解 SiLU 如何用 sigmoid 给输入本身做平滑门控，以及为什么它也被称为 $\beta=1$ 时的 Swish。

SiLU 可以先理解成“输入乘上自己的 sigmoid 门”。ReLU 是用 $0$ 做硬阈值，GELU 是用标准正态 CDF 做平滑门控；SiLU 则直接使用 sigmoid 作为门控函数。

## 1. 核心直觉和符号

SiLU 的门控路径很直接：

```text
pre-activation x -> sigmoid(x) -> x * sigmoid(x)
```

| 符号 | 含义 |
|---|---|
| $x$ | 激活函数的输入，可以是一个标量或张量里的某个元素 |
| $\operatorname{SiLU}(x)$ | SiLU 处理后的输出 |
| $\sigma(x)$ | sigmoid 函数，输出范围是 $(0,1)$ |
| $\beta$ | Swish 里的可选缩放系数 |

直觉上，$\sigma(x)$ 是一个从 $0$ 平滑增加到 $1$ 的门。输入越大，门越打开；输入越小，门越关闭。这里的门控值是确定性函数值，不是模型预测概率。

## 2. 它解决什么问题

ReLU 和 Leaky ReLU 都是分段线性函数，规则很清楚，但在 $0$ 附近仍然有硬切换。GELU 和 SiLU 这类平滑激活函数的目标，是让这个切换更柔和。

看 $0$ 附近的输入：

| $x$ | ReLU 输出 | sigmoid 门 $\sigma(x)$ | SiLU 输出 $x\sigma(x)$ |
|---:|---:|---:|---:|
| $-0.1$ | $0$ | $\approx 0.475$ | $\approx -0.048$ |
| $0$ | $0$ | $0.500$ | $0$ |
| $0.1$ | $0.1$ | $\approx 0.525$ | $\approx 0.052$ |

这说明 SiLU 在 $0$ 附近不是突然打开，而是用 sigmoid 门控平滑过渡。它也不会像 ReLU 那样把所有负输入都压成 $0$，而是保留少量负输出。

## 3. 公式和 Swish 的关系

SiLU 的公式是：

$$
\operatorname{SiLU}(x)
=
x\sigma(x)
$$

其中：

$$
\sigma(x)
=
\frac{1}{1+\exp(-x)}
$$

Swish 常写成：

$$
\operatorname{Swish}(x)
=
x\sigma(\beta x)
$$

当 $\beta=1$ 时：

$$
\operatorname{Swish}(x)
=
x\sigma(x)
=
\operatorname{SiLU}(x)
$$

因此在很多实践语境里，SiLU 和 Swish 会被放在一起讨论。PyTorch 里的 `silu` 对应的是 $\beta=1$ 的版本。

## 4. 数值例子

把几个输入代入 SiLU：

| $x$ | $\sigma(x)$ | $\operatorname{SiLU}(x)$ | ReLU 输出 |
|---:|---:|---:|---:|
| $-3$ | $\approx 0.047$ | $\approx -0.142$ | $0$ |
| $-1$ | $\approx 0.269$ | $\approx -0.269$ | $0$ |
| $0$ | $0.500$ | $0$ | $0$ |
| $1$ | $\approx 0.731$ | $\approx 0.731$ | $1$ |
| $3$ | $\approx 0.953$ | $\approx 2.858$ | $3$ |

很大的正数几乎原样通过，因为 sigmoid 门接近 $1$。很小的负数会保留一点负值；很大的负数会被压到接近 $0$。

## 5. 导数与梯度传播

SiLU 的导数可以由乘法法则得到：

$$
\frac{d}{dx}\operatorname{SiLU}(x)
=
\sigma(x) + x\sigma(x)(1-\sigma(x))
$$

几个位置的梯度大致是：

| $x$ | SiLU 输出 | SiLU 导数 |
|---:|---:|---:|
| $-1$ | $\approx -0.269$ | $\approx 0.072$ |
| $0$ | $0$ | $0.5$ |
| $1$ | $\approx 0.731$ | $\approx 0.928$ |

和 ReLU 相比，SiLU 的梯度在 $0$ 附近平滑变化。和 GELU 类似，SiLU 也有一个很浅的负区间下凹区域，所以某些更负的输入处导数可能略小于 $0$。

## 6. 在神经网络里的实践

SiLU 常用于现代卷积网络和一些前馈网络结构。它的优点是平滑、非单调，并且可以直接复用 sigmoid 的门控直觉。

PyTorch 里常见写法：

```python
import torch
import torch.nn.functional as F

x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
y = F.silu(x)
```

如果写成模块形式，也可以使用：

```python
activation = torch.nn.SiLU()
y = activation(x)
```

如果想手动写出 Swish 的 $\beta$ 版本：

```python
beta = 1.5
y = x * torch.sigmoid(beta * x)
```

一个常见案例是隐藏层激活：线性层先产生一组中间特征，SiLU 再用 sigmoid 门决定每个特征保留多少。相比 ReLU，SiLU 在 $0$ 附近过渡更平滑；相比 sigmoid 本身，SiLU 不会把输出限制在 $(0,1)$，正区间仍然可以随输入继续增大。

配套演示：[silu-swish.ipynb](silu-swish.ipynb)。
