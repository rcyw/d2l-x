# GLU

目标：理解 GLU 如何把线性输出拆成 value 和 gate 两部分，用 sigmoid gate 按特征维度控制信息放行。

GLU 是 Gated Linear Unit，中文常叫门控线性单元。它不像 ReLU、GELU、SiLU 那样只对一个输入 $x$ 做逐元素变换，而是把输入拆成两部分：一部分作为要传递的值，另一部分经过 sigmoid 变成门控系数。因此它更像一个小型门控结构，而不是普通的单输入激活函数。

## 1. 核心直觉和符号

GLU 的核心路径是：

```text
input -> linear projection -> split into value a and gate logits b
output = a * sigmoid(b)
```

| 符号 | 含义 |
|---|---|
| $a$ | value 分支，也就是准备传递的信息 |
| $b$ | gate logit 分支，用来决定每个位置放行多少 |
| $\sigma(b)$ | sigmoid gate，范围在 $(0,1)$ |
| $\odot$ | 逐元素乘法 |

直觉上，$a$ 是“内容”，$\sigma(b)$ 是“开关”。如果某个 gate 接近 $1$，对应内容几乎原样通过；如果 gate 接近 $0$，对应内容会被压小。

## 2. 它解决什么问题

普通线性层会把每个输出特征直接交给下一层：

$$
y = a
$$

问题是：线性层本身没有一个显式机制来按特征维度决定“这一路信息现在要不要放行”。当然后续层可以继续学习组合，但 GLU 把这个选择做成了一个直接的门控结构。

看一个小例子。假设 value 分支是：

$$
a=[2,\,-1,\,0.5]
$$

gate logit 分支是：

$$
b=[-4,\,0,\,4]
$$

经过 sigmoid：

$$
\sigma(b)\approx[0.018,\,0.5,\,0.982]
$$

于是 GLU 输出：

$$
a\odot\sigma(b)
\approx
[0.036,\,-0.5,\,0.491]
$$

| 位置 | value $a$ | gate logit $b$ | gate $\sigma(b)$ | GLU 输出 |
|---:|---:|---:|---:|---:|
| 1 | $2$ | $-4$ | $\approx 0.018$ | $\approx 0.036$ |
| 2 | $-1$ | $0$ | $0.5$ | $-0.5$ |
| 3 | $0.5$ | $4$ | $\approx 0.982$ | $\approx 0.491$ |

这说明 GLU 不是简单地“激活或不激活”某个标量，而是让模型为每个特征学习一个放行比例。

## 3. 公式和形状变化

GLU 的常见公式是：

$$
\operatorname{GLU}(a,b)
=
a \odot \sigma(b)
$$

如果从一个输入 $x$ 出发，通常先用线性层或卷积层产生两倍宽度的中间表示：

$$
[a,b] = xW + c
$$

然后沿特征维度拆开：

$$
a,b \in \mathbb{R}^{d}
$$

最后输出：

$$
y = a \odot \sigma(b)
$$

所以如果中间张量的最后一维是 $2d$，GLU 后的最后一维通常是 $d$。这是它和普通逐点激活函数的重要区别。使用 PyTorch 的 `F.glu` 时，被拆分的维度长度必须是偶数，否则无法平均分成 value 和 gate 两半。

## 4. 数值例子

继续使用：

$$
a=[2,\,-1,\,0.5],
\quad
b=[-4,\,0,\,4]
$$

逐元素计算：

| value $a_i$ | gate logit $b_i$ | sigmoid gate | output |
|---:|---:|---:|---:|
| $2$ | $-4$ | $\approx 0.018$ | $\approx 0.036$ |
| $-1$ | $0$ | $0.5$ | $-0.5$ |
| $0.5$ | $4$ | $\approx 0.982$ | $\approx 0.491$ |

同一个 value 会因为 gate 不同而被不同程度放行。比如 $a=2$ 本来很大，但 gate logit 为 $-4$ 时，它几乎被关掉。

## 5. 导数与梯度传播

GLU 有两条梯度路径。对：

$$
y = a \odot \sigma(b)
$$

如果只看某一个元素：

$$
y_i = a_i\sigma(b_i)
$$

对 value 分支：

$$
\frac{\partial y_i}{\partial a_i}
=
\sigma(b_i)
$$

对 gate logit 分支：

$$
\frac{\partial y_i}{\partial b_i}
=
a_i\sigma(b_i)(1-\sigma(b_i))
$$

这说明 gate 不只控制前向放行，也控制梯度传回 value 分支的比例。当 gate 接近 $0$ 时，value 分支收到的梯度也会很小；当 gate 接近 $1$ 时，value 分支梯度更容易通过。

## 6. 在神经网络里的实践

GLU 常见于需要显式门控的结构，例如卷积序列模型、RNN 变体，以及后来的门控前馈网络变体。它也是理解 GEGLU、SwiGLU 这类现代门控 FFN 的前置基础。

PyTorch 里可以使用 `torch.nn.functional.glu`。它会沿指定维度把输入拆成两半；这个维度的长度必须是偶数：

```python
import torch
import torch.nn.functional as F

x = torch.tensor([[2.0, -1.0, 0.5, -4.0, 0.0, 4.0]])
y = F.glu(x, dim=-1)
```

这里 `x` 的最后一维是 `6`，前 `3` 个数作为 value 分支，后 `3` 个数作为 gate logit 分支，所以输出最后一维是 `3`。

如果手动写：

```python
a, b = x.chunk(2, dim=-1)
y = a * torch.sigmoid(b)
```

这和 `F.glu(x, dim=-1)` 等价。

配套演示：[glu.ipynb](glu.ipynb)。
