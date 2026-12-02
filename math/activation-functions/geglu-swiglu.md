# GEGLU 与 SwiGLU

目标：理解 GEGLU 和 SwiGLU 如何把 GLU 的 sigmoid gate 换成 GELU 或 SiLU gate，并用于门控前馈网络。

GEGLU 和 SwiGLU 可以看成 GLU 思路在 Transformer 前馈网络中的扩展。GLU 使用 $\sigma(b)$ 控制 value 分支；GEGLU 使用 $\operatorname{GELU}(b)$，SwiGLU 使用 $\operatorname{SiLU}(b)$。它们不是普通的单输入逐点激活函数，而是把中间表示拆成 value 和 gate 两路，再逐元素相乘的门控结构。

## 1. 核心直觉和符号

普通前馈网络常见路径是：

```text
hidden state -> up projection -> activation -> down projection
```

门控前馈网络把中间层变成两路：

```text
hidden state -> up projection -> split into value a and gate b
output = value a * activated gate
```

| 符号 | 含义 |
|---|---|
| $x$ | 输入 hidden state |
| $a$ | value 分支，承载准备传递的内容 |
| $b$ | gate 分支，决定每个特征如何被放行或抑制 |
| $\odot$ | 逐元素乘法 |

直觉上，$a$ 负责“传什么”，$b$ 负责“传多少”。GLU 的 gate 范围在 $(0,1)$；GEGLU 和 SwiGLU 的 gate 不再被限制在 $(0,1)$，因此既能抑制，也能放大，还可能翻转符号。

## 2. 它解决什么问题

普通 FFN 对每个中间特征只做一个固定形状的逐点非线性：

$$
y = \operatorname{GELU}(z)
$$

问题是：这个写法只有一条中间分支。某个特征是否应该通过，完全由它自己的 pre-activation $z$ 决定。门控 FFN 则额外学习一条 gate 分支，让模型用另一路特征来调制 value 分支：

$$
y = a \odot g(b)
$$

看一个小例子。假设 value 分支是：

$$
a=[2,\,-1,\,0.5]
$$

gate 分支是：

$$
b=[-2,\,0,\,2]
$$

不同 gate 会得到不同输出：

| 位置 | value $a$ | gate logit $b$ | GELU gate | GEGLU 输出 | SiLU gate | SwiGLU 输出 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | $2$ | $-2$ | $\approx -0.046$ | $\approx -0.091$ | $\approx -0.238$ | $\approx -0.477$ |
| 2 | $-1$ | $0$ | $0$ | $0$ | $0$ | $0$ |
| 3 | $0.5$ | $2$ | $\approx 1.954$ | $\approx 0.977$ | $\approx 1.762$ | $\approx 0.881$ |

如果不用门控，value 分支会直接进入下一层；使用 GEGLU 或 SwiGLU 后，同一个 value 可以被 gate 分支动态缩小、放大，甚至改变符号。这给 FFN 增加了一种按特征组合信息的能力。

## 3. 公式和形状变化

GEGLU 的常见写法是：

$$
\operatorname{GEGLU}(a,b)
=
a \odot \operatorname{GELU}(b)
$$

SwiGLU 的常见写法是：

$$
\operatorname{SwiGLU}(a,b)
=
a \odot \operatorname{SiLU}(b)
$$

这里的 $\operatorname{SiLU}$ 可以理解成 $\beta=1$ 时的 Swish gate：

$$
\operatorname{SiLU}(b)=b\sigma(b)
$$

如果从 hidden state $x$ 出发，常见实现会先产生两路中间表示：

$$
a = xW_a + c_a
$$

$$
b = xW_b + c_b
$$

然后相乘：

$$
h = a \odot g(b)
$$

最后再投影回模型维度：

$$
y = hW_o + c_o
$$

如果使用一个线性层一次性产生 $[a,b]$，那么中间最后一维通常是 $2d$，拆开后每路是 $d$。这和 GLU 一样，都会在门控之后把最后一维从 $2d$ 变回 $d$。

## 4. 数值例子

继续使用：

$$
a=[2,\,-1,\,0.5],
\quad
b=[-2,\,0,\,2]
$$

GEGLU：

$$
a\odot\operatorname{GELU}(b)
\approx
[-0.091,\,0,\,0.977]
$$

SwiGLU：

$$
a\odot\operatorname{SiLU}(b)
\approx
[-0.477,\,0,\,0.881]
$$

| value $a_i$ | gate $b_i$ | $\operatorname{GELU}(b_i)$ | GEGLU | $\operatorname{SiLU}(b_i)$ | SwiGLU |
|---:|---:|---:|---:|---:|---:|
| $2$ | $-2$ | $\approx -0.046$ | $\approx -0.091$ | $\approx -0.238$ | $\approx -0.477$ |
| $-1$ | $0$ | $0$ | $0$ | $0$ | $0$ |
| $0.5$ | $2$ | $\approx 1.954$ | $\approx 0.977$ | $\approx 1.762$ | $\approx 0.881$ |

这个例子里，第三个 value 只有 $0.5$，但 gate 为 $2$ 时，GELU 和 SiLU gate 都大于 $1$，所以输出被放大。第一个 value 为正，但 gate 为负时，输出反而变成负数。这就是它们和 sigmoid GLU 的重要差别。

## 5. 导数与梯度传播

对一般门控形式：

$$
y_i = a_i g(b_i)
$$

value 分支的梯度是：

$$
\frac{\partial y_i}{\partial a_i}
=
g(b_i)
$$

gate 分支的梯度是：

$$
\frac{\partial y_i}{\partial b_i}
=
a_i g'(b_i)
$$

这说明 gate 函数不只影响前向输出，也影响两条分支的梯度。GEGLU 中 $g=\operatorname{GELU}$，SwiGLU 中 $g=\operatorname{SiLU}$。因为 GELU 和 SiLU 在 $0$ 附近平滑，并且正区间不会饱和到 $1$，所以 gate 分支可以提供比 sigmoid gate 更开放的放大空间。

## 6. 在神经网络里的实践

GEGLU 和 SwiGLU 常用于门控 FFN。概念结构可以写成：

```text
x -> linear_value -> a
x -> linear_gate  -> b
h = a * activation(b)
y = linear_out(h)
```

PyTorch 里可以手动写：

```python
import torch
import torch.nn.functional as F

x = torch.randn(2, 4)
up = torch.nn.Linear(4, 16)
value, gate = up(x).chunk(2, dim=-1)

geglu = value * F.gelu(gate)
swiglu = value * F.silu(gate)
```

如果使用一个投影层一次性产生两路：

```python
projected = torch.randn(2, 16)
value, gate = projected.chunk(2, dim=-1)
swiglu = value * F.silu(gate)
```

实践中最容易混淆的一点是：GEGLU 和 SwiGLU 的输出维度等于 value 分支维度，而不是拼接后的两倍维度。它们通常会先扩展到更宽的中间维度，再经过门控乘法和输出投影回到模型维度。

配套演示：[geglu-swiglu.ipynb](geglu-swiglu.ipynb)。
