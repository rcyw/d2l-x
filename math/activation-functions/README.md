# 激活函数

本目录用于拆解神经网络里常见的激活函数。每个主题都包含一篇说明文档和一个可运行 notebook，方便同时学习公式、图像和代码实践。

## 推荐阅读顺序

学习时建议先看导数与梯度传播，理解为什么激活函数不只影响前向输出，也影响反向传播。然后看最常用、最直观的 ReLU，再看 Leaky ReLU 和 ELU 如何处理 ReLU 的负区间问题，然后看 GELU 和 SiLU/Swish 如何把硬阈值变成平滑门控，最后看会把数值压到固定区间的 sigmoid 和 tanh。理解 sigmoid 之后，可以继续看 GLU、GEGLU、SwiGLU 这类显式门控结构：

```text
导数与梯度传播
-> ReLU
-> Leaky ReLU
-> ELU
-> GELU
-> SiLU / Swish
-> Sigmoid
-> Tanh
-> GLU
-> GEGLU / SwiGLU
```

这个顺序背后的逻辑是：先理解局部导数如何控制梯度通过，再理解分段线性激活如何保留正值、截断负值，再理解负区间保留小梯度或平滑饱和的 ReLU 变体，然后理解现代网络里常见的平滑门控，接着用 SiLU/Swish 衔接 sigmoid 门控本身，再理解 sigmoid 和 tanh 这类平滑压缩函数如何产生饱和区、导数变小和输出范围约束，最后把 sigmoid、GELU、SiLU 用到 GLU、GEGLU、SwiGLU 这类显式门控结构里。

## 阅读入口

| 主题 | 说明 | 演示 |
|---|---|---|
| [导数与梯度传播](derivatives-and-gradients.md) | 解释激活函数的局部导数如何影响反向传播和训练信号 | [notebook](derivatives-and-gradients.ipynb) |
| [ReLU](relu.md) | 分段线性激活，保留正值、截断负值 | [notebook](relu.ipynb) |
| [Leaky ReLU](leaky-relu.md) | 给负区间保留小斜率，缓解 dead ReLU 问题 | [notebook](leaky-relu.ipynb) |
| [ELU](elu.md) | 负区间平滑趋近有限下界，保留负激活差异 | [notebook](elu.ipynb) |
| [GELU](gelu.md) | 用正态 CDF 做平滑门控，常见于 Transformer FFN | [notebook](gelu.ipynb) |
| [SiLU / Swish](silu-swish.md) | 用 sigmoid 门控输入本身，形成平滑非单调激活 | [notebook](silu-swish.ipynb) |
| [Sigmoid](sigmoid.md) | 将实数压到 $(0, 1)$，常用于概率直觉 | [notebook](sigmoid.ipynb) |
| [Tanh](tanh.md) | 将实数压到 $(-1, 1)$，输出以 $0$ 为中心 | [notebook](tanh.ipynb) |
| [GLU](glu.md) | 将 value 与 sigmoid gate 相乘，按特征维度控制信息放行 | [notebook](glu.ipynb) |
| [GEGLU 与 SwiGLU](geglu-swiglu.md) | 将 value 与 GELU 或 SiLU gate 相乘，形成门控前馈网络 | [notebook](geglu-swiglu.ipynb) |

## 使用方式

每个主题都包含一个 Markdown 文档和一个同名 notebook。建议先读 Markdown 建立函数、导数和训练直觉，再运行 notebook 观察曲线和数值变化。

新增激活函数主题时，优先保持下面的节奏：

1. 先说明输入输出直觉和输出范围。
2. 明确它解决的问题：没有这个函数会怎样。
3. 给出公式或分段形式。
4. 用表格、数值或图像给具体案例。
5. 解释导数和梯度传播特点。
6. 最后连接到神经网络中的用途、限制和 PyTorch 写法。
