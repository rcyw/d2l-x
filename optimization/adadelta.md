# Adadelta 优化算法详解

## 1. 算法简介

Adadelta 是一种自适应学习率优化算法，是 [AdaGrad](./adagrad.md) 的改进版本。它解决了 AdaGrad 学习率单调递减的问题，使模型能够继续学习。Adadelta 有两个突出特点：

1. 减少了学习率适应的坐标数量
2. 不需要显式设置学习率参数，因为它使用参数变化量本身作为未来变化的校准标准

Adadelta 算法由 Matthew D. Zeiler 在 2012 年的论文中提出（`Zeiler.2012`）。

## 2. 算法工作原理

### 2.1 直观理解

想象一下，当你在学习一项新技能时，你会根据过去的学习经验来调整学习方法。在陡峭的学习曲线部分，你会小心谨慎地前进；而在平缓的部分，你可以更大胆地尝试。Adadelta 就像是这样一个智能学习系统，它能够：

- 记住过去梯度的情况（类似于你记住哪些知识点比较难）
- 记住过去参数调整的幅度（类似于你记住之前学习时用了多大的努力）
- 根据这两种记忆来决定当前的学习步骤

### 2.2 数学原理

Adadelta 算法使用两个状态变量：

1. $\mathbf{s}_t$ - 用于存储梯度平方的指数移动平均值（类似于梯度的二阶矩估计）
2. $\Delta\mathbf{x}_t$ - 用于存储参数变化量平方的指数移动平均值

> 注：在原文中使用"泄露平均值"（leaky average）这一术语，这实际上指的是指数移动平均值（exponential moving average, EMA），它给予近期数据更高的权重，而远期数据的权重会随时间呈指数衰减。

#### 梯度累积更新

首先，Adadelta 跟踪梯度的平方，类似于 RMSProp：

$$
\begin{aligned}
\mathbf{s}_t &= \rho \mathbf{s}_{t-1} + (1 - \rho) \mathbf{g}_t^2
\end{aligned}
$$

其中：
- $\mathbf{s}_t$ 是当前时刻的梯度平方累积
- $\mathbf{s}_{t-1}$ 是上一时刻的梯度平方累积
- $\rho$ 是衰减率（通常取 0.9 或 0.95）
- $\mathbf{g}_t$ 是当前批次的梯度

这个公式可以理解为：新的累积值 = 历史信息的保留部分 + 当前信息的采纳部分。

#### 参数更新规则

Adadelta 的参数更新使用经过调整的梯度 $\mathbf{g}_t'$：

$$
\begin{aligned}
\mathbf{x}_t &= \mathbf{x}_{t-1} - \mathbf{g}_t'
\end{aligned}
$$

#### 梯度调整计算

Adadelta 的关键创新在于如何计算调整后的梯度 $\mathbf{g}_t'$：

$$
\begin{aligned}
\mathbf{g}_t' &= \frac{\sqrt{\Delta\mathbf{x}_{t-1} + \epsilon}}{\sqrt{\mathbf{s}_t + \epsilon}} \odot \mathbf{g}_t
\end{aligned}
$$

其中：
- $\Delta\mathbf{x}_{t-1}$ 是上一时刻参数变化量平方的累积
- $\epsilon$ 是一个小常数（例如 $10^{-5}$），用于数值稳定性
- $\odot$ 表示按元素相乘（Hadamard 乘积）

这个公式实现了自适应学习率的核心思想：用历史参数变化的尺度来调整当前梯度。

#### 参数变化量累积更新

最后，我们需要更新参数变化量的累积：

$$
\begin{aligned}
\Delta\mathbf{x}_t &= \rho \Delta\mathbf{x}_{t-1} + (1 - \rho) {\mathbf{g}_t'}^2
\end{aligned}
$$

初始时，$\Delta\mathbf{x}_0 = 0$。

### 2.3 Adadelta 与 RMSProp 的区别

Adadelta 与 RMSProp 的主要区别在于梯度调整方式：

- RMSProp 使用学习率 $\eta$ 乘以标准化后的梯度：$\mathbf{g}_t' = \frac{\eta}{\sqrt{\mathbf{s}_t + \epsilon}} \odot \mathbf{g}_t$
- Adadelta 使用历史参数变化量代替固定学习率：$\mathbf{g}_t' = \frac{\sqrt{\Delta\mathbf{x}_{t-1} + \epsilon}}{\sqrt{\mathbf{s}_t + \epsilon}} \odot \mathbf{g}_t$

这使得 Adadelta 不需要设置学习率参数，实现了真正的自适应优化。

## 3. 推导过程

Adadelta 的推导基于以下思想：

1. 首先从 AdaGrad 开始，它使用梯度平方和累积来调整学习率：$\mathbf{g}_t' = \frac{\eta}{\sqrt{\sum_{i=1}^t \mathbf{g}_i^2 + \epsilon}} \odot \mathbf{g}_t$

2. 由于 AdaGrad 中梯度平方和会无限增长，RMSProp 改用指数移动平均值：$\mathbf{s}_t = \rho \mathbf{s}_{t-1} + (1-\rho)\mathbf{g}_t^2$

3. Adadelta 进一步发展，注意到学习率 $\eta$ 与梯度的单位不匹配，为保持单位一致性，应当用参数变化量的平方根来替代 $\eta$：

   $$
   \begin{aligned}
   \mathbf{g}_t' &= \frac{\sqrt{E[\Delta\mathbf{x}^2]_{t-1} + \epsilon}}{\sqrt{E[\mathbf{g}^2]_t + \epsilon}} \odot \mathbf{g}_t
   \end{aligned}
   $$

   其中 $E[\Delta\mathbf{x}^2]_{t-1}$ 是参数变化量平方的指数移动平均值。

4. 最后，我们需要更新这个平均值：$E[\Delta\mathbf{x}^2]_t = \rho E[\Delta\mathbf{x}^2]_{t-1} + (1-\rho)(\Delta\mathbf{x}_t)^2$，其中 $\Delta\mathbf{x}_t = -\mathbf{g}_t'$

这种推导确保了算法在不同尺度的参数和梯度上都能良好工作。

## 4. 代码实现

Adadelta 需要为每个变量维护两个状态变量：$\mathbf{s}_t$ 和 $\Delta\mathbf{x}_t$。以下是其 PyTorch 实现：

```python
import torch
import sys
import os

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# Import necessary functions
from x.optimization.optimization import *


def init_adadelta_states(feature_dim):
    s_w, s_b = torch.zeros((feature_dim, 1)), torch.zeros(1)
    delta_w, delta_b = torch.zeros((feature_dim, 1)), torch.zeros(1)
    return ((s_w, delta_w), (s_b, delta_b))

def adadelta(params, states, hyperparams):
    rho, eps = hyperparams['rho'], 1e-5
    for p, (s, delta) in zip(params, states):
        with torch.no_grad():
            # In-place updates via [:]
            s[:] = rho * s + (1 - rho) * torch.square(p.grad)
            g = (torch.sqrt(delta + eps) / torch.sqrt(s + eps)) * p.grad
            p[:] -= g
            delta[:] = rho * delta + (1 - rho) * g * g
        p.grad.data.zero_()
```

### 4.1 参数选择与实验

对于每次参数更新，选择 $\rho = 0.9$ 相当于信息有 10 个半衰期，这意味着约 10 步后历史信息的权重降至初始值的一半：

```python
data_iter, feature_dim = get_data_ch11(batch_size=10)
train_ch11(adadelta, init_adadelta_states(feature_dim),
           {'rho': 0.9}, data_iter, feature_dim);
```

输出：
```log
loss: 0.243, 0.014 sec/epoch
```

### 4.2 PyTorch 内置实现

为了简洁，我们也可以直接使用 PyTorch 内置的 Adadelta 优化器：

```python
trainer = torch.optim.Adadelta
train_concise_ch11(trainer, {'rho': 0.9}, data_iter)
```

输出：
```log
loss: 0.243, 0.013 sec/epoch
```

## 5. 优缺点分析

### 优点：
- 不需要设置学习率，减少了超参数调整的工作
- 对初始条件和梯度波动不敏感
- 适应不同参数的缩放和单位
- 在 RNN 和 CNN 等复杂模型上表现良好

### 缺点：
- 计算复杂度略高，需要维护两个状态变量
- 在某些情况下可能收敛较慢
- 对于稀疏梯度的问题可能不如 Adam 等其他优化器表现好

## 6. 小结

- Adadelta 通过参数自身的变化率来自适应调整更新步长，无需设置学习率参数
- 该算法使用两个状态变量：一个跟踪梯度平方的指数移动平均值，另一个跟踪参数变化量平方的指数移动平均值
- Adadelta 使用指数移动平均来平滑梯度和参数变化的信息，避免了 AdaGrad 中学习率过早衰减的问题
- 在实践中，Adadelta 是一种稳健的优化算法，特别适合在不确定适合学习率范围的情况下使用

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_optimization/adadelta.md)。本篇为 D2L-x 整理的学习笔记。
