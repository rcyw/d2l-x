# Adam 优化算法：原理、实现与改进

在深度学习中，优化算法的选择至关重要，它直接影响模型的训练效率和最终性能。本文将详细介绍当前最流行的优化算法之一——Adam 算法，从基本原理到实现细节，再到它的改进版本 Yogi。

## 1. 优化算法的进化历程

在学习 Adam 算法之前，让我们先回顾一下优化算法的发展历程，这将帮助我们更好地理解 Adam 算法的创新之处：

- **梯度下降**：最基础的优化方法，使用整个数据集计算梯度
- **随机梯度下降（SGD）**：每次只使用一个样本更新，计算效率更高
- **小批量随机梯度下降（Mini-batch SGD）**：在 SGD 基础上使用小批量数据，平衡了计算效率和梯度估计的准确性
- **动量法（Momentum）**：引入"惯性"概念，累积过去梯度信息加速收敛
- **AdaGrad**：自适应调整学习率，对不同参数采用不同的学习率
- **RMSProp**：改进 AdaGrad，解决学习率过度衰减的问题

## 2. Adam 算法：集大成者

Adam 算法由 Kingma 和 Ba 在 2014 年提出，它巧妙地结合了动量法和 RMSProp 的优点，成为深度学习中最受欢迎的优化算法之一。

### 2.1 核心思想

Adam 算法可以看作是"自适应动量估计"（Adaptive Moment Estimation）的缩写。它的核心思想是：

1. 使用**动量**追踪梯度的一阶矩（均值）
2. 使用**二次矩**（方差）自适应调整每个参数的学习率
3. 引入**偏差修正**机制解决初始化问题

这就像一个既有记忆又会随机应变的智能驾驶系统：它会记住过去的行进方向（动量），同时根据道路的复杂程度（梯度方差）动态调整车速（学习率）。

### 2.2 数学形式化

Adam 算法使用指数加权移动平均值（EWMA）来估算梯度的动量和二次矩。具体来说，它维护两个状态变量：

$$
\begin{aligned}
    \mathbf{v}_t &= \beta_1 \mathbf{v}_{t-1} + (1 - \beta_1) \mathbf{g}_t \\
    \mathbf{s}_t &= \beta_2 \mathbf{s}_{t-1} + (1 - \beta_2) \mathbf{g}_t^2
\end{aligned}
$$

其中：

- $\mathbf{v}_t$ 表示动量（一阶矩估计）
- $\mathbf{s}_t$ 表示梯度平方的累积（二阶矩估计）
- $\mathbf{g}_t$ 是当前批次的梯度
- $\beta_1$ 和 $\beta_2$ 是控制历史信息衰减速度的超参数

这两个公式可以分别理解为：

1. 第一个等式跟踪梯度的**平均值**（动量）
2. 第二个等式跟踪梯度的**平方平均值**（与方差相关）

### 2.3 偏差修正

当我们初始化 $\mathbf{v}_0 = \mathbf{s}_0 = 0$ 时，这些估计在训练初期会有很大的偏差（偏向零）。为了解决这个问题，Adam 引入了偏差修正机制。

使用等比数列求和公式 $\sum_{i=0}^t \beta^i = \frac{1 - \beta^{t+1}}{1 - \beta}$，我们可以得到修正后的估计值：

$$
\hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_1^t} \quad \text{和} \quad \hat{\mathbf{s}}_t = \frac{\mathbf{s}_t}{1 - \beta_2^t}
$$

**推导过程**：
假设真实的梯度期望为 $\mathbb{E}[\mathbf{g}]$，当我们使用 EWMA 时：
$\mathbb{E}[\mathbf{v}_t] = (1-\beta_1)\sum_{i=0}^{t-1}\beta_1^i\mathbb{E}[\mathbf{g}_{t-i}] = (1-\beta_1)\mathbb{E}[\mathbf{g}]\sum_{i=0}^{t-1}\beta_1^i = (1-\beta_1^t)\mathbb{E}[\mathbf{g}]$

因此，通过除以 $(1-\beta_1^t)$，我们可以得到无偏估计。

### 2.4 参数更新规则

有了这些估计值，Adam 的参数更新规则为：

$$\mathbf{g}_t' = \frac{\eta \hat{\mathbf{v}}_t}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon}$$

$$\mathbf{x}_t = \mathbf{x}_{t-1} - \mathbf{g}_t'$$

其中：

- $\eta$ 是基础学习率
- $\epsilon$ 是一个很小的常数，用于数值稳定性（通常设为 $10^{-8}$ 或 $10^{-6}$）
- $\mathbf{x}_t$ 是模型参数

注意 Adam 与 RMSProp 的细微差别：

- Adam 使用修正后的动量 $\hat{\mathbf{v}}_t$ 而不是原始梯度
- 分母中的 $\epsilon$ 项位置不同：$\frac{1}{\sqrt{\hat{\mathbf{s}}_t} + \epsilon}$ vs $\frac{1}{\sqrt{\hat{\mathbf{s}}_t + \epsilon}}$

### 2.5 直观理解

想象一个在山地骑行的自行车手：

- 动量项 $\mathbf{v}_t$ 就像自行车的惯性，帮助骑手平稳前进并越过小坑洼
- 二次矩 $\mathbf{s}_t$ 就像自适应换挡系统，在陡峭的山坡（梯度大）时选择低挡（小步长），在平坦的路段（梯度小）时选择高挡（大步长）
- 偏差修正就像骑行初期的热身调整，确保刚开始时系统不会表现异常

### 2.6 超参数选择

Adam 算法通常使用以下默认值：

- $\beta_1 = 0.9$（动量衰减率）
- $\beta_2 = 0.999$（二次矩衰减率）
- $\epsilon = 10^{-8}$ 或 $10^{-6}$（数值稳定常数）
- 学习率 $\eta$ 通常在 $0.001$ 到 $0.01$ 之间

注意 $\beta_2$ 远大于 $\beta_1$，这意味着二次矩估计变化更慢，提供了更稳定的学习率调整。

## 3. Adam 算法实现

Adam 算法的 Python 实现相对直观。下面是使用 PyTorch 的实现：

```python
import torch
import sys
import os

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# 添加本节依赖的函数：get_data_ch11、train_ch11、train_concise_ch11 等
from x.optimization.optimization import *


def init_adam_states(feature_dim):
    v_w, v_b = torch.zeros((feature_dim, 1)), torch.zeros(1)
    s_w, s_b = torch.zeros((feature_dim, 1)), torch.zeros(1)
    return ((v_w, s_w), (v_b, s_b))

def adam(params, states, hyperparams):
    beta1, beta2, eps = 0.9, 0.999, 1e-6
    for p, (v, s) in zip(params, states):
        with torch.no_grad():
            v[:] = beta1 * v + (1 - beta1) * p.grad
            s[:] = beta2 * s + (1 - beta2) * torch.square(p.grad)
            v_bias_corr = v / (1 - beta1 ** hyperparams['t'])
            s_bias_corr = s / (1 - beta2 ** hyperparams['t'])
            p[:] -= hyperparams['lr'] * v_bias_corr / (torch.sqrt(s_bias_corr)
                                                       + eps)
        p.grad.data.zero_()
    hyperparams['t'] += 1
```

这个实现的每个步骤都与前面讨论的数学公式一一对应。我们还需要初始化状态变量并跟踪时间步 `t`，用于偏差修正计算。

### 3.1 训练示例

使用我们实现的 Adam 算法训练模型：

```python
data_iter, feature_dim = get_data_ch11(batch_size=10)
train_ch11(adam, init_adam_states(feature_dim),
               {'lr': 0.01, 't': 1}, data_iter, feature_dim);
```

输出：

```log
loss: 0.244, 0.015 sec/epoch
```

也可以直接使用 PyTorch 内置的 Adam 优化器：

```python
trainer = torch.optim.Adam
train_concise_ch11(trainer, {'lr': 0.01}, data_iter)
```

输出：

```log
loss: 0.254, 0.015 sec/epoch
```

## 4. Yogi：Adam 的改进版本

虽然 Adam 算法在大多数情况下表现良好，但研究表明在某些情况下它可能无法收敛，特别是当二次矩估计值急剧变化时。

### 4.1 Adam 的局限性

Reddi、Kale 和 Kumar(2019)指出，即使在凸优化问题中，当梯度变化剧烈导致 $\mathbf{s}_t$ 估计值不稳定时，Adam 也可能发散。这类似于导航系统过度反应于突然的道路变化，导致不稳定的驾驶。

### 4.2 Yogi 改进

Zaheer 等人(2018)提出了名为 Yogi 的改进方法，主要对二次矩的更新规则进行了修改。

首先，我们注意到 Adam 中的 $\mathbf{s}_t$ 更新可以重写为：

$$\mathbf{s}_t = \mathbf{s}_{t-1} + (1 - \beta_2) (\mathbf{g}_t^2 - \mathbf{s}_{t-1})$$

在这个形式中，当 $\mathbf{g}_t^2$ 值很大或更新稀疏时，$\mathbf{s}_t$ 可能过快地"忘记"历史信息。

Yogi 的核心改进是将更新差值 $(\mathbf{g}_t^2 - \mathbf{s}_{t-1})$ 替换为它的符号与原梯度平方的乘积：

$$\mathbf{s}_t = \mathbf{s}_{t-1} + (1 - \beta_2) \mathbf{g}_t^2 \odot \text{sign}(\mathbf{g}_t^2 - \mathbf{s}_{t-1})$$

其中 $\odot$ 表示元素级乘法，sign 表示符号函数。

这个改变使得更新的幅度只取决于当前梯度的大小，而方向由差值的符号决定，使算法对大梯度更加鲁棒。这就像开车时，不管坡度多陡，始终保持平稳的加速度，只根据是上坡还是下坡来决定是加速还是减速。

### 4.3 Yogi 实现

```python
def yogi(params, states, hyperparams):
    beta1, beta2, eps = 0.9, 0.999, 1e-3
    for p, (v, s) in zip(params, states):
        with torch.no_grad():
            v[:] = beta1 * v + (1 - beta1) * p.grad
            s[:] = s + (1 - beta2) * torch.sign(
                torch.square(p.grad) - s) * torch.square(p.grad)
            v_bias_corr = v / (1 - beta1 ** hyperparams['t'])
            s_bias_corr = s / (1 - beta2 ** hyperparams['t'])
            p[:] -= hyperparams['lr'] * v_bias_corr / (torch.sqrt(s_bias_corr)
                                                       + eps)
        p.grad.data.zero_()
    hyperparams['t'] += 1

data_iter, feature_dim = get_data_ch11(batch_size=10)
train_ch11(yogi, init_adam_states(feature_dim),
               {'lr': 0.01, 't': 1}, data_iter, feature_dim);
```

输出：

```log
loss: 0.245, 0.015 sec/epoch
```

## 5. 总结与实践建议

### 5.1 Adam 算法优势

- **自适应学习率**：不同参数有不同的学习率，适应不同的特征尺度
- **动量**：平滑优化过程，减少震荡
- **偏差修正**：解决训练初期的偏差问题
- **实用性**：默认超参数在大多数情况下工作良好

### 5.2 实践选择指南

- **一般情况**：首选 Adam，使用默认超参数（$\beta_1=0.9$, $\beta_2=0.999$, $\eta=0.001$）
- **高维稀疏问题**：考虑尝试 Yogi
- **训练不稳定时**：尝试减小学习率或增大批量大小
- **最终微调**：有时 SGD+动量在最终阶段可能提供更好的泛化性能

### 5.3 优化算法选择的整体观

没有一种优化算法在所有情况下都是最佳的。理解不同算法的优缺点，并根据具体问题选择合适的算法是深度学习实践中的重要技能。Adam 因其强大的自适应特性和相对稳健的表现，成为了大多数深度学习任务的首选算法。

Adam 算法是深度学习实践中的重要工具，掌握它的原理和使用方法将帮助你更高效地训练模型。同时，了解其局限性和改进版本（如 Yogi）也能让你在特定问题中做出更明智的选择。

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_optimization/adam.md)。本篇为 D2L-x 整理的学习笔记。
