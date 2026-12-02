# 随机梯度下降

在深度学习的优化方法中，随机梯度下降(Stochastic Gradient Descent, SGD)是一种基础且重要的算法。本章将深入探讨 SGD 的原理、特性及其在实践中的应用。

## 随机梯度下降的基本概念

### 从梯度下降到随机梯度下降

在[梯度下降](./gd.md)章节中，我们了解到梯度下降法是一种通过沿着目标函数的负梯度方向迭代更新参数，以寻找函数最小值的优化算法。然而，当训练数据集非常大时，计算整个数据集的梯度会变得计算成本很高。随机梯度下降正是为解决这一问题而生。

想象一下，如果我们要从城市的一端走到另一端，传统梯度下降就像是在每一步都站在高处观察全局地图后决定方向；而随机梯度下降则像是只看眼前的路标，虽然可能会走些弯路，但每一步的决策成本要低得多。

```python
import math
import torch
import sys
import os

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# 添加本节依赖的函数：show_trace_2d、train_2d 等
from x.optimization.optimization import *
```

## 随机梯度更新原理

### 目标函数的重新表达

在深度学习中，目标函数通常是训练数据集中每个样本的损失函数的平均值。给定一个包含 $n$ 个样本的训练数据集，我们可以将目标函数表示为：

$$f(\mathbf{x}) = \frac{1}{n} \sum_{i = 1}^n f_i(\mathbf{x})$$

其中 $f_i(\mathbf{x})$ 是与索引 $i$ 对应的训练样本的损失函数，$\mathbf{x}$ 是模型参数向量。

目标函数的梯度计算为：

$$\nabla f(\mathbf{x}) = \frac{1}{n} \sum_{i = 1}^n \nabla f_i(\mathbf{x})$$

### 计算复杂度分析

使用传统梯度下降法时，每次迭代需要计算所有 $n$ 个样本的梯度，计算复杂度为 $\mathcal{O}(n)$，随着样本数量 $n$ 的增加，计算成本线性增长。这在大规模数据集上变得非常耗时。

### 随机梯度下降的算法步骤

随机梯度下降通过在每次迭代中只随机选择一个样本来降低计算成本。具体来说，在每次迭代中：

1. 从数据集中随机均匀采样一个索引 $i \in \{1, 2, \ldots, n\}$
2. 仅计算该样本的梯度 $\nabla f_i(\mathbf{x})$
3. 使用该梯度更新参数 $\mathbf{x}$：

$$\mathbf{x}_{t+1} \leftarrow \mathbf{x}_t - \eta \nabla f_i(\mathbf{x}_t)$$

其中 $\mathbf{x}_t$ 是第 $t$ 次迭代的参数值，$\mathbf{x}_{t+1}$ 是更新后的参数值，$\eta$ 是学习率，控制每次更新的步长大小。

这样，每次迭代的计算复杂度从 $\mathcal{O}(n)$ 降低到 $\mathcal{O}(1)$，大大提高了算法效率。

### 随机梯度的无偏估计性质

随机梯度下降中的"随机性"来源于每次只选择一个（或一小批）样本计算梯度，而不是使用所有样本。重要的是，随机选择的梯度 $\nabla f_i(\mathbf{x})$ 是完整梯度 $\nabla f(\mathbf{x})$ 的无偏估计，因为：

$$\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \frac{1}{n} \sum_{i=1}^n \nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x})$$

这意味着平均而言，随机梯度与完整梯度指向相同的方向，只是带有一些随机波动。这种波动类似于在确定的道路上行走时偶尔的左右摇摆，虽然每一步可能不是最优的，但长期来看仍然朝着正确的方向前进。

### 随机梯度下降的可视化比较

下面，我们通过一个简单的例子来比较随机梯度下降与梯度下降的区别。我们将向梯度中添加随机噪声来模拟随机梯度下降的行为：

```python
def f(x1, x2):  # 目标函数
    return x1 ** 2 + 2 * x2 ** 2

def f_grad(x1, x2):  # 目标函数的梯度
    return 2 * x1, 4 * x2

def sgd(x1, x2, s1, s2, f_grad):
    g1, g2 = f_grad(x1, x2)
    # 模拟有噪声的梯度
    g1 += torch.normal(0.0, 1, (1,))
    g2 += torch.normal(0.0, 1, (1,))
    eta_t = eta * lr()
    return (x1 - eta_t * g1, x2 - eta_t * g2, 0, 0)

def constant_lr():
    return 1

eta = 0.1
lr = constant_lr  # 常数学习率
show_trace_2d(f, train_2d(sgd, steps=50, f_grad=f_grad))
```

输出：

```log
epoch 50, x1: 0.020569, x2: 0.227895
```

正如我们所看到的，随机梯度下降中变量的轨迹比我们在[梯度下降](./gd.md)中观察到的轨迹嘈杂得多。这是由于梯度的随机性质导致的。即使我们接近最小值，我们仍然受到通过 $\eta \nabla f_i(\mathbf{x})$ 的瞬间梯度所注入的不确定性的影响。即使经过 50 次迭代，优化质量仍然不那么好。更令人担忧的是，即使进行额外的迭代，优化结果也不会显著改善。

这种噪声可以形象地理解为在山谷中寻找最低点时，每一步都有风吹来让你偏离最佳路径一点。如果步子太大（学习率太高），你可能会在山谷中反复跳跃而无法到达底部；如果步子太小（学习率太低），虽然更稳定但前进太慢，可能需要很长时间才能到达目标。

这就引出了一个关键问题：我们需要调整学习率 $\eta$。然而，这里存在一个两难困境：
- 如果学习率太小，算法在初始阶段将难以取得有意义的进展，可能需要极长时间才能接近最优解
- 如果学习率太大（如上例所示），算法将在最优点附近剧烈震荡，无法收敛到一个好的解决方案

解决这些相互冲突的目标的唯一方法是在优化过程中**动态**调整学习率 — 初始阶段使用较大的学习率快速逼近最优区域，然后逐渐降低学习率以实现精确收敛。

这也是我们在 `sgd` 步长函数中引入学习率函数 `lr` 的原因。在上面的示例中，学习率调度功能处于休眠状态，因为我们将相关的 `lr` 函数设置为返回常数值。接下来我们将探讨如何动态调整学习率以改善优化效果。

## 动态学习率策略

### 学习率调整的必要性

前面的例子表明，使用固定学习率的随机梯度下降可能难以收敛到最优解。这是因为：

1. 如果学习率太大，算法可能在最优点附近震荡，无法收敛
2. 如果学习率太小，算法收敛速度会非常缓慢

因此，在优化过程中动态调整学习率是必要的。一个理想的策略是：初始阶段使用较大的学习率快速接近最优解区域，然后逐渐减小学习率以更精确地定位最优解。

### 常用的学习率调整策略

以下是几种常用的学习率调整策略：

1. **分段常数衰减（Piecewise Constant）**：
   $$\eta(t) = \eta_i \text{ if } t_i \leq t \leq t_{i+1}$$
   
   在不同的训练阶段使用不同的固定学习率。例如，当优化进度停滞时降低学习率。

2. **指数衰减（Exponential Decay）**：
   $$\eta(t) = \eta_0 \cdot e^{-\lambda t}$$
   
   学习率按指数函数衰减，其中 $\lambda > 0$ 是衰减率，$t$ 是迭代次数。这种策略衰减较快，可能导致算法在收敛前过早停止。

3. **多项式衰减（Polynomial Decay）**：
   $$\eta(t) = \eta_0 \cdot (\beta t + 1)^{-\alpha}$$
   
   学习率按多项式函数衰减，其中 $\alpha > 0$ 和 $\beta > 0$ 是控制衰减速率的参数。当 $\alpha = 0.5$ 时，这种策略在凸优化问题中表现良好。

这些策略可以类比为长跑比赛中的配速策略：分段常数类似于根据不同赛段调整配速；指数衰减像是一开始冲刺然后迅速减速；多项式衰减则更平滑，类似于逐渐调整配速以达到最佳表现。

除了上述常见策略，关于如何设置学习率还有更多的选择。例如，我们可以从较小的学习率开始，然后使其迅速上涨，再让它降低，类似于"热身-冲刺-冷却"的过程，尽管这样的调整过程会更加复杂。我们甚至可以在较小和较大的学习率之间周期性切换，这在某些情况下有助于跳出局部最小值。

现在，让我们专注于可以进行全面理论分析的学习率计划，即凸环境下的学习率。对于一般的非凸问题（如大多数深度学习模型），很难获得有意义的收敛保证，因为总的来说，最大限度地减少非线性非凸问题是 NP 困难的。这也是为什么在实践中，学习率的选择往往依赖于经验和反复实验。

### 学习率策略的实际效果

让我们看看指数衰减在实践中的表现：

```python
def exponential_lr():
    # 在函数外部定义，而在内部更新的全局变量
    global t
    t += 1
    return math.exp(-0.1 * t)

t = 1
lr = exponential_lr
show_trace_2d(f, train_2d(sgd, steps=1000, f_grad=f_grad))
```

输出：

```log
epoch 1000, x1: -0.998659, x2: 0.023408
```

从结果可以看出，使用指数衰减学习率后，参数的方差确实减小了，但却未能收敛到最优解 $\mathbf{x}^* = (0, 0)$。这是因为学习率衰减得太快，导致算法在达到最优解之前就几乎停止了更新。

相比之下，多项式衰减通常能提供更好的结果：

```python
def polynomial_lr():
    # 在函数外部定义，而在内部更新的全局变量
    global t
    t += 1
    return (1 + 0.1 * t) ** (-0.5)

t = 1
lr = polynomial_lr
show_trace_2d(f, train_2d(sgd, steps=50, f_grad=f_grad))
```

输出：

```log
epoch 50, x1: -0.174174, x2: -0.000615
```

使用多项式衰减（其中学习率按迭代次数的平方根倒数衰减），只需 50 次迭代就能获得更好的收敛结果。

## 凸目标函数的收敛性分析

### 理论分析背景

接下来我们对随机梯度下降在凸目标函数上的收敛性进行理论分析。这部分内容偏向理论，主要目的是提供对算法行为的更深入理解。

假设对于所有的 $\boldsymbol{\xi}$，目标函数 $f(\boldsymbol{\xi}, \mathbf{x})$ 关于 $\mathbf{x}$ 是凸的。我们考虑随机梯度下降的更新规则：

$$\mathbf{x}_{t+1} = \mathbf{x}_{t} - \eta_t \partial_\mathbf{x} f(\boldsymbol{\xi}_t, \mathbf{x}_t)$$

其中 $f(\boldsymbol{\xi}_t, \mathbf{x}_t)$ 是第 $t$ 步随机选择的训练样本的目标函数，$\boldsymbol{\xi}_t$ 从某个分布中抽取，$\mathbf{x}_t$ 是当前迭代的模型参数。这里 $\partial_\mathbf{x}$ 表示关于 $\mathbf{x}$ 的偏导数操作符。

### 符号定义

我们需要明确以下符号：
- $R(\mathbf{x}) = \mathbb{E}_{\boldsymbol{\xi}}[f(\boldsymbol{\xi}, \mathbf{x})]$ 表示期望风险，即在所有可能的训练样本上的预期损失
- $R^*$ 表示关于 $\mathbf{x}$ 的最低风险，即理论上可以达到的最小损失
- $\mathbf{x}^*$ 表示风险最小化器，即使风险达到最小值的参数值（假设它存在于 $\mathbf{x}$ 的定义域中）

### 收敛性分析的核心步骤

我们的目标是跟踪当前参数 $\mathbf{x}_t$ 与最优参数 $\mathbf{x}^*$ 之间的距离，看它是否随时间改善。

**第一步：分析参数距离的变化**

通过展开 $\|\mathbf{x}_{t+1} - \mathbf{x}^*\|^2$，我们得到：

$$
\begin{aligned}
\|\mathbf{x}_{t+1} - \mathbf{x}^*\|^2 &= \|\mathbf{x}_{t} - \eta_t \partial_\mathbf{x} f(\boldsymbol{\xi}_t, \mathbf{x}_t) - \mathbf{x}^*\|^2 \\
&= \|\mathbf{x}_{t} - \mathbf{x}^*\|^2 + \eta_t^2 \|\partial_\mathbf{x} f(\boldsymbol{\xi}_t, \mathbf{x}_t)\|^2 - 2 \eta_t \left\langle \mathbf{x}_t - \mathbf{x}^*, \partial_\mathbf{x} f(\boldsymbol{\xi}_t, \mathbf{x}_t)\right\rangle
\end{aligned}
$$

**第二步：引入梯度范数和凸性的限制**

我们假设随机梯度 $\partial_\mathbf{x} f(\boldsymbol{\xi}_t, \mathbf{x}_t)$ 的 $L_2$ 范数受到某个常数 $L$ 的限制：

$$\|\partial_\mathbf{x} f(\boldsymbol{\xi}_t, \mathbf{x}_t)\|^2 \leq L^2$$

这意味着
$$\eta_t^2 \|\partial_\mathbf{x} f(\boldsymbol{\xi}_t, \mathbf{x}_t)\|^2 \leq \eta_t^2 L^2$$

根据凸函数的性质，对于任何凸函数 $f$，所有 $\mathbf{x}$ 和 $\mathbf{y}$ 都满足：

$$f(\mathbf{y}) \geq f(\mathbf{x}) + \langle \nabla f(\mathbf{x}), \mathbf{y} - \mathbf{x} \rangle$$

应用到我们的问题上，有：

$$f(\boldsymbol{\xi}_t, \mathbf{x}^*) \geq f(\boldsymbol{\xi}_t, \mathbf{x}_t) + \left\langle \partial_{\mathbf{x}} f(\boldsymbol{\xi}_t, \mathbf{x}_t), \mathbf{x}^* - \mathbf{x}_t \right\rangle$$

**第三步：结合不等式得到距离变化的边界**

将上述两个不等式代入第一步的展开式，我们得到：

$$\|\mathbf{x}_{t} - \mathbf{x}^*\|^2 - \|\mathbf{x}_{t+1} - \mathbf{x}^*\|^2 \geq 2 \eta_t (f(\boldsymbol{\xi}_t, \mathbf{x}_t) - f(\boldsymbol{\xi}_t, \mathbf{x}^*)) - \eta_t^2 L^2$$

这个不等式表明，只要当前损失 $f(\boldsymbol{\xi}_t, \mathbf{x}_t)$ 和最优损失 $f(\boldsymbol{\xi}_t, \mathbf{x}^*)$ 之间的差异超过 $\eta_t L^2/2$，我们就会在减小参数与最优解之间的距离方面取得进展。因为这种差异必然会随着优化过程收敛到零，所以学习率 $\eta_t$ 也需要随时间衰减。

**第四步：取期望并求和**

对不等式取期望，得到：

$$\mathbb{E}\left[\|\mathbf{x}_{t} - \mathbf{x}^*\|^2\right] - \mathbb{E}\left[\|\mathbf{x}_{t+1} - \mathbf{x}^*\|^2\right] \geq 2 \eta_t [\mathbb{E}[R(\mathbf{x}_t)] - R^*] -  \eta_t^2 L^2$$

对 $t \in \{1, \ldots, T\}$ 求和，消除中间项并舍去低阶项：

$$\|\mathbf{x}_1 - \mathbf{x}^*\|^2 \geq 2 \left (\sum_{t=1}^T \eta_t \right) [\mathbb{E}[R(\mathbf{x}_t)] - R^*] - L^2 \sum_{t=1}^T \eta_t^2$$

**第五步：引入加权平均参数**

定义加权平均参数：

$$\bar{\mathbf{x}} \stackrel{\mathrm{def}}{=} \frac{\sum_{t=1}^T \eta_t \mathbf{x}_t}{\sum_{t=1}^T \eta_t}$$

根据詹森不等式（Jensen's inequality）和 $R$ 的凸性，我们有：

$$\mathbb{E}[R(\mathbf{x}_t)] \geq \mathbb{E}[R(\bar{\mathbf{x}})]$$

将其代入前面的不等式，得到最终的收敛边界：

$$\mathbb{E}[R(\bar{\mathbf{x}})] - R^* \leq \frac{r^2 + L^2 \sum_{t=1}^T \eta_t^2}{2 \sum_{t=1}^T \eta_t}$$

其中 $r^2 \stackrel{\mathrm{def}}{=} \|\mathbf{x}_1 - \mathbf{x}^*\|^2$ 是初始参数与最优参数之间距离的平方。

### 收敛率分析

根据上述分析，收敛速度取决于：
1. 随机梯度范数的上界（$L$）- 这反映了问题的"难度"
2. 初始参数与最优参数之间的距离（$r$）- 这反映了起点离目标的远近

如果我们选择学习率 $\eta = r/(L \sqrt{T})$，那么收敛上界为 $rL/\sqrt{T}$，意味着算法将以 $\mathcal{O}(1/\sqrt{T})$ 的速度收敛到最优解。

这可以类比为接近目标的过程：如果每一步的不确定性越大（$L$ 越大），或者起点离目标越远（$r$ 越大），那么达到目标的难度就越高，需要的时间也越长。

## 随机梯度下降的实践考量

### 有限样本的随机梯度

在实际应用中，我们处理的是有限的训练样本。对于包含 $n$ 个样本的离散分布 $p(x, y) = \frac{1}{n} \sum_{i=1}^n \delta_{x_i}(x) \delta_{y_i}(y)$，我们有两种主要的抽样方式：

1. **有放回抽样**：每次都从整个数据集中随机选择样本，同一样本可能被多次选择
2. **无放回抽样**：每个样本在一个训练周期（epoch）中只使用一次，确保所有样本都被使用

让我们分析有放回抽样的特性：

- 从 $n$ 个样本中随机选择一个元素 $i$ 的概率是 $1/n$
- 选择元素 $i$ **至少一次**的概率是：

$$P(\text{选择} i) = 1 - P(\text{不选择} i) = 1 - (1-1/n)^n \approx 1-e^{-1} \approx 0.63$$

- 选择某样本**恰好一次**的概率是：

$${n \choose 1} \frac{1}{n} \left(1-\frac{1}{n}\right)^{n-1} = \frac{n}{n-1} \left(1-\frac{1}{n}\right)^{n} \approx e^{-1} \approx 0.37$$

这意味着有放回抽样会导致约 37%的样本只使用一次，而一些样本可能被使用多次，另一些则可能完全不被使用。这增加了方差并降低了数据效率。

因此，在实践中我们通常使用**无放回抽样**，即在每个训练周期内遍历整个数据集，但每次都以不同的随机顺序进行，确保每个样本都被使用且仅使用一次。这种方法结合了随机性的好处（避免陷入局部最小值）和数据效率（充分利用所有样本）。

## 总结

随机梯度下降是深度学习中最常用的优化算法之一，它通过以下特点解决了传统梯度下降的问题：

1. **计算效率**：通过每次仅使用一个或一小批样本计算梯度，将每次迭代的计算复杂度从 $\mathcal{O}(n)$ 降低到 $\mathcal{O}(1)$ 或 $\mathcal{O}(b)$（$b$ 为小批量大小）。

2. **随机性**：引入的随机性不仅降低了计算成本，还有助于逃离局部最小值，尤其在非凸优化问题中。

3. **学习率调整**：动态学习率是随机梯度下降成功的关键。合适的学习率调整策略（如多项式衰减）可以在保证收敛的同时获得较快的优化速度。

4. **理论保证**：对于凸问题，随机梯度下降有良好的收敛性保证，可以以 $\mathcal{O}(1/\sqrt{T})$ 的速度收敛到最优解。

5. **实践考量**：在实际应用中，通常采用无放回抽样，在每个训练周期中以不同的随机顺序遍历整个数据集，既保持随机性又提高数据利用效率。

需要注意的是，虽然随机梯度下降在非凸情况（如大多数深度学习模型）下没有强收敛保证，但其在实践中表现良好，成为训练深度学习模型的基础算法，也是许多先进优化算法（如 Adam、RMSProp 等）的基础。

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_optimization/sgd.md)。本篇为 D2L-x 整理的学习笔记。
