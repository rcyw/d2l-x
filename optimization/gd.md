# 梯度下降：优化算法的基石

梯度下降（Gradient Descent）是机器学习和深度学习中最基础的优化算法之一。虽然在实际深度学习应用中很少直接使用原始的梯度下降算法，但它是理解更高级优化算法（如随机梯度下降等）的关键基础。本文将从直观理解出发，逐步深入梯度下降的原理和应用。

## 一维梯度下降：从直观理解到数学推导

### 基本原理

想象一个在山谷中寻找最低点的旅行者。如果他只能感知自己脚下的斜率，那么最直观的方法就是沿着斜率最陡的方向（即下坡方向）前进。这正是梯度下降的核心思想：**沿着函数梯度的负方向移动，以寻找函数的最小值**。

### 数学推导

考虑一个连续可微的实值函数 $f: \mathbb{R} \rightarrow \mathbb{R}$。为了理解为什么沿负梯度方向移动能减小函数值，我们利用泰勒展开式进行分析：

$$f(x + \epsilon) = f(x) + \epsilon f'(x) + \mathcal{O}(\epsilon^2)$$

这个公式表明，在 $x$ 附近的点 $x+\epsilon$ 处的函数值，可以用 $x$ 处的函数值、一阶导数和高阶项来近似表示。其中 $\mathcal{O}(\epsilon^2)$ 表示当 $\epsilon$ 足够小时可以忽略的高阶项。

如果我们选择在负梯度方向移动，即取 $\epsilon = -\eta f'(x)$（其中 $\eta > 0$ 是一个小的步长，也称为学习率），则有：

$$f(x - \eta f'(x)) = f(x) - \eta [f'(x)]^2 + \mathcal{O}(\eta^2 [f'(x)]^2)$$

在这个式子中，注意到 $-\eta [f'(x)]^2$ 始终是非正的（当 $f'(x) \neq 0$ 时是负的），而当 $\eta$ 足够小时，高阶项 $\mathcal{O}(\eta^2 [f'(x)]^2)$ 可以忽略不计。因此：

$$f(x - \eta f'(x)) \leq f(x)$$

这就证明了沿着负梯度方向以适当的步长移动，可以使函数值下降。

基于上述分析，梯度下降算法的更新规则为：

$$x \leftarrow x - \eta f'(x)$$

重复这个更新过程，直到达到某个停止条件，例如梯度幅度 $|f'(x)|$ 足够小或达到预设的迭代次数。

### 实例：优化二次函数

为了直观理解梯度下降的工作过程，让我们以简单的二次函数 $f(x)=x^2$ 为例。尽管这个函数的最小值 $x=0$ 是显而易见的，但通过观察梯度下降的迭代过程，我们可以更好地理解算法的工作原理。

对于 $f(x)=x^2$，其导数（梯度）为 $f'(x)=2x$。梯度下降的更新规则为：

$$x \leftarrow x - \eta \cdot 2x = (1 - 2\eta)x$$

这意味着每次迭代，$x$ 都会向 0（最小值点）靠近。

下面是一个实现示例，我们从 $x=10$ 开始，使用学习率 $\eta=0.2$ 进行 10 次迭代：

```python
import numpy as np
import torch
import sys
import os

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# 添加本节依赖的函数：plot, set_figsize、plt 等
from x.optimization.optimization import *


def f(x):  # 目标函数
    return x ** 2

def f_grad(x):  # 目标函数的梯度(导数)
    return 2 * x
```

梯度下降的实现：

```python
def gd(eta, f_grad):
    x = 10.0
    results = [x]
    for i in range(10):
        x -= eta * f_grad(x)
        results.append(float(x))
    print(f'epoch 10, x: {x:f}')
    return results

results = gd(0.2, f_grad)
```

输出结果显示，经过 10 次迭代后，$x$ 的值从 10 下降到接近 0：

```
epoch 10, x: 0.060466
```

可以绘制优化过程中 $x$ 和函数值的变化：

```python
def show_trace(results, f):
    n = max(abs(min(results)), abs(max(results)))
    f_line = torch.arange(-n, n, 0.01)
    set_figsize()
    plot([f_line, results], [[f(x) for x in f_line], [
        f(x) for x in results]], 'x', 'f(x)', fmts=['-', '-o'])

show_trace(results, f)
```

### 学习率的影响

学习率 $\eta$ 是梯度下降算法中的关键参数，它决定了每次迭代时沿梯度方向移动的步长。选择适当的学习率对算法的收敛性和效率至关重要。

#### 学习率过小的问题

如果学习率太小，算法收敛会非常缓慢，需要更多的迭代次数才能达到最优点。以下示例展示了当学习率 $\eta=0.05$ 时的情况：

```python
show_trace(gd(0.05, f_grad), f)
```

输出：

```
epoch 10, x: 3.486784
```

可以看到，即使经过 10 次迭代，$x$ 的值仍然离最优解 0 较远。

#### 学习率过大的问题

如果学习率太大，算法可能会"越过"最优点，导致震荡甚至发散。在极端情况下，函数值可能会不断增大而非减小。

从数学角度解释，当学习率 $\eta$ 过大时，泰勒展开式中的高阶项 $\mathcal{O}(\eta^2 [f'(x)]^2)$ 不再可忽略。回顾梯度下降的更新公式：

$$f(x - \eta f'(x)) = f(x) - \eta [f'(x)]^2 + \mathcal{O}(\eta^2 [f'(x)]^2)$$

当 $\eta$ 很大时，二阶项 $\mathcal{O}(\eta^2 [f'(x)]^2)$ 的影响变得显著，可能超过一阶项 $-\eta [f'(x)]^2$ 的影响。此时，我们不能保证 $f(x - \eta f'(x)) < f(x)$，即函数值可能不再下降，甚至可能上升，导致算法发散。

这就像在陡峭的山坡上迈出过大的步子，不仅越过了山谷最低点，还可能踏上对面更高的山坡。

当学习率 $\eta=1.1$ 时：

```python
show_trace(gd(1.1, f_grad), f)
```

输出：

```
epoch 10, x: 61.917364
```

在这种情况下，$x$ 的值不仅没有向 0 靠近，反而越来越远，算法发散了。实际上，对于我们的示例 $f(x) = x^2$，当 $\eta > \frac{1}{2}$ 时，更新公式变为 $x \leftarrow (1-2\eta)x$，系数 $|1-2\eta| > 1$，导致 $x$ 的值越来越大，算法必然发散。

#### 学习率选择的直观理解

学习率选择可以类比为下山时的步幅：
- 步幅太小（学习率小）：虽然安全但行进缓慢，需要更多步才能到达山底
- 步幅适中（学习率合适）：既安全又高效，能较快到达山底
- 步幅太大（学习率大）：可能会踏空或跨过山底，甚至走向更高处（算法发散）

### 局部极小值的问题

在非凸函数优化中，梯度下降可能会陷入局部极小值而无法找到全局最优解。这就像一个旅行者可能会停留在山谷中的一个小凹陷处，而看不到远处更低的山谷。

以函数 $f(x) = x \cdot \cos(cx)$ 为例，其中 $c$ 是一个常数。这个函数有无数个局部极小值，梯度下降算法最终会收敛到哪一个取决于初始点和学习率的选择。

```python
c = torch.tensor(0.15 * np.pi)

def f(x):  # 目标函数
    return x * torch.cos(c * x)

def f_grad(x):  # 目标函数的梯度
    return torch.cos(c * x) - c * x * torch.sin(c * x)

show_trace(gd(2, f_grad), f)
```

输出：

```
epoch 10, x: -1.528166
```

这个结果表明，使用较大的学习率可能会导致算法收敛到一个并非全局最优的局部极小值。

## 多元梯度下降：处理多维输入

在实际应用中，我们通常需要优化具有多个变量的函数。此时，我们考虑向量形式的输入 $\mathbf{x} = [x_1, x_2, \ldots, x_d]^\top$ 和标量输出的函数 $f: \mathbb{R}^d \to \mathbb{R}$。

### 梯度的推广

在多变量情况下，梯度是由各个方向上的偏导数组成的向量：

$$\nabla f(\mathbf{x}) = \left[\frac{\partial f(\mathbf{x})}{\partial x_1}, \frac{\partial f(\mathbf{x})}{\partial x_2}, \ldots, \frac{\partial f(\mathbf{x})}{\partial x_d}\right]^\top$$

每个分量 $\frac{\partial f(\mathbf{x})}{\partial x_i}$ 表示函数 $f$ 在 $\mathbf{x}$ 处沿第 $i$ 个坐标轴的变化率。

与一维情况类似，我们可以使用泰勒展开来分析多变量函数的局部行为：

$$f(\mathbf{x} + \boldsymbol{\epsilon}) = f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f(\mathbf{x}) + \mathcal{O}(\|\boldsymbol{\epsilon}\|^2)$$

在这个展开式中，$\boldsymbol{\epsilon}^\top \nabla f(\mathbf{x})$ 是向量 $\boldsymbol{\epsilon}$ 和梯度 $\nabla f(\mathbf{x})$ 的内积。为了最大程度地减小 $f$ 的值，我们应选择 $\boldsymbol{\epsilon}$ 使得这个内积最小，即取 $\boldsymbol{\epsilon} = -\eta \nabla f(\mathbf{x})$，其中 $\eta > 0$ 是学习率。

因此，多变量情况下的梯度下降更新规则为：

$$\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$$

### 实例：二维函数优化

让我们考虑一个简单的二维二次函数 $f(\mathbf{x}) = x_1^2 + 2x_2^2$，其中 $\mathbf{x} = [x_1, x_2]^\top$。这个函数的梯度为 $\nabla f(\mathbf{x}) = [2x_1, 4x_2]^\top$。

下面我们将从初始点 $[-5, -2]$ 开始，观察梯度下降的轨迹：

```python
def train_2d(trainer, steps=20, f_grad=None):
    """用定制的训练机优化2D目标函数"""
    # s1和s2是稍后将使用的内部状态变量
    x1, x2, s1, s2 = -5, -2, 0, 0
    results = [(x1, x2)]
    for i in range(steps):
        if f_grad:
            x1, x2, s1, s2 = trainer(x1, x2, s1, s2, f_grad)
        else:
            x1, x2, s1, s2 = trainer(x1, x2, s1, s2)
        results.append((x1, x2))
    print(f'epoch {i + 1}, x1: {float(x1):f}, x2: {float(x2):f}')
    return results

def show_trace_2d(f, results):
    """显示优化过程中2D变量的轨迹"""
    set_figsize()
    plt.plot(*zip(*results), '-o', color='#ff7f0e')
    x1, x2 = torch.meshgrid(torch.arange(-5.5, 1.0, 0.1),
                          torch.arange(-3.0, 1.0, 0.1))
    plt.contour(x1, x2, f(x1, x2), colors='#1f77b4')
    plt.xlabel('x1')
    plt.ylabel('x2')
```

定义目标函数及其梯度：

```python
def f_2d(x1, x2):  # 目标函数
    return x1 ** 2 + 2 * x2 ** 2

def f_2d_grad(x1, x2):  # 目标函数的梯度
    return (2 * x1, 4 * x2)

def gd_2d(x1, x2, s1, s2, f_grad):
    g1, g2 = f_grad(x1, x2)
    return (x1 - eta * g1, x2 - eta * g2, 0, 0)

eta = 0.1
show_trace_2d(f_2d, train_2d(gd_2d, f_grad=f_2d_grad))
```

输出：

```
epoch 20, x1: -0.057646, x2: -0.000073
```

这个结果显示，经过 20 次迭代后，点 $(x_1, x_2)$ 已经非常接近最优解 $(0, 0)$。

值得注意的是，由于该函数在 $x_2$ 方向上的曲率是 $x_1$ 方向的两倍（因为 $x_2$ 前面的系数是 2），所以优化过程中 $x_2$ 收敛得更快。这也说明了在不同方向上使用统一学习率的局限性。

## 高级优化方法：超越简单梯度下降

正如我们在前面分析学习率时看到的，选择恰当的学习率是一个棘手的问题。学习率太小会导致收敛缓慢，学习率太大则可能导致发散。那么，是否有方法可以自动确定合适的步长，甚至完全避免手动设置学习率呢？

### 牛顿法：利用曲率信息

牛顿法是一种利用函数曲率信息（即二阶导数）的优化算法。它的基本思想是：不仅考虑函数的梯度（函数值的变化方向），还考虑梯度自身的变化率（函数的曲率），从而更精确地确定每一步的移动距离。

#### 数学推导

对于函数 $f: \mathbb{R}^d \rightarrow \mathbb{R}$，我们可以写出其二阶泰勒展开：

$$f(\mathbf{x} + \boldsymbol{\epsilon}) = f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f(\mathbf{x}) + \frac{1}{2} \boldsymbol{\epsilon}^\top \nabla^2 f(\mathbf{x}) \boldsymbol{\epsilon} + \mathcal{O}(\|\boldsymbol{\epsilon}\|^3)$$

其中 $\nabla^2 f(\mathbf{x})$ 是函数的海森矩阵（Hessian matrix），包含了所有二阶偏导数。为简化表示，我们记 $\mathbf{H} = \nabla^2 f(\mathbf{x})$。

在最优点处，我们有 $\nabla f(\mathbf{x}) = 0$。如果我们想找到从当前点 $\mathbf{x}$ 移动到最优点附近的步长 $\boldsymbol{\epsilon}$，可以对上式关于 $\boldsymbol{\epsilon}$ 求导并令其等于零：

$$\nabla f(\mathbf{x}) + \mathbf{H} \boldsymbol{\epsilon} = 0$$

解得：

$$\boldsymbol{\epsilon} = -\mathbf{H}^{-1} \nabla f(\mathbf{x})$$

因此，牛顿法的更新规则为：

$$\mathbf{x} \leftarrow \mathbf{x} - \mathbf{H}^{-1} \nabla f(\mathbf{x})$$

与普通梯度下降相比，牛顿法相当于在每个方向上使用了"自适应的学习率"，这个学习率由海森矩阵的逆决定。在曲率大的方向上（函数变化快），步长较小；在曲率小的方向上（函数变化慢），步长较大。

#### 简单例子

对于一维二次函数 $f(x) = \frac{1}{2}x^2$，其梯度为 $f'(x) = x$，海森矩阵（在一维情况下就是二阶导数）为 $f''(x) = 1$。

牛顿法的更新规则为：

$$x \leftarrow x - \frac{f'(x)}{f''(x)} = x - \frac{x}{1} = 0$$

这意味着无论起始点如何，牛顿法只需一步就能找到最优解 $x = 0$。这是因为二次函数的二阶泰勒展开是精确的，没有高阶误差项。

#### 凸函数的例子

对于凸函数，如双曲余弦函数 $f(x) = \cosh(cx)$，牛顿法也能快速收敛：

```python
c = torch.tensor(0.5)

def f(x):  # 目标函数
    return torch.cosh(c * x)

def f_grad(x):  # 目标函数的梯度
    return c * torch.sinh(c * x)

def f_hess(x):  # 目标函数的Hessian
    return c**2 * torch.cosh(c * x)

def newton(eta=1):
    x = 10.0
    results = [x]
    for i in range(10):
        x -= eta * f_grad(x) / f_hess(x)
        results.append(float(x))
    print('epoch 10, x:', x)
    return results

show_trace(newton(), f)
```

输出：

```
epoch 10, x: tensor(0.)
```

#### 非凸函数的问题

对于非凸函数，如 $f(x) = x \cos(cx)$，牛顿法可能表现不佳。这是因为在非凸区域，海森矩阵可能有负特征值，导致算法向函数值增加的方向移动。

```python
c = torch.tensor(0.15 * np.pi)

def f(x):  # 目标函数
    return x * torch.cos(c * x)

def f_grad(x):  # 目标函数的梯度
    return torch.cos(c * x) - c * x * torch.sin(c * x)

def f_hess(x):  # 目标函数的Hessian
    return - 2 * c * torch.sin(c * x) - x * c**2 * torch.cos(c * x)

show_trace(newton(), f)
```

输出：

```
epoch 10, x: tensor(26.8341)
```

这个结果表明算法发散了，没有找到最优解。

#### 改进方法

有几种方法可以改进牛顿法在非凸函数上的表现：

1. 使用海森矩阵的绝对值或确保其正定性
2. 引入学习率来控制步长：$\mathbf{x} \leftarrow \mathbf{x} - \eta \mathbf{H}^{-1} \nabla f(\mathbf{x})$

```python
show_trace(newton(0.5), f)
```

输出：

```
epoch 10, x: tensor(7.2699)
```

使用较小的学习率 $\eta = 0.5$ 后，算法性能得到了改善。

### 牛顿法的收敛性分析

对于满足特定条件的凸函数（三次可微且二阶导数严格大于零），牛顿法具有二次收敛性质。这意味着误差的平方在每次迭代后都会减小，收敛速度远快于梯度下降的线性收敛。

设 $x^{(k)}$ 表示第 $k$ 次迭代的点，$x^*$ 表示最优解，$e^{(k)} = x^{(k)} - x^*$ 表示误差。通过一系列数学推导（略），可以证明：

$$|e^{(k+1)}| \leq c (e^{(k)})^2$$

其中 $c$ 是一个常数。这表明误差以二次速率减小，即每次迭代后，误差的数量级会翻倍减小。这就是为什么牛顿法在凸函数优化中如此高效的原因。

### 预处理：计算效率与优化效果的平衡

尽管牛顿法收敛快，但在高维问题中计算和存储完整的海森矩阵代价很高（存储复杂度为 $O(d^2)$，其中 $d$ 是参数维度）。预处理是一种简化的方法，它只考虑海森矩阵的对角线元素：

$$\mathbf{x} \leftarrow \mathbf{x} - \eta \mathrm{diag}(\mathbf{H})^{-1} \nabla f(\mathbf{x})$$

预处理相当于为每个方向分配不同的学习率，这在参数尺度差异很大的问题中特别有效。例如，如果一个参数以毫米为单位，另一个以公里为单位，统一的学习率会导致优化困难，而预处理可以自然地解决这个问题。

### 线搜索：找到最佳步长

梯度下降（和牛顿法）的另一个改进是结合线搜索。基本思想是：确定移动方向后（通常是负梯度方向），通过一维搜索找到能使函数值最小化的步长。

形式上，线搜索寻找学习率 $\eta$ 使得：

$$\eta = \arg\min_{\eta > 0} f(\mathbf{x} - \eta \nabla f(\mathbf{x}))$$

虽然线搜索理论上效果很好，但在深度学习中应用受限，因为每次评估目标函数都需要在整个数据集上计算，计算成本过高。

## 小结与实践建议

梯度下降及其变种是优化领域的基础算法，通过本文的学习，我们应该掌握以下要点：

1. **学习率选择的重要性**：
   - 学习率过小：收敛缓慢，浪费计算资源
   - 学习率过大：可能导致发散，无法找到解
   - 在实践中，通常需要尝试多个学习率并选择最佳值

2. **局部极小值的挑战**：
   - 梯度下降在非凸函数上可能陷入局部极小值，无法达到全局最优
   - 随机初始化、动量方法、模拟退火等技术可以帮助跳出局部极小值

3. **高维优化的复杂性**：
   - 高维空间中优化更加复杂，需要更先进的算法
   - 不同方向的最佳学习率可能差异很大

4. **二阶方法的优势与局限**：
   - 利用曲率信息（如牛顿法）可以显著加速收敛
   - 但计算和存储海森矩阵在高维问题中代价高昂
   - 预处理是一种实用的折中方案

5. **自适应方法的价值**：
   - 在深度学习中，自适应优化算法（如Adam、RMSProp等）融合了预处理的思想，能自动调整每个参数的学习率
   - 这些算法是从本文讨论的基本原理发展而来的

理解梯度下降的基本原理和局限性，对于选择和调整更高级的优化算法至关重要。在实际应用中，应根据问题的性质和计算资源的限制，选择合适的优化方法。

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_optimization/gd.md)。本篇为 D2L-x 整理的学习笔记。
