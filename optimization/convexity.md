# 凸性：优化理论中的核心概念

_凸性_（convexity）在优化算法的设计中起到至关重要的作用。这一概念之所以重要，主要有两个原因：

1. 在凸性条件下，我们可以更容易地分析和测试算法性能
2. 如果算法在满足凸性的简单情况下表现不佳，那么在更复杂的非凸情况下通常也难以取得好结果

值得注意的是，尽管深度学习中的优化问题通常是非凸的，但它们往往在局部极小值附近表现出一些凸性特征。这种局部凸性特征使得研究人员能够开发出一些创新的优化方法，例如 `Izmailov.Podoprikhin.Garipov.ea.2018` 中提出的方法。

```python
import numpy as np
import torch
from mpl_toolkits import mplot3d
import sys
import os

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# 添加本节依赖的函数：use_svg_display, set_figsize, plot 等
from x.optimization.optimization import *
```

## 凸性的基本定义

在深入探讨凸性分析之前，我们需要先理解两个基本概念：_凸集_（convex sets）和*凸函数*（convex functions）。这两个概念是理解凸优化的基础。

### 凸集：理解直观的几何概念

_凸集_（convex set）是凸性理论的基础。我们可以用一个直观的几何解释来理解它：想象一个集合中的任意两点，如果连接这两点的所有线段都完全位于该集合内，那么这个集合就是凸的。

形式化地说，如果对于任何 $a, b \in \mathcal{X}$，连接 $a$ 和 $b$ 的线段也位于 $\mathcal{X}$ 中，则向量空间中的一个集合 $\mathcal{X}$ 是*凸*（convex）的。用数学语言表达，这意味着对于所有 $\lambda \in [0, 1]$，我们有：

$$\lambda a + (1-\lambda) b \in \mathcal{X} \text{ 当且仅当 } a, b \in \mathcal{X}$$

这里的 $\lambda$ 可以理解为在线段上的位置参数：当 $\lambda = 0$ 时，我们位于点 $b$；当 $\lambda = 1$ 时，我们位于点 $a$；当 $\lambda$ 在 $0$ 和 $1$ 之间时，我们位于连接 $a$ 和 $b$ 的线段上。

为了直观理解，想象以下场景：

- 一个实心圆或球体是凸集，因为任意两点间的线段都在内部
- 一个空心环（如甜甜圈形状）不是凸集，因为可以找到两点，它们之间的线段会穿出环形

下图展示了三种不同的形状，第一种（类似吃豆人形状）是非凸的，因为存在两点之间的线段部分落在集合外；而另外两个形状（圆形和三角形）则是凸的。

![第一组是非凸的，另外两组是凸的。](../img/pacman.svg)

_图：第一组是非凸的，另外两组是凸的。_

#### 凸集的性质：交集与并集

凸集有一些重要的性质，其中最基本的是关于交集和并集的性质：

**性质 1：凸集的交集仍然是凸集**

假设 $\mathcal{X}$ 和 $\mathcal{Y}$ 都是凸集，那么它们的交集 $\mathcal{X} \cap \mathcal{Y}$ 也是凸集。

证明思路：

1. 考虑任意两点 $a, b \in \mathcal{X} \cap \mathcal{Y}$
2. 由于 $a, b$ 同时位于 $\mathcal{X}$ 和 $\mathcal{Y}$ 中，且两者都是凸集
3. 因此连接 $a$ 和 $b$ 的线段完全位于 $\mathcal{X}$ 中，也完全位于 $\mathcal{Y}$ 中
4. 所以这条线段位于 $\mathcal{X} \cap \mathcal{Y}$ 中，证明交集是凸的

![两个凸集的交集是凸的。](../img/convex-intersect.svg)

_图：两个凸集的交集是凸的。两个圆形代表凸集，它们的交集（中间重叠部分）依然是凸集。_

这个性质可以推广到任意数量的凸集：给定任意数量的凸集 $\mathcal{X}_i$，它们的交集 $\cap_{i} \mathcal{X}_i$ 也是凸的。

**性质 2：凸集的并集不一定是凸集**

与交集不同，两个凸集的并集可能不是凸集。考虑两个不相交的凸集 $\mathcal{X}$ 和 $\mathcal{Y}$（即 $\mathcal{X} \cap \mathcal{Y} = \emptyset$）。如果我们选择 $a \in \mathcal{X}$ 和 $b \in \mathcal{Y}$，那么连接它们的线段必然会有一部分既不在 $\mathcal{X}$ 中也不在 $\mathcal{Y}$ 中，因此不在并集 $\mathcal{X} \cup \mathcal{Y}$ 中。这表明并集可能是非凸的。

![两个凸集的并集不一定是凸的。](../img/nonconvex.svg)

_图：两个凸集的并集不一定是凸的。两个分离的圆形区域的并集是非凸的，因为连接两个区域的点的线段必然会通过集合外部。_

#### 凸集在深度学习中的应用

在深度学习领域，许多优化问题都是在凸集上定义的：

- 最常见的是 $\mathbb{R}^d$，即 $d$ 维实数向量的集合，这显然是凸集，因为任意两点之间的线段都在 $\mathbb{R}^d$ 中
- 有时我们会使用有界集合，如半径为 $r$ 的球体：$\{\mathbf{x} | \mathbf{x} \in \mathbb{R}^d \text{ 且 } \| \mathbf{x} \| \leq r\}$，这也是凸集

### 凸函数：理解优化景观

在理解了凸集之后，我们可以引入*凸函数*（convex function）的概念。直观地说，凸函数就像一个向上弯曲的碗，从任何角度看都是凹向上的。

给定一个定义在凸集 $\mathcal{X}$ 上的函数 $f: \mathcal{X} \to \mathbb{R}$，如果对于所有 $x, x' \in \mathcal{X}$ 和所有 $\lambda \in [0, 1]$，满足以下不等式，则称 $f$ 是凸的：

$$\lambda f(x) + (1-\lambda) f(x') \geq f(\lambda x + (1-\lambda) x')$$

这个不等式有一个直观的几何解释：函数图像上任意两点之间的线段（左侧）位于函数图像（右侧）的上方或与之重合。换句话说，如果你在凸函数的图像上选择任意两点，连接它们的直线不会穿过函数图像。

为了更好地理解，可以想象一个 U 形碗：碗的任意两点之间的直线要么与碗壁重合，要么在碗的上方空间中，而不会穿过碗壁进入碗内部。

下面我们通过几个具体例子来说明：

```python
f = lambda x: 0.5 * x**2  # 凸函数（抛物线，形似碗状）
g = lambda x: torch.cos(np.pi * x)  # 非凸函数（余弦函数，有波峰波谷）
h = lambda x: torch.exp(0.5 * x)  # 凸函数（指数函数，持续向上弯曲）

x, segment = torch.arange(-2, 2, 0.01), torch.tensor([-1.5, 1])
use_svg_display()
_, axes = plt.subplots(1, 3, figsize=(9, 3))
for ax, func in zip(axes, [f, g, h]):
    plot([x, segment], [func(x), func(segment)], axes=ax)
```

从图像中可以看出：

- 抛物线函数 $f(x) = 0.5x^2$ 是凸函数，它像一个向上的碗
- 余弦函数 $g(x) = \cos(\pi x)$ 不是凸函数，因为它有波峰和波谷
- 指数函数 $h(x) = e^{0.5x}$ 是凸函数，它持续向上弯曲

需要特别注意的是，定义凸函数时要求其定义域是凸集，这是确保 $f(\lambda x + (1-\lambda) x')$ 有意义的必要条件。

### 詹森不等式：凸性的强大工具

在凸函数理论中，_詹森不等式_（Jensen's inequality）是一个非常有用的工具，它是凸性定义的推广。对于凸函数 $f$，詹森不等式有以下两种表达形式：

$$\sum_i \alpha_i f(x_i) \geq f\left(\sum_i \alpha_i x_i\right)$$

以及

$$E_X[f(X)] \geq f\left(E_X[X]\right)$$

其中 $\alpha_i$ 是满足 $\sum_i \alpha_i = 1$ 的非负实数，$X$ 是随机变量，$E_X$ 表示对随机变量 $X$ 取期望。

这个不等式可以通过日常生活中的例子来理解：想象一个凸函数 $f(x) = x^2$，它代表距离家的平方与耗时的关系。假设你的三个朋友分别住在离市中心 1km、3km 和 5km 的地方，而你住在平均距离 3km 处。根据詹森不等式，你的朋友平均耗时（对应 $\sum_i \alpha_i f(x_i)$，其中 $\alpha_i = 1/3$）将大于或等于你的耗时（对应 $f(\sum_i \alpha_i x_i)$）。

#### 推导过程

詹森不等式可以通过多次应用凸函数的定义来证明。对于第一个形式，我们可以使用归纳法：

**基本情况**：对于两个点，即 $i \in \{1, 2\}$，由凸函数的定义直接得到：
$$\alpha_1 f(x_1) + \alpha_2 f(x_2) \geq f(\alpha_1 x_1 + \alpha_2 x_2)$$

**归纳步骤**：假设不等式对 $n-1$ 个点成立，我们需要证明它对 $n$ 个点也成立。令 $\beta = \sum_{i=1}^{n-1} \alpha_i$，则：

$$
\begin{aligned}
\sum_{i=1}^n \alpha_i f(x_i) &= \beta \left(\sum_{i=1}^{n-1} \frac{\alpha_i}{\beta} f(x_i)\right) + \alpha_n f(x_n) \\
&\geq \beta f\left(\sum_{i=1}^{n-1} \frac{\alpha_i}{\beta} x_i\right) + \alpha_n f(x_n) \\
&\geq f\left(\beta \sum_{i=1}^{n-1} \frac{\alpha_i}{\beta} x_i + \alpha_n x_n\right) \\
&= f\left(\sum_{i=1}^n \alpha_i x_i\right)
\end{aligned}
$$

其中第一个不等号使用了归纳假设，第二个不等号使用了凸函数的定义。

对于连续形式（即期望形式），可以将其视为离散形式在极限情况下的推广。

#### 应用实例

詹森不等式在机器学习中有广泛应用，特别是在概率模型中。一个典型例子是对数似然的应用：

由于对数函数是凹函数（即 $-\log$ 是凸函数），对于随机变量 $Y$ 和条件概率 $P(X|Y)$，我们有：

$$E_{Y \sim P(Y)}[-\log P(X|Y)] \geq -\log \left( E_{Y \sim P(Y)}[P(X|Y)] \right) = -\log P(X)$$

这个不等式在变分推断等技术中非常有用，其中 $Y$ 通常是未观察到的潜在变量，$P(Y)$ 是我们对其分布的最佳猜测，而 $P(X|Y)$ 是条件模型。

## 凸函数的重要性质

凸函数具有许多使其在优化中特别有用的性质。下面我们将探讨几个最重要的性质。

### 局部极小值即全局极小值

凸函数最重要的性质之一是：**任何局部极小值也是全局极小值**。这个性质使得凸优化问题特别容易处理，因为我们不必担心算法会陷入次优的局部极小值。

我们可以通过反证法来证明这一性质：

假设 $x^* \in \mathcal{X}$ 是凸函数 $f$ 的一个局部最小值。根据局部最小值的定义，存在一个正数 $p > 0$，使得对于所有满足 $0 < |x - x^*| \leq p$ 的 $x \in \mathcal{X}$，都有 $f(x^*) \leq f(x)$。

现在，我们反设 $x^*$ 不是全局最小值，即存在某点 $x' \in \mathcal{X}$ 使得 $f(x') < f(x^*)$。

基于这个假设，我们可以构造一个特殊的点。选择 $\lambda \in [0, 1)$，例如 $\lambda = 1 - \frac{p}{|x^* - x'|}$（若 $|x^* - x'| > p$），使得点 $z = \lambda x^* + (1-\lambda) x'$ 满足 $0 < |z - x^*| \leq p$。

根据凸函数的定义，我们有：

$$
\begin{aligned}
f(z) = f(\lambda x^* + (1-\lambda) x') &\leq \lambda f(x^*) + (1-\lambda) f(x') \\
&< \lambda f(x^*) + (1-\lambda) f(x^*) \\
&= f(x^*)
\end{aligned}
$$

这与 $x^*$ 是局部最小值的假设矛盾（因为 $z$ 在 $x^*$ 的 $p$ 邻域内）。因此，我们的反设不成立，$x^*$ 必须是全局最小值。

这个性质可以用一个简单的例子来说明：考虑凸函数 $f(x) = (x-1)^2$，它在 $x=1$ 处有一个局部最小值，根据上述性质，这也是它的全局最小值。

```python
f = lambda x: (x - 1) ** 2
set_figsize()
plot([x, segment], [f(x), f(segment)], 'x', 'f(x)')
```

需要注意的是，虽然局部最小值是全局最小值，但这并不意味着：

1. 全局最小值必须是唯一的（可能有多个点都达到最小值）
2. 全局最小值一定存在（如 $f(x) = e^x$ 在 $\mathbb{R}$ 上没有最小值）

例如：

- 函数 $f(x) = \max(|x|-1, 0)$ 在整个区间 $[-1,1]$ 上的值都是 $0$，所以这个区间内的所有点都是全局最小值
- 函数 $f(x) = e^x$ 在 $\mathbb{R}$ 上没有最小值，尽管当 $x \to -\infty$ 时，函数值无限接近于 $0$

### 下水平集的凸性

凸函数的另一个重要性质是：**凸函数的下水平集是凸集**。

给定定义在凸集 $\mathcal{X}$ 上的凸函数 $f$，其任意下水平集（也称为亚水平集）定义为：

$$\mathcal{S}_b := \{x | x \in \mathcal{X} \text{ 且 } f(x) \leq b\}$$

这个集合包含了所有函数值不超过 $b$ 的点。我们可以证明这个集合是凸的：

对于任意两点 $x, x' \in \mathcal{S}_b$，我们有 $f(x) \leq b$ 和 $f(x') \leq b$。对于任意 $\lambda \in [0, 1]$，根据凸函数的定义：

$$f(\lambda x + (1-\lambda) x') \leq \lambda f(x) + (1-\lambda) f(x') \leq \lambda b + (1-\lambda) b = b$$

因此 $\lambda x + (1-\lambda) x' \in \mathcal{S}_b$，证明了下水平集 $\mathcal{S}_b$ 是凸的。

这个性质在优化算法和机器学习中有重要应用。例如，许多约束优化问题可以表示为在某个下水平集上最小化目标函数。

### 凸性与二阶导数：二阶条件

对于可二次微分的函数，判断凸性有一个非常方便的方法：检查其二阶导数（对于多变量函数，则是 Hessian 矩阵）。

**一维情况**：
对于一元函数 $f: \mathbb{R} \to \mathbb{R}$，如果其二阶导数非负，即 $f''(x) \geq 0$，则 $f$ 是凸函数。

这可以通过几何直观来理解：如果函数的二阶导数（曲率）处处非负，那么函数图像总是向上弯曲的，满足凸函数的定义。

**推导过程**：
我们可以从凸函数的定义开始。对于任意点 $x$ 和微小偏移 $\epsilon$，凸性意味着：

$$\frac{1}{2} f(x + \epsilon) + \frac{1}{2} f(x - \epsilon) \geq f\left(\frac{x + \epsilon}{2} + \frac{x - \epsilon}{2}\right) = f(x)$$

重排这个不等式：

$$\frac{f(x + \epsilon) + f(x - \epsilon) - 2f(x)}{2} \geq 0$$

当 $\epsilon \to 0$ 时，根据二阶导数的定义，左侧表达式的极限正是 $\frac{\epsilon^2}{2}f''(x)$：

$$f''(x) = \lim_{\epsilon \to 0} \frac{f(x+\epsilon) + f(x - \epsilon) - 2f(x)}{\epsilon^2} \geq 0$$

这就证明了凸函数必须满足 $f''(x) \geq 0$。

反过来，如果 $f''(x) \geq 0$ 对所有 $x$ 成立，我们可以证明 $f$ 是凸函数。关键观察是 $f''(x) \geq 0$ 意味着导数 $f'(x)$ 是单调非减的函数。

对于任意点 $a < x < b$，其中 $x = (1-\lambda)a + \lambda b$（$\lambda \in (0,1)$），根据中值定理，存在点 $\alpha \in [a,x]$ 和 $\beta \in [x,b]$ 使得：

$$f'(\alpha) = \frac{f(x) - f(a)}{x-a} \text{ 且 } f'(\beta) = \frac{f(b) - f(x)}{b-x}$$

由于 $\alpha \leq \beta$ 且 $f'$ 是单调非减的，我们有 $f'(\alpha) \leq f'(\beta)$，即：

$$\frac{f(x) - f(a)}{x-a} \leq \frac{f(b) - f(x)}{b-x}$$

通过代数操作，我们可以得到：

$$\frac{x-a}{b-a}f(b) + \frac{b-x}{b-a}f(a) \geq f(x)$$

将 $x = (1-\lambda)a + \lambda b$ 代入，可得：

$$\lambda f(b) + (1-\lambda)f(a) \geq f((1-\lambda)a + \lambda b)$$

这正是凸函数的定义。

**多维情况**：
对于多变量函数 $f: \mathbb{R}^n \to \mathbb{R}$，凸性等价于其 Hessian 矩阵 $\nabla^2 f$ 是半正定的，即对于所有 $\mathbf{x} \in \mathbb{R}^n$，有 $\mathbf{x}^\top \mathbf{H} \mathbf{x} \geq 0$（其中 $\mathbf{H} = \nabla^2 f$）。

这一结果的证明相对复杂，但基本思路是将多维函数限制在任意一维线上，然后应用一维的结果。

具体来说，我们需要证明：函数 $f: \mathbb{R}^n \to \mathbb{R}$ 是凸的，当且仅当对于任意 $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$，函数 $g(z) = f(z\mathbf{x} + (1-z)\mathbf{y})$（其中 $z \in [0,1]$）是凸的。

一旦我们证明了这个等价性，由一维情况可知，$g$ 是凸的当且仅当 $g''(z) \geq 0$。通过计算 $g''(z)$，我们可以得到：

$$g''(z) = (\mathbf{x} - \mathbf{y})^\top \mathbf{H} (\mathbf{x} - \mathbf{y})$$

其中 $\mathbf{H}$ 是 $f$ 的 Hessian 矩阵。因此，$f$ 是凸的当且仅当对于所有 $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$，有 $(\mathbf{x} - \mathbf{y})^\top \mathbf{H} (\mathbf{x} - \mathbf{y}) \geq 0$，这等价于 $\mathbf{H}$ 是半正定的。

举例来说，函数 $f(\mathbf{x}) = \frac{1}{2}\|\mathbf{x}\|^2$ 是凸的，因为其 Hessian 矩阵是单位矩阵 $\mathbf{I}$，显然是半正定的。

## 约束优化与凸性

凸优化的一个强大特性是能够有效处理约束条件。在实际应用中，我们经常需要在某些约束条件下优化目标函数，这就是约束优化问题。

一个标准的约束优化问题可以表述为：

$$
\begin{aligned}
\mathop{\mathrm{minimize~}}_{\mathbf{x}} & f(\mathbf{x}) \\
\text{subject to } & c_i(\mathbf{x}) \leq 0 \text{ for all } i \in \{1, \ldots, N\}
\end{aligned}
$$

其中 $f$ 是目标函数，$c_i$ 是约束函数。例如：

- 如果约束是 $c_1(\mathbf{x}) = \|\mathbf{x}\|_2 - 1 \leq 0$，则要求 $\mathbf{x}$ 在单位球内
- 如果约束是 $c_2(\mathbf{x}) = \mathbf{v}^\top \mathbf{x} + b \leq 0$，则要求 $\mathbf{x}$ 在由 $\mathbf{v}$ 和 $b$ 定义的半空间内

当同时满足多个约束时，可行域可能变得非常复杂。例如，同时满足上述两个约束相当于在单位球上切一个平面，得到一个"球冠"区域。

### 拉格朗日函数方法

求解约束优化问题的一种经典方法是使用*拉格朗日函数*（Lagrangian function）。这种方法背后的直观思想来自物理学：

想象一个球在一个有墙的容器中滚动。在重力作用下，球会趋向于容器的最低点，但受到墙壁的限制。在平衡状态下，重力（对应目标函数的梯度）会被墙壁施加的反作用力（对应约束函数的梯度）所平衡。重要的是，只有球实际接触到的墙壁才能产生反作用力。

这种直观理解可以用数学方式通过拉格朗日函数来表达：

$$L(\mathbf{x}, \alpha_1, \ldots, \alpha_N) = f(\mathbf{x}) + \sum_{i=1}^N \alpha_i c_i(\mathbf{x})$$

其中系数 $\alpha_i \geq 0$ 被称为*拉格朗日乘数*（Lagrange multipliers）。拉格朗日乘数的作用类似于物理中的反作用力强度，它确保约束条件 $c_i(\mathbf{x}) \leq 0$ 被满足。

特别地，对于不起作用的约束（即 $c_i(\mathbf{x}) < 0$，对应球没有接触到的墙壁），我们有 $\alpha_i = 0$，表示这个约束不需要产生"力"。

求解约束优化问题转化为寻找拉格朗日函数的鞍点：我们希望关于 $\mathbf{x}$ 最小化 $L$，同时关于 $\alpha_i$ 最大化 $L$。这是一个*鞍点*（saddle point）优化问题。

在满足一定条件（如 Slater 条件）的情况下，原约束优化问题的解恰好是拉格朗日函数鞍点问题的解。这一结果是凸优化的强大基础理论之一。

### 惩罚法：实用的近似方法

在实际应用中，精确求解约束优化问题可能很困难。一种常用的近似方法是*惩罚法*（penalty method）：将约束条件通过惩罚项加入目标函数，形成一个无约束问题。

具体来说，我们可以考虑最小化以下修改后的目标函数：

$$\tilde{f}(\mathbf{x}) = f(\mathbf{x}) + \sum_{i=1}^N \lambda_i \max(0, c_i(\mathbf{x}))$$

其中 $\lambda_i > 0$ 是惩罚参数。当约束 $c_i(\mathbf{x}) \leq 0$ 被满足时，对应的惩罚项为零；当约束被违反时，惩罚项为正，且违反程度越大，惩罚越严重。

这种方法在机器学习中非常常见。例如，权重衰减（weight decay）就是一种惩罚方法：

在目标函数中添加项 $\frac{\lambda}{2} \|\mathbf{w}\|^2$ 可以看作是对约束 $\|\mathbf{w}\|^2 - r^2 \leq 0$（即权重范数不超过 $r$）的软执行。通过调整 $\lambda$ 的值，我们可以间接控制权重的大小。

惩罚法的一个主要优点是实现简单，对非凸问题也适用。在实践中，它通常比严格执行约束条件更为稳健，特别是在求解非凸优化问题时。

### 投影法：直接满足约束

另一种处理约束的方法是*投影法*（projection method）。基本思想是：每当算法生成一个可能违反约束的点时，我们将其投影回可行域。

在凸集 $\mathcal{X}$ 上的投影定义为：

$$\mathrm{Proj}_\mathcal{X}(\mathbf{x}) = \mathop{\mathrm{argmin}}_{\mathbf{x}' \in \mathcal{X}} \|\mathbf{x} - \mathbf{x}'\|$$

也就是说，投影点是集合 $\mathcal{X}$ 中离原点 $\mathbf{x}$ 最近的点。

![凸投影示意图](../img/projections.svg)

_图：凸投影示意图。左边是球形约束，右边是菱形约束（对应 L1 范数约束）。黄色点代表集合内点（投影后保持不变），黑色点代表集合外点，红色点代表黑色点在集合上的投影。_

投影的概念在机器学习算法中非常有用。例如，在梯度下降法中，如果我们希望参数满足某个约束，可以在每次更新后将参数投影回可行域。

一个具体例子是梯度截断（gradient clipping），这是处理梯度爆炸问题的常用技术：

$$\mathbf{g} \leftarrow \mathbf{g} \cdot \min(1, \theta/\|\mathbf{g}\|)$$

这个操作将梯度向量 $\mathbf{g}$ 投影到半径为 $\theta$ 的球面上，确保梯度范数不超过阈值 $\theta$。

在压缩感知和稀疏学习中，我们经常将权重向量投影到 L1 球上，以促进稀疏性。这对应于图中右侧的菱形投影。

## 小结

凸性是优化理论中的核心概念，对理解和设计深度学习优化算法提供了重要基础：

- **凸集**是包含任意两点间线段的集合，凸集的交集是凸的，但并集通常不是
- **凸函数**的图像位于其任意两点间连线的下方，具有局部最小值即全局最小值的重要性质
- **詹森不等式**表明凸函数的期望不小于期望的凸函数，在概率模型中有广泛应用
- 可二次微分函数是凸的，当且仅当其 Hessian 矩阵是半正定的
- **约束优化**可通过拉格朗日函数、惩罚法或投影法来处理，这些方法在机器学习算法中都有应用

虽然深度学习模型通常是非凸的，但凸性分析仍然提供了理解优化行为和设计有效算法的重要框架，特别是在损失函数局部区域内，模型常常表现出近似凸的性质。

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_optimization/convexity.md)。本篇为 D2L-x 整理的学习笔记。
