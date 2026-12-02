# 动量法：加速你的优化之旅

在 :numref:`sec_sgd`一节中，我们详述了随机梯度下降的原理和实现方法。当我们只能获取嘈杂的梯度信息时，优化过程面临着许多挑战。对于这类带有噪声的梯度，选择合适的学习率变得尤为重要：如果学习率衰减太快，优化过程可能会过早停滞；相反，如果学习率过大，我们又可能无法收敛到最优解。

## 基础概念

本节将探讨一种更高效的优化算法——动量法，它特别适合解决实际应用中常见的某些类型优化问题。

### 泄漏平均值：累积过去的智慧

在前一节中，我们讨论了小批量随机梯度下降如何加速计算过程。除了计算加速，它还带来了一个重要的副作用：通过平均多个样本的梯度，显著减小了梯度的方差（即噪声）。

小批量随机梯度下降的梯度计算可以表示为：

$$
\mathbf{g}_{t, t-1} = \partial_{\mathbf{w}} \frac{1}{|\mathcal{B}_t|} \sum_{i \in \mathcal{B}_t} f(\mathbf{x}_{i}, \mathbf{w}_{t-1}) = \frac{1}{|\mathcal{B}_t|} \sum_{i \in \mathcal{B}_t} \mathbf{h}_{i, t-1}.
$$

为简化表示，我们用 $\mathbf{h}_{i, t-1} = \partial_{\mathbf{w}} f(\mathbf{x}_i, \mathbf{w}_{t-1})$ 表示在时间步 $t-1$ 时使用权重 $\mathbf{w}_{t-1}$ 计算的样本 $i$ 的梯度。

如果我们能够进一步降低梯度方差，甚至超过小批量梯度平均带来的效果，那将会非常有益。实现这一目标的一种方法是引入**泄漏平均值**（leaky average）来替代单纯的梯度计算：

$$\mathbf{v}_t = \beta \mathbf{v}_{t-1} + \mathbf{g}_{t, t-1}$$

其中 $\beta \in (0, 1)$ 是一个控制历史信息保留程度的参数。这个公式实际上是将即时梯度替换为了多个"历史"梯度的加权平均。这里的 $\mathbf{v}$ 被称为**动量**（momentum），它累积并保存了过去梯度的信息。

为了更直观地理解这个过程，我们可以将 $\mathbf{v}_t$ 递归展开：

$$
\begin{aligned}
\mathbf{v}_t &= \beta \mathbf{v}_{t-1} + \mathbf{g}_{t, t-1} \\
&= \beta(\beta \mathbf{v}_{t-2} + \mathbf{g}_{t-1, t-2}) + \mathbf{g}_{t, t-1} \\
&= \beta^2 \mathbf{v}_{t-2} + \beta \mathbf{g}_{t-1, t-2} + \mathbf{g}_{t, t-1} \\
\end{aligned}
$$

继续展开 $\mathbf{v}_{t-2}$：

$$
\begin{aligned}
\mathbf{v}_t &= \beta^2 (\beta \mathbf{v}_{t-3} + \mathbf{g}_{t-2, t-3}) + \beta \mathbf{g}_{t-1, t-2} + \mathbf{g}_{t, t-1} \\
&= \beta^3 \mathbf{v}_{t-3} + \beta^2 \mathbf{g}_{t-2, t-3} + \beta \mathbf{g}_{t-1, t-2} + \mathbf{g}_{t, t-1} \\
\end{aligned}
$$

以此类推，完整展开后得到：

$$
\begin{aligned}
\mathbf{v}_t &= \beta^{t-1} \mathbf{v}_1 + \sum_{\tau = 0}^{t-2} \beta^{\tau} \mathbf{g}_{t-\tau, t-\tau-1} \\
&= \sum_{\tau = 0}^{t-1} \beta^{\tau} \mathbf{g}_{t-\tau, t-\tau-1} \quad \text{(假设 $\mathbf{v}_1 = \mathbf{g}_{1,0}$)}
\end{aligned}
$$

**数值示例**：假设我们有一个一维优化问题，梯度序列为 $g_1 = 4, g_2 = -2, g_3 = 1$（简化表示为 $g_t = \mathbf{g}_{t,t-1}$），动量参数 $\beta = 0.9$。

使用递归定义计算：

- $v_1 = g_1 = 4$
- $v_2 = 0.9 \times 4 + (-2) = 1.6$
- $v_3 = 0.9 \times 1.6 + 1 = 2.44$

也可以直接使用展开式计算 $v_3$：

- $v_3 = \sum_{\tau=0}^{2} \beta^{\tau} g_{3-\tau} = g_3 + \beta g_2 + \beta^2 g_1 = 1 + 0.9 \times (-2) + 0.9^2 \times 4 = 1 - 1.8 + 3.24 = 2.44$

请注意，虽然 $g_2$ 为负值，但累积的动量 $v_3$ 仍然是正的，这说明动量法保持了初始梯度方向的趋势，不会因为单个负梯度而立即改变方向。

从展开式可以看出，较大的 $\beta$ 值会让更久远的历史梯度在当前更新中保持较高的权重，形成一个长期平均效应；而较小的 $\beta$ 值则使当前梯度的影响更大，仅相当于对标准梯度法的轻微修正。

这种做法类似于我们在做重要决策时，不仅考虑当前状况，还会参考过去的经验和趋势，以得出更稳健的判断。通过这种方式，我们的优化方向不再仅指向单个样本梯度最陡的方向，而是指向过去一系列梯度的加权平均方向，这通常能提供更稳定、更可靠的下降路径。

上述思想构成了"加速"梯度方法的基础。在优化问题条件不佳的情况下（例如，某些方向的进展比其他方向慢得多，就像在狭窄的峡谷中行走），动量方法能带来额外的效率提升。实际上，即使对于无噪声的凸问题，动量带来的加速效果也是其受欢迎的关键原因之一。

### 条件不佳的问题：穿越崎岖地形的挑战

为了更好地理解动量法的几何特性，让我们先回顾一下标准梯度下降在处理不那么"友好"的目标函数时的表现。

在 :numref:`sec_gd` 中，我们使用了函数 $f(\mathbf{x}) = x_1^2 + 2 x_2^2$，这是一个中度扭曲的椭球目标函数。现在，我们通过进一步拉伸 $x_1$ 方向来增加函数的扭曲程度：

$$f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2.$$

与之前一样，这个函数在点 $(0, 0)$ 处取得最小值，但现在它在 $x_1$ 方向上变得**非常**平坦。这种平坦性会使得梯度下降算法在该方向上进展缓慢。

**数值示例**：在点 $(2, 1)$ 处，梯度为：

- $\nabla f(2, 1) = (0.2 \times 2, 4 \times 1) = (0.4, 4)$

可以看到，即使 $x_1$ 的值比 $x_2$ 大一倍，其梯度分量却比 $x_2$ 的梯度分量小 10 倍，这表明在 $x_1$ 方向上的优化会非常缓慢。

想象一下，你正在一个山谷中徒步，谷底并不均匀 —— 一个方向很陡峭（对应 $x_2$ 方向），另一个方向则相当平缓（对应 $x_1$ 方向）。仅靠普通梯度下降算法，就好比你每一步都严格沿着当前位置最陡的方向走，这可能会导致你在陡峭方向上来回震荡，而在平缓方向上进展缓慢。

```python
from matplotlib import pyplot as plt
from matplotlib_inline import backend_inline
import torch

def use_svg_display():
    """Use the svg format to display a plot in Jupyter."""
    backend_inline.set_matplotlib_formats('svg')


def set_figsize(figsize=(3.5, 2.5)):
    """Set the figure size for matplotlib."""
    use_svg_display()
    plt.rcParams['figure.figsize'] = figsize


def show_trace_2d(f, results):
    """Show the trace of 2D variables during optimization."""

    set_figsize()
    plt.plot(*zip(*results), '-o', color='#ff7f0e')
    x1, x2 = torch.meshgrid(torch.arange(-5.5, 1.0, 0.1),
                            torch.arange(-3.0, 1.0, 0.1), indexing='ij')
    plt.contour(x1, x2, f(x1, x2), colors='#1f77b4')
    plt.xlabel('x1')
    plt.ylabel('x2')


def train_2d(trainer, steps=20, f_grad=None):
    """Optimize a 2D objective function with a customized trainer."""

    # `s1` and `s2` are internal state variables that will be used in Momentum, adagrad, RMSProp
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
```

让我们通过代码实验来观察标准梯度下降在这个函数上的表现：

```python
eta = 0.4  # Learning rate
def f_2d(x1, x2):
    return 0.1 * x1 ** 2 + 2 * x2 ** 2  # Objective function
def gd_2d(x1, x2, s1, s2):
    return (x1 - eta * 0.2 * x1, x2 - eta * 4 * x2, 0, 0)  # Gradient descent update

show_trace_2d(f_2d, train_2d(gd_2d))
```

从这个函数的构造可以看出，$x_2$ 方向的梯度比 $x_1$ 方向的梯度大得多，变化也快得多。这导致了一个两难困境：

- 如果选择较小的学习率，我们可以确保解在 $x_2$ 方向不会发散，但要付出在 $x_1$ 方向收敛极为缓慢的代价。
- 相反，如果选择较大的学习率，虽然在 $x_1$ 方向上进展快，但在 $x_2$ 方向上可能会发散，导致整体优化失败。

**数值分析**：如果学习率 $\eta = 0.4$，假设我们起始于点 $(-5, -2)$：

- 第一步更新：
  - $x_1$ 更新：$-5 - 0.4 \times 0.2 \times (-5) = -5 + 0.4 = -4.6$
  - $x_2$ 更新：$-2 - 0.4 \times 4 \times (-2) = -2 + 3.2 = 1.2$
- 可以看到 $x_2$ 方向变化非常剧烈，从 $-2$ 直接变为 $1.2$，而 $x_1$ 方向变化较小。

下面的例子展示了即使将学习率从 $0.4$ 略微提高到 $0.6$，优化路径也会发生显著变化：$x_1$ 方向的收敛有所加速，但整体解的质量反而变差了。

```python
eta = 0.6  # Slightly increased learning rate
show_trace_2d(f_2d, train_2d(gd_2d))
```

### 动量法：智能地穿越优化地形

**动量法**（momentum）可以有效解决上述梯度下降的困境。观察前面的优化轨迹，我们可能会直觉地认为：如果能够累积过去的梯度信息，或许可以获得更好的前进方向。

这就像在复杂地形中徒步时，不仅考虑当前坡度，还要保持一定的行进"惯性"，使得路径更加平滑和高效。在平坦地形上（如 $x_1$ 方向），惯性帮助我们保持前进；而在陡峭地形上（如 $x_2$ 方向），当我们来回震荡时，惯性会相互抵消，减少不必要的摆动。

具体来说，在 $x_1$ 方向上，因为梯度方向基本一致，动量会累积这些相似梯度，增加每一步的前进距离。而在梯度频繁变向的 $x_2$ 方向，相反方向的梯度会通过动量相互抵消，从而减小步长波动。

**数值示例**：假设 $\beta = 0.5$，$\eta = 0.6$，起始点 $(-5, -2)$，初始动量 $v_1 = 0$, $v_2 = 0$：

- 第一步：
  - 梯度：$(0.2 \times (-5), 4 \times (-2)) = (-1, -8)$
  - 新动量：$v_1 = 0.5 \times 0 + (-1) = -1$, $v_2 = 0.5 \times 0 + (-8) = -8$
  - 参数更新：$x_1 = -5 - 0.6 \times (-1) = -4.4$, $x_2 = -2 - 0.6 \times (-8) = 2.8$
- 第二步：
  - 梯度：$(0.2 \times (-4.4), 4 \times 2.8) = (-0.88, 11.2)$
  - 新动量：$v_1 = 0.5 \times (-1) + (-0.88) = -1.38$, $v_2 = 0.5 \times (-8) + 11.2 = 7.2$
  - 参数更新：$x_1 = -4.4 - 0.6 \times (-1.38) = -3.57$, $x_2 = 2.8 - 0.6 \times 7.2 = -1.52$

使用动量 $\mathbf{v}_t$ 替代原始梯度 $\mathbf{g}_t$，我们可以得到以下更新公式：

$$
\begin{aligned}
\mathbf{v}_t &= \beta \mathbf{v}_{t-1} + \mathbf{g}_{t, t-1}, \\
\mathbf{x}_t &= \mathbf{x}_{t-1} - \eta_t \mathbf{v}_t.
\end{aligned}
$$

值得注意的是，当 $\beta = 0$ 时，动量法退化为标准梯度下降算法。

让我们通过代码实验来观察动量法的实际效果：

```python
def momentum_2d(x1, x2, v1, v2):
    v1 = beta * v1 + 0.2 * x1  # Update momentum in x1 direction
    v2 = beta * v2 + 4 * x2    # Update momentum in x2 direction
    return x1 - eta * v1, x2 - eta * v2, v1, v2  # Return updated variables and momentum

eta, beta = 0.6, 0.5  # Learning rate and momentum parameter
show_trace_2d(f_2d, train_2d(momentum_2d))
```

正如我们所见，即使使用与前面相同的学习率 $\eta=0.6$，动量法仍然实现了良好的收敛。这展示了动量法在处理条件不佳的优化问题时的强大能力。

让我们进一步探索动量参数 $\beta$ 的影响。将其减半至 $\beta = 0.25$ 会导致什么结果？

```python
eta, beta = 0.6, 0.25  # Same learning rate, reduced momentum
show_trace_2d(f_2d, train_2d(momentum_2d))
```

我们可以看到，降低动量参数导致收敛路径不如之前平滑，但仍然比没有动量时的情况要好得多。

动量法不仅可以应用于标准梯度下降，还可以与随机梯度下降（特别是小批量随机梯度下降）结合使用。唯一的区别是，在随机版本中，我们将确定性梯度 $\mathbf{g}_{t, t-1}$ 替换为随机估计的梯度 $\mathbf{g}_t$。为了实现方便，我们通常在时间 $t=0$ 时将动量初始化为零向量，即 $\mathbf{v}_0 = \mathbf{0}$。

### 有效样本权重：历史梯度的影响力

回顾动量的展开式 $\mathbf{v}_t = \sum_{\tau = 0}^{t-1} \beta^{\tau} \mathbf{g}_{t-\tau, t-\tau-1}$，我们可以发现一个有趣的现象。在极限情况下，有：

$$\sum_{\tau=0}^\infty \beta^\tau = \frac{1}{1-\beta}$$

这个式子的推导如下：
对于无穷级数 $S = 1 + \beta + \beta^2 + \beta^3 + \ldots$
我们有 $\beta S = \beta + \beta^2 + \beta^3 + \ldots$
因此 $S - \beta S = 1$
整理得 $S(1-\beta) = 1$，所以 $S = \frac{1}{1-\beta}$

**数值示例**：

- 当 $\beta = 0.9$ 时，$\frac{1}{1-0.9} = 10$，意味着动量相当于平均了大约 10 个历史梯度
- 当 $\beta = 0.99$ 时，$\frac{1}{1-0.99} = 100$，意味着有效样本数增加到约 100

这个结果告诉我们，使用动量法相当于在采用步长为 $\frac{\eta}{1-\beta}$ 的同时，选择了一个可能更优的下降方向。这有效地将学习率放大了 $\frac{1}{1-\beta}$ 倍，同时提供了更稳定的优化路径。

例如，当 $\beta = 0.9$ 时，动量法相当于同时考虑了约 $\frac{1}{1-0.9} = 10$ 个过去梯度的加权平均，这大大增加了算法的稳定性。

为了直观地展示不同 $\beta$ 值如何影响历史梯度的权重，我们可以绘制 $\beta^x$ 随时间 $x$ 的变化图：

```python
set_figsize()
betas = [0.95, 0.9, 0.6, 0]
for beta in betas:
    x = torch.arange(40).detach().numpy()
    plt.plot(x, beta ** x, label=f'beta = {beta:.2f}')
plt.xlabel('time')
plt.legend();
```

从图中可以看出，$\beta$ 值越大，历史梯度的影响衰减得越慢，使得更远的历史信息仍能影响当前的更新方向。

**具体数值比较**：

- 当 $\beta = 0.95$ 时，10 步前的梯度权重为 $0.95^{10} \approx 0.599$，仍然保留了约 60%的影响力
- 当 $\beta = 0.9$ 时，10 步前的梯度权重为 $0.9^{10} \approx 0.349$，保留了约 35%的影响力
- 当 $\beta = 0.6$ 时，10 步前的梯度权重为 $0.6^{10} \approx 0.006$，影响力已几乎可以忽略

## 实际实验

理论分析之后，让我们来看看动量法在实际问题上的表现。

### 从零开始实现动量法

与小批量随机梯度下降相比，动量法需要维护一组额外的变量——速度（velocity）向量。这个速度向量与模型参数具有相同的形状。在下面的实现中，我们称这些变量为 `states`：

```python
def init_momentum_states(feature_dim):
    v_w = torch.zeros((feature_dim, 1))  # Momentum for weights
    v_b = torch.zeros(1)                 # Momentum for bias
    return (v_w, v_b)
```

动量法的核心更新逻辑如下：

```python
def sgd_momentum(params, states, hyperparams):
    for p, v in zip(params, states):
        with torch.no_grad():
            v[:] = hyperparams['momentum'] * v + p.grad  # Update momentum
            p[:] -= hyperparams['lr'] * v               # Update parameters
        p.grad.data.zero_()  # Reset gradients
```

现在让我们在实际问题上测试动量法的性能：

```python
def train_momentum(lr, momentum, num_epochs=2):
    train_ch11(sgd_momentum, init_momentum_states(feature_dim),
                   {'lr': lr, 'momentum': momentum}, data_iter,
                   feature_dim, num_epochs)

data_iter, feature_dim = get_data_ch11(batch_size=10)
train_momentum(0.02, 0.5)  # 使用较小的动量参数
```

当我们将动量参数 `momentum` 增加到 0.9 时，相当于考虑了约 $\frac{1}{1-0.9} = 10$ 个历史梯度。为了保持稳定性，我们适当降低学习率至 0.01：

```python
train_momentum(0.01, 0.9)  # 提高动量参数
```

进一步降低学习率至 0.005，我们可以获得更好的收敛性能：

```python
train_momentum(0.005, 0.9)  # 进一步微调学习率
```

### 简洁实现

现代深度学习框架已经内置了动量法，我们只需设置相应的参数即可：

```python
trainer = torch.optim.SGD
train_concise_ch11(trainer, {'lr': 0.005, 'momentum': 0.9}, data_iter)
```

## 理论分析

前面的二维示例 $f(x) = 0.1 x_1^2 + 2 x_2^2$ 虽然简单，但实际上它代表了一类在实际应用中非常常见的问题。接下来，我们将从理论角度分析动量法，特别是在凸二次函数优化中的表现。

### 二次凸函数：更一般的视角

考虑这样一个一般形式的二次函数：

$$h(\mathbf{x}) = \frac{1}{2} \mathbf{x}^\top \mathbf{Q} \mathbf{x} + \mathbf{x}^\top \mathbf{c} + b.$$

这里，$\mathbf{Q}$ 是一个正定矩阵（即所有特征值都大于零的对称矩阵），$\mathbf{c}$ 是一个向量，$b$ 是一个标量常数。对于这类函数，其最小值点可以直接计算为 $\mathbf{x}^* = -\mathbf{Q}^{-1} \mathbf{c}$，对应的最小值是 $b - \frac{1}{2} \mathbf{c}^\top \mathbf{Q}^{-1} \mathbf{c}$。

**最小值点计算推导**：
对 $h(\mathbf{x})$ 求导并令其为零：
$$\nabla h(\mathbf{x}) = \mathbf{Q}\mathbf{x} + \mathbf{c} = \mathbf{0}$$
解得 $\mathbf{x}^* = -\mathbf{Q}^{-1}\mathbf{c}$

**最小值计算推导**：
将 $\mathbf{x}^*$ 代入原函数：

$$
\begin{aligned}
h(\mathbf{x}^*) &= \frac{1}{2}(-\mathbf{Q}^{-1}\mathbf{c})^\top \mathbf{Q} (-\mathbf{Q}^{-1}\mathbf{c}) + (-\mathbf{Q}^{-1}\mathbf{c})^\top \mathbf{c} + b \\
&= \frac{1}{2}\mathbf{c}^\top (\mathbf{Q}^{-1})^\top \mathbf{Q} \mathbf{Q}^{-1}\mathbf{c} - \mathbf{c}^\top \mathbf{Q}^{-1}\mathbf{c} + b \\
&= \frac{1}{2}\mathbf{c}^\top \mathbf{Q}^{-1}\mathbf{c} - \mathbf{c}^\top \mathbf{Q}^{-1}\mathbf{c} + b \\
&= b - \frac{1}{2}\mathbf{c}^\top \mathbf{Q}^{-1}\mathbf{c}
\end{aligned}
$$

利用这一信息，我们可以将函数 $h$ 重写为：

$$h(\mathbf{x}) = \frac{1}{2} (\mathbf{x} - \mathbf{Q}^{-1} \mathbf{c})^\top \mathbf{Q} (\mathbf{x} - \mathbf{Q}^{-1} \mathbf{c}) + b - \frac{1}{2} \mathbf{c}^\top \mathbf{Q}^{-1} \mathbf{c}.$$

**重写推导**：
我们将 $\mathbf{x}$ 拆分为 $\mathbf{x} = (\mathbf{x} - \mathbf{x}^*) + \mathbf{x}^*$，其中 $\mathbf{x}^* = -\mathbf{Q}^{-1}\mathbf{c}$：

$$
\begin{aligned}
h(\mathbf{x}) &= \frac{1}{2}\mathbf{x}^\top \mathbf{Q} \mathbf{x} + \mathbf{x}^\top \mathbf{c} + b \\
&= \frac{1}{2}((\mathbf{x} - \mathbf{x}^*) + \mathbf{x}^*)^\top \mathbf{Q} ((\mathbf{x} - \mathbf{x}^*) + \mathbf{x}^*) + ((\mathbf{x} - \mathbf{x}^*) + \mathbf{x}^*)^\top \mathbf{c} + b \\
\end{aligned}
$$

展开后整理（利用 $\mathbf{Q}\mathbf{x}^* = -\mathbf{c}$ 以及 $\mathbf{Q}$ 的对称性）：

$$
\begin{aligned}
h(\mathbf{x}) &= \frac{1}{2}(\mathbf{x} - \mathbf{x}^*)^\top \mathbf{Q} (\mathbf{x} - \mathbf{x}^*) + \frac{1}{2}(\mathbf{x}^*)^\top \mathbf{Q} \mathbf{x}^* + (\mathbf{x}^*)^\top \mathbf{c} + b + \text{交叉项} \\
&= \frac{1}{2}(\mathbf{x} - \mathbf{x}^*)^\top \mathbf{Q} (\mathbf{x} - \mathbf{x}^*) + \frac{1}{2}(\mathbf{Q}^{-1}\mathbf{c})^\top \mathbf{Q} \mathbf{Q}^{-1}\mathbf{c} - \mathbf{c}^\top \mathbf{Q}^{-1}\mathbf{c} + b + \text{交叉项} \\
\end{aligned}
$$

由于交叉项可以证明为零，最终得到：

$$h(\mathbf{x}) = \frac{1}{2} (\mathbf{x} - \mathbf{Q}^{-1} \mathbf{c})^\top \mathbf{Q} (\mathbf{x} - \mathbf{Q}^{-1} \mathbf{c}) + b - \frac{1}{2} \mathbf{c}^\top \mathbf{Q}^{-1} \mathbf{c}$$

这个表达式清楚地表明，函数值与当前点 $\mathbf{x}$ 到最优点 $\mathbf{x}^* = -\mathbf{Q}^{-1} \mathbf{c}$ 的"距离"（由矩阵 $\mathbf{Q}$ 定义的度量）有关。

**数值示例**：假设 $\mathbf{Q} = \begin{pmatrix} 2 & 0 \\ 0 & 4 \end{pmatrix}$，$\mathbf{c} = \begin{pmatrix} -4 \\ 8 \end{pmatrix}$，$b = 5$。

则 $\mathbf{Q}^{-1} = \begin{pmatrix} 0.5 & 0 \\ 0 & 0.25 \end{pmatrix}$，
$\mathbf{x}^* = -\mathbf{Q}^{-1}\mathbf{c} = \begin{pmatrix} 2 \\ -2 \end{pmatrix}$，
最小值为 $b - \frac{1}{2}\mathbf{c}^\top \mathbf{Q}^{-1}\mathbf{c} = 5 - \frac{1}{2}((-4) \times 0.5 \times (-4) + 8 \times 0.25 \times 8) = 5 - \frac{1}{2}(8 + 16) = -7$。

函数 $h$ 关于 $\mathbf{x}$ 的梯度为：

$$\partial_{\mathbf{x}} h(\mathbf{x}) = \mathbf{Q} (\mathbf{x} - \mathbf{Q}^{-1} \mathbf{c})$$

**梯度推导**：

$$
\begin{aligned}
\partial_{\mathbf{x}} h(\mathbf{x}) &= \partial_{\mathbf{x}} \left(\frac{1}{2} \mathbf{x}^\top \mathbf{Q} \mathbf{x} + \mathbf{x}^\top \mathbf{c} + b\right) \\
&= \frac{1}{2} \partial_{\mathbf{x}}(\mathbf{x}^\top \mathbf{Q} \mathbf{x}) + \mathbf{c} \\
&= \frac{1}{2}(\mathbf{Q} + \mathbf{Q}^\top)\mathbf{x} + \mathbf{c} \\
&= \mathbf{Q}\mathbf{x} + \mathbf{c} \quad \text{(因为 $\mathbf{Q}$ 是对称矩阵)} \\
&= \mathbf{Q}(\mathbf{x} + \mathbf{Q}^{-1}\mathbf{c}) \\
&= \mathbf{Q}(\mathbf{x} - \mathbf{x}^*)
\end{aligned}
$$

这表明梯度方向由当前位置与最优位置之间的差值决定，并受矩阵 $\mathbf{Q}$ 的"形状"影响。

因为 $\mathbf{Q}$ 是正定的，我们可以将其分解为：$\mathbf{Q} = \mathbf{O}^\top \boldsymbol{\Lambda} \mathbf{O}$，其中 $\mathbf{O}$ 是正交矩阵（几何上相当于旋转操作），$\boldsymbol{\Lambda}$ 是包含 $\mathbf{Q}$ 所有特征值的对角矩阵。

**矩阵分解解释**：

- 正交矩阵 $\mathbf{O}$ 满足 $\mathbf{O}\mathbf{O}^\top = \mathbf{O}^\top\mathbf{O} = \mathbf{I}$，表示坐标系的旋转变换
- 对角矩阵 $\boldsymbol{\Lambda}$ 的对角元素是 $\mathbf{Q}$ 的特征值，表示在新坐标系中各方向的"缩放"程度
- 例如，对于 $\mathbf{Q} = \begin{pmatrix} 0.1 & 0 \\ 0 & 2 \end{pmatrix}$，$\mathbf{O}$ 是单位矩阵，$\boldsymbol{\Lambda} = \mathbf{Q}$，特征值分别是 0.1 和 2

这种分解使我们能够通过变量替换 $\mathbf{z} := \mathbf{O} (\mathbf{x} - \mathbf{Q}^{-1} \mathbf{c})$ 将问题简化：

$$h(\mathbf{z}) = \frac{1}{2} \mathbf{z}^\top \boldsymbol{\Lambda} \mathbf{z} + b'.$$

其中 $b' = b - \frac{1}{2} \mathbf{c}^\top \mathbf{Q}^{-1} \mathbf{c}$ 是一个常数。

**变量替换推导**：

$$
\begin{aligned}
h(\mathbf{x}) &= \frac{1}{2} (\mathbf{x} - \mathbf{Q}^{-1} \mathbf{c})^\top \mathbf{Q} (\mathbf{x} - \mathbf{Q}^{-1} \mathbf{c}) + b - \frac{1}{2} \mathbf{c}^\top \mathbf{Q}^{-1} \mathbf{c} \\
&= \frac{1}{2} (\mathbf{x} - \mathbf{Q}^{-1} \mathbf{c})^\top \mathbf{O}^\top \boldsymbol{\Lambda} \mathbf{O} (\mathbf{x} - \mathbf{Q}^{-1} \mathbf{c}) + b' \\
&= \frac{1}{2} (\mathbf{O}(\mathbf{x} - \mathbf{Q}^{-1} \mathbf{c}))^\top \boldsymbol{\Lambda} (\mathbf{O}(\mathbf{x} - \mathbf{Q}^{-1} \mathbf{c})) + b' \\
&= \frac{1}{2} \mathbf{z}^\top \boldsymbol{\Lambda} \mathbf{z} + b'
\end{aligned}
$$

在这个转换后的空间中，梯度下降更新变为：

$$\mathbf{z}_t = \mathbf{z}_{t-1} - \boldsymbol{\Lambda} \mathbf{z}_{t-1} = (\mathbf{I} - \boldsymbol{\Lambda}) \mathbf{z}_{t-1}.$$

**梯度下降更新推导**：
在 $\mathbf{z}$ 空间中，函数为 $h(\mathbf{z}) = \frac{1}{2} \mathbf{z}^\top \boldsymbol{\Lambda} \mathbf{z} + b'$
梯度为 $\nabla h(\mathbf{z}) = \boldsymbol{\Lambda} \mathbf{z}$
使用学习率为 1 的梯度下降：
$$\mathbf{z}_t = \mathbf{z}_{t-1} - \nabla h(\mathbf{z}_{t-1}) = \mathbf{z}_{t-1} - \boldsymbol{\Lambda} \mathbf{z}_{t-1} = (\mathbf{I} - \boldsymbol{\Lambda}) \mathbf{z}_{t-1}$$

这个表达式揭示了一个关键事实：在 $\mathbf{Q}$ 的特征向量所定义的坐标系中，梯度下降实际上是沿每个坐标轴独立进行的，不同方向之间没有相互影响。

**数值示例**：对于 $\boldsymbol{\Lambda} = \begin{pmatrix} 0.1 & 0 \\ 0 & 2 \end{pmatrix}$，更新公式为：
$$\mathbf{z}_t = \begin{pmatrix} 1-0.1 & 0 \\ 0 & 1-2 \end{pmatrix} \mathbf{z}_{t-1} = \begin{pmatrix} 0.9 & 0 \\ 0 & -1 \end{pmatrix} \mathbf{z}_{t-1}$$

这表明在特征值较小的方向上（0.1），每次迭代只减少 10%的距离；而在特征值较大的方向上（2），每次迭代会超调并在最优点另一侧震荡。

同样，动量法在这个转换空间中的更新方程为：

$$
\begin{aligned}
\mathbf{v}_t &= \beta \mathbf{v}_{t-1} + \boldsymbol{\Lambda} \mathbf{z}_{t-1} \\
\mathbf{z}_t &= \mathbf{z}_{t-1} - \eta (\beta \mathbf{v}_{t-1} + \boldsymbol{\Lambda} \mathbf{z}_{t-1}) \\
&= (\mathbf{I} - \eta \boldsymbol{\Lambda}) \mathbf{z}_{t-1} - \eta \beta \mathbf{v}_{t-1}.
\end{aligned}
$$

**动量法推导**：
定义动量 $\mathbf{v}_t = \beta \mathbf{v}_{t-1} + \boldsymbol{\Lambda} \mathbf{z}_{t-1}$
参数更新 $\mathbf{z}_t = \mathbf{z}_{t-1} - \eta \mathbf{v}_t$
代入得 $\mathbf{z}_t = \mathbf{z}_{t-1} - \eta (\beta \mathbf{v}_{t-1} + \boldsymbol{\Lambda} \mathbf{z}_{t-1})$
整理得 $\mathbf{z}_t = (\mathbf{I} - \eta \boldsymbol{\Lambda}) \mathbf{z}_{t-1} - \eta \beta \mathbf{v}_{t-1}$

这个结果证明了一个重要定理：对于二次凸函数，不论是标准梯度下降还是带动量的梯度下降，优化过程都可以分解为沿着特征向量方向的一系列独立的一维优化问题。

这一理论结果解释了为什么我们前面看到的简单二维例子能够很好地代表更复杂的优化场景，因为许多实际问题在局部可以近似为二次函数。

### 标量函数：最简单的情况

为了更直观地理解动量法的收敛特性，让我们考察最简单的情况：一维二次函数 $f(x) = \frac{\lambda}{2} x^2$，其中 $\lambda > 0$。

对于标准梯度下降，更新公式为：

$$x_{t+1} = x_t - \eta \lambda x_t = (1 - \eta \lambda) x_t.$$

**推导过程**：
函数 $f(x) = \frac{\lambda}{2} x^2$ 的导数是 $f'(x) = \lambda x$
梯度下降更新：$x_{t+1} = x_t - \eta f'(x_t) = x_t - \eta \lambda x_t = (1 - \eta \lambda) x_t$

只要 $|1 - \eta \lambda| < 1$，这个迭代过程就会以指数速度收敛到最优解 $x^* = 0$。经过 $t$ 步迭代后，我们有 $x_t = (1 - \eta \lambda)^t x_0$。

**数值示例**：
假设 $\lambda = 0.5$，$\eta = 0.1$，$x_0 = 10$：

- $x_1 = (1 - 0.1 \times 0.5) \times 10 = 0.95 \times 10 = 9.5$
- $x_2 = 0.95 \times 9.5 = 9.025$
- $x_3 = 0.95 \times 9.025 = 8.57$
- ...
- $x_{10} = 0.95^{10} \times 10 = 0.599 \times 10 = 5.99$

这表明，随着学习率 $\eta$ 增加（但保持 $\eta \lambda < 1$），收敛速度会加快。然而，一旦 $\eta \lambda > 1$，迭代就开始发散，且当 $\eta \lambda > 2$ 时，发散变得不可逆。

下面的图表展示了不同 $\lambda$ 值下，$(1 - \eta \lambda)^t$ 随时间的变化情况，其中 $\eta = 0.1$：

```python
lambdas = [0.1, 1, 10, 19]
eta = 0.1
set_figsize((6, 4))
for lam in lambdas:
    t = torch.arange(20).detach().numpy()
    plt.plot(t, (1 - eta * lam) ** t, label=f'lambda = {lam:.2f}')
plt.xlabel('time')
plt.legend();
```

对于动量法，我们需要同时跟踪位置 $x$ 和动量 $v$。更新方程可以写成矩阵形式：

$$
\begin{bmatrix} v_{t+1} \\ x_{t+1} \end{bmatrix} =
\begin{bmatrix} \beta & \lambda \\ -\eta \beta & (1 - \eta \lambda) \end{bmatrix}
\begin{bmatrix} v_{t} \\ x_{t} \end{bmatrix} = \mathbf{R}(\beta, \eta, \lambda) \begin{bmatrix} v_{t} \\ x_{t} \end{bmatrix}.
$$

**矩阵形式推导**：
动量更新方程：

- $v_{t+1} = \beta v_t + \lambda x_t$
- $x_{t+1} = x_t - \eta v_{t+1} = x_t - \eta (\beta v_t + \lambda x_t) = (1 - \eta \lambda)x_t - \eta \beta v_t$

写成矩阵形式：
$$\begin{bmatrix} v_{t+1} \\ x_{t+1} \end{bmatrix} = \begin{bmatrix} \beta & \lambda \\ -\eta \beta & (1 - \eta \lambda) \end{bmatrix} \begin{bmatrix} v_{t} \\ x_{t} \end{bmatrix}$$

我们用矩阵 $\mathbf{R}$ 来描述系统的整体更新规则。经过 $t$ 步迭代后，初始状态 $[v_0, x_0]$ 会变为 $\mathbf{R}^t [v_0, x_0]$。因此，收敛速度主要由矩阵 $\mathbf{R}$ 的特征值决定。

**数值示例**：
假设 $\lambda = 0.5$，$\eta = 0.1$，$\beta = 0.9$，$x_0 = 10$，$v_0 = 0$：

$$\mathbf{R} = \begin{bmatrix} 0.9 & 0.5 \\ -0.09 & 0.95 \end{bmatrix}$$

- 第 1 步：
  $$\begin{bmatrix} v_1 \\ x_1 \end{bmatrix} = \begin{bmatrix} 0.9 & 0.5 \\ -0.09 & 0.95 \end{bmatrix} \begin{bmatrix} 0 \\ 10 \end{bmatrix} = \begin{bmatrix} 5 \\ 9.5 \end{bmatrix}$$

- 第 2 步：
  $$\begin{bmatrix} v_2 \\ x_2 \end{bmatrix} = \begin{bmatrix} 0.9 & 0.5 \\ -0.09 & 0.95 \end{bmatrix} \begin{bmatrix} 5 \\ 9.5 \end{bmatrix} = \begin{bmatrix} 9.25 \\ 8.68 \end{bmatrix}$$

研究表明，当 $0 < \eta \lambda < 2 + 2\beta$ 时，动量法能够保证收敛。与标准梯度下降的条件 $0 < \eta \lambda < 2$ 相比，这提供了更广泛的参数选择范围。此外，较大的 $\beta$ 值通常能带来更好的收敛性能。

想要深入了解动量法的数学性质，可参考 :cite:`Goh.2017` 的可视化文章和 :cite:`Flammarion.Bach.2015` 的理论分析。

## 小结

- 动量法通过累积过去梯度的信息替代单纯的即时梯度，显著加快了优化收敛速度。
- 动量法对标准梯度下降和随机梯度下降都能带来明显改进。
- 使用动量法可以有效防止优化过程在复杂目标函数上停滞不前的问题。
- 动量法对历史梯度进行了指数加权平均，有效样本数约为 $\frac{1}{1-\beta}$，其中 $\beta$ 是动量参数。
- 在凸二次优化问题中，动量法的理论性质可以被精确分析，这些分析结果能够指导我们在实际应用中选择合适的参数。
- 动量法实现简单，只需在标准优化算法基础上添加额外的状态向量（动量 $\mathbf{v}$）。

## 练习

1. 尝试使用不同的动量超参数和学习率组合，观察并分析实验结果的差异。
2. 使用梯度下降和动量法分别求解一个多特征值二次问题：$f(x) = \frac{1}{2} \sum_i \lambda_i x_i^2$，其中特征值呈几何级数衰减，例如 $\lambda_i = 2^{-i}$。从 $x_i = 1$ 开始，绘制优化轨迹并比较两种算法的性能差异。
3. 推导二次函数 $h(\mathbf{x}) = \frac{1}{2} \mathbf{x}^\top \mathbf{Q} \mathbf{x} + \mathbf{x}^\top \mathbf{c} + b$ 的最小值和最小化器的完整过程。
4. 分析在随机环境下动量法的表现：当我们将动量法应用于随机梯度下降或小批量随机梯度下降时，算法行为会有什么变化？不同参数组合如何影响收敛性能？

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_optimization/momentum.md)。本篇为 D2L-x 整理的学习笔记。
