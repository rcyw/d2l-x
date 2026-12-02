# AdaGrad 算法：自适应梯度下降优化方法

在机器学习领域，如何有效地训练模型是一个核心问题。本章我们将探讨一种名为 AdaGrad 的优化算法，它能够针对不同参数自动调整学习率，特别适合处理稀疏数据的场景。

## 稀疏特征与学习率调整挑战

### 问题引入

想象一下我们正在训练一个语言模型，需要学习词汇表中每个单词的表示。一些常见词如"的"、"是"、"和"等在文本中频繁出现，而一些专业术语或罕见词汇如"预先条件"则出现频率很低。

在标准梯度下降算法中，所有参数共享同一个学习率，并且这个学习率通常会随着训练过程按照 $$\mathcal{O}(t^{-\frac{1}{2}})$$ 的速度逐渐减小（其中 $t$ 表示迭代次数）。这种全局学习率策略会导致一个两难困境：

- 对于**频繁出现的特征**：参数更新次数多，很快就会收敛到最佳值
- 对于**稀疏特征**：参数更新机会少，可能还没来得及找到好的值，学习率就已经变得很小了

这就像是一个班级里有活跃的学生和安静的学生，如果老师只用一种固定的提问方式，活跃的学生会得到充分的练习机会，而安静的学生可能还没来得及开口，课就结束了。

### 特征计数方法

一个直观的解决方案是针对每个特征维度设置独立的学习率，根据该特征出现的频率来调整：

$$\eta_i = \frac{\eta_0}{\sqrt{s(i, t) + c}}$$

这里 $\eta_i$ 是特征 $i$ 的学习率，$\eta_0$ 是初始学习率，$s(i, t)$ 计数了截至时间 $t$ 特征 $i$ 出现的次数，$c$ 是一个小常数用于数值稳定性。相比全局使用 $\eta = \frac{\eta_0}{\sqrt{t + c}}$，这种方法能更好地适应不同特征的学习需求。

**数值示例**：假设 $\eta_0 = 1.0$，$c = 1$，一个频繁特征在 $t=100$ 时已经出现了 80 次，则其学习率为 $\eta_i = \frac{1.0}{\sqrt{80+1}} \approx 0.111$。而一个稀疏特征仅出现了 5 次，其学习率为 $\eta_i = \frac{1.0}{\sqrt{5+1}} \approx 0.408$，保持相对较高的值。

### AdaGrad 的创新方法

AdaGrad 算法（Adaptive Gradient Algorithm）由 Duchi 等人在 2011 年提出，它进一步改进了上述思路。不仅考虑特征出现的频率，还考虑了梯度的大小，用过去梯度平方和来代替简单的计数：

$$s(i, t+1) = s(i, t) + \left(\partial_i f(\mathbf{x})\right)^2$$

这里 $\partial_i f(\mathbf{x})$ 是目标函数 $f$ 对参数 $\mathbf{x}$ 的第 $i$ 维的偏导数（即梯度的第 $i$ 个分量）。

**数值示例**：假设某参数两次更新的梯度分别为 1.5 和 0.8，则 $s(i, 2) = 0 + 1.5^2 + 0.8^2 = 2.25 + 0.64 = 2.89$。新的学习率将变为 $\eta_i = \frac{1.0}{\sqrt{2.89+\epsilon}} \approx 0.588$（假设 $\eta_0 = 1.0$，$\epsilon$ 为极小常数）。

这种策略带来两个显著优势：

1. **自动调节**：不需要人为判断梯度何时足够大
2. **适应性强**：梯度大的参数（可能已经接近最优）学习速度会快速降低，而梯度小的参数会得到相对温和的调整

形象地说，这就像是一个有经验的教练，根据学员的表现动态调整训练强度——进步快的适当放缓，需要加强的则保持足够的训练量。

## 从预处理角度理解 AdaGrad

要深入理解 AdaGrad 的工作原理，我们可以从优化理论的角度进行分析。

### 二次凸优化问题

考虑一个二次凸优化问题：

$$f(\mathbf{x}) = \frac{1}{2} \mathbf{x}^\top \mathbf{Q} \mathbf{x} + \mathbf{c}^\top \mathbf{x} + b$$

这里 $\mathbf{Q}$ 是一个对称正定矩阵，$\mathbf{c}$ 是一个向量，$b$ 是常数。

**数值示例**：比如在二维情况下，可能有 $\mathbf{Q} = \begin{bmatrix} 2 & 1 \\ 1 & 5 \end{bmatrix}$，$\mathbf{c} = \begin{bmatrix} -3 \\ -2 \end{bmatrix}$，$b = 1$。则目标函数为 $f(x_1, x_2) = \frac{1}{2}(2x_1^2 + 2x_1x_2 + 5x_2^2) - 3x_1 - 2x_2 + 1$。

通过矩阵 $\mathbf{Q}$ 的特征分解，我们可以更好地理解优化问题的性质。特征分解的步骤如下：

1. 求解特征方程 $\det(\mathbf{Q} - \lambda \mathbf{I}) = 0$，得到特征值 $\lambda_1, \lambda_2, ..., \lambda_n$
2. 对每个特征值 $\lambda_i$，求解相应的特征向量 $\mathbf{v}_i$，满足 $\mathbf{Q}\mathbf{v}_i = \lambda_i \mathbf{v}_i$
3. 将特征向量组成正交矩阵 $\mathbf{U} = [\mathbf{v}_1, \mathbf{v}_2, ..., \mathbf{v}_n]$
4. 则 $\mathbf{Q} = \mathbf{U}^\top \boldsymbol{\Lambda} \mathbf{U}$，其中 $\boldsymbol{\Lambda} = \text{diag}(\lambda_1, \lambda_2, ..., \lambda_n)$

**数值示例**：对于上面的矩阵 $\mathbf{Q}$，特征值为 $\lambda_1 \approx 5.62$, $\lambda_2 \approx 1.38$，对应的特征向量（归一化后）分别为 $\mathbf{v}_1 \approx \begin{bmatrix} 0.27 \\ 0.96 \end{bmatrix}$ 和 $\mathbf{v}_2 \approx \begin{bmatrix} 0.96 \\ -0.27 \end{bmatrix}$。

通过这个特征分解，我们可以将原问题转化为一个更简单的形式：

$$f(\mathbf{x}) = \bar{f}(\bar{\mathbf{x}}) = \frac{1}{2} \bar{\mathbf{x}}^\top \boldsymbol{\Lambda} \bar{\mathbf{x}} + \bar{\mathbf{c}}^\top \bar{\mathbf{x}} + b$$

这里我们定义了坐标变换 $\bar{\mathbf{x}} = \mathbf{U}\mathbf{x}$ 和 $\bar{\mathbf{c}} = \mathbf{U}\mathbf{c}$。在这个新坐标系中，优化问题的解为：

$$\bar{\mathbf{x}} = -\boldsymbol{\Lambda}^{-1} \bar{\mathbf{c}}$$

求解过程如下：

1. 在新坐标系中，梯度为 $\nabla \bar{f}(\bar{\mathbf{x}}) = \boldsymbol{\Lambda}\bar{\mathbf{x}} + \bar{\mathbf{c}}$
2. 令梯度为零：$\boldsymbol{\Lambda}\bar{\mathbf{x}} + \bar{\mathbf{c}} = 0$
3. 解得：$\bar{\mathbf{x}} = -\boldsymbol{\Lambda}^{-1} \bar{\mathbf{c}}$

即最优值为：

$$-\frac{1}{2} \bar{\mathbf{c}}^\top \boldsymbol{\Lambda}^{-1} \bar{\mathbf{c}} + b$$

**数值示例**：继续上面的例子，假设 $\bar{\mathbf{c}} = \mathbf{U}\mathbf{c} \approx \begin{bmatrix} -2.42 \\ -2.69 \end{bmatrix}$，则最优点为 $\bar{\mathbf{x}} = -\boldsymbol{\Lambda}^{-1} \bar{\mathbf{c}} \approx \begin{bmatrix} 0.43 \\ 1.95 \end{bmatrix}$。最优值约为 $-\frac{1}{2} \bar{\mathbf{c}}^\top \boldsymbol{\Lambda}^{-1} \bar{\mathbf{c}} + b \approx -1.23 + 1 = -0.23$。

### 条件数问题

当我们稍微改变向量 $\mathbf{c}$ 时，我们预期最优解也应只有微小变化。但实际上，这取决于矩阵 $\mathbf{Q}$ 的特征值分布。

- 当特征值 $\boldsymbol{\Lambda}_i$ 较大时，$\bar{\mathbf{c}}$ 的微小变化只会导致 $\bar{\mathbf{x}}_i$ 的微小变化
- 当特征值 $\boldsymbol{\Lambda}_i$ 较小时，即使 $\bar{\mathbf{c}}$ 只有微小变化，$\bar{\mathbf{x}}_i$ 也可能发生剧烈变化

**数值示例**：假设特征值分别为 $\lambda_1 = 100$ 和 $\lambda_2 = 0.1$，如果 $\bar{\mathbf{c}}$ 第一个分量变化 0.1，则 $\bar{\mathbf{x}}_1$ 变化量为 $\frac{0.1}{100} = 0.001$；而如果 $\bar{\mathbf{c}}$ 第二个分量变化 0.1，则 $\bar{\mathbf{x}}_2$ 变化量为 $\frac{0.1}{0.1} = 1$，差异达到 1000 倍。

这种现象与优化问题的**条件数**（condition number）有关：

$$\kappa = \frac{\boldsymbol{\Lambda}_1}{\boldsymbol{\Lambda}_d}$$

其中 $\boldsymbol{\Lambda}_1$ 和 $\boldsymbol{\Lambda}_d$ 分别是最大和最小特征值。条件数越大，优化问题就越"不规整"，求解越困难。

**数值示例**：上面例子中的条件数为 $\kappa = \frac{100}{0.1} = 1000$，表明这是一个病态问题，在某些方向上学习将非常困难。

这就像在一个山谷地形中寻找最低点——在某些方向上地形非常陡峭（大特征值），而在其他方向则很平缓（小特征值）。在陡峭方向上的小步移动会带来海拔的显著变化，而在平缓方向上即使走很远，海拔变化也不明显。

### 预处理思想

理想情况下，我们希望能够"重塑"问题空间，使其在各个方向上都具有相似的特征值，就像将椭圆形的山谷变成圆形，这样在任何方向上移动都有相似的效果。

理论上，我们可以通过变换 $\mathbf{z} := \boldsymbol{\Lambda}^{\frac{1}{2}} \mathbf{U} \mathbf{x}$ 将原优化问题完美地重塑，使 $\mathbf{x}^\top \mathbf{Q} \mathbf{x}$ 简化为 $\|\mathbf{z}\|^2$。这个变换可以从以下推导理解：

1. 原目标函数中的二次项为 $\mathbf{x}^\top \mathbf{Q} \mathbf{x} = \mathbf{x}^\top \mathbf{U}^\top \boldsymbol{\Lambda} \mathbf{U} \mathbf{x}$
2. 代入 $\mathbf{U}\mathbf{x} = \boldsymbol{\Lambda}^{-\frac{1}{2}}\mathbf{z}$，得到 $\mathbf{x}^\top \mathbf{U}^\top \boldsymbol{\Lambda} \boldsymbol{\Lambda}^{-\frac{1}{2}}\mathbf{z} = \mathbf{x}^\top \mathbf{U}^\top \boldsymbol{\Lambda}^{\frac{1}{2}}\mathbf{z}$
3. 由于 $\mathbf{x} = \mathbf{U}^\top \boldsymbol{\Lambda}^{-\frac{1}{2}}\mathbf{z}$，所以 $\mathbf{x}^\top \mathbf{U}^\top \boldsymbol{\Lambda}^{\frac{1}{2}}\mathbf{z} = \mathbf{z}^\top \boldsymbol{\Lambda}^{-\frac{1}{2}} \mathbf{U} \mathbf{U}^\top \boldsymbol{\Lambda}^{\frac{1}{2}}\mathbf{z} = \mathbf{z}^\top \mathbf{z} = \|\mathbf{z}\|^2$

但这需要计算 $\mathbf{Q}$ 的特征值和特征向量，计算成本过高。

一种实用的替代方法是使用 $\mathbf{Q}$ 的对角元素进行缩放：

$$\tilde{\mathbf{Q}} = \mathrm{diag}^{-\frac{1}{2}}(\mathbf{Q}) \mathbf{Q} \mathrm{diag}^{-\frac{1}{2}}(\mathbf{Q})$$

这里 $\mathrm{diag}(\mathbf{Q})$ 表示 $\mathbf{Q}$ 的对角元素组成的对角矩阵。这种变换使得：

$$\tilde{\mathbf{Q}}_{ij} = \frac{\mathbf{Q}_{ij}}{\sqrt{\mathbf{Q}_{ii} \mathbf{Q}_{jj}}}$$

**数值示例**：如果 $\mathbf{Q} = \begin{bmatrix} 4 & 1 \\ 1 & 9 \end{bmatrix}$，则 $\mathrm{diag}(\mathbf{Q}) = \begin{bmatrix} 4 & 0 \\ 0 & 9 \end{bmatrix}$，$\mathrm{diag}^{-\frac{1}{2}}(\mathbf{Q}) = \begin{bmatrix} \frac{1}{2} & 0 \\ 0 & \frac{1}{3} \end{bmatrix}$。预处理后，$\tilde{\mathbf{Q}} = \begin{bmatrix} 1 & \frac{1}{6} \\ \frac{1}{6} & 1 \end{bmatrix}$。可以看到对角元素都变为 1，非对角元素的比例也减小，这表明问题的条件数得到了改善。

特别地，对于所有 $i$，我们有 $\tilde{\mathbf{Q}}_{ii} = 1$，即对角线元素全为 1，这通常能有效改善条件数。

### AdaGrad 与黑塞矩阵的联系

在深度学习中，计算目标函数的二阶导数（即黑塞矩阵 Hessian）通常不可行，因为它需要 $\mathcal{O}(d^2)$ 的存储空间，其中 $d$ 是参数维度。

黑塞矩阵 $\mathbf{H}$ 定义为目标函数的二阶偏导数矩阵：
$$\mathbf{H}_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$$

对于上述二次函数 $f(\mathbf{x}) = \frac{1}{2} \mathbf{x}^\top \mathbf{Q} \mathbf{x} + \mathbf{c}^\top \mathbf{x} + b$，其黑塞矩阵正是 $\mathbf{Q}$。

AdaGrad 的巧妙之处在于，它使用梯度的平方和作为黑塞矩阵对角线的近似，既容易计算又存储高效。

为什么这种近似合理呢？让我们从数学上来看。对于上述变换后的函数 $\bar{f}(\bar{\mathbf{x}})$，其梯度为：

$$\partial_{\bar{\mathbf{x}}} \bar{f}(\bar{\mathbf{x}}) = \boldsymbol{\Lambda} \bar{\mathbf{x}} + \bar{\mathbf{c}} = \boldsymbol{\Lambda} \left(\bar{\mathbf{x}} - \bar{\mathbf{x}}_0\right)$$

其中 $\bar{\mathbf{x}}_0$ 是 $\bar{f}$ 的最优解。推导过程如下：

1. 梯度 $\partial_{\bar{\mathbf{x}}} \bar{f}(\bar{\mathbf{x}}) = \boldsymbol{\Lambda} \bar{\mathbf{x}} + \bar{\mathbf{c}}$
2. 在最优点 $\bar{\mathbf{x}}_0$，梯度为零，即 $\boldsymbol{\Lambda} \bar{\mathbf{x}}_0 + \bar{\mathbf{c}} = 0$，所以 $\bar{\mathbf{c}} = -\boldsymbol{\Lambda} \bar{\mathbf{x}}_0$
3. 代入梯度表达式：$\partial_{\bar{\mathbf{x}}} \bar{f}(\bar{\mathbf{x}}) = \boldsymbol{\Lambda} \bar{\mathbf{x}} - \boldsymbol{\Lambda} \bar{\mathbf{x}}_0 = \boldsymbol{\Lambda} \left(\bar{\mathbf{x}} - \bar{\mathbf{x}}_0\right)$

这表明，梯度的大小与特征值 $\boldsymbol{\Lambda}$ 以及当前点与最优点的距离 $\bar{\mathbf{x}} - \bar{\mathbf{x}}_0$ 成正比。

**数值示例**：假设在某方向上特征值为 10，当前点距离最优点 0.5 个单位，则该方向的梯度大小为 $10 \times 0.5 = 5$；而在特征值为 0.1 的方向上，即使距离最优点 2 个单位，梯度也只有 $0.1 \times 2 = 0.2$。这说明梯度大小确实与特征值强相关。

当使用随机梯度下降时，即使在最优点附近，由于采样的随机性，梯度仍然会有非零方差。因此，梯度大小的累积可以作为特征值大小的合理估计。

## AdaGrad 算法详解

现在让我们正式介绍 AdaGrad 算法的具体步骤。

### 算法流程

AdaGrad 使用变量 $\mathbf{s}_t$ 来累积过去梯度的平方，基本流程如下：

1. 计算当前梯度：
   $$\mathbf{g}_t = \partial_{\mathbf{w}} l(y_t, f(\mathbf{x}_t, \mathbf{w}))$$

2. 累积梯度平方：
   $$\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2$$

3. 更新参数：
   $$\mathbf{w}_t = \mathbf{w}_{t-1} - \frac{\eta}{\sqrt{\mathbf{s}_t + \epsilon}} \cdot \mathbf{g}_t$$

在这些公式中：

- $\mathbf{g}_t$ 是第 $t$ 步的梯度
- $\mathbf{s}_t$ 是累积的梯度平方和
- $\mathbf{w}_t$ 是更新后的参数
- $\eta$ 是基础学习率
- $\epsilon$ 是一个小常数（如 $10^{-6}$），用于数值稳定性，防止除以零
- 所有操作都是按元素进行的，即 $\mathbf{g}_t^2$ 表示 $\mathbf{g}_t$ 的每个元素的平方

初始时，我们设 $\mathbf{s}_0 = \mathbf{0}$。

**数值示例**：假设我们有一个二维参数 $\mathbf{w} = [w_1, w_2]$，初始值为 $[1.0, 2.0]$，基础学习率 $\eta = 0.1$，$\epsilon = 10^{-6}$。前三次迭代如下：

迭代 1:

- 梯度 $\mathbf{g}_1 = [0.5, -1.0]$
- 累积梯度平方 $\mathbf{s}_1 = [0, 0] + [0.25, 1.0] = [0.25, 1.0]$
- 更新参数 $\mathbf{w}_1 = [1.0, 2.0] - \frac{0.1}{\sqrt{[0.25, 1.0] + 10^{-6}}} \cdot [0.5, -1.0] = [1.0, 2.0] - [0.1, -0.1] = [0.9, 2.1]$

迭代 2:

- 梯度 $\mathbf{g}_2 = [0.3, -0.8]$
- 累积梯度平方 $\mathbf{s}_2 = [0.25, 1.0] + [0.09, 0.64] = [0.34, 1.64]$
- 更新参数 $\mathbf{w}_2 = [0.9, 2.1] - \frac{0.1}{\sqrt{[0.34, 1.64] + 10^{-6}}} \cdot [0.3, -0.8] \approx [0.9, 2.1] - [0.051, -0.062] \approx [0.849, 2.162]$

迭代 3:

- 梯度 $\mathbf{g}_3 = [0.1, -0.5]$
- 累积梯度平方 $\mathbf{s}_3 = [0.34, 1.64] + [0.01, 0.25] = [0.35, 1.89]$
- 更新参数 $\mathbf{w}_3 \approx [0.849, 2.162] - \frac{0.1}{\sqrt{[0.35, 1.89] + 10^{-6}}} \cdot [0.1, -0.5] \approx [0.849, 2.162] - [0.017, -0.036] \approx [0.832, 2.198]$

可以看到，随着训练进行，第一个参数的学习率从 0.2 降至约 0.17，而第二个参数的学习率从 0.1 降至约 0.072。由于第二个参数的梯度较大，其学习率下降更快。

### 算法特性分析

AdaGrad 的几个重要特性：

1. **自适应学习率**：每个参数维度有自己的学习率，更新频繁或梯度大的参数学习率会更快减小。

2. **计算效率**：虽然需要额外存储梯度平方和 $\mathbf{s}_t$，但计算开销与标准 SGD 相比增加不多，因为主要计算量集中在计算梯度本身。

3. **渐进性能**：随着训练进行，$\mathbf{s}_t$ 持续累加，导致有效学习率以约 $\mathcal{O}(t^{-\frac{1}{2}})$ 的速度降低。这种速率对凸优化问题足够好，但对深度学习中的非凸问题可能过快。

这就像是一个逐渐消耗能量的弹簧——初始时可以大幅度弹跳，随着能量耗散，弹跳幅度越来越小，最终在某一点稳定下来。

## 实验与示例

为了直观理解 AdaGrad 的行为，我们来看一个简单的二次凸优化问题：

$$f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$$

这是一个二维问题，两个维度的曲率（即二阶导数）相差 20 倍，使用标准梯度下降会导致椭圆形的优化路径。

### Python 实现

```python
def adagrad_2d(x1, x2, s1, s2):
    eps = 1e-6
    g1, g2 = 0.2 * x1, 4 * x2  # 计算梯度
    s1 += g1 ** 2  # 累积梯度平方
    s2 += g2 ** 2
    x1 -= eta / math.sqrt(s1 + eps) * g1  # 更新参数
    x2 -= eta / math.sqrt(s2 + eps) * g2
    return x1, x2, s1, s2

def f_2d(x1, x2):
    return 0.1 * x1 ** 2 + 2 * x2 ** 2

eta = 0.4  # 初始学习率较小
show_trace_2d(f_2d, train_2d(adagrad_2d))
```

使用较小的学习率（$\eta = 0.4$）时，我们可以观察到自变量的迭代轨迹较平滑，但随着 $\mathbf{s}_t$ 累积增大，学习率下降，导致后期优化速度变慢。

如果我们将学习率提高到 $\eta = 2$，优化性能会更好：

```python
eta = 2  # 增大初始学习率
show_trace_2d(f_2d, train_2d(adagrad_2d))
```

这表明即使在无噪声的简单问题上，AdaGrad 的学习率下降也可能过快，需要通过调整初始学习率来弥补。

### 深度学习框架实现

在实际应用中，我们通常使用深度学习框架提供的实现。以下是使用 PyTorch 从零实现 AdaGrad 的示例：

```python
def init_adagrad_states(feature_dim):
    s_w = torch.zeros((feature_dim, 1))
    s_b = torch.zeros(1)
    return (s_w, s_b)

def adagrad(params, states, hyperparams):
    eps = 1e-6
    for p, s in zip(params, states):
        with torch.no_grad():
            s[:] += torch.square(p.grad)
            p[:] -= hyperparams['lr'] * p.grad / torch.sqrt(s + eps)
        p.grad.data.zero_()
```

也可以直接使用框架的内置优化器：

```python
trainer = torch.optim.Adagrad
train_concise_ch11(trainer, {'lr': 0.1}, data_iter)
```

## 总结与思考

### AdaGrad 算法的优势

- **参数自适应**：为每个参数维度自动调整学习率
- **稀疏数据友好**：对不常出现的特征能保持较高学习率
- **预处理效果**：在不显式计算二阶导数的情况下，实现了类似预处理的效果
- **实现简单**：算法简洁，计算效率高

### 局限性与改进方向

- **学习率衰减过快**：对于深度学习中的非凸问题，学习率可能下降太快
- **长期训练问题**：当训练持续很长时间时，学习率可能变得过小，导致训练停滞

这些局限促使研究者提出了 AdaGrad 的多种变体，如 RMSProp 和 Adam 算法，它们通过引入指数加权平均等机制来改善学习率的动态变化。这些改进将在后续章节中详细讨论。

## 练习与思考题

1. 证明正交变换不改变向量的欧几里得范数：对于正交矩阵 $\mathbf{U}$ 和向量 $\mathbf{c}$，证明 $\|\mathbf{c} - \mathbf{\delta}\|_2 = \|\mathbf{U} \mathbf{c} - \mathbf{U} \mathbf{\delta}\|_2$。这意味着什么？

2. 比较 AdaGrad 在原始函数 $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ 和旋转 45 度后的函数 $f(\mathbf{x}) = 0.1 (x_1 + x_2)^2 + 2 (x_1 - x_2)^2$ 上的表现差异。

3. 格什戈林圆盘定理指出，矩阵 $\mathbf{M}$ 的特征值 $\lambda_i$ 满足：至少存在一个 $j$ 使得 $|\lambda_i - \mathbf{M}_{jj}| \leq \sum_{k \neq j} |\mathbf{M}_{jk}|$。证明这一定理，并解释它对对角线预处理矩阵特征值分布的启示。

4. 如何修改 AdaGrad 算法，使其学习率衰减速度更慢，更适合深度学习任务？

5. 在实际深度学习项目中尝试应用 AdaGrad，并与其他优化器（如 SGD、Adam）进行比较。

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_optimization/adagrad.md)。本篇为 D2L-x 整理的学习笔记。
