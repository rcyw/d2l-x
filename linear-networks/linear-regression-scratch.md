# 线性回归的从零开始实现

在理解了[线性回归的基本原理](linear-regression.md)后，本节将带领您通过代码从零开始实现线性回归。这种"从零开始"的方法虽然在实际应用中并不常用（因为有现成的深度学习框架），但它能帮助我们深入理解算法的内部工作机制。

## 🎯 学习目标

**我们将实现整个线性回归流程，包括：**

- 📊 **数据生成与处理** - 创建符合线性关系的合成数据
- 🏗️ **模型定义** - 构建线性回归的数学模型
- 📉 **损失函数设计** - 衡量预测误差的标准
- ⚡ **优化算法实现** - 小批量随机梯度下降
- 🎓 **模型训练与评估** - 完整的学习过程

这种从基础构建的方式，就像是自己动手组装一辆汽车，而不是直接购买成品车。虽然费时费力，但您将了解每个"零件"如何协同工作。

## 🔧 环境准备

首先导入必要的库：

```python
import random  # 用于数据随机化处理
import torch   # PyTorch深度学习框架
```

---

## 📊 第一步：生成合成数据集

### 为什么需要合成数据？

为了便于理解和可视化，我们将创建一个人工合成的数据集。这就像在实验室中创造一个理想的环境来验证我们的理论。

### 数据生成的数学原理

我们假设存在一个真实的线性关系：

$$\mathbf{y} = \mathbf{X}\mathbf{w} + b + \mathbf{\epsilon}$$

其中：

- $\mathbf{X} \in \mathbb{R}^{n \times d}$：特征矩阵（$n$ 个样本，$d$ 个特征）
- $\mathbf{w} \in \mathbb{R}^{d}$：权重向量（每个特征的重要性）
- $b \in \mathbb{R}$：偏置项（截距）
- $\mathbf{\epsilon} \sim \mathcal{N}(0, \sigma^2)$：高斯噪声

### 实际应用场景类比

想象一下，我们在研究房屋价格（目标变量）与房屋面积和建造年份（特征变量）的关系：

- **房屋面积**：面积越大，价格通常越高（正相关）
- **建造年份**：年份越久远，价格可能越低（负相关）
- **随机噪声**：市场波动、地段差异等无法量化的因素

### 代码实现

```python
def synthetic_data(w, b, num_examples):
    """
    生成合成数据集

    参数:
        w: 真实权重向量
        b: 真实偏置
        num_examples: 样本数量

    返回:
        X: 特征矩阵
        y: 标签向量
    """
    # 生成特征矩阵：从标准正态分布采样
    X = torch.normal(0, 1, (num_examples, len(w)))

    # 计算真实标签：线性变换
    y = torch.matmul(X, w) + b

    # 添加噪声：模拟现实世界的不确定性
    y += torch.normal(0, 0.01, y.shape)

    # 将y重塑为列向量
    return X, y.reshape((-1, 1))

# 设置真实参数
true_w = torch.tensor([2, -3.4])  # 权重：[面积系数, 年份系数]
true_b = 4.2                      # 偏置：基础价格
features, labels = synthetic_data(true_w, true_b, 1000)
```

### 🔗 代码与数学的对应关系

上述代码直接实现了线性模型的数据生成过程：

1. **特征生成**：`X = torch.normal(0, 1, (num_examples, len(w)))`

   - 对应数学：$\mathbf{X} \sim \mathcal{N}(0, \mathbf{I})$，其中 $\mathbf{I}$ 是单位矩阵
   - 生成 1000×2 的特征矩阵，每个元素独立同分布
   - **通俗理解**：就像从一个标准的"抽奖箱"中随机抽取数字，每次抽取都是独立的

2. **线性变换**：`y = torch.matmul(X, w) + b`

   - 对应数学：$\mathbf{y} = \mathbf{X}\mathbf{w} + b$
   - 这是线性回归的核心假设：输出是输入的线性组合
   - **生活类比**：就像计算总分，每门课的成绩（特征）乘以对应的权重（重要性），再加上基础分（偏置）

3. **噪声添加**：`y += torch.normal(0, 0.01, y.shape)`
   - 对应数学：$\mathbf{y} \leftarrow \mathbf{y} + \mathbf{\epsilon}$，其中 $\mathbf{\epsilon} \sim \mathcal{N}(0, 0.01^2)$
   - 模拟现实世界中无法完全用线性关系解释的随机变化
   - **现实类比**：就像测量身高时，即使是同一个人，每次测量结果也会有微小差异

**具体数值验证**：

- 真实权重：$\mathbf{w} = [2, -3.4]^T$
- 真实偏置：$b = 4.2$
- 对于任意样本 $\mathbf{x}_i = [x_{i1}, x_{i2}]^T$，理论标签为：$y_i = 2x_{i1} - 3.4x_{i2} + 4.2 + \epsilon_i$

### 数据解读

让我们检查生成的数据：

```python
print('特征样例:', features[0])
print('标签样例:', labels[0])
```

**输出解释：**

```
特征样例: tensor([1.4632, 0.5511])  # [面积特征, 年份特征]
标签样例: tensor([5.2498])          # 对应的房价
```

这意味着：对于面积特征为 1.4632、年份特征为 0.5511 的房屋，其价格为 5.2498（加上噪声后的结果）。

---

## 🔄 第二步：实现数据批量处理

### 为什么需要批量处理？

在训练机器学习模型时，我们通常不会一次性使用所有数据，而是将数据分成小批量（mini-batches）进行处理。这就像吃饭时不会一口吞下整盘菜，而是一口一口地吃。

### 批量处理的优势

1. **内存效率**：避免一次性加载过多数据导致内存溢出
2. **计算效率**：GPU 并行计算在适当批量大小下效率最高
3. **优化效果**：引入随机性，帮助模型跳出局部最优解
4. **收敛速度**：比单样本更新更稳定，比全批量更新更快

### 代码实现

```python
def data_iter(batch_size, features, labels):
    """
    数据迭代器：将数据集分割成小批量

    参数:
        batch_size: 批量大小
        features: 特征矩阵
        labels: 标签向量

    生成:
        每次返回一个批量的特征和标签
    """
    num_examples = len(features)
    indices = list(range(num_examples))

    # 随机打乱样本顺序：就像洗牌一样
    random.shuffle(indices)

    # 按批量大小分组返回数据
    for i in range(0, num_examples, batch_size):
        # 获取当前批次的索引
        batch_indices = torch.tensor(
            indices[i: min(i + batch_size, num_examples)])

        # 返回对应的特征和标签
        yield features[batch_indices], labels[batch_indices]
```

### 🔗 批量处理的数学意义

虽然批量处理主要是工程实现技巧，但它有重要的数学含义：

1. **随机采样**：`random.shuffle(indices)` 实现了对数据集的随机采样

   - 对应数学：从总体分布 $P(\mathbf{x}, y)$ 中无放回采样
   - 保证每个批次都是原始数据分布的无偏估计
   - **生活类比**：就像从一副洗好的扑克牌中依次抽取，保证每张牌被抽到的概率相等

2. **批量梯度估计**：小批量允许我们用有限样本估计真实梯度
   - 真实梯度：$\nabla L = \mathbb{E}_{(\mathbf{x},y) \sim P}[\nabla \ell(\mathbf{x}, y)]$
   - 批量估计：$\nabla L \approx \frac{1}{|\mathcal{B}|} \sum_{(\mathbf{x}_i, y_i) \in \mathcal{B}} \nabla \ell(\mathbf{x}_i, y_i)$
   - **统计直觉**：就像民意调查，我们不需要问遍所有人，只需要问一个代表性的小样本就能估计整体趋势

### 批量处理演示

```python
batch_size = 10

# 查看第一个批量的数据
for X, y in data_iter(batch_size, features, labels):
    print('批量特征形状:', X.shape)
    print('批量标签形状:', y.shape)
    print('特征样例:\n', X[:3])  # 显示前3个样本
    print('标签样例:\n', y[:3])
    break
```

---

## ⚙️ 第三步：初始化模型参数

### 参数初始化的重要性

模型参数的初始化就像给登山者选择起点一样重要。好的起点能让我们更快到达山顶（全局最优解），而糟糕的起点可能让我们困在半山腰（局部最优解）。

### 初始化策略

```python
# 权重初始化：小的随机值
w = torch.normal(0, 0.01, size=(2,1), requires_grad=True)

# 偏置初始化：通常设为0
b = torch.zeros(1, requires_grad=True)
```

**参数说明：**

- **权重 $\mathbf{w}$**：从 $\mathcal{N}(0, 0.01^2)$ 分布采样
  - 均值为 0：避免系统性偏差
  - 小方差：防止梯度爆炸或消失
- **偏置 $b$**：初始化为 0 是常见做法
- **`requires_grad=True`**：告诉 PyTorch 需要计算这些参数的梯度

### 🔗 初始化的数学理论

参数初始化直接影响优化过程的收敛性：

1. **权重初始化**：$\mathbf{w}^{(0)} \sim \mathcal{N}(0, \sigma^2)$

   - **为什么选择正态分布？** 正态分布是自然界最常见的分布，具有良好的数学性质
   - 如果 $\sigma$ 太大：初始预测 $|\mathbf{X}\mathbf{w}^{(0)}|$ 可能很大，导致梯度爆炸
     - **类比**：就像开车时起步油门踩得太猛，车子会失控
   - 如果 $\sigma$ 太小：梯度可能很小，导致收敛缓慢
     - **类比**：就像开车时油门踩得太轻，车子启动很慢
   - 经验选择：$\sigma = 0.01$ 对于标准化数据通常效果良好

2. **偏置初始化**：$b^{(0)} = 0$
   - **数学依据**：如果数据已中心化（均值为 0），最优偏置的期望值为 0
   - **直觉理解**：偏置就像是"起跑线"，如果数据已经平衡，那么从零开始是最公平的
   - 实践中：即使数据未中心化，从 0 开始也是安全的选择

### 初始化的数学直觉

如果权重初始化过大，比如从 $\mathcal{N}(0, 1)$ 采样，那么：

- 初始预测值可能非常大：$|\mathbf{X}\mathbf{w}| \gg |b|$
- 损失函数值很大，梯度也很大
- 参数更新步长过大，可能导致训练不稳定

---

## 🏗️ 第四步：定义线性回归模型

### 线性模型的数学表达

线性回归模型的核心是一个简单的线性变换：

$$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$$

### 几何解释

在二维空间中，这个方程表示一条直线：

- **斜率**：由权重 $\mathbf{w}$ 决定
- **截距**：由偏置 $b$ 决定

在高维空间中，这表示一个超平面，我们的目标是找到最佳的超平面来拟合数据点。

### 代码实现

```python
def linreg(X, w, b):
    """
    线性回归模型的前向传播

    参数:
        X: 输入特征矩阵 [batch_size, num_features]
        w: 权重向量 [num_features, 1]
        b: 偏置标量

    返回:
        预测值 [batch_size, 1]
    """
    # 矩阵乘法：X @ w，然后广播加法：+ b
    return torch.matmul(X, w) + b
```

### 🔗 代码与线性代数的精确对应

这个简单的函数实现了线性代数中的**仿射变换**（Affine Transformation）：

1. **矩阵乘法**：`torch.matmul(X, w)`

   - 数学表达：$\mathbf{X}\mathbf{w}$，其中 $\mathbf{X} \in \mathbb{R}^{m \times n}$，$\mathbf{w} \in \mathbb{R}^{n \times 1}$
   - 结果：$\mathbf{X}\mathbf{w} \in \mathbb{R}^{m \times 1}$
   - **物理意义**：每个样本的特征加权求和
   - **生活类比**：就像计算加权平均分，每门课成绩乘以学分数再求和

2. **广播加法**：`+ b`
   - 数学表达：$\mathbf{X}\mathbf{w} + b \cdot \mathbf{1}$，其中 $\mathbf{1}$ 是全 1 向量
   - **PyTorch 的"魔法"**：自动广播机制让标量 $b$ 被加到向量的每个元素上
   - **几何意义**：将超平面沿法向量方向平移
   - **简单理解**：就像给每个人的成绩都加上相同的奖励分

**具体计算示例**：
对于批量大小为 3，特征维度为 2 的情况：
$$\begin{bmatrix} x_{11} & x_{12} \\ x_{21} & x_{22} \\ x_{31} & x_{32} \end{bmatrix} \begin{bmatrix} w_1 \\ w_2 \end{bmatrix} + b = \begin{bmatrix} x_{11}w_1 + x_{12}w_2 + b \\ x_{21}w_1 + x_{22}w_2 + b \\ x_{31}w_1 + x_{32}w_2 + b \end{bmatrix}$$

**逐步理解**：

- 第一步：每行与权重向量做内积（点乘）
- 第二步：每个结果都加上相同的偏置值
- 最终：得到每个样本的预测值

### 矩阵运算详解

对于批量数据，矩阵乘法的维度变化：

- $\mathbf{X}$: $[batch\_size, num\_features] = [10, 2]$
- $\mathbf{w}$: $[num\_features, 1] = [2, 1]$
- $\mathbf{X}\mathbf{w}$: $[10, 2] \times [2, 1] = [10, 1]$
- 加上偏置 $b$: $[10, 1] + [1] = [10, 1]$（广播机制）

---

## 📉 第五步：设计损失函数

### 为什么需要损失函数？

损失函数就像是一个"评分系统"，告诉我们模型的预测有多"糟糕"。我们的目标是让这个"糟糕程度"尽可能小。

### 均方误差损失

均方误差（MSE）是回归问题中最常用的损失函数：

$$L(\hat{y}, y) = \frac{1}{2}(\hat{y} - y)^2$$

### 为什么选择平方误差？

1. **数学性质好**：处处可导，便于优化
2. **惩罚大误差**：平方函数使大误差得到更重的惩罚
3. **几何意义**：欧几里得距离的平方
4. **统计意义**：在高斯噪声假设下，MSE 对应最大似然估计

### 代码实现

```python
def squared_loss(y_hat, y):
    """
    均方损失函数

    参数:
        y_hat: 模型预测值 [batch_size, 1]
        y: 真实标签 [batch_size, 1]

    返回:
        损失值 [batch_size, 1]
    """
    # 确保y和y_hat形状一致
    y = y.reshape(y_hat.shape)

    # 计算平方误差，除以2是为了求导时的简洁性
    return (y_hat - y) ** 2 / 2
```

### 🔗 损失函数的数学推导与实现

这个函数实现了统计学习理论中的核心概念：

1. **单样本损失**：`(y_hat - y) ** 2 / 2`

   - 数学表达：$\ell(\hat{y}_i, y_i) = \frac{1}{2}(\hat{y}_i - y_i)^2$
   - **几何意义**：预测值与真实值之间欧几里得距离的平方
   - **生活类比**：就像射箭，箭离靶心越远，"惩罚"（损失）越大，而且是平方级增长

2. **批量损失**：函数返回每个样本的损失向量

   - 数学表达：$\mathbf{L} = [\ell(\hat{y}_1, y_1), \ell(\hat{y}_2, y_2), \ldots, \ell(\hat{y}_m, y_m)]^T$
   - **实用考虑**：保持每个样本的损失分开，后续会通过 `loss.sum()` 或 `loss.mean()` 聚合
   - **灵活性**：可以分析哪些样本预测得好，哪些预测得差

3. **最大似然估计的深层联系**：
   - **基本假设**：$y_i = f(\mathbf{x}_i) + \epsilon_i$，其中 $\epsilon_i \sim \mathcal{N}(0, \sigma^2)$
     - **通俗解释**：真实值 = 模型预测 + 随机噪声
   - **似然函数**：$p(y_i|\mathbf{x}_i) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(y_i - f(\mathbf{x}_i))^2}{2\sigma^2}\right)$
     - **概率解释**：在给定输入下，观察到某个输出的概率
   - **负对数似然**：$-\log p(y_i|\mathbf{x}_i) \propto \frac{(y_i - f(\mathbf{x}_i))^2}{2\sigma^2}$
     - **关键洞察**：最小化 MSE 等价于最大化似然函数！
   - **统计学意义**：我们在寻找最可能产生观察数据的参数

### 损失函数的梯度

损失函数对预测值的梯度为：

$$\frac{\partial L}{\partial \hat{y}} = \hat{y} - y$$

这个简洁的形式正是我们除以 2 的原因！

---

## ⚡ 第六步：实现优化算法

### 梯度下降的直觉

想象你在一个有雾的山上，想要找到最低点：

- **梯度**：告诉你当前位置的最陡上坡方向
- **梯度下降**：沿着最陡下坡方向（梯度的反方向）移动
- **学习率**：每一步的步长大小

### 小批量随机梯度下降（Mini-batch SGD）

参数更新公式：

$$\mathbf{w} \leftarrow \mathbf{w} - \eta \frac{1}{|\mathcal{B}|} \sum_{i \in \mathcal{B}} \nabla_{\mathbf{w}} L(\hat{y}^{(i)}, y^{(i)})$$

$$b \leftarrow b - \eta \frac{1}{|\mathcal{B}|} \sum_{i \in \mathcal{B}} \nabla_{b} L(\hat{y}^{(i)}, y^{(i)})$$

其中：

- $\eta$：学习率（步长）
- $\mathcal{B}$：当前小批量
- $|\mathcal{B}|$：批量大小

### 代码实现

```python
def sgd(params, lr, batch_size):
    """
    小批量随机梯度下降优化器

    参数:
        params: 参数列表 [w, b]
        lr: 学习率
        batch_size: 批量大小
    """
    # 不需要计算梯度的上下文
    with torch.no_grad():
        for param in params:
            # 参数更新：param = param - lr * 平均梯度
            param -= lr * param.grad / batch_size

            # 清零梯度：为下一次迭代做准备
            param.grad.zero_()
```

### 🔗 优化算法的数学实现

这个函数精确实现了梯度下降的数学公式：

1. **梯度计算**：`param.grad`

   - 通过**自动微分**计算：$\nabla_{\theta} \sum_{i \in \mathcal{B}} \ell(\hat{y}_i, y_i)$
   - **自动微分是什么？** 就像有一个"数学助手"，自动帮你计算复杂函数的导数
   - 对于线性回归的具体形式：
     - $\nabla_{\mathbf{w}} \sum_{i} \ell_i = \sum_{i} (\hat{y}_i - y_i) \mathbf{x}_i = \mathbf{X}^T(\hat{\mathbf{y}} - \mathbf{y})$
     - $\nabla_{b} \sum_{i} \ell_i = \sum_{i} (\hat{y}_i - y_i) = \mathbf{1}^T(\hat{\mathbf{y}} - \mathbf{y})$

2. **平均梯度**：`param.grad / batch_size`

   - 数学表达：$\frac{1}{|\mathcal{B}|} \nabla_{\theta} \sum_{i \in \mathcal{B}} \ell_i$
   - **为什么要平均？** 确保更新幅度不依赖于批量大小
   - **类比理解**：就像计算班级平均分，不管班里有多少人，平均分的含义是一样的

3. **参数更新**：`param -= lr * param.grad / batch_size`
   - 数学表达：$\theta^{(t+1)} = \theta^{(t)} - \eta \frac{1}{|\mathcal{B}|} \nabla_{\theta} \sum_{i \in \mathcal{B}} \ell_i$
   - **梯度下降直觉**：沿着"最陡下坡"的方向移动
   - **学习率的作用**：控制每一步的大小，太大会"跳过"最优点，太小会收敛很慢

**具体的梯度计算推导**：
对于损失函数 $L = \frac{1}{2}(\mathbf{X}\mathbf{w} + b - \mathbf{y})^2$：

- **权重梯度**：$\frac{\partial L}{\partial \mathbf{w}} = \mathbf{X}^T(\mathbf{X}\mathbf{w} + b - \mathbf{y})$
  - **直觉**：每个特征对总误差的"贡献"
- **偏置梯度**：$\frac{\partial L}{\partial b} = \mathbf{1}^T(\mathbf{X}\mathbf{w} + b - \mathbf{y})$
  - **直觉**：所有样本误差的总和

### 学习率的选择

学习率的选择至关重要：

- **太大**：可能跳过最优解，甚至发散
- **太小**：收敛速度慢，可能陷入局部最优
- **经验法则**：通常从 0.01 开始尝试，根据损失变化调整

---

## 🎓 第七步：模型训练过程

### 训练循环的整体流程

训练过程可以看作是一个反复试错和改进的过程：

1. **前向传播**：用当前参数计算预测值
2. **损失计算**：评估预测质量
3. **反向传播**：计算参数梯度
4. **参数更新**：沿梯度反方向调整参数
5. **重复**：直到收敛或达到最大迭代次数

### 完整训练代码

```python
# 训练超参数设置
lr = 0.03           # 学习率
num_epochs = 3      # 训练轮数
batch_size = 10     # 批量大小

# 模型和损失函数
net = linreg        # 线性回归模型
loss = squared_loss # 均方损失

print("开始训练...")
print("=" * 50)

# 训练主循环
for epoch in range(num_epochs):
    epoch_loss = 0.0  # 记录每轮的总损失
    num_batches = 0   # 记录批次数量

    # 遍历所有小批量数据
    for X, y in data_iter(batch_size, features, labels):
        # 1. 前向传播：计算预测值
        y_hat = net(X, w, b)

        # 2. 计算损失
        l = loss(y_hat, y)

        # 3. 反向传播：计算梯度
        # l.sum()将批量损失求和，然后计算梯度
        l.sum().backward()

        # 4. 参数更新
        sgd([w, b], lr, batch_size)

        # 记录损失用于监控
        epoch_loss += l.sum().item()
        num_batches += 1

    # 计算并打印每轮的平均损失
    avg_loss = epoch_loss / (num_batches * batch_size)

    # 在整个数据集上计算损失（用于监控）
    with torch.no_grad():
        train_l = loss(net(features, w, b), labels)
        total_loss = float(train_l.mean())

    print(f'第 {epoch + 1} 轮, 平均损失: {total_loss:.6f}')

print("=" * 50)
print("训练完成！")
```

### 🔗 训练过程的数学解释

训练循环实现了**经验风险最小化**（Empirical Risk Minimization, ERM）：

1. **经验风险**：
   $$\hat{R}(\theta) = \frac{1}{n} \sum_{i=1}^{n} \ell(f(\mathbf{x}_i; \theta), y_i)$$

   - **通俗理解**：在现有数据上的平均表现
   - **与真实风险的区别**：真实风险是在所有可能数据上的表现，但我们只能看到有限的训练数据
   - 代码中通过 `loss(net(features, w, b), labels).mean()` 计算

2. **随机梯度下降的数学过程**：

   - 每个批次：$\mathcal{B}_t \subset \{1, 2, \ldots, n\}$
     - **随机采样**：每次只看一小部分数据
   - 批次损失：$\hat{R}_{\mathcal{B}_t}(\theta) = \frac{1}{|\mathcal{B}_t|} \sum_{i \in \mathcal{B}_t} \ell(f(\mathbf{x}_i; \theta), y_i)$
     - **局部估计**：用小批量估计整体趋势
   - 参数更新：$\theta_{t+1} = \theta_t - \eta \nabla \hat{R}_{\mathcal{B}_t}(\theta_t)$
     - **迭代改进**：每次都朝着减少误差的方向调整

3. **收敛性理论**：
   - **凸函数的优势**：线性回归的 MSE 是凸函数，只有一个全局最优解
     - **山谷类比**：就像一个只有一个最低点的山谷，无论从哪里开始，都能找到最低点
   - **收敛保证**：对于凸函数，SGD 保证收敛到全局最优
   - **收敛速度**：$O(1/\sqrt{T})$，其中 $T$ 是迭代次数
     - **实际意义**：迭代次数增加 4 倍，误差减少一半

### 训练过程解析

**为什么调用 `l.sum().backward()`？**

- `l` 的形状是 `[batch_size, 1]`，包含每个样本的损失
- `l.sum()` 将批量内所有样本的损失求和，得到标量
- 只有标量才能调用 `.backward()` 进行反向传播

**梯度累积与清零：**

- PyTorch 默认会累积梯度（不会自动清零）
- 每次更新参数后，必须手动调用 `param.grad.zero_()` 清零梯度

---

## 📊 第八步：评估训练结果

### 参数恢复精度评估

由于我们使用的是合成数据，我们知道真实的模型参数，可以评估学习效果：

```python
print("=" * 50)
print("参数恢复结果评估")
print("=" * 50)

# 计算参数估计误差
w_error = true_w - w.reshape(true_w.shape)
b_error = true_b - b

print(f'真实权重 w: {true_w}')
print(f'学习权重 w: {w.reshape(true_w.shape).detach()}')
print(f'权重估计误差: {w_error.detach()}')
print()
print(f'真实偏置 b: {true_b}')
print(f'学习偏置 b: {b.detach().item():.4f}')
print(f'偏置估计误差: {b_error.detach().item():.4f}')

# 计算相对误差
w_relative_error = torch.abs(w_error / true_w) * 100
b_relative_error = abs(b_error / true_b) * 100

print()
print("相对误差分析:")
print(f'权重相对误差: {w_relative_error.detach()}%')
print(f'偏置相对误差: {b_relative_error.detach().item():.4f}%')
```

### 预测性能评估

```python
# 在测试数据上评估模型性能
test_features, test_labels = synthetic_data(true_w, true_b, 100)

with torch.no_grad():
    test_predictions = net(test_features, w, b)
    test_loss = loss(test_predictions, test_labels)

print(f'\n测试集平均损失: {test_loss.mean().item():.6f}')

# 计算R²决定系数
ss_res = torch.sum((test_labels - test_predictions) ** 2)
ss_tot = torch.sum((test_labels - torch.mean(test_labels)) ** 2)
r_squared = 1 - (ss_res / ss_tot)

print(f'R²决定系数: {r_squared.item():.6f}')
```

### 🔗 评估指标的数学含义

1. **参数估计误差**：

   - **绝对误差**：$|\hat{\theta} - \theta^*|$
     - **直接比较**：学到的参数与真实参数的直接差距
   - **相对误差**：$\frac{|\hat{\theta} - \theta^*|}{|\theta^*|} \times 100\%$
     - **百分比表示**：更直观地表示误差大小
   - **理论期望**：在无噪声情况下，SGD 应该收敛到真实参数
     - **现实考虑**：有噪声时，我们期望误差很小但不为零

2. **$R^2$决定系数**：
   $$R^2 = 1 - \frac{\sum_{i}(y_i - \hat{y}_i)^2}{\sum_{i}(y_i - \bar{y})^2} = 1 - \frac{SS_{res}}{SS_{tot}}$$
   - **$SS_{res}$（残差平方和）**：模型无法解释的变异
     - **通俗理解**：模型"猜错"的部分
   - **$SS_{tot}$（总平方和）**：数据的总变异
     - **基准比较**：如果我们只用平均值来预测，会有多大误差
   - **$R^2$ 的含义**：$R^2 \in [0, 1]$，越接近 1 表示模型拟合越好
     - **0.8 的 R²**：意味着模型解释了 80%的数据变异
     - **完美拟合**：$R^2 = 1$，模型完全解释了数据
     - **无效模型**：$R^2 = 0$，模型不比简单平均值好

### 结果解读

**典型输出：**

```
第 1 轮, 平均损失: 0.043705
第 2 轮, 平均损失: 0.000172
第 3 轮, 平均损失: 0.000047

权重估计误差: tensor([ 0.0003, -0.0002])
偏置估计误差: 0.0010
```

**分析：**

1. **快速收敛**：损失在 3 轮内从 0.04 降到 0.00005，说明线性回归在线性数据上收敛很快
2. **高精度恢复**：参数误差在 0.001 量级，相对误差小于 0.1%
3. **理论验证**：证明了梯度下降能够有效找到全局最优解

---

## 🤔 深入思考

### 为什么梯度下降如此有效？

1. **凸优化问题**：线性回归的损失函数是凸函数，只有一个全局最优解
2. **解析解存在**：虽然我们用迭代方法，但线性回归有闭式解：$\mathbf{w} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$
3. **梯度信息丰富**：损失函数的梯度直接指向最优解方向

### 实际应用中的注意事项

1. **特征缩放**：不同特征的量级差异可能影响收敛速度
2. **学习率调度**：可以使用学习率衰减策略
3. **正则化**：防止过拟合，特别是在高维数据中
4. **数据质量**：异常值对线性回归影响很大

### 扩展到复杂模型

这个从零实现为理解更复杂的模型奠定了基础：

- **多层感知机**：多个线性层+非线性激活函数
- **卷积神经网络**：特殊的线性变换（卷积）
- **循环神经网络**：时间序列上的线性变换

---

## 📝 本章小结

### 🎯 核心收获

1. **完整流程掌握**：从数据生成到模型评估的完整机器学习流程
2. **底层原理理解**：深入理解梯度下降、反向传播等核心概念
3. **代码实现能力**：使用 PyTorch 张量和自动微分实现算法
4. **数学直觉建立**：将抽象的数学公式与具体代码联系起来

### 🔑 关键概念回顾

- **线性模型**：$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$
- **均方损失**：$L = \frac{1}{2}(\hat{y} - y)^2$
- **梯度下降**：$\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla_{\mathbf{w}} L$
- **批量处理**：平衡计算效率与内存使用
- **参数初始化**：影响收敛速度和稳定性

### 🚀 下一步学习方向

在后续章节中，我们将探索：

1. **高级 API 实现**：使用深度学习框架的简洁实现方式
2. **复杂模型构建**：多层神经网络、卷积网络等
3. **优化技巧**：动量、Adam 等高级优化器
4. **正则化方法**：防止过拟合的技术

这种"从零开始"的学习方法为您打下了坚实的基础，让您能够理解和构建更复杂的机器学习系统！

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_linear-networks/linear-regression-scratch.md)。本篇为 D2L-x 整理的学习笔记。
