# Softmax 回归的从零开始实现

## 📚 学习目标与背景

**为什么要学习 Softmax 回归？**

想象一下，你正在开发一个智能衣橱应用，需要自动识别照片中的服装类型——是 T 恤、裤子、还是连衣裙？这就是一个典型的**多分类问题**。与只需要判断"是"或"否"的二分类不同，多分类需要从多个选项中选择一个正确答案。

**就像我们[从零开始实现线性回归](./linear-regression-scratch.md)一样**，我们认为 softmax 回归也是深度学习中的重要基础。通过亲手实现每一个细节，我们能够：

- 🎯 **深入理解**：掌握 softmax 函数的数学原理和计算过程
- 🔧 **实践能力**：学会从零构建完整的分类模型
- 🚀 **进阶准备**：为理解更复杂的神经网络打下坚实基础

本文将采用**阶梯式学习路径**，从基础概念开始，逐步构建完整的 softmax 回归模型。

---

## 🛠️ 环境准备与数据加载

### 数据集介绍

我们将使用 [Fashion-MNIST 数据集](./image-classification-dataset.md)，这是一个包含 10 种服装类型的图像数据集。可以把它想象成一个"数字化的服装店"，每件商品都有明确的分类标签。

### 环境配置

```python
import sys
import os

# 添加项目根目录到 Python 路径，确保能够导入自定义模块
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# 导入项目根目录下的线性网络模块
# 这个模块定义了 load_data_fashion_mnist 等本节需要的函数
from x.linear_networks.linear_networks import *
```

### 数据加载设置

```python
# 设置批量大小为 256
# 批量大小就像是"一次处理多少件衣服"
# 256 是一个常用的值，既能充分利用计算资源，又不会占用过多内存
batch_size = 256

# 加载训练集和测试集的数据迭代器
# train_iter: 用于训练模型的数据
# test_iter: 用于评估模型性能的数据
train_iter, test_iter = load_data_fashion_mnist(batch_size)
```

---

## 🎯 模型参数初始化

### 理解输入输出维度

在开始编写代码之前，我们需要明确模型的输入和输出规格：

**📥 输入维度分析**

- 原始图像：$28 \times 28$ 像素的灰度图像
- 展平后：$28 \times 28 = 784$ 维的一维向量
- 比喻：就像把一张拼图拆散，然后按顺序排成一条长线

**📤 输出维度分析**

- Fashion-MNIST 包含 10 个类别：T 恤、裤子、套头衫、连衣裙、外套、凉鞋、衬衫、运动鞋、包、短靴
- 模型需要为每个类别输出一个"评分"
- 比喻：就像评委为每个选手打分，最后选出得分最高的

### 数学模型定义

Softmax 回归的数学表达式为：

$$\mathbf{o} = \mathbf{X}\mathbf{W} + \mathbf{b}$$

其中：

- $\mathbf{X} \in \mathbb{R}^{n \times 784}$：输入矩阵，$n$ 是批量大小（batch size）
- $\mathbf{W} \in \mathbb{R}^{784 \times 10}$：权重矩阵，连接输入特征和输出类别
- $\mathbf{b} \in \mathbb{R}^{1 \times 10}$：偏置向量，为每个类别提供基础评分
- $\mathbf{o} \in \mathbb{R}^{n \times 10}$：输出矩阵，包含每个样本对各类别的原始评分（logits）

**🔍 符号详解**：

- **批量大小 $n$**：一次处理的样本数量，如 256
- **特征维度 784**：展平后的图像像素数 ($28 \times 28 = 784$)
- **类别数 10**：Fashion-MNIST 的服装类型数量
- **logits**：模型输出的原始评分，尚未经过 softmax 转换

### 参数初始化策略

```python
# 定义模型的输入和输出维度
num_inputs = 784   # 输入特征数：28×28=784
num_outputs = 10   # 输出类别数：Fashion-MNIST 的 10 个类别

# 初始化权重矩阵 W
# 使用正态分布随机初始化，均值为0，标准差为0.01
# 这样的小随机值有助于打破对称性，避免所有神经元学到相同的特征
W = torch.normal(0, 0.01, size=(num_inputs, num_outputs), requires_grad=True)

# 初始化偏置向量 b
# 偏置初始化为0是常见做法，因为权重已经提供了足够的随机性
b = torch.zeros(num_outputs, requires_grad=True)
```

**🔍 参数初始化的重要性**

- **权重初始化**：如果所有权重都相同，模型将无法学习到不同的特征
- **偏置初始化**：偏置为 0 是安全的选择，训练过程中会自动调整
- **梯度追踪**：`requires_grad=True` 告诉 PyTorch 需要计算这些参数的梯度

---

## 🧮 张量维度运算基础

### 为什么要理解张量运算？

在实现 softmax 函数之前，我们需要掌握张量的 `sum` 运算。这就像学习烹饪前要先学会使用基本的厨具一样重要。

### 张量求和的维度概念

**🎯 核心概念**：在多维张量中，我们可以沿着不同的"方向"进行求和。

```python
# 创建一个示例矩阵来演示张量运算
X = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print("原始矩阵 X:")
print(X)
print(f"矩阵形状: {X.shape}")  # 输出: torch.Size([2, 3])
```

**📊 不同维度求和的含义**：

```python
# dim=0: 沿着第0维求和（跨行求和，结果是每列的和）
# 想象成"垂直方向压缩"，把每一列的数字相加
sum_dim0 = X.sum(0, keepdim=True)
print(f"沿 dim=0 求和 (跨行求和，得到列和): {sum_dim0}")
print(f"结果形状: {sum_dim0.shape}")

# dim=1: 沿着第1维求和（跨列求和，结果是每行的和）
# 想象成"水平方向压缩"，把每一行的数字相加
sum_dim1 = X.sum(1, keepdim=True)
print(f"沿 dim=1 求和 (跨列求和，得到行和): {sum_dim1}")
print(f"结果形状: {sum_dim1.shape}")

# 完整的演示
X.sum(0, keepdim=True), X.sum(1, keepdim=True)
```

**🔍 深入理解**：

- `dim=0`：沿着第 0 维（行维度）求和，**跨行操作**，把每一列的数字加起来，得到列和
- `dim=1`：沿着第 1 维（列维度）求和，**跨列操作**，把每一行的数字加起来，得到行和
- `keepdim=True`：保持结果的维度数不变，便于后续的广播运算

**💡 记忆技巧**：

- `dim=0` → 第 0 维消失 → 行数变为 1 → 得到列和
- `dim=1` → 第 1 维消失 → 列数变为 1 → 得到行和

**💡 实际应用场景**：
在 softmax 中，我们需要对每个样本（每一行）的所有类别评分进行归一化，因此会使用 `dim=1` 的求和操作，即跨列求和得到每行的和。

---

## 🎲 Softmax 函数：从评分到概率

### 什么是 Softmax？

**🍕 生活化比喻**：想象你在一家披萨店，面对 10 种不同口味的披萨。你对每种口味都有一个"喜好评分"（可能是负数、正数或零）。Softmax 函数的作用就是将这些任意的评分转换为"选择每种披萨的概率"，确保：

1. 所有概率都是正数（0 到 1 之间）
2. 所有概率的总和等于 1（100%）

### Softmax 的数学原理

**📐 数学定义**：

对于输入向量 $\mathbf{x} = [x_1, x_2, \ldots, x_k]$，softmax 函数定义为：

$$\text{softmax}(\mathbf{x})_i = \frac{\exp(x_i)}{\sum_{j=1}^{k} \exp(x_j)}$$

**🔍 公式解读**：

- **分子** $\exp(x_i)$：将评分转换为正数，评分越高，指数值越大
- **分母** $\sum_{j=1}^{k} \exp(x_j)$：归一化因子，确保所有概率和为 1
- **结果**：每个元素都在 $(0,1)$ 区间内，且总和为 1

### 三步理解 Softmax 计算过程

**步骤 1：指数化（Exponentiation）**

```python
# 将所有评分转换为正数
# 评分越高，指数值越大，但所有值都变成正数
scores = torch.tensor([3.0, 1.0, 2.0])  # 原始评分
exp_scores = torch.exp(scores)           # 指数化
print(f"原始评分: {scores}")
print(f"指数化后: {exp_scores}")
```

**步骤 2：求和（Summation）**

```python
# 计算归一化因子（配分函数）
partition = exp_scores.sum()
print(f"归一化因子: {partition}")
```

**步骤 3：归一化（Normalization）**

```python
# 每个指数值除以总和，得到概率分布
probabilities = exp_scores / partition
print(f"最终概率: {probabilities}")
print(f"概率总和: {probabilities.sum()}")  # 应该等于1
```

### Softmax 函数实现

**🔧 基础版本实现**：

```python
def softmax(X):
    """
    计算 softmax 函数

    参数:
        X: 输入张量，形状为 (batch_size, num_classes)

    返回:
        概率分布张量，形状与输入相同
    """
    # 步骤1: 计算每个元素的指数
    X_exp = torch.exp(X)

    # 步骤2: 沿着类别维度（dim=1）求和，得到每个样本的归一化因子
    # keepdim=True 保持维度，便于后续的广播除法
    partition = X_exp.sum(1, keepdim=True)

    # 步骤3: 归一化，利用 PyTorch 的广播机制进行元素级除法
    return X_exp / partition
```

**🧪 验证 Softmax 函数**：

```python
# 创建测试数据：2个样本，每个样本有5个类别的评分
X = torch.normal(0, 1, (2, 5))
print("输入评分矩阵:")
print(X)

# 应用 softmax 函数
X_prob = softmax(X)
print("\nSoftmax 输出概率:")
print(X_prob)

# 验证每行概率和是否为1
print(f"\n每行概率和: {X_prob.sum(1)}")
```

### 🔍 批量处理的重要说明

**⚠️ 关键理解**：我们实现的 `softmax` 函数处理的是**批量数据（矩阵）**，而不是单个向量！

**📊 维度解析**：

- **输入**：形状为 `(batch_size, num_classes)` 的二维张量
  - 每一**行**代表一个样本的类别评分
  - 每一**列**代表所有样本在某个类别上的评分
- **处理**：对每个样本（每一行）独立进行 softmax 变换
- **输出**：形状相同的概率分布矩阵

**🎯 具体示例**：

```python
# 假设我们有3个样本，每个样本有4个类别
batch_example = torch.tensor([
    [2.0, 1.0, 0.1, 3.0],  # 样本1的类别评分
    [0.5, 2.5, 1.0, 0.8],  # 样本2的类别评分
    [1.2, 0.3, 2.8, 1.5]   # 样本3的类别评分
])

print("批量输入形状:", batch_example.shape)  # torch.Size([3, 4])
print("批量输入内容:")
print(batch_example)

# 应用批量 softmax
batch_probs = softmax(batch_example)
print("\n批量 softmax 输出:")
print(batch_probs)

# 验证：每个样本（每一行）的概率和都应该为1
print("\n每个样本的概率和:")
for i, prob_sum in enumerate(batch_probs.sum(1)):
    print(f"样本 {i+1}: {prob_sum:.6f}")
```

**🔄 逐步分析批量处理过程**：

1. **指数化阶段**：

   ```python
   X_exp = torch.exp(batch_example)
   print("指数化后的矩阵:")
   print(X_exp)
   ```

2. **求和阶段**（关键！）：

   ```python
   # dim=1 表示沿着第1维求和，即跨列求和，对每一行求和
   partition = X_exp.sum(1, keepdim=True)
   print("每个样本的归一化因子（形状保持为列向量）:")
   print(partition)
   print("归一化因子形状:", partition.shape)  # torch.Size([3, 1])
   ```

3. **广播除法阶段**：
   ```python
   # 形状 [3, 4] 除以形状 [3, 1]，PyTorch 自动广播
   result = X_exp / partition
   print("最终概率分布:")
   print(result)
   ```

**💡 为什么使用 `keepdim=True`？**

这是批量处理的关键技巧：

```python
# 不使用 keepdim=True 的情况
partition_no_keepdim = X_exp.sum(1, keepdim=False)
print("不保持维度的求和结果形状:", partition_no_keepdim.shape)  # torch.Size([3])

# 使用 keepdim=True 的情况
partition_keepdim = X_exp.sum(1, keepdim=True)
print("保持维度的求和结果形状:", partition_keepdim.shape)      # torch.Size([3, 1])

# 广播兼容性对比
print("X_exp 形状:", X_exp.shape)                    # torch.Size([3, 4])
print("能否与 [3] 广播？", "否，维度不匹配")
print("能否与 [3, 1] 广播？", "是，完美匹配")
```

**🎯 单向量 vs 批量矩阵对比**：

| 处理方式     | 输入形状                    | 输出形状                    | 应用场景       |
| ------------ | --------------------------- | --------------------------- | -------------- |
| **单向量**   | `(num_classes,)`            | `(num_classes,)`            | 单个样本预测   |
| **批量矩阵** | `(batch_size, num_classes)` | `(batch_size, num_classes)` | 训练和批量预测 |

**📝 实际应用中的意义**：

- **训练效率**：批量处理充分利用 GPU 并行计算能力
- **内存优化**：减少函数调用开销，提高计算效率
- **数值稳定性**：批量操作更容易实现统一的数值稳定性处理

这种批量处理设计是现代深度学习框架的标准做法，确保了模型训练的高效性。

### 数值稳定性问题与解决方案

**⚠️ 潜在问题**：当输入值很大时，`exp()` 函数可能导致数值溢出。

**💡 解决方案**：在计算指数前减去每行的最大值（数学上等价，但数值更稳定）：

$$\text{softmax}(\mathbf{x})_i = \frac{\exp(x_i - \max_j x_j)}{\sum_{j=1}^{k} \exp(x_j - \max_j x_j)}$$

```python
def stable_softmax(X):
    """
    数值稳定的 softmax 实现

    通过减去最大值来避免指数溢出
    """
    # 找到每行的最大值
    X_max = X.max(dim=1, keepdim=True).values

    # 减去最大值后计算指数（数学上等价，但数值更稳定）
    X_exp = torch.exp(X - X_max)

    # 归一化
    partition = X_exp.sum(1, keepdim=True)
    return X_exp / partition
```

**📝 注意**：为了简化后续代码，我们使用基础版本，但在实际应用中应采用数值稳定的版本。

---

## 🏗️ 构建 Softmax 回归模型

### 模型的完整计算流程

**🔄 数据流向图**：

```
输入图像 → 展平 → 线性变换 → Softmax → 概率分布
  (28×28)   (784)   (784→10)    (10)      (10)
```

### 模型实现

```python
def net(X):
    """
    Softmax 回归模型的前向传播

    参数:
        X: 输入批量数据，形状为 (batch_size, 28, 28)

    返回:
        每个样本属于各类别的概率分布，形状为 (batch_size, 10)
    """
    # 步骤1: 将输入图像展平为向量
    # reshape(-1, W.shape[0]) 中的 -1 表示自动推断批量大小
    # W.shape[0] = 784，即展平后的特征维度
    # 例如：(256, 28, 28) → (256, 784)
    X_flattened = X.reshape((-1, W.shape[0]))

    # 步骤2: 线性变换 - 计算原始评分（logits）
    # 矩阵乘法：(256, 784) × (784, 10) = (256, 10)
    # 偏置加法：(256, 10) + (10,) → (256, 10) [广播]
    linear_output = torch.matmul(X_flattened, W) + b

    # 步骤3: 应用 softmax 函数，将 logits 转换为概率
    return softmax(linear_output)
```

**🔍 代码详解**：

- `X.reshape((-1, W.shape[0]))`：将 $(batch\_size, 28, 28)$ 转换为 $(batch\_size, 784)$
  - `-1` 表示自动计算该维度大小（保持总元素数不变）
  - `W.shape[0]` 确保与权重矩阵的输入维度匹配
- `torch.matmul(X_flattened, W)`：执行矩阵乘法 $\mathbf{X}\mathbf{W}$
- `+ b`：广播加法，为每个样本的每个类别添加偏置

---

## 📊 交叉熵损失函数

### 为什么需要损失函数？

**🎯 目标导向**：损失函数告诉模型"什么是好的预测，什么是坏的预测"。就像考试评分一样，我们需要一个标准来衡量模型的表现。

### 交叉熵的直观理解

**💡 核心思想**：

- 当模型给**正确类别**分配**高概率**时，损失**较低**（好的预测）
- 当模型给**正确类别**分配**低概率**时，损失**较高**（坏的预测）

**🎲 赌博类比**：想象你在赌某个事件的结果。如果你对正确结果下了大注（高概率），你的损失就小；如果你对正确结果下了小注（低概率），你的损失就大。

### 交叉熵的数学定义

**📐 一般形式（理论完整版）**：

对于真实标签 $\mathbf{y}$ 和预测概率 $\hat{\mathbf{y}}$：

$$\mathcal{L}(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{i=1}^{k} y_i \log(\hat{y}_i)$$

其中 $\mathbf{y}$ 是 one-hot 编码向量，$k$ 是类别总数。

**📐 实际使用的简化形式**：

当真实标签用类别索引表示时（如 Fashion-MNIST 中的标签 0, 1, 2, ...）：

$$\mathcal{L}(y, \hat{\mathbf{y}}) = -\log(\hat{y}_y)$$

其中：

- $y$ 是正确类别的索引（整数，如 0, 1, 2, ..., 9）
- $\hat{y}_y$ 是模型对正确类别的预测概率
- 这个公式等价于一般形式，因为 one-hot 编码中只有正确类别位置为 1，其他位置为 0

**🔍 两种形式的关系**：

- **一般形式**：适用于 one-hot 编码的标签 `[0, 1, 0, 0, ...]`
- **简化形式**：适用于类别索引标签 `1`（表示第 1 类）
- **实际编程**：我们通常使用简化形式，因为数据集标签通常是整数索引

### 交叉熵计算示例

**🧮 具体计算过程**：

```python
# 示例数据
# y: 真实标签索引 [第1个样本属于类别0, 第2个样本属于类别2]
y = torch.tensor([0, 2])

# y_hat: 模型预测的概率分布
# 第1行: 对3个类别的预测概率 [0.1, 0.3, 0.6]
# 第2行: 对3个类别的预测概率 [0.3, 0.2, 0.5]
y_hat = torch.tensor([[0.1, 0.3, 0.6], [0.3, 0.2, 0.5]])

print("真实标签:", y)
print("预测概率:")
print(y_hat)
```

**🎯 提取正确类别的预测概率**：

```python
# 使用高级索引提取每个样本对应正确类别的概率
# y_hat[0, 0] = 0.1 (第1个样本对类别0的预测概率)
# y_hat[1, 2] = 0.5 (第2个样本对类别2的预测概率)
correct_class_probs = y_hat[range(len(y_hat)), y]
print("正确类别的预测概率:", correct_class_probs)
```

### 交叉熵损失函数实现

```python
def cross_entropy(y_hat, y):
    """
    计算交叉熵损失

    参数:
        y_hat: 预测概率分布，形状为 (batch_size, num_classes)
        y: 真实标签索引，形状为 (batch_size,)

    返回:
        每个样本的交叉熵损失，形状为 (batch_size,)
    """
    # 使用高级索引选择正确类别的预测概率
    # 然后计算负对数似然
    return -torch.log(y_hat[range(len(y_hat)), y])

# 计算示例的交叉熵损失
loss_values = cross_entropy(y_hat, y)
print("交叉熵损失:", loss_values)
```

**🔍 结果解释**：

- 第 1 个样本：$-\log(0.1) \approx 2.30$（损失较高，因为正确类别概率较低）
- 第 2 个样本：$-\log(0.5) \approx 0.69$（损失较低，因为正确类别概率较高）

**💡 损失函数的特性**：

- 当预测概率接近 1 时，损失接近 0（完美预测）
- 当预测概率接近 0 时，损失趋向无穷大（最差预测）
- 损失函数是凸函数，便于优化

## 🎯 分类精度评估

### 为什么需要精度指标？

**📈 性能衡量**：虽然交叉熵损失是训练模型的优化目标，但在实际应用中，我们更关心模型的**分类精度**——模型正确预测的样本比例。这就像考试不仅要看总分，还要看答对了多少道题。

**📧 实际应用举例**：

- Gmail 邮件分类：如果系统将 100 封邮件中的 90 封正确分类，精度为 90%
- 医疗诊断：如果模型正确识别了 95% 的病例，精度为 95%

### 精度计算的步骤

**🔄 计算流程**：

1. **预测类别**：选择每个样本预测概率最高的类别
2. **比较结果**：将预测类别与真实标签进行比较
3. **统计精度**：计算正确预测的比例

### 精度计算函数实现

```python
def accuracy(y_hat, y):
    """
    计算预测正确的数量

    参数:
        y_hat: 预测概率分布，形状为 (batch_size, num_classes) 或预测类别索引
        y: 真实标签索引，形状为 (batch_size,)

    返回:
        正确预测的数量（浮点数）
    """
    # 如果 y_hat 是概率分布矩阵，需要先获取预测类别
    if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
        # 使用 argmax 获取每行中最大元素的索引作为预测类别
        y_hat = y_hat.argmax(axis=1)

    # 比较预测类别与真实标签
    # 确保数据类型一致，避免比较时的类型错误
    cmp = y_hat.type(y.dtype) == y

    # 计算正确预测的总数并转换为浮点数
    return float(cmp.type(y.dtype).sum())
```

**🧪 验证精度计算**：

```python
# 使用前面的示例数据
y = torch.tensor([0, 2])
y_hat = torch.tensor([[0.1, 0.3, 0.6], [0.3, 0.2, 0.5]])

# 计算精度
correct_predictions = accuracy(y_hat, y)
total_samples = len(y)
accuracy_rate = correct_predictions / total_samples

print(f"正确预测数量: {correct_predictions}")
print(f"总样本数: {total_samples}")
print(f"精度: {accuracy_rate:.2%}")
```

### 数据集精度评估

为了评估模型在整个数据集上的性能，我们需要一个函数来遍历数据迭代器：

```python
def evaluate_accuracy(net, data_iter):
    """
    计算在指定数据集上模型的精度

    参数:
        net: 神经网络模型
        data_iter: 数据迭代器

    返回:
        模型在数据集上的精度（0到1之间的浮点数）
    """
    # 如果是 PyTorch 模型，设置为评估模式（关闭 dropout 等）
    if isinstance(net, torch.nn.Module):
        net.eval()

    # 创建累加器：[正确预测数, 预测总数]
    metric = Accumulator(2)

    # 在评估过程中不计算梯度，节省内存和计算时间
    with torch.no_grad():
        for X, y in data_iter:
            # 累加当前批次的正确预测数和样本总数
            metric.add(accuracy(net(X), y), y.numel())

    # 返回总体精度
    return metric[0] / metric[1]
```

### 累加器辅助类

```python
class Accumulator:
    """
    在 n 个变量上累加数值

    这个类用于在训练过程中累计多个指标，如损失、精度等
    """
    def __init__(self, n):
        """
        初始化 n 个累加变量

        参数:
            n: 需要累加的变量数量
        """
        self.data = [0.0] * n

    def add(self, *args):
        """
        将新的数值加到对应的累加变量上

        参数:
            *args: 要累加的数值，数量应与初始化时的 n 相同
        """
        self.data = [a + float(b) for a, b in zip(self.data, args)]

    def reset(self):
        """重置所有累加变量为0"""
        self.data = [0.0] * len(self.data)

    def __getitem__(self, idx):
        """获取指定索引的累加值"""
        return self.data[idx]
```

### 初始模型性能测试

```python
# 测试随机初始化模型的精度
# 对于10个类别，随机猜测的理论精度约为10%
initial_accuracy = evaluate_accuracy(net, test_iter)
print(f"随机初始化模型的精度: {initial_accuracy:.2%}")
```

---

## 🚀 模型训练实现

### 训练过程概览

**🔄 训练循环的核心步骤**：

1. **前向传播**：计算模型预测
2. **损失计算**：评估预测质量
3. **反向传播**：计算参数梯度
4. **参数更新**：根据梯度调整参数
5. **性能评估**：监控训练进度

### 单个训练周期实现

```python
def train_epoch_ch3(net, train_iter, loss, updater):
    """
    训练模型一个完整的迭代周期（epoch）

    参数:
        net: 神经网络模型
        train_iter: 训练数据迭代器
        loss: 损失函数
        updater: 参数更新器（优化器）

    返回:
        (平均训练损失, 训练精度)
    """
    # 将模型设置为训练模式
    if isinstance(net, torch.nn.Module):
        net.train()

    # 初始化累加器：[训练损失总和, 训练准确度总和, 样本数]
    metric = Accumulator(3)

    # 遍历训练数据的每个批次
    for X, y in train_iter:
        # 步骤1: 前向传播 - 计算模型预测
        y_hat = net(X)

        # 步骤2: 计算当前批次的损失
        l = loss(y_hat, y)

        # 步骤3 & 4: 反向传播和参数更新
        if isinstance(updater, torch.optim.Optimizer):
            # 使用 PyTorch 内置优化器的标准流程
            updater.zero_grad()    # 清零上一次的梯度
            l.mean().backward()    # 对平均损失进行反向传播
            updater.step()         # 根据梯度更新参数
        else:
            # 使用自定义优化器（如我们实现的 SGD）的流程
            l.sum().backward()     # 对总损失进行反向传播
            updater(X.shape[0])    # 传入批次大小，手动进行参数更新

        # 步骤5: 更新训练指标
        # l.sum(): 当前批次的总损失
        # accuracy(y_hat, y): 当前批次的正确预测数
        # y.numel(): 当前批次的样本总数
        metric.add(float(l.sum()), accuracy(y_hat, y), y.numel())

    # 返回平均训练损失和训练精度
    return metric[0] / metric[2], metric[1] / metric[2]
```

### 训练过程可视化

```python
class Animator:
    """
    实时绘制训练过程中的指标变化

    这个类帮助我们可视化训练损失、训练精度和测试精度的变化趋势
    """
    def __init__(self, xlabel=None, ylabel=None, legend=None, xlim=None,
                 ylim=None, xscale='linear', yscale='linear',
                 fmts=('-', 'm--', 'g-.', 'r:'), nrows=1, ncols=1,
                 figsize=(3.5, 2.5)):
        """
        初始化动画绘图器

        参数:
            xlabel, ylabel: 坐标轴标签
            legend: 图例
            xlim, ylim: 坐标轴范围
            fmts: 线条格式
            figsize: 图形大小
        """
        if legend is None:
            legend = []
        use_svg_display()
        self.fig, self.axes = plt.subplots(nrows, ncols, figsize=figsize)
        if nrows * ncols == 1:
            self.axes = [self.axes, ]

        # 配置坐标轴的函数
        self.config_axes = lambda: set_axes(
            self.axes[0], xlabel, ylabel, xlim, ylim, xscale, yscale, legend)
        self.X, self.Y, self.fmts = None, None, fmts

    def add(self, x, y):
        """
        向图表中添加新的数据点

        参数:
            x: x轴数据（如epoch数）
            y: y轴数据（如损失值、精度等）
        """
        # 处理输入数据格式
        if not hasattr(y, "__len__"):
            y = [y]
        n = len(y)
        if not hasattr(x, "__len__"):
            x = [x] * n

        # 初始化数据存储
        if not self.X:
            self.X = [[] for _ in range(n)]
        if not self.Y:
            self.Y = [[] for _ in range(n)]

        # 添加新数据点
        for i, (a, b) in enumerate(zip(x, y)):
            if a is not None and b is not None:
                self.X[i].append(a)
                self.Y[i].append(b)

        # 重新绘制图表
        self.axes[0].cla()
        for x, y, fmt in zip(self.X, self.Y, self.fmts):
            self.axes[0].plot(x, y, fmt)
        self.config_axes()
        display.display(self.fig)
        display.clear_output(wait=True)
```

### 完整训练函数

```python
def train_ch3(net, train_iter, test_iter, loss, num_epochs, updater):
    """
    训练模型并实时可视化训练过程

    参数:
        net: 神经网络模型
        train_iter: 训练数据迭代器
        test_iter: 测试数据迭代器
        loss: 损失函数
        num_epochs: 训练轮数
        updater: 参数更新器
    """
    # 初始化动画绘图器
    animator = Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0.3, 0.9],
                        legend=['train loss', 'train acc', 'test acc'])

    # 训练指定轮数
    for epoch in range(num_epochs):
        # 训练一个epoch
        train_metrics = train_epoch_ch3(net, train_iter, loss, updater)

        # 在测试集上评估模型
        test_acc = evaluate_accuracy(net, test_iter)

        # 更新可视化图表
        animator.add(epoch + 1, train_metrics + (test_acc,))

    # 获取最终的训练指标
    train_loss, train_acc = train_metrics

    # 验证训练结果的合理性
    assert train_loss < 0.5, f"训练损失过高: {train_loss}"
    assert train_acc <= 1 and train_acc > 0.7, f"训练精度异常: {train_acc}"
    assert test_acc <= 1 and test_acc > 0.7, f"测试精度异常: {test_acc}"
```

### 优化器设置和模型训练

```python
# 设置学习率
# 学习率是控制参数更新步长的重要超参数
lr = 0.1

def updater(batch_size):
    """
    自定义的随机梯度下降优化器

    参数:
        batch_size: 当前批次的样本数量
    """
    return sgd([W, b], lr, batch_size)

# 设置训练轮数
# 轮数太少可能欠拟合，太多可能过拟合
num_epochs = 10

# 开始训练模型
print("开始训练 Softmax 回归模型...")
train_ch3(net, train_iter, test_iter, cross_entropy, num_epochs, updater)
print("训练完成！")
```

---

## 🔮 模型预测与应用

### 预测函数实现

```python
def predict_ch3(net, test_iter, n=6):
    """
    使用训练好的模型进行预测并可视化结果

    参数:
        net: 训练好的模型
        test_iter: 测试数据迭代器
        n: 要显示的样本数量
    """
    # 获取一个批次的测试数据
    for X, y in test_iter:
        break

    # 获取真实标签的文本描述
    trues = get_fashion_mnist_labels(y)

    # 进行预测：获取概率最高的类别
    predictions = net(X).argmax(axis=1)
    preds = get_fashion_mnist_labels(predictions)

    # 创建标题：真实标签 + 预测标签
    titles = [true + '\n' + pred for true, pred in zip(trues, preds)]

    # 可视化结果
    show_images(X[0:n].reshape((n, 28, 28)), 1, n, titles=titles[0:n])

# 进行预测演示
predict_ch3(net, test_iter)
```

---

## 📚 核心知识总结

### 🎯 关键概念回顾

**1. Softmax 回归的本质**

- **目标**：解决多分类问题，将原始评分转换为概率分布
- **核心**：Softmax 函数确保输出为有效的概率分布（所有值为正且和为 1）
- **应用**：图像分类、文本分类、语音识别等多分类任务

**2. 数学原理精要**

| 组件             | 数学表达式                                                          | 作用                     |
| ---------------- | ------------------------------------------------------------------- | ------------------------ |
| **线性变换**     | $\mathbf{o} = \mathbf{X}\mathbf{W} + \mathbf{b}$                    | 将输入特征映射到类别评分 |
| **Softmax 函数** | $\text{softmax}(\mathbf{x})_i = \frac{\exp(x_i)}{\sum_j \exp(x_j)}$ | 将评分转换为概率分布     |
| **交叉熵损失**   | $\mathcal{L}(y, \hat{\mathbf{y}}) = -\log(\hat{y}_y)$               | 衡量预测与真实标签的差异 |

**3. 训练流程要点**

```mermaid
graph LR
    A[数据加载] --> B[前向传播]
    B --> C[损失计算]
    C --> D[反向传播]
    D --> E[参数更新]
    E --> F[性能评估]
    F --> B
```

### 💡 实践经验总结

**🔧 技术要点**：

- **参数初始化**：权重用小随机数，偏置用零
- **数值稳定性**：实际应用中使用稳定版本的 softmax
- **批量处理**：合理设置批量大小平衡效率和内存使用
- **学习率调优**：过大导致震荡，过小导致收敛慢

**⚠️ 常见陷阱**：

- 忘记将图像展平为向量
- 混淆损失函数的输入参数顺序
- 在评估时忘记设置模型为评估模式
- 梯度累积导致的内存泄漏

**🚀 进阶方向**：

- **正则化技术**：L1/L2 正则化、Dropout
- **优化算法**：Adam、RMSprop 等自适应优化器
- **深度扩展**：多层感知机、卷积神经网络
- **实际应用**：迁移学习、模型部署

### 🎯 学习成果检验

通过本章学习，您应该能够：

✅ **理论掌握**：

- 解释 Softmax 函数的数学原理和几何意义
- 理解交叉熵损失函数的设计动机
- 掌握多分类问题的基本解决思路

✅ **实践能力**：

- 从零实现完整的 Softmax 回归模型
- 编写训练循环和评估代码
- 调试和优化模型性能

✅ **应用拓展**：

- 将所学知识应用到其他分类数据集
- 为更复杂的深度学习模型打下基础
- 理解现代深度学习框架的底层原理

**🎉 恭喜您完成了 Softmax 回归的完整学习之旅！** 这些基础知识将为您后续学习更高级的深度学习模型提供坚实的理论基础和实践经验。

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_linear-networks/softmax-regression-scratch.md)。本篇为 D2L-x 整理的学习笔记。
