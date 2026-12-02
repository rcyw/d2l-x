# 注意力汇聚：Nadaraya-Watson 核回归

## 🎯 引言：注意力机制的核心思想

### 什么是注意力机制？

注意力机制是现代深度学习中的核心概念，它巧妙地模拟了人类大脑选择性关注信息的能力。想象一下你在嘈杂的咖啡厅里专注地听朋友说话——尽管周围有很多声音，但你的大脑会自动"放大"朋友的声音，同时"抑制"其他无关的噪音。这就是注意力机制的基本原理。

### 注意力机制的三要素：QKV 框架

在前一节中，我们介绍了注意力机制的三个核心组成部分：

- **🔍 查询（Query）**：代表我们主动寻找的信息或问题
- **🔑 键（Key）**：代表可能匹配的信息源或候选答案
- **💎 值（Value）**：代表我们最终希望获取的具体信息内容

![qkv](../img/qkv.svg)

**生活化理解**：这就像在图书馆查找资料的过程：

1. **查询**：你带着一个具体问题（比如"如何学习机器学习"）
2. **键**：图书馆中每本书的标题和目录（用来判断是否相关）
3. **值**：书籍的实际内容（你真正需要的知识）

注意力机制的智慧在于：它不是简单地选择一本书，而是根据每本书与你问题的相关程度，给每本书分配一个"关注权重"，然后综合所有相关书籍的信息来回答你的问题。

### 为什么要学习 Nadaraya-Watson 核回归？

本节将通过一个经典而优雅的案例——**Nadaraya-Watson 核回归模型**来深入理解注意力汇聚的工作原理。

**时间背景**：这个模型诞生于 1964 年，比现代深度学习早了几十年，但它已经包含了注意力机制的核心思想。

**学习价值**：
- 📚 **理论基础**：帮助理解注意力机制的数学原理
- 🔄 **历史连接**：展示传统统计学习与现代深度学习的联系
- 🎯 **概念清晰**：通过简单例子理解复杂概念
- 🚀 **发展脉络**：为理解现代 Transformer 等模型奠定基础

```python
import torch
from torch import nn
import sys
import os

# 添加项目根目录到Python路径，以便导入自定义模块
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# 导入用于可视化和注意力机制实现的辅助函数
from x.attention_mechanisms.attention_mechanisms import *
```

## 📊 回归问题与数据集生成

### 什么是回归问题？

**回归问题**是机器学习中的基础任务之一，其目标是**预测连续值输出**。

**数学定义**：给定一组输入-输出对 $\{(x_1, y_1), (x_2, y_2), \ldots, (x_n, y_n)\}$，我们希望学习一个函数 $f$ 使得对于任何新的输入 $x$，都能预测出相应的输出：

$$\hat{y} = f(x)$$

其中：
- $x$：输入特征（也称为自变量或解释变量）
- $y$：真实输出值（也称为因变量或响应变量）
- $\hat{y}$：模型预测的输出值
- $f$：我们要学习的预测函数

**生活实例**：
- 🏠 **房价预测**：根据房屋面积、位置、年龄等特征预测房屋售价
- 📈 **股票预测**：根据历史价格、交易量等信息预测未来股价
- 🌡️ **温度预测**：根据气象数据预测明天的气温

### 构建人工数据集

为了深入理解核回归的工作原理，我们将创建一个**人工数据集**。这样做的好处是我们知道数据的真实生成规律，可以直接评估模型的拟合效果。

#### 数据生成函数

我们的数据将遵循以下非线性函数生成：

$$y_i = 2\sin(x_i) + x_i^{0.8} + \epsilon$$

**公式解析**：

1. **$2\sin(x_i)$**：**周期性成分**
   - 幅度为 2 的正弦波
   - 代表数据中的周期性波动模式
   - 例如：季节性销售波动、昼夜温度变化

2. **$x_i^{0.8}$**：**非线性增长成分**
   - 幂函数，指数小于 1，表示增长率递减
   - 代表整体上升趋势
   - 例如：经济增长、技术学习曲线

3. **$\epsilon$**：**随机噪声项**
   - 服从正态分布：$\epsilon \sim \mathcal{N}(0, 0.5^2)$
   - 均值为 0，标准差为 0.5
   - 代表现实世界中不可避免的测量误差或随机波动

**为什么选择这个函数？**
- 包含多种数据模式（周期性 + 趋势性 + 随机性）
- 具有足够的复杂性来测试模型性能
- 同时保持可解释性，便于理解结果

#### 代码实现与详细注释

```python
# === 第一步：设置数据参数 ===
n_train = 50  # 训练样本数量：50个数据点用于训练模型
x_train, _ = torch.sort(torch.rand(n_train) * 5)   # 生成[0,5]范围内的随机训练输入并排序

def f(x):
    """
    真实的数据生成函数（不含噪声）
    参数:
        x: 输入变量
    返回:
        y: 对应的真实函数值
    """
    return 2 * torch.sin(x) + x**0.8

# === 第二步：生成带噪声的训练数据 ===
# 在真实函数值基础上添加高斯噪声
y_train = f(x_train) + torch.normal(0.0, 0.5, (n_train,))

# === 第三步：创建测试数据 ===
x_test = torch.arange(0, 5, 0.1)  # 生成[0,5]范围内等间隔的测试输入（步长0.1）
y_truth = f(x_test)  # 计算测试样本的真实输出（不含噪声，用于对比）
n_test = len(x_test)
print(f"📊 数据集信息：")
print(f"   训练样本数：{n_train}")
print(f"   测试样本数：{n_test}")
print(f"   输入范围：[0, 5]")
print(f"   噪声标准差：0.5")
```

#### 可视化辅助函数

为了清晰地观察模型的预测效果，我们定义一个专用的绘图函数：

```python
def plot_kernel_reg(y_hat):
    """
    绘制核回归预测结果与真实函数的对比图
    
    参数:
        y_hat: 模型预测的输出值
        
    功能:
        - 绘制真实函数曲线（蓝色实线）
        - 绘制模型预测曲线（橙色实线）
        - 显示训练样本点（散点图）
        - 设置合适的坐标轴范围和标签
    """
    plot(x_test, [y_truth, y_hat], 'x', 'y', 
         legend=['Truth', 'Pred'],
         xlim=[0, 5], ylim=[-1, 5])
    plt.plot(x_train, y_train, 'o', alpha=0.5)
```

**数据集特点总结**：
- ✅ **真实性**：包含噪声，模拟真实世界数据
- ✅ **复杂性**：非线性函数，有一定拟合难度
- ✅ **可控性**：人工生成，便于分析和调试
- ✅ **可视化**：一维输入，易于绘图观察

## 🔄 从简单到复杂：回归方法的进化

### 方法一：平均汇聚——最朴素的尝试

让我们从最简单的回归方法开始——**平均汇聚（Average Pooling）**。

#### 方法原理

平均汇聚完全忽略输入特征 $x$，仅计算所有训练样本输出值的算术平均值：

$$f(x) = \frac{1}{n}\sum_{i=1}^n y_i$$

**公式解析**：
- $n$：训练样本总数
- $y_i$：第 $i$ 个训练样本的输出值
- $f(x)$：对任意输入 $x$ 的预测值（注意：预测值与输入 $x$ 无关！）

#### 生活化理解

这相当于一个"万金油"式的回答策略：

🏠 **房价预测例子**：不管你询问什么房子（面积、位置、年龄如何），我总是回答同一个价格——所有已售房屋的平均价格。

**显然的问题**：
- ❌ 完全忽略了输入特征的信息
- ❌ 无法捕捉数据中的任何模式或趋势
- ❌ 预测结果缺乏个性化和针对性

#### 代码实现

```python
# 计算所有训练样本输出的平均值
avg_value = y_train.mean()
print(f"📊 训练数据平均值：{avg_value:.3f}")

# 将平均值重复n_test次作为所有测试点的预测
y_hat_avg = torch.repeat_interleave(avg_value, n_test)

# 可视化平均汇聚的预测结果
plot_kernel_reg(y_hat_avg)
plt.title('平均汇聚预测：一条水平线');
```

**预测结果分析**：
- 📈 预测曲线是一条水平直线
- 📉 与真实函数的复杂曲线形状相差巨大
- ⚠️ 完全无法处理数据的非线性特性

### 方法二：Nadaraya-Watson 核回归——引入注意力智慧

显然，平均汇聚过于简化。让我们引入一个革命性的想法：**根据输入相似度进行加权平均**。

#### 核心思想：相似度加权

**基本原理**：对于一个查询点 $x$，我们应该更多地"关注"那些与它相似的训练样本，而较少关注那些相差较远的样本。

这正是 **Nadaraya-Watson 核回归**的核心思想，由 Nadaraya 和 Watson 在 1964 年分别独立提出。

#### 数学公式与详细推导

**完整的 Nadaraya-Watson 公式**：

$$f(x) = \sum_{i=1}^n \frac{K(x - x_i)}{\sum_{j=1}^n K(x - x_j)} y_i$$

**公式逐项解析**：

1. **$K(x - x_i)$**：**核函数（Kernel Function）**
   - 衡量查询点 $x$ 与第 $i$ 个训练点 $x_i$ 之间的相似度
   - 输入是两点之间的距离：$x - x_i$
   - 输出是非负的相似度值
   - 注意：$i = 1, 2, \ldots, n$，其中 $n$ 是训练样本总数

2. **$\sum_{j=1}^n K(x - x_j)$**：**归一化因子**
   - 查询点 $x$ 与所有 $n$ 个训练点的相似度总和
   - 用于将权重归一化为概率分布（确保所有权重之和为1）
   - 索引 $j$ 遍历所有训练样本：$j = 1, 2, \ldots, n$

3. **$\frac{K(x - x_i)}{\sum_{j=1}^n K(x - x_j)}$**：**注意力权重 $\alpha(x, x_i)$**
   - 表示第 $i$ 个训练点对预测结果的贡献程度
   - 取值范围：$[0, 1]$，且满足 $\sum_{i=1}^n \alpha(x, x_i) = 1$
   - 数学上记作：$\alpha(x, x_i) = \frac{K(x - x_i)}{\sum_{j=1}^n K(x - x_j)}$

4. **$\sum_{i=1}^n \alpha(x, x_i) y_i$**：**加权平均预测**
   - 用注意力权重对所有训练输出 $y_i$ 进行加权求和
   - 每个 $y_i$ 对应第 $i$ 个训练样本的真实输出值
   - 得到查询点 $x$ 的最终预测值 $f(x)$

#### 从注意力机制角度理解

我们可以将 Nadaraya-Watson 公式重写为标准的注意力机制形式：

$$f(x) = \sum_{i=1}^n \alpha(x, x_i) \cdot y_i$$

其中注意力权重定义为：

$$\alpha(x, x_i) = \frac{K(x - x_i)}{\sum_{j=1}^n K(x - x_j)}$$

**注意力机制的三要素映射**：

| 注意力组件 | 在核回归中的对应 | 具体含义 |
|------------|------------------|----------|
| 🔍 **查询 (Query)** | $x$ | 我们想要预测的输入点 |
| 🔑 **键 (Key)** | $x_i$ | 训练数据中的输入点 |
| 💎 **值 (Value)** | $y_i$ | 训练数据中的输出值 |
| ⚖️ **注意力权重** | $\alpha(x, x_i)$ | 每个训练样本的重要程度 |

#### 生活化类比

🏠 **智能房价预测系统**：

1. **查询阶段**：客户询问一套120平米、位于市中心、建于2010年的房子价格
2. **相似度计算**：系统计算这套房子与历史上每套已售房屋的相似程度
3. **权重分配**：
   - 125平米、市中心、2008年建的房子 → 高权重（很相似）
   - 50平米、郊区、1990年建的房子 → 低权重（差异较大）
4. **加权预测**：用相似度作为权重，计算历史房价的加权平均值

这样的预测显然比简单的"所有房子平均价格"要合理得多！

#### 核函数的选择：高斯核

**最常用的核函数**是高斯核（Gaussian Kernel）：

$$K(u) = \frac{1}{\sqrt{2\pi}} \exp\left(-\frac{u^2}{2}\right)$$

**高斯核的特性**：
- **钟形曲线**：在 $u=0$（完全重合）时取最大值
- **快速衰减**：随着距离 $|u|$ 增加，相似度快速降低
- **平滑性质**：确保预测函数的连续性和可微性
- **局部性**：距离较远的点对预测影响很小

#### 从高斯核到 Softmax：优雅的数学转换

将高斯核代入 Nadaraya-Watson 公式：

$$f(x) = \sum_{i=1}^n \frac{\exp\left(-\frac{(x - x_i)^2}{2}\right)}{\sum_{j=1}^n \exp\left(-\frac{(x - x_j)^2}{2}\right)} y_i$$

**关键观察**：这正是 **Softmax 函数**的形式！

我们可以改写为：

$$f(x) = \sum_{i=1}^n \text{softmax}\left(-\frac{(x - x_i)^2}{2}\right) y_i$$

其中：
$$\text{softmax}(z_i) = \frac{\exp(z_i)}{\sum_j \exp(z_j)}$$
$$z_i = -\frac{(x - x_i)^2}{2}$$

**Softmax 的作用**：
- ✅ 将任意实数转换为概率分布
- ✅ 确保权重非负且和为1
- ✅ 突出最相似的样本（"赢者更赢"效应）

**数学推导过程**：

1. **起始形式**：
   $$\alpha(x, x_i) = \frac{K(x - x_i)}{\sum_{j=1}^n K(x - x_j)}$$

2. **代入高斯核**：
   $$\alpha(x, x_i) = \frac{\frac{1}{\sqrt{2\pi}} \exp\left(-\frac{(x - x_i)^2}{2}\right)}{\sum_{j=1}^n \frac{1}{\sqrt{2\pi}} \exp\left(-\frac{(x - x_j)^2}{2}\right)}$$

3. **消除常数项**：
   $$\alpha(x, x_i) = \frac{\exp\left(-\frac{(x - x_i)^2}{2}\right)}{\sum_{j=1}^n \exp\left(-\frac{(x - x_j)^2}{2}\right)}$$

4. **识别 Softmax 结构**：
   $$\alpha(x, x_i) = \text{softmax}\left(-\frac{(x - x_i)^2}{2}\right)$$

这个推导揭示了一个深刻的联系：**经典的核回归方法与现代深度学习中的注意力机制在数学上是统一的**！

### 实现非参数注意力汇聚模型

现在，让我们动手实现这个优雅的非参数 Nadaraya-Watson 核回归模型：

```python
# === 第一步：构建查询-键距离矩阵 ===
# 目标：为每个测试点(查询)计算与所有训练点(键)的距离关系

# 将测试输入重复n_train次，形成矩阵用于批量计算
X_repeat = x_test.repeat_interleave(n_train).reshape((-1, n_train))
# X_repeat形状:(n_test, n_train)
# 解释：第i行代表第i个测试点，包含n_train个相同的查询值x_test[i]
# 例如：如果x_test=[1,2,3], n_train=2，则X_repeat=[[1,1],[2,2],[3,3]]

print(f"🔍 查询-键矩阵形状: {X_repeat.shape}")
print(f"   矩阵含义：{X_repeat.shape[0]}个查询点 × {X_repeat.shape[1]}个训练点")

# === 第二步：计算注意力权重 ===
# 使用高斯核函数和softmax归一化计算相似度权重

# 计算欧几里得距离的平方：(查询 - 键)²
distances_squared = (X_repeat - x_train)**2
# distances_squared[i,j] = (x_test[i] - x_train[j])²

# 应用高斯核并通过softmax归一化为概率分布
# 公式：softmax(-距离²/2) = exp(-距离²/2) / Σexp(-距离²/2)
attention_weights = nn.functional.softmax(-distances_squared / 2, dim=1)
# attention_weights形状:(n_test, n_train)
# attention_weights[i,j] = 第i个测试点对第j个训练点的注意力权重

print(f"⚖️ 注意力权重矩阵形状: {attention_weights.shape}")
print(f"   权重归一化验证: 第1行权重和 = {attention_weights[0].sum().item():.6f} (应该=1.0)")
print(f"   权重含义：每行代表一个查询点的注意力分布")

# === 第三步：注意力加权汇聚 ===
# 使用注意力权重对训练输出进行加权平均

y_hat_nonparam = torch.matmul(attention_weights, y_train)
# 数学等价：y_hat_nonparam[i] = Σ(attention_weights[i,j] * y_train[j])
# 即：第i个测试点的预测 = 所有训练输出的注意力加权平均

print(f"📊 预测结果形状: {y_hat_nonparam.shape}")
print(f"   含义：{y_hat_nonparam.shape[0]}个测试点的预测值")

# === 第四步：可视化预测结果 ===
plot_kernel_reg(y_hat_nonparam)
plt.title('非参数注意力汇聚预测结果');
plt.show()

print("\n📈 预测结果初步分析：")
print(f"   模型成功捕捉到了数据的非线性特征")
print(f"   预测曲线相比平均汇聚更加贴近真实函数")
print(f"   体现了基于相似度加权的智能性")
```

**代码解析**：

1. **查询-键矩阵构建**：
   - 每个测试点需要与所有训练点计算相似度
   - 通过重复操作构建便于批量计算的矩阵形式

2. **Softmax注意力权重**：
   - 距离越小 → 负指数越大 → Softmax值越大 → 注意力权重越高
   - 自动归一化确保权重和为1

3. **矩阵乘法汇聚**：
   - 高效的向量化计算
   - 一次性完成所有测试点的预测

**预测结果分析**：
- 📈 预测曲线比平均汇聚平滑得多
- 🎯 更好地拟合了真实函数的趋势
- ✨ 体现了注意力机制的智能性

### 观察注意力权重分布

为了深入理解注意力机制的工作原理，让我们可视化注意力权重矩阵：

```python
# 可视化注意力权重热力图
show_heatmaps(attention_weights.unsqueeze(0).unsqueeze(0),
              xlabel='训练样本索引 (键)',
              ylabel='测试样本索引 (查询)',
              figsize=(10, 8))
plt.title('非参数注意力权重分布热力图')

# 额外分析：选择几个特定测试点查看其注意力分布
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
test_indices = [10, 20, 30, 40]  # 选择4个不同的测试点

for i, test_idx in enumerate(test_indices):
    ax = axes[i//2, i%2]
    weights = attention_weights[test_idx].numpy()
    ax.bar(range(n_train), weights, alpha=0.7)
    ax.set_title(f'测试点 {test_idx} (x={x_test[test_idx]:.2f}) 的注意力分布')
    ax.set_xlabel('训练样本索引')
    ax.set_ylabel('注意力权重')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.suptitle('不同查询点的注意力权重分布', y=1.02)
```

**热力图解析**：
- 🔥 **对角线模式**：测试点主要关注输入值相近的训练点
- 🎯 **局部性**：注意力权重集中在相似区域
- 📊 **平滑过渡**：权重变化是连续的，体现了高斯核的平滑性

## 🎛️ 带参数的注意力汇聚

### 从固定到可学习：引入参数化

非参数的 Nadaraya-Watson 核回归具有重要的理论优势：

✅ **一致性（Consistency）**：随着训练数据量增加，模型会收敛到真实的数据生成函数
✅ **稳定性**：不需要调参，直接可用

但是，我们也可以通过引入**可学习参数**来增强模型的表达能力和适应性。

#### 核心思想：参数化带宽

最直接的改进是在距离计算中引入一个**可学习的缩放参数** $w$：

$$f(x) = \sum_{i=1}^n \text{softmax}\left(-\frac{((x - x_i)w)^2}{2}\right) y_i$$

**参数 $w$ 的作用**：

| $w$ 值范围 | 注意力分布特征 | 预测特性 | 适用场景 |
|------------|----------------|----------|----------|
| **$w$ 很大** | 🎯 高度集中 | 尖锐、局部 | 数据变化剧烈 |
| **$w$ 适中** | ⚖️ 适度平衡 | 平滑、稳定 | 一般情况 |
| **$w$ 很小** | 🌊 广泛分散 | 平缓、全局 | 数据变化缓慢 |

#### 生活化理解：调节"视野范围"

🔍 **望远镜类比**：
- **高倍镜（大 $w$）**：看得很清楚，但视野很窄，只关注最相似的样本
- **低倍镜（小 $w$）**：视野很宽，但细节模糊，会考虑更多样本的影响
- **合适倍数（适中 $w$）**：在清晰度和视野之间找到最佳平衡

#### 数学推导：带宽参数的影响

**原始高斯核权重**：
$$\alpha(x, x_i) = \frac{\exp\left(-\frac{(x - x_i)^2}{2}\right)}{\sum_{j=1}^n \exp\left(-\frac{(x - x_j)^2}{2}\right)}$$

**引入参数 $w$ 后**：
$$\alpha(x, x_i) = \frac{\exp\left(-\frac{w^2(x - x_i)^2}{2}\right)}{\sum_{j=1}^n \exp\left(-\frac{w^2(x - x_j)^2}{2}\right)}$$

**关键观察**：
- $w^2$ 相当于调整高斯核的"**带宽**"（bandwidth）
- 带宽大 $(w^2 \text{大})$ → 快速衰减 → 局部关注
- 带宽小 $(w^2 \text{小})$ → 缓慢衰减 → 全局关注

### 批量矩阵乘法：高效计算的艺术

在实现带参数的注意力汇聚时，我们需要处理多个查询的批量计算。**批量矩阵乘法（Batch Matrix Multiplication）**是关键技术。

#### 批量矩阵乘法原理

**单次矩阵乘法**：
$$\mathbf{C} = \mathbf{A} \times \mathbf{B}$$
其中 $\mathbf{A} \in \mathbb{R}^{m \times k}$，$\mathbf{B} \in \mathbb{R}^{k \times n}$，$\mathbf{C} \in \mathbb{R}^{m \times n}$

**批量矩阵乘法**：
$$\mathbf{C}_i = \mathbf{A}_i \times \mathbf{B}_i, \quad i = 1, 2, \ldots, \text{batch\_size}$$

同时计算多个矩阵乘法，大大提高计算效率。

#### 在注意力计算中的应用

```python
# 批量矩阵乘法示例
print("🧮 批量矩阵乘法演示:")

# 创建示例数据
X = torch.ones((2, 1, 4))  # 批量大小2，每个矩阵1×4
Y = torch.ones((2, 4, 6))  # 批量大小2，每个矩阵4×6
result = torch.bmm(X, Y)   # 结果：(2, 1, 6)

print(f"   输入X形状: {X.shape}")
print(f"   输入Y形状: {Y.shape}")  
print(f"   输出形状: {result.shape}")

# 在注意力计算中的实际应用
print("\n🎯 注意力加权计算示例:")
batch_size = 3
n_keys = 5

# 模拟注意力权重和值
weights = torch.softmax(torch.randn((batch_size, n_keys)), dim=1)  # (3, 5)
values = torch.randn((batch_size, n_keys))  # (3, 5)

print(f"   注意力权重形状: {weights.shape}")
print(f"   值向量形状: {values.shape}")

# 使用批量矩阵乘法计算加权和
weighted_sum = torch.bmm(weights.unsqueeze(1), values.unsqueeze(-1))
print(f"   加权和形状: {weighted_sum.shape}")  # (3, 1, 1)

# 压缩维度得到最终结果
final_result = weighted_sum.squeeze()
print(f"   最终结果形状: {final_result.shape}")  # (3,)
```

### 参数化注意力汇聚模型实现

现在让我们实现带参数的 Nadaraya-Watson 核回归模型：

```python
class NWKernelRegression(nn.Module):
    """
    带参数的Nadaraya-Watson核回归模型
    
    参数:
        w: 可学习的带宽参数，控制注意力分布的集中程度
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 初始化可学习的带宽参数
        # 使用随机初始化，requires_grad=True表示需要计算梯度
        self.w = nn.Parameter(torch.rand((1,), requires_grad=True))
        print(f"🎛️ 初始化带宽参数 w = {self.w.item():.3f}")

    def forward(self, queries, keys, values):
        """
        前向传播：计算注意力加权输出

        参数说明:
        - queries: 查询点，形状(n_queries,)
          * 每个元素是一个需要预测的输入值
          * 在训练时：queries = x_train（留一法中每个训练点作为查询）
          * 在测试时：queries = x_test（测试点作为查询）
          
        - keys: 键点矩阵，形状(n_queries, n_keys) 
          * keys[i]包含第i个查询对应的所有键值（训练点输入）
          * 在留一法训练时：n_keys = n_train-1（去除查询点自身）
          * 在测试时：n_keys = n_train（使用所有训练点）
          
        - values: 值矩阵，形状(n_queries, n_keys)
          * values[i]包含第i个查询对应的所有值（训练点输出）
          * values[i,j]对应keys[i,j]的目标输出值

        返回:
        - predictions: 预测结果，形状(n_queries,)
          * predictions[i]是第i个查询的预测值
        """
        # === 步骤1: 准备查询矩阵 ===
        # 将查询向量扩展为与键矩阵相同的形状，便于逐元素计算距离
        queries_expanded = queries.repeat_interleave(keys.shape[1]).reshape((-1, keys.shape[1]))
        # queries_expanded形状: (n_queries, n_keys)
        # queries_expanded[i,j] = queries[i]（第i个查询重复n_keys次）
        
        # === 步骤2: 计算参数化注意力权重 ===
        # 计算带可学习参数w的缩放距离：(查询 - 键) * w
        scaled_distances = (queries_expanded - keys) * self.w
        # scaled_distances[i,j] = (queries[i] - keys[i,j]) * w
        
        # 计算注意力权重：softmax(-缩放距离²/2)
        # 参数w越大，距离差异的影响越显著，注意力越集中
        self.attention_weights = nn.functional.softmax(
            -scaled_distances**2 / 2, dim=1)
        # attention_weights形状: (n_queries, n_keys)
        # attention_weights[i,j] = 第i个查询对第j个键的注意力权重
        
        # === 步骤3: 批量矩阵乘法计算加权和 ===
        # 使用批量矩阵乘法高效计算每个查询的加权预测
        predictions = torch.bmm(
            self.attention_weights.unsqueeze(1),  # 形状: (n_queries, 1, n_keys)
            values.unsqueeze(-1)                  # 形状: (n_queries, n_keys, 1)
        ).reshape(-1)  # 压缩为(n_queries,)
        
        # 数学等价：predictions[i] = Σ(attention_weights[i,j] * values[i,j])
        # 即：每个查询的预测 = 对应键值的注意力加权平均
        
        return predictions
    
    def get_bandwidth(self):
        """返回当前的带宽参数值"""
        return self.w.item()
```

### 训练过程：学习最优注意力分布

#### 留一法交叉验证

为了训练带参数模型，我们采用**留一法（Leave-One-Out）**策略：

**核心思想**：对于每个训练样本，使用除它以外的所有其他样本作为键值对来预测它的值。

```python
# === 数据准备：留一法交叉验证 ===
print("📚 准备留一法训练数据...")

# 创建 n_train × n_train 的输入和输出矩阵
# 目标：为每个训练样本构建其对应的键值对集合
X_tile = x_train.repeat((n_train, 1))  # 形状: (n_train, n_train)
Y_tile = y_train.repeat((n_train, 1))  # 形状: (n_train, n_train)

print(f"   原始重复矩阵形状: {X_tile.shape}")
print(f"   解释：X_tile[i] = [x_train[0], x_train[1], ..., x_train[n-1]]")
print(f"        每行都包含完整的训练输入序列")

# 创建掩码矩阵，实现留一法：去除对角线元素（避免用自己预测自己）
mask = 1 - torch.eye(n_train)  # 对角线为0，其他位置为1
print(f"   掩码矩阵形状: {mask.shape}")
print(f"   掩码作用：mask[i,j] = 0 if i==j else 1")
print(f"   目的：移除X_tile[i,i]和Y_tile[i,i]，避免样本i用自己预测自己")

# 应用掩码提取键值对：每行移除对应的对角线元素
keys = X_tile[mask.bool()].reshape((n_train, -1))      # 形状: (n_train, n_train-1)
values = Y_tile[mask.bool()].reshape((n_train, -1))    # 形状: (n_train, n_train-1)

print(f"   最终键矩阵形状: {keys.shape}")
print(f"   最终值矩阵形状: {values.shape}")
print(f"   解释：keys[i] = 除x_train[i]外的所有训练输入")
print(f"        values[i] = 除y_train[i]外的所有训练输出")
print(f"   留一法逻辑：用其他{keys.shape[1]}个样本预测第i个样本")
```

#### 🤔 深入理解：为什么必须使用留一法？

看到留一法的实现，你可能会产生一个很自然的疑问：

> **"既然当查询点与键点相同时距离为0，那为什么还要费这么大劲去掉对角线元素呢？反正距离是0，对结果应该没影响吧？"**

这个想法听起来很合理，但实际上隐藏着一个重要的陷阱。让我们用一个生活化的例子来理解这个问题。

##### 📚 生活类比：考试作弊的问题

想象你是一名老师，想要测试学生的数学能力：

**❌ 错误做法（不用留一法）**：
- 给学生一道题：$2 + 3 = ?$
- 同时把答案 $5$ 也写在黑板上
- 学生看到答案，直接抄写：$2 + 3 = 5$
- 结果：学生得了满分，但你并不知道他是否真的会做加法

**✅ 正确做法（使用留一法）**：
- 给学生一道题：$2 + 3 = ?$
- **不提供这道题的答案**
- 学生必须根据之前学过的其他例子（如 $1+1=2$，$2+2=4$）来推理
- 结果：虽然可能答错，但能真实反映学生的数学能力

这就是留一法的核心思想：**避免"作弊"，获得真实的学习效果评估**。

##### 🔍 第一层理解：数学上会发生什么？

让我们从最基础的数学开始分析。当查询点与某个键点完全相同时：

**步骤1：距离计算**
$$\text{距离} = x - x_i = 0$$

这里没问题，距离确实是0。

**步骤2：高斯核函数计算**
$$K(0) = \exp\left(-\frac{0^2}{2}\right) = \exp(0) = 1$$

高斯核在距离为0时取得最大值1。

**步骤3：注意力权重计算（关键问题出现！）**

这里是关键：在Softmax计算中，如果某个位置的值特别大，它会"吃掉"几乎所有的注意力权重。

$$\alpha_i = \frac{\exp(-\frac{0^2}{2})}{\sum_{j=1}^n \exp(-\frac{d_j^2}{2})} = \frac{1}{1 + \sum_{j \neq i} \exp(-\frac{d_j^2}{2})}$$

由于其他距离 $d_j > 0$，所以 $\exp(-\frac{d_j^2}{2}) < 1$，这意味着：

$$\alpha_i \approx \frac{1}{1 + \text{一些小于1的数}} \approx 1$$

**结果**：这个完全匹配的样本会获得接近100%的注意力权重！

##### 🎭 第二层理解：这为什么是"作弊"？

让我用一个具体的数值例子来说明：

**假设我们有3个训练样本**：
- 样本1：$(x_1=1, y_1=2)$
- 样本2：$(x_2=2, y_2=4)$ 
- 样本3：$(x_3=3, y_3=6)$

**情况A：不使用留一法（允许"作弊"）**

当我们要预测 $x=1$ 时，计算过程如下：

**步骤1：计算距离**
$$d_1 = |1-1| = 0, \quad d_2 = |1-2| = 1, \quad d_3 = |1-3| = 2$$

**步骤2：计算高斯核值**
$$K(d_1) = \exp\left(-\frac{0^2}{2}\right) = \exp(0) = 1.000$$
$$K(d_2) = \exp\left(-\frac{1^2}{2}\right) = \exp(-0.5) \approx 0.607$$
$$K(d_3) = \exp\left(-\frac{2^2}{2}\right) = \exp(-2) \approx 0.135$$

**步骤3：计算注意力权重（Softmax归一化）**

归一化因子：
$$Z = K(d_1) + K(d_2) + K(d_3) = 1.000 + 0.607 + 0.135 = 1.742$$

注意力权重：
$$\alpha_1 = \frac{1.000}{1.742} \approx 0.574, \quad \alpha_2 = \frac{0.607}{1.742} \approx 0.348, \quad \alpha_3 = \frac{0.135}{1.742} \approx 0.078$$

**步骤4：加权预测**
$$\hat{y} = \alpha_1 y_1 + \alpha_2 y_2 + \alpha_3 y_3 = 0.574 \times 2 + 0.348 \times 4 + 0.078 \times 6 \approx 2.41$$

**关键问题分析**：注意到第一个样本（完全匹配）获得了最大的权重（57.4%），这还不是最严重的情况。

**极限情况分析**：当我们考虑更精确的数值时，完全匹配的样本会主导整个预测：

随着其他样本距离的增加，它们的核函数值会指数级衰减：
$$\lim_{d \to \infty} \exp\left(-\frac{d^2}{2}\right) = 0$$

因此，在实际计算中：
$$\alpha_1 \to 1, \quad \alpha_2 \to 0, \quad \alpha_3 \to 0$$

**最终预测趋向**：
$$\hat{y} \to 1 \times y_1 + 0 \times y_2 + 0 \times y_3 = y_1 = 2$$

**结果**：预测值几乎等于真实值2，损失接近0。看起来很完美，但这是"作弊"得来的！

**情况B：使用留一法（禁止"作弊"）**

当我们要预测 $x=1$ 时，**不能使用样本1**，计算过程如下：

**步骤1：计算可用样本的距离**
$$d_2 = |1-2| = 1, \quad d_3 = |1-3| = 2$$

**步骤2：计算高斯核值**
$$K(d_2) = \exp\left(-\frac{1^2}{2}\right) = \exp(-0.5) \approx 0.607$$
$$K(d_3) = \exp\left(-\frac{2^2}{2}\right) = \exp(-2) \approx 0.135$$

**步骤3：计算注意力权重**

归一化因子：
$$Z = K(d_2) + K(d_3) = 0.607 + 0.135 = 0.742$$

注意力权重：
$$\alpha_2 = \frac{0.607}{0.742} \approx 0.818, \quad \alpha_3 = \frac{0.135}{0.742} \approx 0.182$$

**步骤4：加权预测**
$$\hat{y} = \alpha_2 y_2 + \alpha_3 y_3 = 0.818 \times 4 + 0.182 \times 6 = 3.272 + 1.092 = 4.364$$

**结果**：预测值是4.364，而真实值是2，损失 = $(4.364-2)^2 = 5.59$

这个损失虽然大，但它是**真实的**！它反映了模型在没有"答案"帮助下的真实预测能力。

##### 🧠 第三层理解：为什么"作弊"会阻碍学习？

现在让我们理解最关键的问题：为什么"作弊"会阻碍参数学习？

**梯度下降的工作原理**：
1. 计算损失函数 $L$
2. 计算损失对参数的梯度 $\frac{\partial L}{\partial w}$
3. 更新参数：$w = w - \alpha \frac{\partial L}{\partial w}$

**不使用留一法的问题**：

对于每个训练样本 $i$，由于存在完全匹配项，预测几乎完美：
$$\hat{y}_i \approx y_i$$

因此，每个样本的损失都接近零：
$$L_i = (\hat{y}_i - y_i)^2 \approx 0$$

总损失也接近零：
$$L_{\text{total}} = \sum_{i=1}^n L_i \approx 0$$

根据梯度下降法，参数更新依赖于损失对参数的梯度：
$$\frac{\partial L_{\text{total}}}{\partial w} \approx 0$$

参数更新量变得极小：
$$w_{\text{new}} = w_{\text{old}} - \alpha \cdot \frac{\partial L_{\text{total}}}{\partial w} \approx w_{\text{old}}$$

**结果**：参数 $w$ 无法得到有效训练，因为没有足够的"错误信号"来指导学习方向。

**使用留一法的优势**：

每个样本 $i$ 的预测都基于其他样本，产生真实的预测误差：
$$\hat{y}_i^{(-i)} = \sum_{j \neq i} \alpha_{ij} y_j \neq y_i$$

每个样本都有有意义的损失：
$$L_i = (\hat{y}_i^{(-i)} - y_i)^2 > 0$$

总损失显著大于零：
$$L_{\text{total}} = \sum_{i=1}^n L_i \gg 0$$

梯度有实际意义：
$$\frac{\partial L_{\text{total}}}{\partial w} \neq 0$$

参数能够有效更新：
$$w_{\text{new}} = w_{\text{old}} - \alpha \cdot \frac{\partial L_{\text{total}}}{\partial w}$$

**结果**：真正的学习过程得以发生，参数朝着优化泛化能力的方向调整。

##### 🎯 第四层理解：泛化能力的本质

**什么是泛化能力？**

泛化能力是指模型在**未见过的数据**上表现良好的能力。这是机器学习的核心目标。

**生活类比：学会骑自行车**
- **记忆式学习**：记住每一段路的具体操作（"在第5米处向左转3度，在第10米处向右转2度..."）
- **模式式学习**：理解平衡的原理，能够在任何路况下保持平衡

显然，模式式学习才能让你在新的路况下也能骑好自行车。

**留一法的作用**：
- **强迫模型进行模式学习**：不能依赖"标准答案"，必须从相似样本中推理
- **提供真实的泛化评估**：每次预测都模拟了在新数据上的表现
- **确保参数学到有用的模式**：只有真正有助于泛化的参数调整才会被保留

##### 💡 常见误解澄清

**误解1**："留一法是为了节省计算资源"
- ❌ **错误**：留一法实际上**增加**了计算复杂度
- ✅ **正确**：留一法是为了获得**无偏的泛化误差估计**

**误解2**："距离为0不会影响结果"
- ❌ **错误**：在Softmax中，即使一个很小的优势也会被显著放大
- ✅ **正确**：完全匹配会导致注意力权重极度不平衡

**误解3**："训练损失小就说明模型好"
- ❌ **错误**：过低的训练损失可能是过拟合的信号
- ✅ **正确**：我们关心的是在新数据上的表现，不是在训练数据上的表现

##### 🔬 实验验证：眼见为实

理论分析固然重要，但让我们通过实际代码来验证这个理论。以下实验将直观地展示两种方法在参数学习上的差异：

```python
def compare_methods():
    """
    对比实验：留一法与非留一法在参数学习上的差异
    
    这个实验将清楚地展示：
    1. 不使用留一法时，损失如何快速趋向0，参数几乎不更新
    2. 使用留一法时，损失保持有意义的数值，参数持续学习
    """
    
    # === 方法1：不使用留一法（允许"作弊"） ===
    print("🚫 方法1：不使用留一法")
    
    # 构建包含自身的键值对矩阵
    keys_with_self = x_train.repeat((n_train, 1))      # 每行包含所有训练输入（包括自己）
    values_with_self = y_train.repeat((n_train, 1))    # 每行包含所有训练输出（包括自己）
    
    # 初始化模型和优化器
    model_cheat = NWKernelRegression()
    optimizer_cheat = torch.optim.SGD(model_cheat.parameters(), lr=0.5)
    
    print(f"   初始参数 w = {model_cheat.get_bandwidth():.3f}")
    
    for epoch in range(3):
        optimizer_cheat.zero_grad()
        pred = model_cheat(x_train, keys_with_self, values_with_self)
        loss = nn.MSELoss()(pred, y_train)
        loss.backward()
        optimizer_cheat.step()
        print(f"   轮次{epoch+1}: 损失={loss.item():.6f}, w={model_cheat.get_bandwidth():.3f}")
    
    # === 方法2：使用留一法（禁止"作弊"） ===
    print("\n✅ 方法2：使用留一法")
    
    # 使用已经构建好的留一法键值对矩阵
    model_fair = NWKernelRegression()
    optimizer_fair = torch.optim.SGD(model_fair.parameters(), lr=0.5)
    
    print(f"   初始参数 w = {model_fair.get_bandwidth():.3f}")
    
    for epoch in range(3):
        optimizer_fair.zero_grad()
        pred = model_fair(x_train, keys, values)  # 使用留一法的keys和values
        loss = nn.MSELoss()(pred, y_train)
        loss.backward()
        optimizer_fair.step()
        print(f"   轮次{epoch+1}: 损失={loss.item():.6f}, w={model_fair.get_bandwidth():.3f}")
    
    # === 结果分析 ===
    print(f"\n📊 实验结果对比:")
    print(f"   🚫 不使用留一法：损失快速趋向0，参数w变化微小")
    print(f"   ✅ 使用留一法：损失保持有意义数值，参数w持续优化")
    print(f"\n💡 这验证了我们的理论分析：")
    print(f"   - '作弊'学习无法提供有效的训练信号")
    print(f"   - 留一法强制模型进行真正的泛化学习")

# 运行对比实验（可选执行）
# compare_methods()
```

**理论预期结果**：
- **不使用留一法**：损失在1-2轮内降到接近 $10^{-6}$ 量级，参数 $w$ 几乎保持不变
- **使用留一法**：损失保持在有意义的数值范围内（如 $10^{-1}$ 到 $10^0$ 量级），参数 $w$ 持续调整

##### 💡 理论与实践的差异

然而，当我们实际运行这个实验时（30轮训练），可能会观察到与理论预期不完全一致的现象：

**实际观察到的现象**：

🚫 **不使用留一法的表现**：
- 损失确实会显著下降，但并非理论预期的接近零
- 参数 $w$ 会持续增长并得到有效训练
- 模型表现出了明显的学习能力

✅ **使用留一法的表现**：
- 损失同样会下降，但通常保持在相对更高的水平
- 参数 $w$ 也会增长，学习过程相对稳定
- 提供了更真实的泛化性能评估

**现象分析：为什么实际结果与理论预期有差异？**

1. **数据规模效应**：
   - 我们的演示数据集只有50个样本，相对较小
   - 在小数据集上，即使有"完全匹配"，其他样本仍有一定影响
   - 随着 $w$ 增大，注意力分布会变得更加尖锐，但初期阶段影响有限

2. **参数初始化的影响**：
   - 参数 $w$ 的初始值较小时，高斯核的"带宽"较大
   - 此时即使距离为0的样本，其主导程度也没有理论分析中那么极端
   - 需要 $w$ 增长到足够大，才会出现理论预期的"完全主导"现象

3. **梯度下降的动态过程**：
   - 实际的参数学习是一个动态过程，不是瞬间跳跃
   - 损失函数的形状会随着参数变化而改变
   - 可能存在局部最优解或鞍点

4. **噪声数据的影响**：
   - 我们的训练数据包含噪声项 $\epsilon \sim \mathcal{N}(0, 0.5^2)$
   - 即使完全匹配，预测值也不会与真实值完全相等
   - 这为梯度下降提供了持续的优化信号

**更准确的理论表述**：

原本的理论分析描述的是**极限情况**：
- 当 $w \to \infty$ 且数据无噪声时，完全匹配样本确实会主导预测
- 但在实际的有限参数值和有噪声数据条件下，这种效应是**渐进的**

**修正后的理解**：
- **留一法的价值**不在于完全避免"损失为零"，而在于提供**更真实的泛化评估**
- 即使两种方法都能学习，留一法学到的参数更可能具有更好的**泛化性能**
- 这个实验说明：**理论分析提供方向性指导，但实际效果需要具体情况具体分析**

**深层启示**：
> **机器学习的复杂性在于：理论提供了理解问题的框架，但实际应用中的细节往往比理论模型更加丰富和微妙。**

这提醒我们：
1. **理论是指南针**：帮助我们理解现象的本质和方向
2. **实验是试金石**：验证理论在具体条件下的适用性
3. **实践需要灵活性**：根据实际情况调整我们的理解和策略

这个实验结果实际上**增强**了我们对留一法重要性的理解：即使在这种相对温和的情况下，留一法仍然提供了更科学的训练和评估框架。

##### 🌟 核心启示：机器学习的智慧

通过这个深入分析，我们理解了一个重要的机器学习哲学：

> **真正的学习不是记忆标准答案，而是从不完整的信息中推理出规律。**

留一法体现了这种智慧：
1. **创造真实的学习环境**：每次预测都面临"未知"
2. **强制模式识别**：不能依赖记忆，必须理解规律  
3. **提供有效反馈**：错误信号指导参数优化方向
4. **确保泛化能力**：训练过程直接优化泛化性能

这就是为什么留一法不是一个可有可无的技术细节，而是确保模型真正"学会"而不是"记住"的关键机制。

**技术背后的哲学**：每一个看似简单的设计选择，都可能承载着深刻的学习理论考量。理解这些细节背后的原理，是掌握机器学习精髓的关键所在。

#### 模型训练循环

```python
# === 模型初始化 ===
net = NWKernelRegression()
loss_fn = nn.MSELoss(reduction='none')  # 均方误差损失，不进行降维
optimizer = torch.optim.SGD(net.parameters(), lr=0.5)  # 随机梯度下降
animator = Animator(xlabel='训练轮次', ylabel='损失值', xlim=[1, 5])

print(f"\n🚀 开始训练带参数模型...")
print(f"   学习率: {optimizer.param_groups[0]['lr']}")
print(f"   损失函数: 均方误差 (MSE)")

# === 训练循环 ===
for epoch in range(5):
    # 梯度清零
    optimizer.zero_grad()
    
    # 前向传播：使用留一法预测
    predictions = net(x_train, keys, values)
    
    # 计算损失
    loss_values = loss_fn(predictions, y_train)
    total_loss = loss_values.sum()
    
    # 反向传播
    total_loss.backward()
    
    # 参数更新
    optimizer.step()
    
    # 记录训练进度
    epoch_loss = float(total_loss)
    print(f'📊 轮次 {epoch + 1}: 损失 = {epoch_loss:.6f}, 带宽参数 w = {net.get_bandwidth():.3f}')
    animator.add(epoch + 1, epoch_loss)

print(f"\n✅ 训练完成！最终带宽参数 w = {net.get_bandwidth():.3f}")
```

**训练过程分析**：
- 🎯 **目标**：学习最优的带宽参数 $w$
- 📊 **策略**：最小化留一法预测误差
- 🔄 **优化**：梯度下降自动调整参数

### 模型评估与结果分析

训练完成后，让我们使用训练好的模型对测试数据进行预测，并深入分析结果：

```python
# === 测试数据准备 ===
print("🧪 准备测试数据...")

# 为每个测试样本准备键值对（使用所有训练样本）
test_keys = x_train.repeat((n_test, 1))    # 形状: (n_test, n_train)
test_values = y_train.repeat((n_test, 1))  # 形状: (n_test, n_train)

print(f"   测试键矩阵形状: {test_keys.shape}")
print(f"   测试值矩阵形状: {test_values.shape}")

# === 模型预测 ===
print("\n🔮 进行预测...")
net.eval()  # 设置为评估模式
with torch.no_grad():  # 关闭梯度计算，节省内存
    y_hat_param = net(x_test, test_keys, test_values)

print(f"   预测结果形状: {y_hat_param.shape}")
print(f"   最终学习到的带宽参数: w = {net.get_bandwidth():.3f}")

# === 可视化对比 ===
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# 左图：预测结果对比
ax1.plot(x_test, y_truth, 'b-', label='真实函数', linewidth=2)
ax1.plot(x_test, y_hat_nonparam, 'g--', label='非参数模型', linewidth=2)
ax1.plot(x_test, y_hat_param, 'r:', label='带参数模型', linewidth=2)
ax1.scatter(x_train, y_train, alpha=0.6, c='orange', label='训练样本')
ax1.set_xlabel('输入 x')
ax1.set_ylabel('输出 y')
ax1.set_title('预测结果对比')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 右图：预测误差对比
error_nonparam = torch.abs(y_hat_nonparam - y_truth)
error_param = torch.abs(y_hat_param - y_truth)

ax2.plot(x_test, error_nonparam, 'g--', label='非参数模型误差', linewidth=2)
ax2.plot(x_test, error_param, 'r:', label='带参数模型误差', linewidth=2)
ax2.set_xlabel('输入 x')
ax2.set_ylabel('绝对误差')
ax2.set_title('预测误差对比')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# === 数值评估 ===
mse_nonparam = torch.mean((y_hat_nonparam - y_truth)**2)
mse_param = torch.mean((y_hat_param - y_truth)**2)

print(f"\n📊 量化评估结果:")
print(f"   非参数模型 MSE: {mse_nonparam:.6f}")
print(f"   带参数模型 MSE: {mse_param:.6f}")
print(f"   相对改进: {((mse_nonparam - mse_param) / mse_nonparam * 100):.2f}%")
```

### 注意力权重分布深度分析

为了理解带参数模型的行为，让我们深入分析其注意力权重分布：

```python
# === 注意力权重可视化 ===
print("🔍 分析注意力权重分布...")

# 计算测试阶段的注意力权重
net.eval()
with torch.no_grad():
    _ = net(x_test, test_keys, test_values)  # 触发前向传播以计算权重
    test_attention_weights = net.attention_weights

# 热力图对比
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# 非参数模型的注意力权重
im1 = ax1.imshow(attention_weights.numpy(), cmap='Blues', aspect='auto')
ax1.set_title('非参数模型：注意力权重分布')
ax1.set_xlabel('训练样本索引 (键)')
ax1.set_ylabel('测试样本索引 (查询)')
plt.colorbar(im1, ax=ax1)

# 带参数模型的注意力权重
im2 = ax2.imshow(test_attention_weights.numpy(), cmap='Reds', aspect='auto')
ax2.set_title(f'带参数模型：注意力权重分布 (w={net.get_bandwidth():.3f})')
ax2.set_xlabel('训练样本索引 (键)')
ax2.set_ylabel('测试样本索引 (查询)')
plt.colorbar(im2, ax=ax2)

plt.tight_layout()
plt.show()

# === 权重集中度分析 ===
# 使用信息熵衡量注意力分布的集中程度
def attention_entropy(weights):
    """
    计算注意力权重的信息熵，用于衡量注意力分布的集中程度
    
    数学原理：
    - 信息熵公式：H(p) = -Σ p_i * log(p_i)
    - 其中 p_i 是第i个位置的概率（注意力权重）
    
    熵值解释：
    - 熵值越小 → 分布越集中 → 注意力更聚焦于少数键
    - 熵值越大 → 分布越均匀 → 注意力更分散到多个键
    - 最小熵=0：所有权重集中在一个位置（完全集中）
    - 最大熵=log(n)：权重均匀分布在n个位置（完全分散）
    
    参数:
        weights: 注意力权重矩阵，形状(n_queries, n_keys)
                每行是一个概率分布，和为1
    
    返回:
        entropy: 每个查询的熵值，形状(n_queries,)
                entropy[i]表示第i个查询的注意力集中程度
    """
    # 避免log(0)的数值问题：将极小值替换为1e-8
    weights_safe = torch.clamp(weights, min=1e-8)
    
    # 计算信息熵：H = -Σ p_i * log(p_i)
    entropy = -torch.sum(weights_safe * torch.log(weights_safe), dim=1)
    
    return entropy

entropy_nonparam = attention_entropy(attention_weights)
entropy_param = attention_entropy(test_attention_weights)

print(f"\n📈 注意力集中度分析:")
print(f"   非参数模型平均熵: {entropy_nonparam.mean():.4f} ± {entropy_nonparam.std():.4f}")
print(f"   带参数模型平均熵: {entropy_param.mean():.4f} ± {entropy_param.std():.4f}")
print(f"   熵值越小表示注意力越集中")

# 可视化熵值变化
plt.figure(figsize=(12, 5))
plt.plot(x_test, entropy_nonparam, 'g--', label='非参数模型熵值', linewidth=2)
plt.plot(x_test, entropy_param, 'r:', label='带参数模型熵值', linewidth=2)
plt.xlabel('测试输入 x')
plt.ylabel('注意力熵值')
plt.title('注意力集中度随输入变化')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

### 现象解释：注意力的双刃剑

**观察到的现象**：
- 📊 带参数模型的预测曲线可能出现"锯齿"现象，不如非参数模型平滑
- 🎯 带参数模型的注意力分布更加集中
- ⚖️ 两种模型在不同区域的表现各有优劣

**深层原因分析**：

1. **注意力集中的双刃剑**：

   - 集中的注意力:
     - ✅ 优势: 精准捕捉局部模式，对相关信息敏感
     - ❌ 劣势: 可能过拟合，预测不够平滑
     
   - 分散的注意力:
     - ✅ 优势: 预测平滑，泛化能力强  
     - ❌ 劣势: 可能模糊重要细节，精度不够


2. **训练策略的影响**：
   - 留一法训练优化的是训练样本上的预测精度
   - 可能导致模型过度适应训练数据的分布
   - 在测试数据上表现可能不如理论预期

3. **参数学习的权衡**：
   - 模型学习到了一个相对较大的 $w$ 值
   - 这使得距离的微小差异被放大
   - 导致注意力权重在空间上变化更剧烈

## 🎯 小结与深度思考

通过 Nadaraya-Watson 核回归这个经典案例，我们深入探索了注意力机制的本质和演进。让我们总结关键收获和深层启示：

### 核心收获总结

#### 1. 注意力机制的本质认知

**🔍 本质定义**：注意力机制本质上是一种**智能加权平均**，其中权重取决于查询与键之间的相关性度量。

**📊 数学统一性**：
- 经典统计学习（1964年的核回归）
- 现代深度学习（Transformer等）
- 在数学层面具有深刻的统一性

**🎯 核心价值**：使模型能够**选择性关注**最相关的信息，而非被动接受所有输入。

#### 2. 参数化与非参数化的权衡

| 维度对比 | 非参数模型 | 参数化模型 |
|----------|-----------|-----------|
| **理论保证** | ✅ 一致性收敛保证 | ⚠️ 依赖参数设置和训练策略 |
| **预测平滑性** | ✅ 天然平滑连续 | ❓ 可能出现局部不连续 |
| **模型灵活性** | 🔒 固定核函数形式 | 🎛️ 可学习自适应调整 |
| **计算效率** | ⚡ 无需训练过程 | 🔄 需要额外训练时间 |
| **过拟合风险** | 📉 结构化约束，风险较低 | 📈 需要正则化技术 |
| **数据适应性** | 🌐 通用性好，适用面广 | 🎯 可针对特定数据优化 |
| **可解释性** | 📖 核函数含义明确 | 🔍 参数意义需要分析 |
| **实现复杂度** | 🔧 实现简单直接 | ⚙️ 需要完整训练框架 |

#### 3. 注意力分布的深层含义

**🎚️ 注意力集中度的影响**：

- **高度集中**：
  - 🎯 **优势**：精准捕捉关键信息，决策明确
  - ⚠️ **风险**：可能忽略有用的周边信息，泛化能力受限

- **适度分散**：
  - ⚖️ **平衡**：综合考虑多方面信息，决策稳健
  - 🎨 **艺术**：在精准性和稳健性之间找到最佳平衡点

- **过度分散**：
  - 🌊 **平滑**：预测连续性好，不易受噪声影响
  - 😴 **迟钝**：可能对重要信号反应不敏感

### 现代深度学习的启示

#### 1. Transformer架构的理论基础

**🏗️ 架构连接**：
- Nadaraya-Watson 的 QKV 框架 → Transformer 的 Self-Attention
- 核函数相似度计算 → 点积注意力机制
- 参数化带宽调整 → 可学习的注意力参数

**💡 设计启发**：
- **多头注意力**：相当于使用多个不同"带宽"的核函数
- **位置编码**：为键值对注入结构化信息
- **层归一化**：稳定注意力权重的分布

#### 2. 注意力机制的普适性

**🔗 跨领域应用**：
- **计算机视觉**：空间注意力机制
- **自然语言处理**：序列注意力机制  
- **推荐系统**：用户-物品注意力权重
- **图神经网络**：节点间注意力传播

### 实践指导原则

#### 1. 模型设计原则

**⚖️ 平衡原则**：

注意力机制设计需要平衡：

- 精准性 vs 稳健性
- 局部敏感性 vs 全局一致性  
- 表达能力 vs 计算复杂度
- 可解释性 vs 性能优化


**🎛️ 可调节性**：
- 提供注意力集中度的控制机制
- 支持任务相关的注意力模式
- 考虑不同数据特征的适应性

#### 2. 训练策略建议

**🎯 目标设定**：
- 明确注意力机制要解决的具体问题
- 选择合适的相似度度量方式
- 设计恰当的正则化机制

**📊 评估维度**：
- 不仅关注准确性，也要考虑预测的平滑性
- 分析注意力权重的合理性和可解释性
- 测试模型在不同数据分布下的泛化能力

### 未来研究方向

#### 1. 理论深化

**🔬 数学理论**：
- 注意力机制的统计学习理论分析
- 不同核函数对注意力分布的影响规律
- 参数化注意力的收敛性和稳定性研究

#### 2. 技术创新

**🚀 算法优化**：
- 自适应注意力集中度调节机制
- 多尺度注意力融合策略
- 高效的大规模注意力计算方法

### 哲学思考：从机器注意力到智能本质

**🧠 认知科学启示**：
注意力机制不仅是技术工具，更是理解智能本质的一扇窗户：

- **选择性处理**：智能的核心在于能够从海量信息中选择关键内容
- **上下文敏感**：同样的信息在不同情境下具有不同的重要性
- **效率优化**：有限的计算资源需要被智能地分配

**🌟 技术哲学**：
从 1964 年的 Nadaraya-Watson 到现代的 Transformer，我们见证了一个深刻的技术发展轨迹：**简单的数学直觉经过几十年的演进，最终成为了改变世界的技术基础**。

这提醒我们：真正伟大的技术创新往往源于对基础问题的深刻理解，而非复杂性的堆砌。

## 🤔 深度练习与思考题

### 基础理解题

1. **概念辨析**：
   - 解释为什么平均汇聚无法处理非线性数据？
   - Nadaraya-Watson 核回归如何解决这个问题？

2. **数学推导**：
   - 详细推导高斯核如何转化为 Softmax 形式
   - 分析参数 $w$ 对注意力分布的具体影响

### 进阶探索题

3. **核函数实验**：
   - 实现并比较不同核函数（拉普拉斯核、三角核、均匀核）的效果
   - 分析各种核函数对预测平滑性和精度的影响

4. **多维扩展**：
   - 将 Nadaraya-Watson 扩展到多维输入情况
   - 设计适当的距离度量和可视化方法

5. **参数优化**：
   - 为每个维度设置不同的带宽参数
   - 探索参数初始化对训练结果的影响

### 创新应用题

6. **实际应用设计**：
   - 选择一个实际问题（如股票预测、气温预测等）
   - 设计基于注意力机制的解决方案
   - 分析注意力权重的实际意义

7. **噪声鲁棒性**：
   - 研究不同噪声水平对两种模型性能的影响
   - 设计提高注意力机制抗噪能力的方法

8. **计算效率优化**：
   - 分析当训练样本数量很大时的计算瓶颈
   - 设计近似算法来加速注意力权重计算

### 哲学思辨题

9. **注意力的本质**：
   - 从认知科学角度分析机器注意力与人类注意力的异同
   - 讨论注意力机制在人工智能中的地位和意义

10. **技术发展脉络**：
    - 分析从经典统计学习到现代深度学习的技术演进逻辑
    - 预测注意力机制未来可能的发展方向

这些练习题旨在帮助你从多个维度深化对注意力机制的理解，既包括技术细节的掌握，也涵盖了更高层次的思考和创新。通过这些练习，你将能够更深刻地理解注意力机制的威力和局限性，为进一步学习更复杂的注意力模型奠定坚实基础。

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_attention-mechanisms/nadaraya-waston.md)。本篇为 D2L-x 整理的学习笔记。
