# 图像分类数据集：Fashion-MNIST

## 🎯 学习目标

通过本章学习，你将掌握：

- 理解图像分类任务的基本概念
- 掌握 Fashion-MNIST 数据集的特点和使用方法
- 学会高效的数据加载和预处理技术
- 了解深度学习中批量处理的重要性

---

## 📚 引言：从人类视觉到机器视觉

### 什么是图像分类？

想象一下，当你走进一家服装店时，你的大脑会自动识别和分类看到的物品：这是一件 T 恤，那是一条裤子，那边是一双运动鞋。这个看似简单的过程，实际上是人类视觉系统经过数百万年进化形成的复杂能力。

**图像分类**就是让计算机模仿这种能力——给定一张图像，算法需要判断图像中的物体属于哪个预定义的类别。这是计算机视觉领域的基础任务，就像学习语言时先要学会识别字母一样。

### 为什么选择 Fashion-MNIST？

在机器学习的世界里，**MNIST 数据集**（包含手写数字 0-9 的图像）曾经是图像分类的"Hello World"——每个初学者都会从它开始。但是，就像学会了加减法的学生需要挑战更复杂的数学题一样，现代机器学习算法已经能够在 MNIST 上获得接近完美的准确率（99%以上），使其变得过于简单。

因此，我们选择**Fashion-MNIST 数据集**作为新的起点。它具有以下优势：

- **🎯 适中的难度**：比 MNIST 更具挑战性，但不会过于复杂
- **🌍 实际应用价值**：服装分类在电商、时尚等领域有广泛应用
- **📊 标准化格式**：与 MNIST 具有相同的数据格式，便于算法迁移
- **🔄 可比较性**：研究者可以公平比较不同算法的性能

---

## 🛠️ 环境准备与数据导入

### 项目环境配置

首先，我们需要配置 Python 环境，确保能够访问项目中的工具函数。

```python
import sys
import os

# 将项目根目录添加到Python路径中
# 这样我们就可以导入项目中定义的自定义模块
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# 导入项目根目录下的linear_networks模块
# 该模块包含了我们需要的工具类和函数：
# - Timer类：用于测量代码执行时间
# - use_svg_display函数：设置图像显示格式
# - set_figsize函数：设置图像大小
# - plot函数：绘制图表
from x.linear_networks.linear_networks import *
```

**💡 代码解析：**

- `os.path.abspath()`：获取绝对路径，确保路径的准确性
- `sys.path.append()`：动态添加模块搜索路径，类似于告诉 Python"去这个文件夹里找模块"
- 导入自定义模块让我们可以复用已经编写好的工具函数

---

## 📥 数据集下载与加载

### 自动下载数据集

深度学习框架为我们提供了便捷的数据集下载功能，就像在应用商店一键下载应用一样简单。

```python
# 数据预处理：将图像转换为张量格式
# ToTensor()会自动完成以下转换：
# 1. 将PIL图像或numpy数组转换为PyTorch张量
# 2. 将像素值从[0,255]范围缩放到[0,1]范围
# 3. 调整维度顺序从HWC（高度×宽度×通道）到CHW（通道×高度×宽度）
trans = transforms.ToTensor()

# 下载并加载训练数据集
# root="../data": 指定数据存储目录
# train=True: 获取训练集（用于模型学习）
# transform=trans: 应用上面定义的数据转换
# download=True: 如果数据不存在则自动下载
mnist_train = torchvision.datasets.FashionMNIST(
    root="../data", train=True, transform=trans, download=True)

# 下载并加载测试数据集
# train=False: 获取测试集（用于模型评估）
mnist_test = torchvision.datasets.FashionMNIST(
    root="../data", train=False, transform=trans, download=True)
```

**🔍 深入理解数据转换：**

`ToTensor()`转换的重要性：

1. **数据类型统一**：将不同格式的图像数据统一为张量格式
2. **数值范围标准化**：将像素值从整数[0,255]转换为浮点数[0,1]，便于神经网络处理
3. **维度顺序调整**：PyTorch 期望的通道优先格式（CHW）

### 数据集规模概览

让我们来看看我们的"数字化衣柜"有多大：

```python
# 查看训练集和测试集的大小
print(f"训练集样本数量: {len(mnist_train)}")
print(f"测试集样本数量: {len(mnist_test)}")
```

**预期输出：**

```
训练集样本数量: 60000
测试集样本数量: 10000
```

**📊 数据集设计原理：**

这种 6:1 的训练测试比例是经过精心设计的：

- **训练集（60,000 张）**：提供充足的学习样本，让算法能够学习到每个类别的特征模式
- **测试集（10,000 张）**：提供独立的评估样本，确保模型评估的公正性

就像考试一样，学生用教科书学习（训练集），然后用从未见过的试卷考试（测试集）。

---

## 🔍 数据特征深度分析

### 图像尺寸与格式

每张 Fashion-MNIST 图像都是一个 $28 \times 28$ 像素的灰度图像。让我们详细了解这意味着什么：

```python
# 查看第一张训练图像的形状
# mnist_train[0]返回一个元组：(图像张量, 标签)
# mnist_train[0][0]就是图像张量
sample_image = mnist_train[0][0]
print(f"图像张量形状: {sample_image.shape}")
print(f"图像数据类型: {sample_image.dtype}")
```

**预期输出：**

```
图像张量形状: torch.Size([1, 28, 28])
图像数据类型: torch.float32
```

**📐 形状解析：**

张量形状`[1, 28, 28]`的含义：

- **第 1 维（1）**：通道数，灰度图像只有 1 个通道
  - 对比：彩色 RGB 图像有 3 个通道（红、绿、蓝）
- **第 2 维（28）**：图像高度，28 个像素行
- **第 3 维（28）**：图像宽度，28 个像素列

**💾 存储空间计算：**

每张图像的存储需求：
$$\text{存储空间} = 1 \times 28 \times 28 \times 4 \text{字节} = 3,136 \text{字节} \approx 3.1 \text{KB}$$

其中 4 字节是因为使用了 32 位浮点数（float32）存储每个像素值。

### 类别标签系统

Fashion-MNIST 包含 10 个服装类别，每个类别用 0-9 的数字标签表示：

```python
# 定义标签到类别名称的映射函数
def get_fashion_mnist_labels(labels):
    """
    将数字标签转换为对应的服装类别名称

    参数:
        labels: 数字标签列表或单个标签

    返回:
        对应的文本标签列表
    """
    # 10个服装类别的名称列表，索引对应标签数字
    text_labels = ['t-shirt', 'trouser', 'pullover', 'dress', 'coat',
                   'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']

    # 将每个数字标签转换为对应的文本标签
    return [text_labels[int(i)] for i in labels]

# 测试标签转换功能
sample_labels = [0, 1, 2, 3, 4]
print("数字标签:", sample_labels)
print("文本标签:", get_fashion_mnist_labels(sample_labels))
```

**🏷️ 类别分布：**

| 标签 | 类别       | 中文名称 | 特点       |
| ---- | ---------- | -------- | ---------- |
| 0    | t-shirt    | T 恤     | 短袖上衣   |
| 1    | trouser    | 裤子     | 长裤       |
| 2    | pullover   | 套衫     | 套头衫     |
| 3    | dress      | 连衣裙   | 女装       |
| 4    | coat       | 外套     | 厚重外衣   |
| 5    | sandal     | 凉鞋     | 开放式鞋类 |
| 6    | shirt      | 衬衫     | 正式上衣   |
| 7    | sneaker    | 运动鞋   | 休闲鞋类   |
| 8    | bag        | 包       | 配饰       |
| 9    | ankle boot | 短靴     | 高帮鞋类   |

---

## 🎨 数据可视化：让数据"说话"

### 图像展示函数

可视化是理解数据的最直观方式，就像看商品目录一样。我们创建一个通用的图像展示函数：

```python
def show_images(imgs, num_rows, num_cols, titles=None, scale=1.5):
    """
    在网格中显示多张图像

    参数:
        imgs: 图像列表，可以是张量或PIL图像
        num_rows: 网格行数
        num_cols: 网格列数
        titles: 可选的图像标题列表
        scale: 图像缩放比例，控制显示大小

    返回:
        matplotlib的axes对象列表
    """
    # 计算整个图像网格的尺寸
    # 每个子图的大小 = scale，总尺寸 = 子图数量 × scale
    figsize = (num_cols * scale, num_rows * scale)

    # 创建子图网格
    # num_rows × num_cols 的子图布局
    _, axes = plt.subplots(num_rows, num_cols, figsize=figsize)

    # 将二维axes数组展平为一维，便于遍历
    axes = axes.flatten()

    # 遍历每个子图和对应的图像
    for i, (ax, img) in enumerate(zip(axes, imgs)):
        if torch.is_tensor(img):
            # 如果是PyTorch张量，转换为numpy数组显示
            # .numpy()将张量转换为numpy数组
            ax.imshow(img.numpy())
        else:
            # 如果是PIL图像，直接显示
            ax.imshow(img)

        # 隐藏坐标轴，让图像更清晰
        ax.axes.get_xaxis().set_visible(False)
        ax.axes.get_yaxis().set_visible(False)

        # 如果提供了标题，设置子图标题
        if titles:
            ax.set_title(titles[i])

    return axes
```

### 样本展示

让我们看看训练数据中的一些实际样本：

```python
# 创建数据加载器，一次获取18个样本
# DataLoader是PyTorch中用于批量加载数据的工具
sample_loader = data.DataLoader(mnist_train, batch_size=18)

# 获取第一批数据
# next(iter(...))获取迭代器的第一个元素
# X: 图像张量，形状为[18, 1, 28, 28]
# y: 标签张量，形状为[18]
X, y = next(iter(sample_loader))

# 显示图像网格
# X.reshape(18, 28, 28): 移除通道维度，变为[18, 28, 28]
# 2行9列的网格布局显示18张图像
show_images(X.reshape(18, 28, 28), 2, 9,
           titles=get_fashion_mnist_labels(y))

# 添加总标题
plt.suptitle('Fashion-MNIST 数据集样本展示', fontsize=16, y=1.02)
plt.tight_layout()  # 自动调整子图间距
plt.show()
```

**🎯 可视化的价值：**

通过可视化，我们可以：

1. **验证数据质量**：检查图像是否清晰、标签是否正确
2. **理解数据特点**：观察不同类别的视觉特征
3. **发现潜在问题**：识别异常样本或标注错误
4. **建立直觉**：为后续模型设计提供灵感

---

## ⚡ 高效数据加载：批量处理的艺术

### 为什么需要批量处理？

在深度学习中，我们很少一次只处理一张图像。想象一下，如果你是一个老师，你会选择：

- **方案 A**：每次只批改一份作业，批改完再拿下一份
- **方案 B**：一次拿一摞作业，批量批改

显然，方案 B 更高效！这就是批量处理的核心思想。

### 批量大小的选择

```python
# 设置批量大小
# 批量大小是一个重要的超参数，影响：
# 1. 内存使用：更大的批量需要更多内存
# 2. 训练稳定性：更大的批量提供更稳定的梯度估计
# 3. 训练速度：适中的批量大小能充分利用GPU并行计算
batch_size = 256

def get_dataloader_workers():
    """
    设置数据加载的并行进程数

    多进程数据加载的优势：
    1. 并行读取：多个进程同时读取不同的数据
    2. 减少等待：CPU处理数据的同时，GPU可以进行计算
    3. 提高吞吐量：整体训练速度更快

    返回:
        进程数量（通常设置为CPU核心数的一半）
    """
    return 4

# 创建训练数据加载器
# shuffle=True: 每个epoch开始时随机打乱数据顺序
# 这样做的好处：
# 1. 避免模型记住数据顺序
# 2. 确保每个批次的数据分布相对均匀
# 3. 提高模型的泛化能力
train_iter = data.DataLoader(
    mnist_train,                    # 数据集
    batch_size,                     # 批量大小
    shuffle=True,                   # 随机打乱
    num_workers=get_dataloader_workers()  # 并行进程数
)
```

**📊 批量大小对比分析：**

| 批量大小 | 内存使用 | 训练稳定性 | 收敛速度 | 适用场景   |
| -------- | -------- | ---------- | -------- | ---------- |
| 32       | 低       | 较低       | 较快     | 内存受限   |
| 128      | 中等     | 中等       | 中等     | 平衡选择   |
| 256      | 较高     | 较高       | 较慢     | 大内存环境 |
| 512+     | 高       | 高         | 慢       | 大规模训练 |

### 数据加载性能测试

让我们测量一下数据加载的效率：

```python
# 使用Timer类测量数据加载时间
timer = Timer()

# 遍历整个训练数据集一次
# 这个过程模拟了一个完整的训练epoch
sample_count = 0
batch_count = 0

for X, y in train_iter:
    sample_count += X.shape[0]  # 累计样本数量
    batch_count += 1            # 累计批次数量
    # continue表示我们只测量数据加载时间，不进行实际计算

# 停止计时并显示结果
elapsed_time = timer.stop()

print(f"数据加载完成!")
print(f"总耗时: {elapsed_time:.2f} 秒")
print(f"处理样本数: {sample_count}")
print(f"批次数量: {batch_count}")
print(f"平均每批次耗时: {elapsed_time/batch_count:.4f} 秒")
print(f"数据吞吐量: {sample_count/elapsed_time:.0f} 样本/秒")
```

**⚡ 性能优化技巧：**

1. **合理设置进程数**：通常为 CPU 核心数的 1/2 到 1 倍
2. **使用 SSD 存储**：相比机械硬盘，SSD 能显著提升 I/O 速度
3. **数据预加载**：将常用数据集预先加载到内存中
4. **批量大小调优**：在内存允许的情况下，适当增加批量大小

---

## 🔧 完整数据加载解决方案

### 通用数据加载函数

现在我们将所有组件整合成一个完整的、可复用的函数：

```python
def load_data_fashion_mnist(batch_size, resize=None):
    """
    下载并加载Fashion-MNIST数据集的完整解决方案

    这个函数封装了数据集下载、预处理、加载的全部流程，
    提供了一个简洁的接口供后续使用。

    参数:
        batch_size (int): 批量大小，影响内存使用和训练效率
        resize (int, optional): 可选的图像尺寸调整
                               如果指定，图像将被调整到 resize×resize 大小

    返回:
        tuple: (训练数据加载器, 测试数据加载器)
    """

    # 构建数据预处理管道
    # 使用列表来存储变换操作，便于动态添加
    trans = [transforms.ToTensor()]

    # 如果指定了resize参数，添加尺寸调整变换
    if resize:
        # 将Resize变换插入到列表开头
        # 这样变换顺序为：Resize -> ToTensor
        trans.insert(0, transforms.Resize(resize))

    # 将变换列表组合成一个复合变换
    # Compose会按顺序应用所有变换
    trans = transforms.Compose(trans)

    # 加载训练数据集
    # 应用我们构建的变换管道
    mnist_train = torchvision.datasets.FashionMNIST(
        root="../data",           # 数据存储目录
        train=True,              # 获取训练集
        transform=trans,         # 应用预处理变换
        download=True            # 自动下载（如果不存在）
    )

    # 加载测试数据集
    mnist_test = torchvision.datasets.FashionMNIST(
        root="../data",
        train=False,             # 获取测试集
        transform=trans,
        download=True
    )

    # 创建数据加载器
    # 训练集：随机打乱，用于模型学习
    train_loader = data.DataLoader(
        mnist_train,
        batch_size,
        shuffle=True,            # 训练时需要随机打乱
        num_workers=get_dataloader_workers()
    )

    # 测试集：不打乱，用于模型评估
    test_loader = data.DataLoader(
        mnist_test,
        batch_size,
        shuffle=False,           # 测试时保持原始顺序
        num_workers=get_dataloader_workers()
    )

    return train_loader, test_loader
```

### 功能测试与验证

让我们测试图像尺寸调整功能：

```python
# 测试图像尺寸调整功能
# 将原始28×28图像调整为64×64
print("🔍 测试图像尺寸调整功能...")

train_iter, test_iter = load_data_fashion_mnist(32, resize=64)

# 获取一个批次的数据进行检验
for X, y in train_iter:
    print(f"✅ 图像张量形状: {X.shape}")
    print(f"   - 批量大小: {X.shape[0]}")
    print(f"   - 通道数: {X.shape[1]}")
    print(f"   - 图像高度: {X.shape[2]}")
    print(f"   - 图像宽度: {X.shape[3]}")
    print(f"✅ 图像数据类型: {X.dtype}")
    print(f"✅ 标签张量形状: {y.shape}")
    print(f"✅ 标签数据类型: {y.dtype}")
    break

# 计算调整后的存储需求
pixels_per_image = 64 * 64
bytes_per_image = pixels_per_image * 4  # float32 = 4 bytes
print(f"\n📊 存储需求分析:")
print(f"   - 每张图像像素数: {pixels_per_image:,}")
print(f"   - 每张图像存储空间: {bytes_per_image:,} 字节 ({bytes_per_image/1024:.1f} KB)")
print(f"   - 相比原始28×28图像，存储需求增加了 {(64*64)/(28*28):.1f} 倍")
```

**🎯 尺寸调整的应用场景：**

1. **模型适配**：某些预训练模型需要特定的输入尺寸
2. **性能权衡**：更大的图像提供更多细节，但增加计算成本
3. **数据增强**：通过多尺度训练提高模型鲁棒性
4. **迁移学习**：适配不同数据集的图像尺寸

---

## 📋 核心概念总结

### 🎯 关键知识点

1. **数据集的作用**

   - Fashion-MNIST 是一个标准化的服装分类数据集
   - 包含 10 个类别，每个类别在训练集中有 6,000 张图像，测试集中有 1,000 张图像
   - 相比传统 MNIST，提供了更具挑战性和实用性的分类任务

2. **图像数据表示**

   - 图像形状记为 $h \times w$（高度 × 宽度）或坐标对 $(h, w)$
   - Fashion-MNIST 图像为 $28 \times 28$ 像素的灰度图像
   - 张量形状为 `[通道数, 高度, 宽度]`，即 `[1, 28, 28]`

3. **数据预处理的重要性**

   - `ToTensor()`变换统一数据格式并标准化数值范围
   - 像素值从整数[0,255]转换为浮点数[0,1]
   - 维度顺序从 HWC 调整为 CHW，适配 PyTorch 期望格式

4. **批量处理策略**
   - 批量大小影响内存使用、训练稳定性和计算效率
   - 数据加载器提供高效的批量数据访问
   - 多进程并行加载显著提升数据吞吐量

### 🔧 实用技巧

1. **性能优化**

   - 合理设置批量大小和进程数
   - 使用数据预加载和缓存机制
   - 在训练时随机打乱数据，测试时保持顺序

2. **调试技巧**

   - 通过可视化验证数据质量和标签正确性
   - 监控数据加载时间，识别性能瓶颈
   - 测试不同批量大小对内存和速度的影响

3. **扩展应用**
   - 图像尺寸调整适配不同模型需求
   - 数据加载函数设计便于复用和扩展
   - 标签转换函数提高结果可读性

### 🚀 下一步学习方向

通过本章学习，我们已经掌握了图像分类数据集的基础知识和处理技术。这些技能将在后续章节中发挥重要作用：

- **线性分类器**：使用 Fashion-MNIST 训练第一个分类模型
- **多层感知机**：探索更复杂的神经网络架构
- **卷积神经网络**：专门处理图像数据的深度学习模型
- **模型评估**：使用标准数据集比较不同算法性能

Fashion-MNIST 数据集将成为我们探索各种机器学习算法的"试验田"，帮助我们理解不同方法的优缺点和适用场景。

---

**💡 学习建议：**

1. **动手实践**：运行所有代码示例，观察输出结果
2. **参数实验**：尝试不同的批量大小和图像尺寸
3. **可视化探索**：多看几批数据样本，熟悉数据特点
4. **性能测试**：在你的硬件环境中测试数据加载性能
5. **代码复用**：将数据加载函数保存为工具模块，便于后续使用

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_linear-networks/image-classification-dataset.md)。本篇为 D2L-x 整理的学习笔记。
