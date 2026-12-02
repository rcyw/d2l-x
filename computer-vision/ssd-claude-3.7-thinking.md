# 单发多框检测（SSD）：高效的目标检测算法

## 1. 背景介绍

在前面的章节中，我们已经学习了[边界框](./bounding-box.md)、[锚框](./anchor.md)、[多尺度目标检测](./multiscale-object-detection.md)和[目标检测数据集](./object-detection-dataset.md)等基础知识。现在，我们可以将这些知识整合起来，设计一个完整的目标检测模型：**单发多框检测**（Single Shot Multibox Detection，SSD）。

SSD 模型具有以下特点：

- **效率高**：一次前向传播即可完成检测（"单发"的含义）
- **准确度好**：能同时预测多个目标的位置和类别
- **实用性强**：被广泛应用于实际场景

> **核心概念**：SSD (Single Shot MultiBox Detector) 是一种平衡了速度和准确性的目标检测算法，通过一次网络前向传播同时预测多个目标的位置和类别。

虽然 SSD 只是众多目标检测模型中的一种，但本节介绍的设计原则和实现细节对理解其他目标检测模型也很有帮助。

## 2. SSD 模型架构

### 2.1 整体设计思路

下图展示了 SSD 模型的基本架构：

![单发多框检测模型主要由一个基础网络块和若干多尺度特征块串联而成。](../img/ssd.svg)

**图 1 SSD 模型架构示意图**

SSD 模型主要由两部分组成：

1. **基础网络**：用于从输入图像中提取基本特征
2. **多尺度特征块**：在基础网络后串联多个特征提取模块，逐步减小特征图尺寸

基础网络可以使用经典的深度卷积神经网络，如 VGG 或 ResNet（通常去掉分类层）。SSD 原论文使用了 VGG，但现在 ResNet 也是常见的选择。设计基础网络时，我们希望其输出较大的特征图，这样可以生成更多锚框，有利于检测小目标。

在多尺度特征块中，每个后续模块都会将前一层特征图的高和宽缩小（通常减半），同时扩大每个单元在原始输入图像上的感受野。这种设计与[多尺度目标检测](./multiscale-object-detection.md)中的理念一致：

- 接近输入的特征图尺寸大、感受野小，适合检测数量多但尺寸小的物体
- 靠近输出的特征图尺寸小、感受野大，适合检测数量少但尺寸大的物体

通过这种多尺度特征提取设计，SSD 能够生成不同大小的锚框，并预测这些锚框的类别和位置偏移，从而实现对不同大小目标的有效检测。

> **直观比喻**：可以将 SSD 模型理解为一个"多层望远镜"系统。基础网络就像是普通视力，能看到整体画面；而随后的多尺度特征块就像是不同倍率的望远镜，从低倍率到高倍率，使我们能够同时关注图像中不同大小的物体。低倍率望远镜视野广但看不清细节，适合发现大物体；高倍率望远镜视野窄但看得清细节，适合发现小物体。

接下来，我们将详细介绍 SSD 模型各个组件的实现细节。

### 2.2 类别预测层

假设我们需要检测的目标类别数量为$q$。由于我们还需要区分背景（即不包含任何目标的区域），实际上锚框总共有$q+1$个可能的类别（其中第 0 类为背景）。

在某个特定尺度下，如果特征图的高和宽分别为$h$和$w$，且每个单元生成$a$个锚框，那么我们需要对$h \times w \times a$个锚框进行分类。如果使用全连接层来实现这一功能，参数数量将会非常庞大。

**为了降低模型复杂度**，SSD 采用了[NIN（Network in Network）](../convolutional-modern/nin.md)的思路，使用卷积层的通道来输出类别预测：

1. 具体实现上，类别预测层使用一个保持输入高和宽不变的$3\times3$卷积层。这样，输出特征图上的每个空间位置与输入特征图上的对应位置一一对应。
2. 考虑坐标$(x, y)$处的预测：输出特征图在$(x, y)$位置的通道中包含了以输入特征图$(x, y)$位置为中心生成的所有锚框的类别预测。
3. 因此，输出通道数为$a(q+1)$，其中索引为$i(q+1) + j$（$0 \leq j \leq q$）的通道表示索引为$i$的锚框属于类别$j$的预测结果。

下面我们定义这样一个类别预测层，通过参数`num_anchors`和`num_classes`分别指定$a$和$q$：

```python
import torch
import torchvision
from torch import nn
from torch.nn import functional as F
import os
import sys

# 将项目根目录添加到Python路径
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# 导入所需的可视化函数，例如 multibox_prior, load_data_bananas 等
from x.computer_vision.computer_vision import *

def cls_predictor(num_inputs, num_anchors, num_classes):
    """
    创建类别预测层

    参数:
    - num_inputs: 输入通道数
    - num_anchors: 每个空间位置的锚框数量
    - num_classes: 类别数量

    返回:
    - 一个卷积层，输出通道数为 num_anchors * (num_classes + 1)
    """
    return nn.Conv2d(num_inputs, num_anchors * (num_classes + 1),
                     kernel_size=3, padding=1)
```

这个函数创建了一个卷积层，输入通道数为`num_inputs`，输出通道数为`num_anchors * (num_classes + 1)`。卷积核大小为 3×3，填充为 1，这样卷积操作不会改变特征图的高度和宽度。

### 2.3 边界框预测层

边界框预测层的设计与类别预测层类似，但有一个重要区别：对于每个锚框，我们需要预测 4 个偏移量（中心点的 x、y 坐标以及宽度和高度的调整），而不是$q+1$个类别概率。

下面是边界框预测层的实现代码：

```python
def bbox_predictor(num_inputs, num_anchors):
    """
    创建边界框预测层

    参数:
    - num_inputs: 输入通道数
    - num_anchors: 每个空间位置的锚框数量

    返回:
    - 一个卷积层，输出通道数为 num_anchors * 4 (每个锚框的4个偏移量)
    """
    return nn.Conv2d(num_inputs, num_anchors * 4, kernel_size=3, padding=1)
```

同样，这个函数创建了一个 3×3 卷积层，但输出通道数为`num_anchors * 4`，对应每个锚框的 4 个位置参数。

### 2.4 连结多尺度的预测结果

SSD 模型在多个尺度的特征图上生成锚框并预测其类别和偏移量。不同尺度下，特征图的形状或每个单元生成的锚框数量可能不同，因此各尺度的预测输出形状也会不同。为了有效处理这些不同形状的预测结果，我们需要将它们转换为统一格式后再进行连接。

以下示例展示了对两个不同尺度特征图的预测结果进行处理：

```python
def forward(x, block):
    """简单的前向传播函数"""
    return block(x)

# 创建两个不同尺度的特征图上的类别预测输出
# 两个不同尺度的特征图`Y1`和`Y2`，其中`Y2`的高度和宽度是`Y1`的一半
Y1 = forward(torch.zeros((2, 8, 20, 20)), cls_predictor(8, 5, 10))
Y2 = forward(torch.zeros((2, 16, 10, 10)), cls_predictor(16, 3, 10))
print(Y1.shape, Y2.shape)
```

输出：

```
(torch.Size([2, 55, 20, 20]), torch.Size([2, 33, 10, 10]))
```

可以看到，这两个预测输出的形状（除了批量大小外）都不相同。为了将它们有效地连接起来，我们定义以下转换函数：

```python
def flatten_pred(pred):
    """
    将预测结果从(批量, 通道, 高, 宽)转换为(批量, 高*宽*通道)
    通过先将通道维移到最后，再展平所有空间维度
    """
    return torch.flatten(pred.permute(0, 2, 3, 1), start_dim=1)

def concat_preds(preds):
    """
    连接多个预测层的结果
    """
    return torch.cat([flatten_pred(p) for p in preds], dim=1)
```

这些函数的作用是：

1. `flatten_pred`：首先将通道维度移到最后（permute 操作），然后将除批量维度外的所有维度展平
2. `concat_preds`：对所有预测结果应用`flatten_pred`，然后在维度 1 上连接

经过处理后，尽管原始的`Y1`和`Y2`在通道数、高度和宽度上有不同的尺寸，我们仍然可以将它们有效地连接起来：

```python
print(concat_preds([Y1, Y2]).shape)
```

输出：

```
torch.Size([2, 25300])
```

### 2.5 高和宽减半块：构建多尺度特征

为了在多个尺度下检测目标，SSD 模型需要逐步减小特征图的尺寸。下面我们定义"高和宽减半块"（`down_sample_blk`），它将输入特征图的高度和宽度减半。

这个模块借鉴了[VGG 模型](../convolutional-modern/vgg.md)的设计理念，由两个填充为 1 的 3×3 卷积层和一个步幅为 2 的 2×2 最大池化层组成：

```python
def down_sample_blk(in_channels, out_channels):
    """
    创建一个将特征图高和宽减半的模块

    参数:
    - in_channels: 输入通道数
    - out_channels: 输出通道数

    返回:
    - 一个序列模块，包含两个3x3卷积层和一个2x2最大池化层
    """
    blk = []
    for _ in range(2):
        blk.append(nn.Conv2d(in_channels, out_channels,
                             kernel_size=3, padding=1))
        blk.append(nn.BatchNorm2d(out_channels))
        blk.append(nn.ReLU())
        in_channels = out_channels
    blk.append(nn.MaxPool2d(2))
    return nn.Sequential(*blk)
```

在这个设计中：

- 两个填充为 1 的 3×3 卷积层（不改变特征图形状）
- 每个卷积后都有批量归一化和 ReLU 激活
- 最后是一个步幅为 2 的 2×2 最大池化层（将高和宽减半）

对于此高和宽减半块，输出的每个单元在输入上的感受野大小为 6×6（计算方式：$1\times 2+(3-1)+(3-1)=6$）。

这种设计为输出特征图的每个单元提供了一个 6×6 的感受野，使得网络能够捕捉更大范围的图像信息。

下面的示例展示了高和宽减半块的效果：

```python
print(forward(torch.zeros((2, 3, 20, 20)), down_sample_blk(3, 10)).shape)
```

输出：

```log
torch.Size([2, 10, 10, 10])
```

可以看到，输出特征图的通道数变为 10，高度和宽度都从 20 减半到 10。

### 2.6 基本网络块：初始特征提取

基本网络块（Base Network）用于从输入图像中提取初始特征。为了简化计算，我们构建了一个小型基础网络，它串联了 3 个高和宽减半块，并逐步将通道数翻倍。

```python
def base_net():
    """
    创建基础网络，从输入图像提取特征
    逐步将图像尺寸减小，同时增加通道数
    """
    blk = []
    num_filters = [3, 16, 32, 64]  # 逐步增加通道数
    for i in range(len(num_filters) - 1):
        blk.append(down_sample_blk(num_filters[i], num_filters[i+1]))
    return nn.Sequential(*blk)

# 验证基础网络输出形状
print(forward(torch.zeros((2, 3, 256, 256)), base_net()).shape)
```

输出：

```log
torch.Size([2, 64, 32, 32])
```

对于一个 256×256 像素的输入图像，经过基础网络处理后，特征图尺寸变为 32×32（$256/2^3=32$），通道数增加到 64。这个输出特征图将作为后续多尺度特征块的输入。

### 2.7 完整的 SSD 模型

完整的 SSD 模型由五个模块组成。每个模块生成的特征图既用于生成锚框，又用于预测这些锚框的类别和偏移量。具体来说：

- 第一个模块是基础网络块
- 第二到第四个模块是高和宽减半块
- 第五个模块使用全局最大池化将特征图的高度和宽度都降到 1

从功能上讲，第二到第五个模块构成了**图 1**中的**多尺度特征块**，用于在不同尺度上检测目标。

下面定义获取各个模块的函数：

```python
def get_blk(i):
    """
    根据索引获取对应的模块

    参数:
    - i: 模块索引，0到4

    返回:
    - 对应的网络模块
    """
    if i == 0:
        blk = base_net()
    elif i == 1:
        blk = down_sample_blk(64, 128)
    elif i == 4:
        blk = nn.AdaptiveMaxPool2d((1,1))
    else:
        blk = down_sample_blk(128, 128)
    return blk
```

现在我们为每个模块定义前向传播函数。与图像分类任务不同，SSD 模型的前向传播输出包括：

1. CNN 特征图`Y`
2. 基于`Y`生成的锚框
3. 这些锚框的类别预测和偏移量预测

```python
def blk_forward(X, blk, size, ratio, cls_predictor, bbox_predictor):
    """
    定义块的前向传播

    参数:
    - X: 输入特征
    - blk: 网络块
    - size: 锚框尺寸
    - ratio: 锚框宽高比
    - cls_predictor: 类别预测器
    - bbox_predictor: 边界框预测器

    返回:
    - Y: 输出特征图
    - anchors: 生成的锚框
    - cls_preds: 类别预测
    - bbox_preds: 边界框偏移量预测
    """
    Y = blk(X)
    anchors = multibox_prior(Y, sizes=size, ratios=ratio)
    cls_preds = cls_predictor(Y)
    bbox_preds = bbox_predictor(Y)
    return (Y, anchors, cls_preds, bbox_preds)
```

在 SSD 模型中，不同的多尺度特征块需要生成不同大小的锚框。靠近模型顶部的特征块（感受野更大）用于检测较大的目标，因此需要生成更大的锚框。下面的代码定义了五个模块在不同尺度下的锚框参数：

```python
# 为五个模块设置锚框尺寸
sizes = [[0.2, 0.272], [0.37, 0.447], [0.54, 0.619], [0.71, 0.79],
         [0.88, 0.961]]
# 为所有模块设置相同的宽高比
ratios = [[1, 2, 0.5]] * 5
# 计算每个位置的锚框数量
num_anchors = len(sizes[0]) + len(ratios[0]) - 1
```

锚框的尺寸参数解释：

- 0.2 到 1.05 的区间被均匀分成五个部分，分别对应五个模块的较小锚框尺寸：0.2、0.37、0.54、0.71 和 0.88
- 每个模块的较大锚框尺寸是由相邻两个较小尺寸的几何平均值确定的，例如$\sqrt{0.2 \times 0.37} = 0.272$、$\sqrt{0.37 \times 0.54} = 0.447$等
- 所有模块都使用相同的宽高比例：1:1、2:1 和 1:2

现在，我们可以定义完整的 SSD 模型`TinySSD`：

```python
class TinySSD(nn.Module):
    """
    实现一个简化版的SSD模型
    """
    def __init__(self, num_classes, **kwargs):
        super(TinySSD, self).__init__(**kwargs)
        self.num_classes = num_classes
        # 各模块的输入通道数
        idx_to_in_channels = [64, 128, 128, 128, 128]
        # 创建五个模块及其对应的预测器
        for i in range(5):
            # 设置第i个块
            setattr(self, f'blk_{i}', get_blk(i))
            # 设置第i个块的类别预测器
            setattr(self, f'cls_{i}', cls_predictor(idx_to_in_channels[i],
                                                    num_anchors, num_classes))
            # 设置第i个块的边界框预测器
            setattr(self, f'bbox_{i}', bbox_predictor(idx_to_in_channels[i],
                                                      num_anchors))

    def forward(self, X):
        """
        模型的前向传播

        参数:
        - X: 输入图像批量

        返回:
        - anchors: 所有尺度生成的锚框
        - cls_preds: 所有锚框的类别预测
        - bbox_preds: 所有锚框的边界框预测
        """
        anchors, cls_preds, bbox_preds = [None] * 5, [None] * 5, [None] * 5
        # 逐一处理五个模块
        for i in range(5):
            # 获取模块和预测器
            X, anchors[i], cls_preds[i], bbox_preds[i] = blk_forward(
                X, getattr(self, f'blk_{i}'), sizes[i], ratios[i],
                getattr(self, f'cls_{i}'), getattr(self, f'bbox_{i}'))
        # 连接所有尺度的预测结果
        anchors = torch.cat(anchors, dim=1)
        cls_preds = concat_preds(cls_preds)
        cls_preds = cls_preds.reshape(
            cls_preds.shape[0], -1, self.num_classes + 1)
        bbox_preds = concat_preds(bbox_preds)
        return anchors, cls_preds, bbox_preds
```

`TinySSD`类的实现包括：

1. 初始化时为每个模块创建相应的特征提取层、类别预测层和边界框预测层
2. 前向传播时，依次通过五个模块，获取锚框和预测结果
3. 将所有模块的锚框和预测结果连接起来，返回最终的预测结果

下面创建一个模型实例，并对一个 256×256 像素的小批量图像执行前向传播：

```python
net = TinySSD(num_classes=1)
X = torch.zeros((32, 3, 256, 256))
anchors, cls_preds, bbox_preds = net(X)

print('output anchors:', anchors.shape)
print('output class preds:', cls_preds.shape)
print('output bbox preds:', bbox_preds.shape)
```

输出：

```log
output anchors: torch.Size([1, 5444, 4])
output class preds: torch.Size([32, 5444, 2])
output bbox preds: torch.Size([32, 21776])
```

从输出可以看出：

- 每个图像总共生成了 5444 个锚框
- 类别预测的形状为(批量大小, 锚框数, 类别数+1)
- 边界框预测的形状为(批量大小, 锚框数 ×4)

这 5444 个锚框是如何计算出来的呢？在我们的模型中，五个特征图的尺寸分别是 32×32、16×16、8×8、4×4 和 1×1，每个特征图位置生成 4 个锚框，所以总数为$(32^2 + 16^2 + 8^2 + 4^2 + 1) \times 4 = 5444$个锚框。

## 3. SSD 模型训练

现在我们来介绍如何训练 SSD 模型进行目标检测。

### 3.1 数据准备与模型初始化

首先，加载[目标检测数据集](./object-detection-dataset.md)中介绍的香蕉检测数据集：

```python
# 设置批量大小
batch_size = 32
# 加载香蕉检测数据集
train_iter, _ = load_data_bananas(batch_size)
```

输出：

```log
read 1000 training examples
read 100 validation examples
```

香蕉检测数据集只有一个目标类别（香蕉）。接下来，初始化模型参数并定义优化算法：

```python
# 获取设备并初始化模型
device, net = try_gpu(), TinySSD(num_classes=1)
# 定义优化器
trainer = torch.optim.SGD(net.parameters(), lr=0.2, weight_decay=5e-4)
```

### 3.2 损失函数与评价指标

目标检测模型需要处理两种不同类型的预测：

1. **锚框类别预测**：这是一个分类问题，我们使用交叉熵损失函数
2. **锚框位置预测**：这是一个回归问题，但我们不使用均方误差，而是采用 L1 范数损失（绝对误差）

需要注意的是，只有正类锚框（包含目标的锚框）的位置预测才参与损失计算。为此，我们使用掩码变量`bbox_masks`，使负类锚框（背景）和填充锚框不参与位置损失计算。最终的损失函数是类别损失和位置损失的和。

```python
# 定义损失函数
cls_loss = nn.CrossEntropyLoss(reduction='none')
bbox_loss = nn.L1Loss(reduction='none')

def calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels, bbox_masks):
    """
    计算总损失

    参数:
    - cls_preds: 类别预测
    - cls_labels: 类别标签
    - bbox_preds: 边界框预测
    - bbox_labels: 边界框标签
    - bbox_masks: 边界框掩码，指示哪些锚框参与计算

    返回:
    - 类别损失和边界框损失之和
    """
    batch_size, num_classes = cls_preds.shape[0], cls_preds.shape[2]
    # 计算类别损失
    cls = cls_loss(cls_preds.reshape(-1, num_classes),
                   cls_labels.reshape(-1)).reshape(batch_size, -1).mean(dim=1)
    # 计算边界框损失（仅考虑正类锚框）
    bbox = bbox_loss(bbox_preds * bbox_masks,
                     bbox_labels * bbox_masks).mean(dim=1)
    # 返回总损失
    return cls + bbox
```

对于模型评价，我们使用：

- **分类准确率**：评估锚框类别预测的准确性
- **平均绝对误差（MAE）**：评估边界框位置预测的准确性

```python
def cls_eval(cls_preds, cls_labels):
    """评估类别预测准确率"""
    # 由于类别预测结果放在最后一维，argmax需要指定最后一维
    return float((cls_preds.argmax(dim=-1).type(
        cls_labels.dtype) == cls_labels).sum())

def bbox_eval(bbox_preds, bbox_labels, bbox_masks):
    """评估边界框预测的平均绝对误差"""
    return float((torch.abs((bbox_labels - bbox_preds) * bbox_masks)).sum())
```

### 3.3 训练过程

现在我们可以开始训练 SSD 模型了。训练流程包括：

1. 在模型前向传播过程中生成多尺度锚框和预测结果
2. 根据标签信息为生成的锚框标注类别和偏移量
3. 根据预测值和标注值计算损失函数
4. 反向传播更新模型参数

```python
# 设置训练轮数和计时器
num_epochs, timer = 20, Timer()
# 创建动画器用于可视化训练过程
animator = Animator(xlabel='epoch', xlim=[1, num_epochs],
                        legend=['class error', 'bbox mae'])
# 将模型移至设备
net = net.to(device)

# 开始训练循环
for epoch in range(num_epochs):
    # 创建度量累加器：训练准确度之和、样本数、绝对误差之和、边界框数
    metric = Accumulator(4)
    # 设置为训练模式
    net.train()
    # 遍历训练数据
    for features, target in train_iter:
        timer.start()
        # 清除梯度
        trainer.zero_grad()
        # 将数据移至设备
        X, Y = features.to(device), target.to(device)
        # 生成多尺度锚框，预测类别和偏移量
        anchors, cls_preds, bbox_preds = net(X)
        # 为每个锚框标注类别和偏移量
        bbox_labels, bbox_masks, cls_labels = multibox_target(anchors, Y)
        # 计算损失
        l = calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels,
                      bbox_masks)
        # 反向传播和优化
        l.mean().backward()
        trainer.step()
        # 更新评估指标
        metric.add(cls_eval(cls_preds, cls_labels), cls_labels.numel(),
                   bbox_eval(bbox_preds, bbox_labels, bbox_masks),
                   bbox_labels.numel())
    # 计算指标
    cls_err, bbox_mae = 1 - metric[0] / metric[1], metric[2] / metric[3]
    # 更新可视化
    animator.add(epoch + 1, (cls_err, bbox_mae))

# 打印最终结果
print(f'class err {cls_err:.2e}, bbox mae {bbox_mae:.2e}')
print(f'{len(train_iter.dataset) / timer.stop():.1f} examples/sec on '
      f'{str(device)}')
```

输出：

```log
class err 3.22e-03, bbox mae 3.16e-03
3353.9 examples/sec on cuda:0
```

从训练结果看，模型在训练集上表现良好，分类错误率和边界框平均绝对误差都很低，且训练速度也很快。

## 4. 使用 SSD 模型进行目标检测

训练完成后，我们使用模型对新图像进行目标检测。

### 4.1 图像预处理

首先，读取并预处理测试图像：

```python
# 读取测试图像
X = torchvision.io.read_image('../img/banana.jpg').unsqueeze(0).float()
img = X.squeeze(0).permute(1, 2, 0).long()
```

### 4.2 预测与后处理

使用训练好的模型进行预测，并通过非极大值抑制（NMS）去除重叠的预测框：

```python
def predict(X):
    """
    使用模型预测目标

    参数:
    - X: 输入图像

    返回:
    - 预测的边界框、类别和置信度
    """
    # 设置为评估模式
    net.eval()
    # 前向传播
    anchors, cls_preds, bbox_preds = net(X.to(device))
    # 计算类别概率
    cls_probs = F.softmax(cls_preds, dim=2).permute(0, 2, 1)
    # 应用多框检测算法
    output = multibox_detection(cls_probs, bbox_preds, anchors)
    # 筛选有效的预测框
    idx = [i for i, row in enumerate(output[0]) if row[0] != -1]
    return output[0, idx]

# 进行预测
output = predict(X)
```

`multibox_detection`函数的作用是：

1. 根据锚框和预测的偏移量计算预测边界框
2. 使用非极大值抑制去除重叠的边界框
3. 返回每个保留边界框的类别、置信度和坐标

### 4.3 可视化检测结果

最后，我们可视化检测结果，只显示置信度不低于 0.9 的边界框：

```python
def display(img, output, threshold):
    """
    显示检测结果

    参数:
    - img: 原始图像
    - output: 检测输出
    - threshold: 显示检测框的置信度阈值
    """
    # 设置图像尺寸
    set_figsize((5, 5))
    # 显示图像
    fig = plt.imshow(img)
    # 遍历每个检测框
    for row in output:
        score = float(row[1])
        # 仅显示置信度高于阈值的框
        if score < threshold:
            continue
        # 获取图像尺寸
        h, w = img.shape[0:2]
        # 转换边界框坐标到像素值
        bbox = [row[2:6] * torch.tensor((w, h, w, h), device=row.device)]
        # 显示边界框
        show_bboxes(fig.axes, bbox, '%.2f' % score, 'w')

# 显示置信度大于0.9的检测结果
display(img, output.cpu(), threshold=0.9)
```

## 5. 总结与核心要点

### 5.1 SSD 模型的关键特性

- **多尺度检测**：SSD 是一种多尺度目标检测模型，通过基础网络和多个尺度的特征图，能够检测不同大小的目标
- **端到端训练**：SSD 是一个端到端的目标检测模型，不需要像 R-CNN 那样的候选区域生成步骤
- **高效性**：SSD 在保持较高检测精度的同时，具有较快的推理速度，适合实时应用

### 5.2 核心技术要点

1. **多尺度特征图**：不同尺度的特征图负责检测不同大小的目标
2. **锚框机制**：在特征图的每个位置生成预定义的锚框，作为检测的基础
3. **类别与位置联合预测**：同时预测锚框的类别和位置偏移量
4. **非极大值抑制**：去除重叠的检测框，保留最佳预测

### 5.3 应用场景

SSD 模型由于其高效和准确的特性，广泛应用于：

- 视频监控
- 自动驾驶
- 工业检测
- 移动设备上的实时目标检测

通过学习 SSD 模型，我们不仅掌握了一种实用的目标检测算法，还了解了目标检测模型的基本设计原则，这对理解和应用其他目标检测模型也有很大帮助。
