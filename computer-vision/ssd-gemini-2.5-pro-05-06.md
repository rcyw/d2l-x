# 单发多框检测（SSD）

在之前的章节中，我们学习了[边界框](./bounding-box.md)、[锚框](./anchor.md)、[多尺度目标检测](./multiscale-object-detection.md)以及用于目标检测的[数据集](./object-detection-dataset.md)的相关知识。基于这些背景，我们现在可以设计一个经典的目标检测模型：**单发多框检测**（Single Shot MultiBox Detector, SSD）。该模型因其简洁、高效而被广泛应用。尽管目标检测模型多种多样，但 SSD 中的一些核心设计原则和实现细节，对于理解其他模型也颇有裨益。

## 模型概述

下图清晰地展示了单发多框检测（SSD）模型的核心设计。

![单发多框检测模型主要由一个基础网络块和若干多尺度特征块串联而成。](../img/ssd.svg)

**图 13.7.1 单发多框检测模型主要由一个基础网络块和若干多尺度特征块串联而成。**

此模型主要由两部分构成：

1.  **基础网络**（Base Network）：通常使用一个深度卷积神经网络（如 VGG 或 ResNet，论文中采用的是截断的 VGG），其主要任务是从输入图像中提取基础特征。为了能够检测到尺寸较小的目标，我们可以让基础网络的输出特征图保持较大的高和宽，这样就能生成更多的锚框。
2.  **多尺度特征块**（Multi-scale Feature Blocks）：这些块串联在基础网络之后。每个块都会将前一块输出的特征图尺寸缩小（例如，高和宽减半），同时增大特征图上每个单元在原始输入图像上的**感受野**（Receptive Field）。

回顾一下[多尺度目标检测](./multiscale-object-detection.md)章节中讨论的设计思想：深度神经网络通过其层次结构，能够自然地表示图像的多尺度信息。在 SSD 模型中：

- **较深层的特征图**（靠近上图顶部的那些）：它们的尺寸较小，但每个单元拥有较大的感受野。这使得它们更适合检测图像中尺寸较大但数量可能较少的目标。可以将其想象成用一个大的渔网捕捞大鱼。
- **较浅层的特征图**：它们的尺寸较大，感受野相对较小，适合检测尺寸较小的目标。好比用小网眼的渔网捕捉小鱼。

总而言之，SSD 通过这些多尺度特征块，在不同层级上生成不同尺寸和长宽比的锚框，并对这些锚框进行类别预测和边界框偏移量预测，从而实现对不同大小目标的检测。因此，SSD 是一个典型的**多尺度目标检测模型**。

接下来，我们将深入探讨模型中各个关键组件的实现细节，首先从类别预测和边界框预测开始。

### 类别预测层（Class Prediction Layer）

假设我们需要检测的目标类别数量为 $q$。那么，对于每个锚框，我们需要预测它属于这 $q$ 个类别中的哪一个，或者它是否属于**背景**（不包含任何目标）。因此，总共有 $q+1$ 个类别（其中类别 0 代表背景）。

考虑一个特定尺度的特征图，其高度为 $h$，宽度为 $w$。如果以该特征图上的每个单元（或像素）为中心，生成 $a$ 个不同形状的锚框，那么该特征图总共会产生 $h \times w \times a$ 个锚框。我们需要为所有这些锚框进行分类。

如果直接使用全连接层进行预测，当锚框数量巨大时，模型参数量会急剧增加。为了解决这个问题，SSD 借鉴了 [NiN（Network in Network）](../convolutional-modern/nin.md) 的思想，巧妙地利用卷积层的通道来输出类别预测，从而有效降低了模型的复杂度。

具体实现上，类别预测层采用一个卷积层，该卷积层**保持输入特征图的高和宽不变**（通过合适的填充 padding）。这样，输出特征图上的每个空间位置 $(x, y)$ 就直接对应输入特征图上相同位置 $(x, y)$ 的信息。

关键在于输出通道的设计：

- 输出特征图在 $(x,y)$ 位置的**不同通道**，包含了以输入特征图 $(x,y)$ 位置为中心所生成的**所有 $a$ 个锚框**的类别预测。
- 对于每个锚框，我们需要预测其属于 $q+1$ 个类别中每一个的概率。
- 因此，总的输出通道数为 $a \times (q+1)$。
- 输出通道中，索引为 $i \times (q+1) + j$（其中 $0 \le j \le q$）的通道，代表了第 $i$ 个锚框（以某个固定顺序排列）关于类别 $j$ 的预测得分。

下面是类别预测层的代码实现。它通过参数 `num_anchors` ($a$) 和 `num_classes` ($q$) 来定义。该层使用一个 $3 \times 3$ 的卷积核，填充为 $1$，以确保输入和输出特征图的尺寸一致。

```python
import torch
import torchvision
from torch import nn
from torch.nn import functional as F
import os
import sys

# 将项目根目录添加到Python路径，以便导入自定义模块
# This is a common setup step for Python projects to manage imports.
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)


# 导入必要的辅助函数，例如 multibox_prior, load_data_bananas 等
# These functions are part of the d2l library or custom utilities for this book.
from x.computer_vision.computer_vision import * # 使用通配符导入，可能包含多个函数


def cls_predictor(num_inputs, num_anchors, num_classes):
    """
    类别预测层

    参数:
    num_inputs (int): 输入通道数。
    num_anchors (int): 每个单元生成的锚框数量 (a)。
    num_classes (int): 目标类别数量 (q)。

    返回:
    nn.Conv2d: 一个卷积层，用于预测锚框的类别。
    """
    # 输出通道数为 num_anchors * (num_classes + 1)
    # (num_classes + 1) 是因为需要包含背景类
    return nn.Conv2d(num_inputs, num_anchors * (num_classes + 1),
                     kernel_size=3, padding=1)
```

### 边界框预测层（Bounding Box Prediction Layer）

边界框预测层的设计与类别预测层非常相似。主要的区别在于预测目标：类别预测层为每个锚框预测 $q+1$ 个类别得分，而边界框预测层则需要为每个锚框预测 **4 个偏移量**（offset）。

这 4 个偏移量通常是相对于锚框自身位置和尺寸的调整值，用于更精确地定位目标。例如，$( \Delta x, \Delta y, \Delta w, \Delta h)$，分别表示中心点 $x, y$ 坐标的偏移、宽度和高度的缩放因子。

```python
def bbox_predictor(num_inputs, num_anchors):
    """
    边界框预测层

    参数:
    num_inputs (int): 输入通道数。
    num_anchors (int): 每个单元生成的锚框数量 (a)。

    返回:
    nn.Conv2d: 一个卷积层，用于预测锚框的4个偏移量。
    """
    # 每个锚框需要预测4个偏移量 (dx, dy, dw, dh)
    return nn.Conv2d(num_inputs, num_anchors * 4, kernel_size=3, padding=1)
```

### 连结多尺度的预测（Concatenating Predictions from Multiple Scales）

正如之前强调的，SSD 的核心思想之一是利用**多尺度特征图**来检测不同大小的目标。不同尺度的特征图具有不同的高和宽，甚至以同一单元为中心的锚框数量也可能不同（尽管在本实现中，每个预测点的锚框数量 $a$ 是固定的，但不同尺度的 $a$ 可以设计为不同）。

这就导致了一个问题：来自不同尺度特征图的预测结果（无论是类别预测还是边界框预测）其张量（tensor）形状会不一致。例如，考虑批量大小为 `batch_size`：

- 某个尺度的类别预测输出形状可能为 (`batch_size`, $a(q+1)$, $h_1$, $w_1$)
- 另一个尺度的类别预测输出形状可能为 (`batch_size`, $a(q+1)$, $h_2$, $w_2$)

为了能够高效地处理这些来自不同尺度的预测（例如，在计算损失或进行后续处理时），我们需要将它们转换成一种更规整、更一致的格式，然后才能方便地连结（concatenate）起来。

让我们通过一个具体的例子来说明。假设我们有一个小批量数据（`batch_size=2`），并从两个不同尺度的特征图 `Y1` 和 `Y2` 得到类别预测。

- `Y1` 的形状为 `(2, 8, 20, 20)`，假设其每个单元生成 $a_1=5$ 个锚框，目标类别数 $q=10$。则通道数为 $5 \times (10+1) = 55$。所以 `Y1` 实际形状是 `(2, 55, 20, 20)`。
- `Y2` 的形状为 `(2, 16, 10, 10)`，其高和宽是 `Y1` 的一半。假设其每个单元生成 $a_2=3$ 个锚框。则通道数为 $3 \times (10+1) = 33$。所以 `Y2` 实际形状是 `(2, 33, 10, 10)`。

```python
def forward(x, block):
    # 一个简单的前向传播辅助函数
    return block(x)

# 示例：创建两个不同尺度的特征图的类别预测输出
# Y1: 批量大小=2, 输入通道=8, 高=20, 宽=20。锚框数=5, 类别数=10
Y1 = forward(torch.zeros((2, 8, 20, 20)), cls_predictor(8, 5, 10))
# Y2: 批量大小=2, 输入通道=16, 高=10, 宽=10。锚框数=3, 类别数=10
Y2 = forward(torch.zeros((2, 16, 10, 10)), cls_predictor(16, 3, 10))

print(f"Y1 shape: {Y1.shape}, Y2 shape: {Y2.shape}")
```

输出：

```
Y1 shape: torch.Size([2, 55, 20, 20]), Y2 shape: torch.Size([2, 33, 10, 10])
```

正如预期的那样，除了批量大小维度（维度 0）相同外，其他三个维度（通道、高、宽）的尺寸都可能不同。为了将这些预测连接起来，我们需要进行转换：

1.  **调整维度顺序**：原始输出的形状是 `(批量大小, 通道数, 高, 宽)`。通道维度混合了不同锚框和不同类别的预测。我们希望将与同一空间位置相关的所有锚框的预测组织在一起。因此，首先将通道维度移到最后，得到形状 `(批量大小, 高, 宽, 通道数)`。这可以通过 `permute` 操作完成。
2.  **展平（Flatten）**：调整维度后，对于每个样本，我们将高、宽和新的通道维度展平成一个单一的维度。这样，每个样本的预测结果就变成了一个长向量。形状变为 `(批量大小, 高 * 宽 * 通道数)`。
3.  **连结（Concatenate）**: 现在，来自不同尺度的预测都具有 `(批量大小, 总预测数)` 的二维形状，可以在维度 1 （即总预测数维度）上进行安全连结。

下面的 `flatten_pred` 和 `concat_preds` 函数实现了这个过程。

```python
def flatten_pred(pred):
    """
    展平预测结果，方便后续连结。
    输入 pred 的形状: (批量大小, 通道数, 高, 宽)
    输出的形状: (批量大小, 高 * 宽 * 通道数)
    """
    # permute(0, 2, 3, 1) 将维度从 (N, C, H, W) 变为 (N, H, W, C)
    # 然后使用 flatten 从 start_dim=1 开始展平 (H, W, C) 维度
    return torch.flatten(pred.permute(0, 2, 3, 1), start_dim=1)

def concat_preds(preds):
    """
    连结来自不同尺度的多个预测结果。
    preds 是一个列表，包含多个需要连结的预测张量。
    """
    # 对列表中的每个预测 p 调用 flatten_pred
    # 然后在 dim=1 (特征维度或锚框预测维度)上连结
    return torch.cat([flatten_pred(p) for p in preds], dim=1)
```

经过这样的处理，即使 `Y1` 和 `Y2` 在通道数、高度和宽度方面具有不同的大小，我们仍然可以在同一个小批量的两个不同尺度上有效地连接这两个预测输出。

```python
# 连结 Y1 和 Y2 的展平结果
concatenated_output = concat_preds([Y1, Y2])
print(f"Concatenated output shape: {concatenated_output.shape}")
# Y1 的总预测数: 20*20*55 = 22000
# Y2 的总预测数: 10*10*33 = 3300
# 总计: 22000 + 3300 = 25300
# 形状应为 (2, 25300)
```

输出：

```
Concatenated output shape: torch.Size([2, 25300])
```

### 高和宽减半块（Height and Width Downsampling Block）

为了在多个尺度下检测目标，SSD 模型中一个常见的组件是**高和宽减半块** (`down_sample_blk`)。顾名思义，这个模块的主要功能是将输入特征图的高度和宽度都减半。

这个块的设计借鉴了 [VGG 网络](../convolutional-modern/vgg.md)中的 VGG 模块结构。具体来说，每个高和宽减半块通常由以下几部分组成：

1.  两个 $3 \times 3$ 的卷积层，通常填充为 $1$（`padding=1`）。这样的卷积层在单独使用时不会改变特征图的形状。
2.  在这两个卷积层之后，紧跟一个步幅为 $2$（`stride=2`）的 $2 \times 2$ 最大汇聚层（`MaxPool2d`）。这个汇聚层会将输入特征图的高度和宽度都减少一半。

除了减小特征图尺寸外，这个模块还有一个重要作用：**扩大后续特征图上每个单元的感受野**。

对于本模块，输出特征图中的每个单元（像素）对应于输入特征图上一片 $6 \times 6$ 大小的区域（感受野）。这是因为：

- 第一个 $3 \times 3$ 卷积层（padding=1）后，一个输出像素对应输入 $3 \times 3$ 区域。
- 第二个 $3 \times 3$ 卷积层（padding=1）后，一个输出像素对应前一卷积层输出的 $3 \times 3$ 区域，这相当于原始输入的 $5 \times 5$ 区域。
- 随后的 $2 \times 2$ 最大汇聚层（stride=2）使得其输出的一个像素对应前一特征图（即第二个卷积层输出）的 $2 \times 2$ 区域。由于前一特征图的感受野是 $5 \times 5$，经过步幅为 2 的汇聚后，感受野近似加倍（更精确的计算是：$RF_{out} = RF_{in} + (k-1) \times J_{in}$，其中 $J_{in}$ 是之前累积的步幅。经过两个 stride=1 的卷积后 $J=1, RF=5$。对于 $k=2, stride=2$ 的池化，$RF = 5 + (2-1)*1 = 6$。累积步幅 $J_{out}=J_{in} \times stride_{pool} = 1 \times 2 = 2$）。

简而言之，高和宽减半块在降低空间分辨率的同时，有效地增大了单元的感受野，使得网络能够捕捉更大范围的上下文信息。

```python
def down_sample_blk(in_channels, out_channels):
    """
    高和宽减半块。将输入特征图的高和宽减半。

    参数:
    in_channels (int): 输入通道数。
    out_channels (int): 输出通道数。

    返回:
    nn.Sequential: 包含两个卷积层、批量归一化、ReLU激活和一个最大汇聚层的序列模块。
    """
    blk = []
    # 第一个卷积块
    blk.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
    blk.append(nn.BatchNorm2d(out_channels)) # 批量归一化层
    blk.append(nn.ReLU())                   # ReLU激活函数

    # 第二个卷积块
    # 注意：此时的 in_channels 已经是上一个卷积块的 out_channels
    blk.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))
    blk.append(nn.BatchNorm2d(out_channels))
    blk.append(nn.ReLU())

    # 最大汇聚层，步幅为2，将高和宽减半
    blk.append(nn.MaxPool2d(2))
    return nn.Sequential(*blk) # 使用 * 解包列表中的层，构建 Sequential 模型
```

下面我们构建一个高和宽减半块，并测试其输出形状。它会改变输入通道的数量，并将输入特征图的高度和宽度减半。

```python
# 示例：输入批量大小=2, 通道数=3, 高=20, 宽=20
# 期望输出：通道数=10, 高=10, 宽=10
test_input = torch.zeros((2, 3, 20, 20))
ds_block = down_sample_blk(3, 10)
test_output = forward(test_input, ds_block)
print(f"Downsample block output shape: {test_output.shape}")
```

输出：

```log
Downsample block output shape: torch.Size([2, 10, 10, 10])
```

### 基本网络块（Base Network Block）

**基本网络块** (`base_net`) 的主要任务是从输入图像中提取初步的、层次化的特征。为了计算上的简洁性，我们可以构建一个相对较小的基础网络。

在这个例子中，基础网络通过串联 3 个高和宽减半块 (`down_sample_blk`) 来构成。每个减半块都会将特征图尺寸减半，并逐步增加通道数量（例如，通道数翻倍）。
如果输入图像的形状是 $256 \times 256$：

- 经过第 1 个减半块后，特征图尺寸变为 $128 \times 128$。
- 经过第 2 个减半块后，特征图尺寸变为 $64 \times 64$。
- 经过第 3 个减半块后，特征图尺寸变为 $32 \times 32$。
  所以，对于 $256 \times 256$ 的输入，这个基础网络块输出的特征图形状将是 $32 \times 32$ ($256 / 2^3 = 32$)。

```python
def base_net():
    """
    基础网络块。由多个高和宽减半块串联而成。

    返回:
    nn.Sequential: 基础网络模型。
    """
    blk = []
    # 定义每个阶段的滤波器数量（通道数）
    # 输入图像通道数为3 (RGB)
    # 第1个减半块输出16通道, 第2个输出32通道, 第3个输出64通道
    num_filters = [3, 16, 32, 64]
    for i in range(len(num_filters) - 1):
        # 添加一个高和宽减半块
        # 输入通道为 num_filters[i], 输出通道为 num_filters[i+1]
        blk.append(down_sample_blk(num_filters[i], num_filters[i+1]))
    return nn.Sequential(*blk)

# 示例：测试基础网络块的输出形状
# 输入批量大小=2, 通道数=3, 高=256, 宽=256
test_input_base = torch.zeros((2, 3, 256, 256))
base_network = base_net()
test_output_base = forward(test_input_base, base_network)
print(f"Base network output shape: {test_output_base.shape}")
# 期望输出通道数=64, 高=32, 宽=32
```

输出：

```log
Base network output shape: torch.Size([2, 64, 32, 32])
```

### 完整的模型（The Complete SSD Model）

现在我们可以将所有组件整合起来，构建**完整的单发多框检测模型**。这个模型（在此我们称之为 `TinySSD`）主要由五个模块（或阶段）组成。每个模块都会生成一个特征图，这个特征图将同时用于两个目的：

1.  **生成锚框**：在该特征图的每个空间位置上生成一系列预设大小和长宽比的锚框。
2.  **预测类别和偏移量**：基于该特征图，预测这些锚框的类别以及精确边界框的偏移量。

这五个模块的构成如下：

- **模块 1**：即我们上面定义的**基本网络块** (`base_net`)。
- **模块 2, 3, 4**：均为**高和宽减半块** (`down_sample_blk`)。它们进一步减小特征图尺寸并增加感受野。
- **模块 5**：使用**全局最大池化层** (`nn.AdaptiveMaxPool2d((1,1))`)，将特征图的高度和宽度都降为 1。这会产生一个全局的特征向量。

从功能上看，模块 2 到模块 5 都可以被视为**图 13.7.1**中所示的**多尺度特征块**。它们在基础网络之上，提供了不同尺度的特征信息。

```python
def get_blk(i):
    """
    根据索引 i 获取构成SSD的特定模块。

    参数:
    i (int): 模块的索引 (0 到 4)。

    返回:
    nn.Module: 对应的SSD模块。
    """
    if i == 0:
        # 模块0是基础网络
        blk = base_net()
    elif i == 1:
        # 模块1是一个高和宽减半块，输入通道为基础网络输出的64，输出128
        blk = down_sample_blk(64, 128)
    elif i == 4:
        # 模块4是一个自适应最大池化层，将输出特征图大小变为1x1
        blk = nn.AdaptiveMaxPool2d((1,1))
    else: # i == 2 or i == 3
        # 模块2和模块3是高和宽减半块，输入输出通道数均为128
        blk = down_sample_blk(128, 128)
    return blk
```

接下来，我们为每个模块定义其**前向传播逻辑** (`blk_forward`)。与传统的图像分类任务不同，目标检测模型在每个阶段的输出更为复杂，通常包括：

1.  `Y`：当前模块输出的 CNN 特征图。
2.  `anchors`：在当前尺度下，根据特征图 `Y` 生成的锚框。这些锚框是预定义的，其生成依赖于 `Y` 的尺寸以及预设的 `sizes` 和 `ratios` 参数。（此处的 `multibox_prior` 函数负责生成锚框，其细节在 [锚框](./anchor.md) 章节有介绍）。
3.  `cls_preds`：基于特征图 `Y` 预测的这些锚框的**类别**。
4.  `bbox_preds`：基于特征图 `Y` 预测的这些锚框的**边界框偏移量**。

```python
def blk_forward(X, blk, size_param, ratio_param, cls_pred_layer, bbox_pred_layer):
    """
    单个SSD模块的前向传播。

    参数:
    X (Tensor): 输入特征图。
    blk (nn.Module): 当前的SSD模块 (例如 base_net, down_sample_blk)。
    size_param (list): 用于生成锚框的尺寸参数 (传递给 multibox_prior)。
    ratio_param (list): 用于生成锚框的长宽比参数 (传递给 multibox_prior)。
    cls_pred_layer (nn.Module): 该模块对应的类别预测层。
    bbox_pred_layer (nn.Module): 该模块对应的边界框预测层。

    返回:
    tuple: 包含 (输出特征图 Y, 生成的锚框 anchors, 类别预测 cls_preds, 边界框预测 bbox_preds) 的元组。
    """
    Y = blk(X)  # 通过模块获取输出特征图
    # 使用 multibox_prior 函数生成锚框
    # multibox_prior 的实现细节请参考 anchor.md
    anchors = multibox_prior(Y, sizes=size_param, ratios=ratio_param)
    # 对输出特征图 Y 进行类别预测和边界框预测
    cls_preds = cls_pred_layer(Y)
    bbox_preds = bbox_pred_layer(Y)
    return (Y, anchors, cls_preds, bbox_preds)
```

回顾**图 13.7.1**，越是靠近模型顶层（即较深层）的多尺度特征块，其特征图尺寸越小，感受野越大，因此它们更适合用于检测尺寸较大的目标。这意味着，在这些层级上生成的锚框也应该相应地更大。

在上面的 `blk_forward` 函数中，我们通过调用 `multibox_prior` 函数时传递的 `sizes` 参数来控制不同尺度下锚框的大小。`sizes` 参数通常是一个包含两个比例值的列表 `[s_k', s_k'']`。

- $s_k'$ 是当前尺度的基本尺寸。
- $s_k'' = \sqrt{s_k' s_{k+1}'}$ 是一个稍大的尺寸，结合了当前尺度和下一个尺度的信息。

在下面的实现中，我们将一个从 $0.2$ 到 $1.05$ 的区间大致均匀地（非严格线性，具体数值是预设的）划分，以确定五个模块在不同尺度下的锚框基本尺寸 $s_k'$。这些值分别为：$0.2, 0.37, 0.54, 0.71, 0.88$。

然后，与每个 $s_k'$ 配对的较大尺寸 $s_k''$ 通过 $\sqrt{s_k' \times s_{k+1}'}$ （或类似规则）给出，具体数值也已预设在 `sizes` 列表中。

- `sizes` 列表：`[[0.2, 0.272], [0.37, 0.447], [0.54, 0.619], [0.71, 0.79], [0.88, 0.961]]`

  - 例如，对于第一个特征尺度，锚框的基本尺寸是 $0.2$（相对于输入图像尺寸），以及一个附加尺寸 $0.272$。

- `ratios` 列表：`[[1, 2, 0.5]] * 5`

  - 对于每个尺度的锚框，我们都使用三种长宽比：$1:1, 1:2, 1:0.5$。

- `num_anchors`：每个预测位置生成的锚框数量。
  - 对于每个尺度 $s_k'$，我们会使用所有指定长宽比（`ratios[i]`）来生成锚框。
  - 此外，对于附加尺寸 $s_k''$（即 `sizes[i][1]`），我们通常只使用默认的长宽比 $1:1$。
  - 如果长宽比 `ratios[i]` 中已经包含了 $1$，那么总锚框数是 `len(ratios[i]) + 1`（因为 `sizes[i][1]` 提供一个额外的锚框）。
  - 在本例中，`len(sizes[0])` 是 2 (代表 $s_k'$ 和 $s_k''$)，`len(ratios[0])` 是 3 (代表三种长宽比)。`num_anchors = len(sizes[0]) + len(ratios[0]) - 1 = 2 + 3 - 1 = 4`。这通常意味着：
    1. 使用 `sizes[i][0]` 和 `ratios[i][0]` (即长宽比 1) 生成 1 个锚框。
    2. 使用 `sizes[i][0]` 和 `ratios[i]` 中除去 1 之外的其他长宽比 (即 2, 0.5) 生成 `len(ratios[i])-1` 个锚框。
    3. 使用 `sizes[i][1]` 和长宽比 1 生成 1 个锚框。总共 $1 + (len(ratios[i])-1) + 1 = len(ratios[i]) + 1 = 3+1=4$ 个锚框。

```python
# 为五个模块预设的锚框尺寸 (s_k', s_k'')
sizes = [[0.2, 0.272], [0.37, 0.447], [0.54, 0.619], [0.71, 0.79],
         [0.88, 0.961]]
# 为五个模块预设的锚框长宽比
ratios = [[1, 2, 0.5]] * 5 # 每个模块使用相同的长宽比集合
# 计算每个预测位置生成的锚框数量
# len(sizes[0]) = 2 (一个基本尺寸，一个附加尺寸)
# len(ratios[0]) = 3 (三种长宽比: 1, 2, 0.5)
# num_anchors = 2 (来自不同尺寸的默认长宽比1的锚框) + (3-1) (来自基本尺寸的其他长宽比的锚框) = 4
num_anchors = len(sizes[0]) + len(ratios[0]) - 1
```

现在，我们可以定义完整的 `TinySSD` 模型了。在 `__init__` 方法中，我们：

1.  循环创建 5 个主要的 `blk_i` 模块（使用 `get_blk(i)`）。
2.  为每个 `blk_i` 模块的输出特征图，创建相应的类别预测层 `cls_i` 和边界框预测层 `bbox_i`。
    - 注意 `idx_to_in_channels` 列表，它指定了每个 `cls_i` 和 `bbox_i` 预测层期望的输入通道数，这取决于前一个 `blk_i` 的输出通道数。
    - `setattr` 函数被用来动态地将这些层设置为类的成员变量 (例如 `self.blk_0`, `self.cls_0`, `self.bbox_0` 等)。这是一种灵活创建大量相似层的方法。

在 `forward` 方法中：

1.  输入 `X` 依次通过 5 个 `blk_i` 模块。
2.  在每个模块的输出上，调用 `blk_forward` 来获取该尺度的锚框 `anchors[i]`、类别预测 `cls_preds[i]` 和边界框预测 `bbox_preds[i]`。
3.  收集所有尺度的锚框、类别预测和边界框预测。
4.  使用 `torch.cat` 将所有尺度的锚框连结起来（在维度 1 上，因为锚框通常是 `(1, num_total_anchors_at_scale, 4)` 或 `(num_total_anchors_at_scale, 4)`，连结后成为 `(1, total_num_anchors, 4)` 或 `(total_num_anchors, 4)`）。
5.  使用之前定义的 `concat_preds` 函数来连结所有尺度的类别预测和边界框预测。
6.  对类别预测 `cls_preds` 进行 `reshape`，使其最终形状为 `(批量大小, 总锚框数, 类别数 + 1)`，这便于后续计算损失。
7.  边界框预测 `bbox_preds` 在 `concat_preds` 之后已经是 `(批量大小, 总锚框数 * 4)` 的形状。

```python
class TinySSD(nn.Module):
    def __init__(self, num_classes, **kwargs):
        super(TinySSD, self).__init__(**kwargs)
        self.num_classes = num_classes # 目标类别数 (不含背景)

        # 定义每个预测模块 (cls_i, bbox_i) 期望的输入通道数
        # blk_0 (base_net) 输出 64 通道
        # blk_1 (down_sample_blk) 输出 128 通道
        # blk_2 (down_sample_blk) 输出 128 通道
        # blk_3 (down_sample_blk) 输出 128 通道
        # blk_4 (AdaptiveMaxPool2d) 输入 128 通道，输出128通道 (但后续预测层作用于其输入)
        # 这里idx_to_in_channels[i] 是第i个预测头(cls_i, bbox_i)的输入通道数，
        # 也就是 getattr(self, f'blk_{i}') 的输出通道数（对于 blk_4，是其输入通道数，因为预测头作用于 blk_4 的输入特征图，或者说 blk_4 本身不改变通道）
        # 修正：预测头作用于 blk_i 的输出 Y。
        # blk_0 (base_net) -> 64 channels
        # blk_1 (down_sample_blk(64, 128)) -> 128 channels
        # blk_2 (down_sample_blk(128, 128)) -> 128 channels
        # blk_3 (down_sample_blk(128, 128)) -> 128 channels
        # blk_4 (AdaptiveMaxPool2d on 128 channels) -> 128 channels
        idx_to_in_channels = [64, 128, 128, 128, 128]

        for i in range(5): # 总共5个尺度的预测
            # 创建并设置第 i 个模块 (blk_i)
            # setattr(self, 'attr_name', value) 等价于 self.attr_name = value
            setattr(self, f'blk_{i}', get_blk(i))

            # 创建并设置第 i 个模块对应的类别预测层 (cls_i)
            setattr(self, f'cls_{i}', cls_predictor(idx_to_in_channels[i],
                                                    num_anchors, num_classes))
            # 创建并设置第 i 个模块对应的边界框预测层 (bbox_i)
            setattr(self, f'bbox_{i}', bbox_predictor(idx_to_in_channels[i],
                                                      num_anchors))

    def forward(self, X):
        # 初始化列表用于存储每个尺度的输出
        anchors, cls_preds, bbox_preds = [None] * 5, [None] * 5, [None] * 5

        current_X = X # 当前传递给模块的输入
        for i in range(5):
            # getattr(self, 'attr_name') 等价于 self.attr_name
            # 获取第 i 个模块 (blk_i), 类别预测层 (cls_i), 边界框预测层 (bbox_i)
            # 调用 blk_forward 进行前向传播
            # 注意：blk_forward的第一个参数是上一层的输出 current_X
            # sizes[i] 和 ratios[i] 是为当前尺度预设的锚框参数
            (current_X, anchors[i], cls_preds[i], bbox_preds[i]) = blk_forward(
                current_X, # 输入是上一个 blk 的输出 Y
                getattr(self, f'blk_{i}'),
                sizes[i],
                ratios[i],
                getattr(self, f'cls_{i}'),
                getattr(self, f'bbox_{i}'))

        # 连结所有尺度的锚框
        # 锚框通常由 multibox_prior 为单个图像生成，形状类似于 (num_anchors_scale_i, 4)
        # torch.cat 在 dim=0 或 dim=1 上操作取决于 multibox_prior 的输出格式
        # 假设 anchors[i] 的形状是 (1, num_anchors_at_scale_i, 4) 或 (num_anchors_at_scale_i, 4)
        # 这里假设 dim=1 是锚框列表的维度, d2l中 multibox_prior 返回 (1, num_total_anchors, 4)
        # 如果 multibox_prior 返回的是(N_anchors_i, 4), 那么应该先 unsqueeze(0)再cat，或者直接cat(dim=0)
        # 根据原文输出 anchors: torch.Size([1, 5444, 4]), multibox_prior 返回的anchors[i]应为(1, N_i, 4)
        anchors = torch.cat(anchors, dim=1) # 在锚框数量维度上连结

        # 使用之前定义的 concat_preds 函数连结所有尺度的类别预测
        cls_preds = concat_preds(cls_preds)
        # Reshape 类别预测结果为 (批量大小, 总锚框数, 类别数 + 1)
        # cls_preds.shape[0] 是批量大小
        # -1 表示自动计算该维度的大小 (即总锚框数)
        # self.num_classes + 1 是因为包含背景类
        cls_preds = cls_preds.reshape(
            cls_preds.shape[0], -1, self.num_classes + 1)

        # 使用之前定义的 concat_preds 函数连结所有尺度的边界框预测
        bbox_preds = concat_preds(bbox_preds)
        # bbox_preds 的形状在 concat_preds 后是 (批量大小, 总锚框数 * 4)

        return anchors, cls_preds, bbox_preds
```

我们创建一个 `TinySSD` 模型实例，然后用它对一个 $256 \times 256$ 像素的小批量图像 `X`（例如，批量大小为 32）执行一次前向传播，并观察输出的形状。

回顾一下特征图的尺寸变化：

- 基础网络输出 $32 \times 32$ 的特征图。
- 随后的三个高和宽减半块分别输出 $16 \times 16$, $8 \times 8$, $4 \times 4$ 的特征图。
- 最后一个全局汇聚层输出 $1 \times 1$ 的特征图。

在每个特征图的每个单元（像素）位置，我们都生成 $num\_anchors = 4$ 个锚框。因此，对于一张输入图像，所有五个尺度总共生成的锚框数量为：
$(32^2 + 16^2 + 8^2 + 4^2 + 1^2) \times 4 = (1024 + 256 + 64 + 16 + 1) \times 4 = 1361 \times 4 = 5444$ 个锚框。

```python
# 创建模型实例，假设目标类别为1 (例如，香蕉)
net = TinySSD(num_classes=1)
# 创建一个虚拟的输入批量，批量大小为32，3通道，256x256图像
X = torch.zeros((32, 3, 256, 256))
# 执行前向传播
anchors, cls_preds, bbox_preds = net(X)

print(f'Output anchors shape: {anchors.shape}')
print(f'Output class predictions shape: {cls_preds.shape}')
print(f'Output bounding box predictions shape: {bbox_preds.shape}')
```

输出：

```log
Output anchors shape: torch.Size([1, 5444, 4])
Output class predictions shape: torch.Size([32, 5444, 2])
Output bounding box predictions shape: torch.Size([32, 21776])
```

**输出形状解读**：

- `anchors`: `torch.Size([1, 5444, 4])`
  - 这表示总共生成了 5444 个锚框，每个锚框由 4 个值描述 (通常是 $x_{min}, y_{min}, x_{max}, y_{max}$ 或中心点坐标及宽高)。
  - 第一个维度为 1，表明这些锚框是针对单个图像模板生成的，在训练和预测时会与批量中的每个图像的真实标签或预测进行匹配。
- `cls_preds`: `torch.Size([32, 5444, 2])`
  - `32` 是批量大小。
  - `5444` 是总锚框数，与 `anchors` 对应。
  - `2` 是类别数（`num_classes + 1`，即 1 个目标类 + 1 个背景类）。表示对每个锚框，模型都预测了它属于这两个类别的得分。
- `bbox_preds`: `torch.Size([32, 21776])`
  - `32` 是批量大小。
  - `21776` 等于 $5444 \times 4$。表示对每个锚框，模型都预测了 4 个边界框偏移量。

## 训练模型

现在，我们将描述如何训练用于目标检测的单发多框检测（SSD）模型。

### 读取数据集和初始化

首先，我们需要**读取数据集**。这里我们使用[目标检测数据集](./object-detection-dataset.md)章节中介绍的**香蕉检测数据集**。`load_data_bananas` 是一个辅助函数，用于加载这个数据集并创建数据迭代器。

```python
batch_size = 32 # 设置批量大小
# 加载香蕉检测数据集的训练集和验证集（这里验证集用 '_' 省略了）
# load_data_bananas 是一个自定义的辅助函数
train_iter, _ = load_data_bananas(batch_size)
```

输出日志（来自`load_data_bananas`）：

```log
read 1000 training examples
read 100 validation examples
```

香蕉检测数据集中，我们只关心一个目标类别："香蕉"（`num_classes=1`）。
模型定义好之后（`TinySSD(num_classes=1)`），我们需要**初始化其参数**，并**定义优化算法**。
`try_gpu()` 是一个辅助函数，尝试将模型和数据移到 GPU 上（如果可用）。

```python
# 尝试使用GPU，如果不可用则使用CPU
device = try_gpu()
# 重新实例化模型，确保它在正确的设备上创建（或者后续 .to(device)）
net = TinySSD(num_classes=1)
# net = net.to(device) # 确保模型参数在指定设备上

# 定义优化器：随机梯度下降 (SGD)
# lr: 学习率
# weight_decay: 权重衰减，一种正则化方法
trainer = torch.optim.SGD(net.parameters(), lr=0.2, weight_decay=5e-4)
```

### 定义损失函数和评价函数

目标检测任务通常涉及两种类型的损失：

1.  **类别损失 (Class Loss)**：针对锚框的类别预测。我们可以直接复用图像分类问题中常用的**交叉熵损失函数** (`nn.CrossEntropyLoss`)。
2.  **边界框回归损失 (Bounding Box Regression Loss)**：针对正类锚框（即被分配了真实目标的锚框）的偏移量预测。这是一个回归问题。不同于[线性回归](../linear-networks/linear-regression.md)中常用的平方损失（$L_2$ 损失），在目标检测中，**$L_1$ 范数损失**（即预测值与真实值之差的绝对值）更为常用，因为它对异常值（outliers）不那么敏感。

在计算总损失时：

- 我们将锚框类别损失和正类锚框的边界框偏移量损失相加。
- 通过一个掩码变量 `bbox_masks`，我们可以确保只有正类锚框的边界框损失被计算在内，负类锚框（背景）和填充锚框不参与边界框损失的计算。

```python
# 类别损失：交叉熵损失
# reduction='none' 表示不立即对损失进行求和或求平均，而是返回每个元素的损失
cls_loss = nn.CrossEntropyLoss(reduction='none')
# 边界框回归损失：L1损失
# reduction='none' 同样返回每个元素的损失
bbox_loss = nn.L1Loss(reduction='none')

def calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels, bbox_masks):
    """
    计算SSD模型的总损失。

    参数:
    cls_preds (Tensor): 类别预测，形状 (批量大小, 总锚框数, 类别数 + 1)。
    cls_labels (Tensor): 类别真实标签，形状 (批量大小, 总锚框数)。
    bbox_preds (Tensor): 边界框偏移量预测，形状 (批量大小, 总锚框数 * 4)。
    bbox_labels (Tensor): 边界框偏移量真实标签，形状 (批量大小, 总锚框数 * 4)。
    bbox_masks (Tensor): 边界框掩码，形状 (批量大小, 总锚框数 * 4)，用于指示哪些锚框参与边界框损失计算。

    返回:
    Tensor: 每个样本的总损失 (cls_loss + bbox_loss)，形状 (批量大小, )。
    """
    batch_size, num_classes = cls_preds.shape[0], cls_preds.shape[2]

    # 计算类别损失
    # cls_preds 需要 reshape 成 (批量大小 * 总锚框数, 类别数 + 1)
    # cls_labels 需要 reshape 成 (批量大小 * 总锚框数)
    # cls_loss 输出形状 (批量大小 * 总锚框数)，再 reshape 成 (批量大小, 总锚框数)
    # 然后对每个样本的所有锚框的类别损失求平均
    cls = cls_loss(cls_preds.reshape(-1, num_classes),
                   cls_labels.reshape(-1)).reshape(batch_size, -1).mean(dim=1)

    # 计算边界框损失
    # bbox_preds * bbox_masks 和 bbox_labels * bbox_masks确保只计算掩码指示的部分
    # bbox_loss 输出形状 (批量大小, 总锚框数 * 4)
    # 然后对每个样本的所有锚框的边界框损失求平均（这里是 .mean(dim=1)，原文可能是对所有元素求和再除以正样本数，但这里实现是求均值）
    # 注意：原始代码 bbox_loss(bbox_preds * bbox_masks, bbox_labels * bbox_masks).mean(dim=1)
    # 意味着它对每个样本的 (总锚框数*4) 个元素的L1损失求平均，如果 bbox_masks 很多是0，这会拉低平均值。
    # 通常L1损失只对正样本计算，然后除以正样本数量。
    # 假设 bbox_masks 已经正确处理了这一点，使得非正样本的 bbox_preds * bbox_masks 和 bbox_labels * bbox_masks 均为0。
    bbox = bbox_loss(bbox_preds * bbox_masks,
                     bbox_labels * bbox_masks).mean(dim=1) # 原文实现

    return cls + bbox # 返回类别损失和边界框损失之和
```

对于评价函数：

- **类别预测**：我们可以沿用分类任务中的**准确率**（Accuracy）来评价。
- **边界框预测**：由于偏移量使用了 $L_1$ 范数损失，我们使用**平均绝对误差**（Mean Absolute Error, MAE）来评价边界框预测的精确度。这些预测结果是基于生成的锚框及其预测的偏移量得到的最终边界框。

```python
def cls_eval(cls_preds, cls_labels):
    """
    评价类别预测的准确率。

    参数:
    cls_preds (Tensor): 类别预测，形状 (批量大小, 总锚框数, 类别数 + 1)。
    cls_labels (Tensor): 类别真实标签，形状 (批量大小, 总锚框数)。

    返回:
    float: 正确分类的锚框数量。
    """
    # cls_preds.argmax(dim=-1) 在最后一个维度（类别维度）上找到最大值的索引，即预测的类别
    # .type(cls_labels.dtype) 确保数据类型一致以便比较
    # (== cls_labels) 比较预测类别和真实类别是否相同
    # .sum() 计算正确分类的数量
    return float((cls_preds.argmax(dim=-1).type(
        cls_labels.dtype) == cls_labels).sum())

def bbox_eval(bbox_preds, bbox_labels, bbox_masks):
    """
    评价边界框预测的平均绝对误差 (MAE)。

    参数:
    bbox_preds (Tensor): 边界框偏移量预测。
    bbox_labels (Tensor): 边界框偏移量真实标签。
    bbox_masks (Tensor): 边界框掩码。

    返回:
    float: 边界框预测的绝对误差总和。
    """
    # torch.abs((bbox_labels - bbox_preds) * bbox_masks) 计算每个预测偏移量的绝对误差，并应用掩码
    # .sum() 计算所有这些绝对误差的总和
    return float((torch.abs((bbox_labels - bbox_preds) * bbox_masks)).sum())
```

### 训练模型

在训练循环中，对于每个小批量数据，我们需要执行以下步骤：

1.  **前向传播**：将图像输入模型，得到多尺度锚框 (`anchors`)、以及对这些锚框的类别预测 (`cls_preds`) 和边界框偏移量预测 (`bbox_preds`)。
2.  **目标分配（Target Assignment）**：根据真实的标签信息 `Y`（包含真实边界框及其类别），为模型生成的每个锚框分配一个类别标签 (`cls_labels`) 和一个边界框偏移量目标 (`bbox_labels`)。这个过程由 `multibox_target` 函数完成（其细节在[锚框](./anchor.md)章节有所涉及），它还会生成 `bbox_masks` 来指示哪些锚框是正样本，需要计算边界框损失。
3.  **计算损失**：使用上面定义的 `calc_loss` 函数，根据预测值和分配的真实目标值计算总损失。
4.  **反向传播与参数更新**：计算损失相对于模型参数的梯度，并使用优化器（`trainer`）更新模型参数。
5.  **记录评估指标**：计算并累积类别预测准确率和边界框 MAE 等评估指标。

为了代码简洁，下面的训练循环中没有包含在验证集上进行评估的部分。`Animator` 和 `Accumulator` 是 D2L 库中用于可视化训练过程和累积指标的辅助类。

```python
num_epochs = 20 # 训练的总轮数
timer = Timer()   # D2L 计时器

# D2L Animator 用于动态绘制训练过程中的指标
animator = Animator(xlabel='epoch', xlim=[1, num_epochs],
                        legend=['class error', 'bbox mae'])

net = net.to(device) # 确保模型在正确的设备上
for epoch in range(num_epochs):
    # Accumulator(4) 用于累积4个值：
    # metric[0]: 正确分类的锚框总数
    # metric[1]:参与分类的锚框总数
    # metric[2]: 边界框绝对误差总和
    # metric[3]: 参与边界框误差计算的锚框元素总数 (通常是正样本数 * 4)
    metric = Accumulator(4)
    net.train() # 设置模型为训练模式

    for features, target in train_iter: # 遍历训练数据加载器
        timer.start() # 开始计时
        trainer.zero_grad() # 清空之前的梯度

        X, Y = features.to(device), target.to(device) # 将数据移到指定设备

        # 1. 前向传播：生成多尺度锚框，并为每个锚框预测类别和偏移量
        anchors, cls_preds, bbox_preds = net(X)

        # 2. 目标分配：为每个锚框标注类别和偏移量
        # multibox_target 是核心函数，用于将真实边界框 (Y) 分配给锚框 (anchors)
        # 输出: bbox_labels (真实偏移量), bbox_masks (掩码), cls_labels (真实类别)
        bbox_labels, bbox_masks, cls_labels = multibox_target(anchors, Y)
        bbox_labels = bbox_labels.to(device) # 确保标签在同一设备
        bbox_masks = bbox_masks.to(device)
        cls_labels = cls_labels.to(device)

        # 3. 计算损失：根据类别和偏移量的预测和标注值计算损失函数
        l = calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels,
                      bbox_masks)

        # 4. 反向传播与参数更新
        l.mean().backward() # 对批量损失求平均，然后反向传播计算梯度
        trainer.step()      # 更新模型参数

        # 5. 记录评估指标
        metric.add(cls_eval(cls_preds, cls_labels), cls_labels.numel(), # 累加正确分类数和总分类锚框数
                   bbox_eval(bbox_preds, bbox_labels, bbox_masks), # 累加bbox绝对误差和
                   bbox_labels.numel()) # 累加参与bbox计算的元素总数 (N_positive_anchors * 4)

    # 计算当前epoch的类别错误率和边界框MAE
    cls_err = 1 - metric[0] / metric[1] # 类别错误率 = 1 - (正确数 / 总数)
    bbox_mae = metric[2] / metric[3]    # MAE = 总绝对误差 / 总参与元素数
    animator.add(epoch + 1, (cls_err, bbox_mae)) # 更新绘图

# 训练结束后打印最终的错误率和MAE
print(f'Class error {cls_err:.2e}, BBox MAE {bbox_mae:.2e}')
print(f'{len(train_iter.dataset) / timer.stop():.1f} examples/sec on '
      f'{str(device)}')
```

输出日志（示例）：

```log
Class error 3.22e-03, BBox MAE 3.16e-03
3353.9 examples/sec on cuda:0
```

## 预测目标

在模型训练完成后，我们进入**预测阶段**，目标是在新的图像中检测出所有我们感兴趣的目标。
下面，我们首先读取一张测试图像，对其进行预处理（例如，调整大小），并将其转换为卷积层期望的四维格式（批量大小, 通道数, 高, 宽）。

```python
# 读取测试图像 (例如，一张香蕉图片)
# torchvision.io.read_image 返回 (C, H, W) 格式的张量
X_test = torchvision.io.read_image('../img/banana.jpg').unsqueeze(0).float()
# unsqueeze(0) 增加一个批量维度，变为 (1, C, H, W)
# .float() 将数据类型转为浮点型

# 为了方便显示，我们也将图像转换为 (H, W, C) 格式，并转为长整型
img_display = X_test.squeeze(0).permute(1, 2, 0).long()
# squeeze(0) 移除批量维度
# permute(1, 2, 0) 将 (C, H, W) 转为 (H, W, C)
```

接下来，我们定义一个 `predict` 函数。这个函数执行以下操作：

1.  将模型设置为评估模式 (`net.eval()`)。这会关闭 Dropout 和 BatchNorm 的更新等只在训练时使用的行为。
2.  对输入图像 `X` 进行前向传播，得到锚框、类别预测和边界框偏移量预测。
3.  对类别预测应用 Softmax 函数，将其转换为概率分布 (`cls_probs`)。
4.  使用 `multibox_detection` 函数（该函数通常包含解码边界框和**非极大值抑制 NMS** 等步骤）：
    - **解码边界框**：将模型预测的偏移量应用到锚框上，得到最终的预测边界框坐标。
    - **非极大值抑制 (NMS)**：对于同一个目标，模型可能会输出多个高度重叠的边界框。NMS 是一种后处理技术，用于移除这些冗余的检测框，只保留置信度最高且不与更高置信度框过度重叠的框。
5.  筛选出有效的预测结果（例如，`multibox_detection` 可能用 -1 标记被抑制的框）。

```python
def predict(X_input):
    """
    使用训练好的SSD模型对输入图像进行目标检测预测。

    参数:
    X_input (Tensor): 输入图像张量，形状 (批量大小, C, H, W)。

    返回:
    Tensor: 检测到的目标的预测结果，通常包含 (类别索引, 置信度, x_min, y_min, x_max, y_max)。
    """
    net.eval() # 设置模型为评估模式
    # 前向传播获取预测结果
    anchors, cls_preds, bbox_preds = net(X_input.to(device))

    # 将类别预测转换为概率
    # cls_preds 形状 (B, N_anchors, N_classes+1)
    # F.softmax 在类别维度 (dim=2) 上计算 softmax
    # .permute(0, 2, 1) 将形状变为 (B, N_classes+1, N_anchors) 以符合 multibox_detection 的输入要求
    cls_probs = F.softmax(cls_preds, dim=2).permute(0, 2, 1)

    # multibox_detection 函数进行边界框解码和非极大值抑制 (NMS)
    # 输入: 类别概率, 边界框偏移量预测, 锚框
    # 输出: (批量大小, 最大检测数量, 6)，其中6列通常是 [类别id, 置信度, xmin, ymin, xmax, ymax]
    # 被抑制的框或低置信度的框的类别id可能被设为-1
    output = multibox_detection(cls_probs, bbox_preds, anchors)

    # 筛选有效的预测结果
    # output[0] 取出第一个（也是唯一一个）样本的预测结果
    # row[0] != -1 表示类别ID不是-1 (即有效的检测)
    idx = [i for i, row in enumerate(output[0]) if row[0] != -1]
    return output[0, idx] # 返回该样本所有有效检测的结果

# 对测试图像进行预测
output_preds = predict(X_test)
```

最后，我们定义一个 `display` 函数，用于将检测到的边界框可视化地绘制在原始图像上。这个函数会筛选出置信度高于某个阈值（例如 0.9）的边界框，并将它们显示出来。`show_bboxes` 是 D2L 库中的一个辅助函数，用于在图像上绘制边界框和标签。

```python
def display(img_to_show, detected_output, conf_threshold):
    """
    在图像上显示检测到的边界框。

    参数:
    img_to_show (Tensor or ndarray): 要显示的图像。
    detected_output (Tensor): predict 函数的输出，包含检测到的目标信息。
    conf_threshold (float): 置信度阈值，只显示高于此阈值的检测结果。
    """
    set_figsize((5, 5)) # D2L 辅助函数，设置图像显示大小
    fig = plt.imshow(img_to_show.cpu()) # 显示图像，确保在CPU上

    for row in detected_output: # 遍历每个检测到的目标
        score = float(row[1]) # 获取置信度
        if score < conf_threshold: # 如果置信度低于阈值，则跳过
            continue

        # 获取图像的原始高度和宽度
        h, w = img_to_show.shape[0:2]
        # 边界框坐标通常是归一化的 (0到1之间)，需要乘以图像的实际宽高
        # row[2:6] 是 [xmin, ymin, xmax, ymax]
        # device=row.device 确保张量在同一设备上进行计算
        bbox_coords = [row[2:6] * torch.tensor((w, h, w, h), device=row.device)]

        # 使用 show_bboxes 函数绘制边界框
        # '%.2f' % score 将置信度格式化为两位小数的字符串
        # 'w' 表示标签文字颜色为白色
        show_bboxes(fig.axes, bbox_coords, '%.2f' % score, 'w')

# 显示检测结果，阈值为0.9
display(img_display, output_preds.cpu(), conf_threshold=0.9)
plt.show() # 显示图像
```

## 小结

- **单发多框检测（SSD）是一种高效的多尺度目标检测模型。** 它通过结合一个基础网络块和多个后续的多尺度特征块，能够在不同层级生成不同数量和不同大小的锚框。
- SSD 通过对这些锚框进行**类别预测**（判断锚框内是何种目标或背景）和**偏移量预测**（微调锚框位置以更精确地匹配目标），从而实现对不同大小目标的检测。
- 在训练 SSD 模型时，其**损失函数**是综合了锚框的类别预测损失（通常是交叉熵损失）和正类锚框的边界框偏移量预测损失（通常是 $L_1$ 损失）计算得出的。目标分配策略（如何将真实目标分配给锚框）是训练过程中的一个关键环节。
