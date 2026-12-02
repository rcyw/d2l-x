# 目标检测数据集：理解与应用

## 引言：数据集的重要性

目标检测是计算机视觉的核心任务之一，它不仅需要识别图像中的对象（_图像分类_），还需要精确定位这些对象的位置（_目标定位_）。与图像分类领域拥有 MNIST 和 Fashion-MNIST 等经典小型数据集不同，目标检测领域缺少类似的小规模、适合快速实验的数据集。

为解决这一问题，我们专门设计并标注了一个简化的目标检测数据集——香蕉检测数据集。该数据集的创建过程如下：

1. 拍摄多角度的香蕉照片，生成 1000 张不同角度和大小的香蕉图像
2. 将这些香蕉图像随机放置在各种背景图片上
3. 为每个香蕉图像标注精确的边界框（Bounding Box）

这个数据集虽然简单，但包含了目标检测的基本元素：单一类别的目标、多样的目标位置、尺寸和角度，以及标准的边界框标注格式。

## 数据集下载与组织结构

香蕉检测数据集包含所有图像文件和相应的 CSV 标签文件，可以直接从互联网下载。该数据集按照标准的训练集/验证集结构进行组织。

```python
import os
import pandas as pd
import torch
import torchvision
import sys

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# Import required visualization functions
from x.computer_vision.computer_vision import *


DATA_HUB['banana-detection'] = (
    DATA_URL + 'banana-detection.zip',
    '5de26c8fce5ccdea9f91267273464dc968d20d72')
```

数据集具有以下结构：

- `bananas_train/`: 训练集文件夹
  - `images/`: 包含训练图像
  - `label.csv`: 训练图像的标签信息
- `bananas_val/`: 验证集文件夹
  - `images/`: 包含验证图像
  - `label.csv`: 验证图像的标签信息

每个 CSV 文件包含重要的标注信息：目标类别标签（香蕉）和边界框坐标（左上角和右下角的 x, y 坐标）。

## 数据加载与预处理

### 数据读取函数

首先，我们需要一个函数来读取香蕉检测数据集中的图像和对应的标签信息。`read_data_bananas` 函数实现了这一功能：

```python
#@save
def read_data_bananas(is_train=True):
    """读取香蕉检测数据集中的图像和标签"""
    data_dir = download_extract('banana-detection')
    csv_fname = os.path.join(data_dir, 'bananas_train' if is_train
                             else 'bananas_val', 'label.csv')
    csv_data = pd.read_csv(csv_fname)
    csv_data = csv_data.set_index('img_name')
    images, targets = [], []
    for img_name, target in csv_data.iterrows():
        images.append(torchvision.io.read_image(
            os.path.join(data_dir, 'bananas_train' if is_train else
                         'bananas_val', 'images', f'{img_name}')))
        # 这里的target包含（类别，左上角x，左上角y，右下角x，右下角y），
        # 其中所有图像都具有相同的香蕉类（索引为0）
        targets.append(list(target))
    return images, torch.tensor(targets).unsqueeze(1) / 256
```

函数实现了以下步骤：

1. 下载并解压数据集（如果尚未下载）
2. 根据是训练集还是验证集选择相应的标签文件
3. 读取 CSV 标签文件，并将图像名称设为索引
4. 遍历每个条目，读取相应的图像和标签信息
5. 处理标签信息：将其转换为 tensor 并进行尺寸调整
6. 将坐标值归一化到 0-1 范围内（除以 256）

### 自定义数据集类

有了数据读取函数，我们需要创建一个自定义数据集类来封装数据加载逻辑，并实现 PyTorch 的 `Dataset` 接口：

```python
#@save
class BananasDataset(torch.utils.data.Dataset):
    """一个用于加载香蕉检测数据集的自定义数据集"""
    def __init__(self, is_train):
        self.features, self.labels = read_data_bananas(is_train)
        print('read ' + str(len(self.features)) + (f' training examples' if
              is_train else f' validation examples'))

    def __getitem__(self, idx):
        return (self.features[idx].float(), self.labels[idx])

    def __len__(self):
        return len(self.features)
```

这个类实现了 PyTorch `Dataset` 接口的三个核心方法：

- `__init__`: 初始化方法，加载图像和标签
- `__getitem__`: 访问器方法，返回指定索引的样本（图像和标签）
- `__len__`: 返回数据集的大小

### 批量加载函数

最后，我们定义一个加载函数，它为训练集和验证集创建数据加载器，实现批量数据加载：

```python
#@save
def load_data_bananas(batch_size):
    """加载香蕉检测数据集"""
    train_iter = torch.utils.data.DataLoader(BananasDataset(is_train=True),
                                             batch_size, shuffle=True)
    val_iter = torch.utils.data.DataLoader(BananasDataset(is_train=False),
                                           batch_size)
    return train_iter, val_iter
```

此函数创建两个数据加载器实例：

- 训练集加载器：随机打乱数据（`shuffle=True`）
- 验证集加载器：按顺序加载数据

## 数据格式与边界框表示

让我们检查数据的格式，以便更好地理解数据加载过程：

```python
batch_size, edge_size = 32, 256
train_iter, _ = load_data_bananas(batch_size)
batch = next(iter(train_iter))
print(batch[0].shape, batch[1].shape)
```

输出：

```log
(torch.Size([32, 3, 256, 256]), torch.Size([32, 1, 5]))
```

这里我们可以看到：

1. **图像数据**：形状为 `[batch_size, channels, height, width]` = `[32, 3, 256, 256]`

   - 32 张图像
   - 3 个颜色通道（RGB）
   - 高度和宽度均为 256 像素

2. **标签数据**：形状为 `[batch_size, max_objects, 5]` = `[32, 1, 5]`
   - 32 张图像的标签
   - 每张图像最多有 1 个对象（`max_objects=1`，即香蕉）
   - 每个对象有 5 个属性值

### 标签格式详解

在目标检测任务中，标签格式比图像分类更为复杂。每个标签都是一个长度为 5 的数组，格式如下：

$$[class\_id, x_{min}, y_{min}, x_{max}, y_{max}]$$

其中：

- `class_id`：对象的类别 ID（在香蕉数据集中始终为 0）
- `(x_min, y_min)`：边界框左上角的坐标（归一化到 0-1 范围）
- `(x_max, y_max)`：边界框右下角的坐标（归一化到 0-1 范围）

需要注意的是，小批量处理要求每张图像具有相同数量的边界框。为了处理具有不同边界框数量的情况，通常会：

1. 确定数据集中单张图像最多包含的边界框数量 $m$
2. 对于边界框数量少于 $m$ 的图像，使用"填充边界框"（用 `class_id=-1` 标记）补齐

在香蕉数据集中，每张图像只有一个边界框（$m=1$），因此不需要进行填充。

## 数据可视化与理解

让我们通过可视化来直观理解数据集中的图像和边界框：

```python
imgs = (batch[0][0:10].permute(0, 2, 3, 1)) / 255
axes = show_images(imgs, 2, 5, scale=2)
for ax, label in zip(axes, batch[1][0:10]):
    show_bboxes(ax, [label[0][1:5] * edge_size], colors=['w'])
```

上面的代码：

1. 选择批量中的前 10 张图像
2. 重新排列维度顺序为 `[n, h, w, c]`（适合显示）
3. 将像素值从 0-255 范围归一化到 0-1 范围
4. 显示图像并在其上绘制边界框

通过可视化，我们可以观察到香蕉在图像中的多样性：

- 不同的旋转角度（水平、倾斜、垂直等）
- 不同的大小（占据图像的比例不同）
- 不同的位置（图像中的不同区域）
- 不同的背景（多样化的背景图像）

这种多样性对于训练稳健的目标检测模型至关重要，使模型能够在各种条件下识别和定位香蕉。

## 数据集增强与实际应用

虽然香蕉数据集是一个简化版的目标检测数据集，但它体现了真实世界数据集的几个重要特点：

1. **单一类别 vs 多类别**：香蕉数据集只有一个类别（香蕉），而实际应用中的数据集通常包含多个类别，如 COCO 数据集包含 80 个类别，PASCAL VOC 包含 20 个类别。

2. **目标密度**：每张图像中目标的数量也是不同的。香蕉数据集每张图像只有一个目标，而真实场景中，一张图像可能包含多个不同类别的对象。

3. **尺度变化**：目标在图像中的大小可能有很大变化，从占据整个图像的大物体到仅几个像素的小物体。

4. **遮挡处理**：实际应用中，物体可能被部分遮挡，这增加了检测的难度。

## 小结与关键点

- **数据结构**：目标检测数据集包含图像和对应的边界框标注，标注通常包括类别 ID 和边界框坐标。

- **数据格式**：边界框通常表示为 `[class_id, x_min, y_min, x_max, y_max]`，坐标值通常归一化到 0-1 范围。

- **数据加载**：目标检测的数据加载与图像分类类似，但需要考虑边界框的批量处理，包括可能的边界框填充。

- **应用扩展**：虽然香蕉数据集仅包含单一类别和每张图像一个目标，但其加载和处理逻辑可以扩展到更复杂的多类别、多目标检测数据集。

通过这个简单的香蕉检测数据集，我们可以快速测试和理解目标检测模型的基本工作流程，为处理更复杂的真实世界目标检测任务打下基础。
