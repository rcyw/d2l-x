# 微调：迁移学习的核心技术

## 数据规模挑战与迁移学习解决方案

在实际应用中，我们常常面临这样的困境：可用的训练数据量介于小型数据集（如 Fashion-MNIST 的 6 万张图像）和大型数据集（如 ImageNet 的 1000 万+图像）之间。例如，当我们需要构建一个识别不同类型椅子的系统时，虽然能够收集到比 Fashion-MNIST 更多的数据（如 100 种椅子，每种 1000 张图片），但这样的数据量依然远小于 ImageNet。

这种情况下会出现两个问题：

1. **模型容量与数据量不匹配**：为 ImageNet 设计的复杂模型可能在较小的数据集上过拟合
2. **准确性不足**：仅靠有限的训练样本，很难达到实际应用所需的准确率水平

虽然收集更多数据是一种直接解决方案，但这往往成本高昂且耗时。**迁移学习**提供了一种更高效的选择，它能将从大型源数据集学到的知识迁移到小型目标数据集上。例如，尽管 ImageNet 中大多数图像与椅子无关，但模型通过学习边缘、纹理、形状等通用视觉特征，依然能够帮助识别椅子。

## 微调：迁移学习的四步法

微调（fine-tuning）是迁移学习中最常用的技术，它遵循以下四个步骤：

![微调流程](../img/finetune.svg)

1. **预训练源模型**：在大规模源数据集（如 ImageNet）上训练神经网络模型
2. **创建目标模型**：复制源模型的设计和参数值（除输出层外），因为这些参数包含了通用的视觉特征知识
3. **替换输出层**：添加新的输出层，其输出单元数等于目标数据集的类别数，并随机初始化该层参数
4. **训练目标模型**：在目标数据集上训练模型，其中：

   - 输出层从零开始训练（使用较大学习率）
   - 其他层进行微调（使用较小学习率）

当目标数据集比源数据集小得多时，微调能显著提升模型的泛化能力，避免过拟合。

## 实战案例：热狗识别器

让我们通过一个实际案例来理解微调的实现过程。我们将构建一个热狗识别器——使用预训练的 ResNet 模型，在一个包含热狗和非热狗图像的小型数据集上进行微调。

```python
import os
import torch
import torchvision
from torch import nn
import sys

# 设置项目路径
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# 导入计算机视觉工具包
from x.computer_vision.computer_vision import *
```

### 数据集准备与预处理

我们使用的热狗数据集包含约 1400 张热狗图像（正类）和同等数量的其他食物图像（负类）。其中 1000 张用于训练，剩余部分用于测试。

```python
#@save
DATA_HUB['hotdog'] = (DATA_URL + 'hotdog.zip',
                      'fba480ffa8aa7e0febbb511d181409f899b9baa5')

data_dir = download_extract('hotdog')
```

数据集结构为两个主文件夹（train 和 test），每个主文件夹下有两个子文件夹（hotdog 和 not-hotdog）。我们使用 ImageFolder 类来加载这些数据：

```python
train_imgs = torchvision.datasets.ImageFolder(os.path.join(data_dir, 'train'))
test_imgs = torchvision.datasets.ImageFolder(os.path.join(data_dir, 'test'))
```

查看样本图像可以发现，图像的大小和纵横比各不相同，这反映了真实世界数据的多样性：

```python
hotdogs = [train_imgs[i][0] for i in range(8)]
not_hotdogs = [train_imgs[-i - 1][0] for i in range(8)]
show_images(hotdogs + not_hotdogs, 2, 8, scale=1.4);
```

### 图像增广与标准化

为提高模型泛化能力，我们应用了几种图像增广技术：

**训练集增广**：

- 随机裁剪并调整为 224×224 尺寸
- 随机水平翻转
- 通道标准化

**测试集处理**：

- 调整为 256×256 尺寸
- 中心裁剪得到 224×224 区域
- 通道标准化

通道标准化使用的是 ImageNet 的统计值，这有利于迁移学习，因为预训练模型就是用这些值训练的。

```python
# 标准化参数：基于ImageNet统计值
normalize = torchvision.transforms.Normalize(
    [0.485, 0.456, 0.406],  # RGB三通道的均值
    [0.229, 0.224, 0.225])  # RGB三通道的标准差

# 训练集增广流程
train_augs = torchvision.transforms.Compose([
    torchvision.transforms.RandomResizedCrop(224),  # 随机裁剪并调整大小
    torchvision.transforms.RandomHorizontalFlip(),  # 随机水平翻转
    torchvision.transforms.ToTensor(),              # 转换为张量并归一化到[0,1]
    normalize])                                     # 通道标准化

# 测试集处理流程
test_augs = torchvision.transforms.Compose([
    torchvision.transforms.Resize([256, 256]),      # 调整大小
    torchvision.transforms.CenterCrop(224),         # 中心裁剪
    torchvision.transforms.ToTensor(),              # 转换为张量
    normalize])                                     # 通道标准化
```

### 模型构建与参数设置

我们使用预训练的 ResNet-18 作为基础模型：

```python
pretrained_net = torchvision.models.resnet18(pretrained=True)
```

查看原始预训练模型的输出层，可以看到它设计用于 ImageNet 的 1000 类分类：

```python
pretrained_net.fc  # 输出：Linear(in_features=512, out_features=1000, bias=True)
```

现在，我们创建目标模型，保留预训练模型的所有层，但替换输出层：

```python
finetune_net = torchvision.models.resnet18(pretrained=True)
# 替换最后的全连接层，输出单元数从1000改为2（热狗/非热狗）
finetune_net.fc = nn.Linear(finetune_net.fc.in_features, 2)
# 使用Xavier初始化新层的权重
nn.init.xavier_uniform_(finetune_net.fc.weight);
```

### 微调训练策略

微调的核心在于对不同层使用不同的学习率：

```python
# 微调训练函数
def train_fine_tuning(net, learning_rate, batch_size=128, num_epochs=5,
                      param_group=True):
    # 数据加载器设置
    train_iter = torch.utils.data.DataLoader(
        torchvision.datasets.ImageFolder(os.path.join(data_dir, 'train'),
                                         transform=train_augs),
        batch_size=batch_size, shuffle=True)
    test_iter = torch.utils.data.DataLoader(
        torchvision.datasets.ImageFolder(os.path.join(data_dir, 'test'),
                                         transform=test_augs),
        batch_size=batch_size)

    devices = try_all_gpus()
    loss = nn.CrossEntropyLoss(reduction="none")

    # 关键点：差异化学习率设置
    if param_group:
        # 为预训练参数和新参数设置不同学习率
        params_1x = [param for name, param in net.named_parameters()
                    if name not in ["fc.weight", "fc.bias"]]
        trainer = torch.optim.SGD([
            {'params': params_1x},                        # 预训练参数：基础学习率
            {'params': net.fc.parameters(),
             'lr': learning_rate * 10}                    # 新层参数：10倍学习率
        ], lr=learning_rate, weight_decay=0.001)
    else:
        # 所有参数使用相同学习率（用于从头训练的对照组）
        trainer = torch.optim.SGD(net.parameters(),
                                  lr=learning_rate,
                                  weight_decay=0.001)

    # 训练模型
    train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

### 微调效果验证

我们使用较小的学习率对预训练模型进行微调：

```python
train_fine_tuning(finetune_net, 5e-5)  # 基础学习率5e-5，新层使用5e-4
```

输出显示微调模型达到了很好的性能：

```
loss 0.220, train acc 0.915, test acc 0.939
999.1 examples/sec on [device(type='cuda', index=0), device(type='cuda', index=1)]
```

为了对比，我们从头训练一个相同结构但参数随机初始化的模型：

```python
scratch_net = torchvision.models.resnet18()
scratch_net.fc = nn.Linear(scratch_net.fc.in_features, 2)
train_fine_tuning(scratch_net, 5e-4, param_group=False)  # 使用更大学习率
```

输出结果表明从头训练的模型性能较差：

```
loss 0.374, train acc 0.839, test acc 0.843
1623.8 examples/sec on [device(type='cuda', index=0), device(type='cuda', index=1)]
```

测试准确率对比：微调模型 93.9% vs 从头训练模型 84.3%，证明了微调的显著优势。

## 理论分析与实践指导

微调之所以有效，主要基于以下原理：

1. **特征迁移**：低层特征（如边缘、纹理）具有通用性，可跨任务迁移
2. **参数优化**：预训练参数提供了比随机初始化更好的起点
3. **样本效率**：利用预训练知识，减少了对大量训练样本的需求

实践建议：

- 目标数据集越小，保留越多的预训练层参数并使用越小的学习率
- 目标任务与源任务相似度越高，迁移效果越好
- 对于特定领域任务，可考虑使用领域相关的预训练模型而非通用模型

## 小结

- 迁移学习将源数据集的知识迁移到目标数据集，微调是其最常用的实现方式
- 微调的核心步骤：复制预训练模型结构和参数、替换输出层、使用差异化学习率进行训练
- 微调模型通常比从头训练的模型表现更好，特别是在目标数据集较小的情况下
- 实践中，预训练层使用小学习率微调，新增层使用大学习率从头训练

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_computer-vision/fine-tuning.md)。本篇为 D2L-x 整理的学习笔记。
