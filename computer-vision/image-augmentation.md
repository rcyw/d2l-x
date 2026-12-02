# 图像增广：提升模型泛化能力的关键技术

## 引言：为什么需要图像增广？

[深度卷积神经网络（AlexNet）](../convolutional-modern/alexnet.md)的成功证明了大型数据集对于深度神经网络训练的重要性。然而，收集和标注大规模数据集成本高昂且耗时。**图像增广**技术通过对现有训练图像进行一系列随机变换，可以创造出视觉上相似但细节不同的新样本，从而实现两个关键目标：

1. **扩充训练数据**：通过变换生成更多样本，有效扩大训练集规模
2. **提高泛化能力**：通过引入随机变化，减少模型对特定图像特征的过度依赖

想象一下，如果我们的模型只学习到猫总是出现在图像中央，那么它可能无法识别位于边缘的猫。通过随机裁剪和移动，模型学会关注猫的本质特征，而非其位置。同理，通过调整亮度和颜色，模型能在不同光照条件下依然准确识别对象。

图像增广就像是教会模型在"不同场景"中识别同一对象的能力，就如同人类能在各种环境下认出熟悉的事物一样。本节将详细介绍这项计算机视觉领域的基础技术。

```python
import torch
import torchvision
from torch import nn
import sys
import os

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# 导入计算机视觉相关工具包
from x.computer_vision.computer_vision import *
```

## 图像增广技术分类

图像增广方法可以分为几个主要类别，每类针对不同的图像特性：

1. **几何变换**：改变对象的位置、大小和形状（翻转、旋转、裁剪、缩放等）
2. **颜色变换**：调整图像的色彩属性（亮度、对比度、饱和度、色调等）
3. **噪声添加**：增加随机噪声以提高模型鲁棒性
4. **滤波与模糊**：应用不同的图像滤波器效果
5. **复合变换**：组合多种技术以获得更丰富的变化

下面我们将使用一张$400\times 500$像素的猫咪图像来演示各种增广效果。

```python
set_figsize()
img = Image.open('../img/cat1.jpg')
plt.imshow(img)
```

为了便于观察增广效果，我们定义一个辅助函数`apply`，它能对输入图像应用指定的增广方法多次，并将结果可视化展示：

```python
def apply(img, aug, num_rows=2, num_cols=4, scale=1.5):
    Y = [aug(img) for _ in range(num_rows * num_cols)]
    show_images(Y, num_rows, num_cols, scale=scale)
```

## 几何变换增广

### 翻转变换

**水平翻转**（左右镜像）是最基础且最常用的增广技术之一。这种变换之所以有效，是因为大多数对象的左右翻转不会改变其类别——比如猫的左右镜像仍然是猫。水平翻转可使模型学习到对象的对称特性，提高识别能力。

```python
# 随机水平翻转：每张图像有50%概率被翻转
apply(img, torchvision.transforms.RandomHorizontalFlip())
```

**垂直翻转**（上下镜像）则使用相对较少，因为在自然场景中，物体上下颠倒的情况较为罕见。例如，上下颠倒的房子在现实中几乎不存在。然而，对于某些特定场景（如卫星图像或医学图像），垂直翻转可能很有用，因为这些图像可能没有明确的"上下"方向。

```python
# 随机垂直翻转：每张图像有50%概率被翻转
apply(img, torchvision.transforms.RandomVerticalFlip())
```

### 随机裁剪与缩放

在实际场景中，感兴趣的对象可能出现在图像的任何位置，且大小各异。**随机裁剪**帮助模型学习识别不同位置和比例下的对象，减少对特定位置的依赖。

[池化层](../convolutional-neural-networks/pooling.md)可以在一定程度上提供位置不变性，但随机裁剪能更直接地训练模型适应对象位置和大小的变化。这种增广方法特别适合处理那些对象位置不固定的自然图像。

下面代码实现了一个复合变换，它首先随机裁剪原图的一部分区域，然后将该区域重新调整为固定大小：

```python
# 随机裁剪并调整大小
# scale参数控制裁剪区域占原图的比例范围：10%-100%
# ratio参数控制裁剪区域的宽高比范围：0.5-2之间
shape_aug = torchvision.transforms.RandomResizedCrop(
    (200, 200),    # 输出尺寸：高x宽
    scale=(0.1, 1),  # 裁剪区域占原图面积的比例范围
    ratio=(0.5, 2)   # 裁剪区域的宽高比范围
)
apply(img, shape_aug)
```

`scale`参数是调整裁剪强度的关键：

- 较小的下限（如 0.1）允许裁剪非常小的区域，这有助于模型学习对象的局部特征
- 较大的上限（如 1.0）保留了整体裁剪的可能性，确保模型也能学习对象的整体结构

`ratio`参数控制裁剪区域的形状变化，模拟不同视角下物体形状的变化。范围 0.5-2 意味着宽度可以是高度的一半到两倍。

## 颜色变换增广

颜色变换通过修改图像的色彩属性，帮助模型适应不同光照和色彩条件，减少对特定颜色的依赖。

### 亮度调整

亮度变化在现实场景中非常常见，如白天与夜晚的光照差异。通过随机调整亮度，模型能在各种光照条件下保持识别能力。

```python
# 随机调整亮度：变化范围为原亮度的50%-150%
apply(img, torchvision.transforms.ColorJitter(
    brightness=0.5,  # 亮度变化范围：原亮度的(1-0.5)到(1+0.5)倍
    contrast=0,      # 不调整对比度
    saturation=0,    # 不调整饱和度
    hue=0            # 不调整色调
))
```

### 色调调整

色调变化可以模拟不同色温下的图像效果，或者不同设备捕获的色彩差异。

```python
# 随机调整色调：变化范围为±0.5（色相环的一半）
apply(img, torchvision.transforms.ColorJitter(
    brightness=0,    # 不调整亮度
    contrast=0,      # 不调整对比度
    saturation=0,    # 不调整饱和度
    hue=0.5          # 色调变化范围：±0.5
))
```

### 综合颜色变换

在实际应用中，我们通常同时调整多个颜色属性，创造更丰富的变化效果：

```python
# 综合颜色调整：同时随机变化亮度、对比度、饱和度和色调
color_aug = torchvision.transforms.ColorJitter(
    brightness=0.5,  # 亮度变化范围：原亮度的50%-150%
    contrast=0.5,    # 对比度变化范围：原对比度的50%-150%
    saturation=0.5,  # 饱和度变化范围：原饱和度的50%-150%
    hue=0.5          # 色调变化范围：±0.5（色相环的一半）
)
apply(img, color_aug)
```

## 组合增广策略

实际训练中，我们通常组合多种增广技术以获得最佳效果。这种组合可以显著扩大数据的多样性，帮助模型学习更稳健的特征表示。

TorchVision 的`Compose`类可以方便地将多个变换串联在一起，按顺序应用：

```python
# 组合多种增广技术：首先尝试水平翻转，然后应用颜色变换，最后进行裁剪和缩放
augs = torchvision.transforms.Compose([
    torchvision.transforms.RandomHorizontalFlip(),  # 随机水平翻转
    color_aug,                                      # 颜色变换
    shape_aug                                       # 随机裁剪和缩放
])
apply(img, augs)
```

增广的应用顺序会影响最终结果。一般建议：

1. 先应用几何变换（如翻转、裁剪）
2. 再应用颜色变换（如亮度、对比度调整）
3. 最后应用归一化等预处理操作

## 在模型训练中应用图像增广

下面我们将在实际训练任务中应用图像增广技术。我们选择 CIFAR-10 数据集而非 Fashion-MNIST，因为 CIFAR-10 中的图像对象位置、大小和颜色更加多样化，更能体现增广的效果。

```python
# 获取并显示CIFAR-10数据集的前32张训练图像
all_images = torchvision.datasets.CIFAR10(train=True, root="../data",
                                          download=True)
show_images([all_images[i][0] for i in range(32)], 4, 8, scale=0.8);
```

### 训练与测试时的增广策略

在应用图像增广时，需要区分训练和测试阶段的处理方式：

- **训练阶段**：应用随机增广以增加数据多样性
- **测试阶段**：通常只应用确定性变换（如调整大小、归一化），不使用随机变换

这种区别很重要，因为在测试/推理时，我们希望模型的输出是确定性的，而不是受随机增广影响而变化。

```python
# 训练集增广策略：随机水平翻转 + 转换为张量
train_augs = torchvision.transforms.Compose([
     torchvision.transforms.RandomHorizontalFlip(),  # 随机水平翻转
     torchvision.transforms.ToTensor()               # 转换为张量并归一化到[0,1]
])

# 测试集只进行确定性变换，不使用随机增广
test_augs = torchvision.transforms.Compose([
     torchvision.transforms.ToTensor()  # 仅转换为张量并归一化
])
```

接下来定义数据加载函数，该函数将增广策略应用到数据集上：

```python
def load_cifar10(is_train, augs, batch_size):
    """加载CIFAR-10数据集并应用指定的增广策略"""
    dataset = torchvision.datasets.CIFAR10(root="../data", train=is_train,
                                           transform=augs, download=True)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                    shuffle=is_train, num_workers=get_dataloader_workers())
    return dataloader
```

### 模型训练

我们使用 ResNet-18 模型在 CIFAR-10 数据集上进行训练。为了加速训练过程，我们采用多 GPU 并行训练策略。

```python
#@save
def train_batch_ch13(net, X, y, loss, trainer, devices):
    """用多GPU进行小批量训练"""
    if isinstance(X, list):
        # 微调BERT中所需
        X = [x.to(devices[0]) for x in X]
    else:
        X = X.to(devices[0])
    y = y.to(devices[0])
    net.train()
    trainer.zero_grad()
    pred = net(X)
    l = loss(pred, y)
    l.sum().backward()
    trainer.step()
    train_loss_sum = l.sum()
    train_acc_sum = accuracy(pred, y)
    return train_loss_sum, train_acc_sum
#@save
def train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs,
               devices=try_all_gpus()):
    """用多GPU进行模型训练"""
    timer, num_batches = Timer(), len(train_iter)
    animator = Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 1],
                            legend=['train loss', 'train acc', 'test acc'])
    net = nn.DataParallel(net, device_ids=devices).to(devices[0])
    for epoch in range(num_epochs):
        # 4个维度：储存训练损失，训练准确度，实例数，特点数
        metric = Accumulator(4)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            l, acc = train_batch_ch13(
                net, features, labels, loss, trainer, devices)
            metric.add(l, acc, labels.shape[0], labels.numel())
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], metric[1] / metric[3],
                              None))
        test_acc = evaluate_accuracy_gpu(net, test_iter)
        animator.add(epoch + 1, (None, None, test_acc))
    print(f'loss {metric[0] / metric[2]:.3f}, train acc '
          f'{metric[1] / metric[3]:.3f}, test acc {test_acc:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec on '
          f'{str(devices)}')
```

现在我们定义一个函数，将图像增广应用到训练过程中：

```python
batch_size, devices, net = 256, try_all_gpus(), resnet18(10, 3)

def init_weights(m):
    """使用Xavier均匀分布初始化模型权重"""
    if type(m) in [nn.Linear, nn.Conv2d]:
        nn.init.xavier_uniform_(m.weight)

net.apply(init_weights)  # 应用权重初始化

def train_with_data_aug(train_augs, test_augs, net, lr=0.001):
    """使用图像增广训练模型"""
    train_iter = load_cifar10(True, train_augs, batch_size)  # 应用训练增广
    test_iter = load_cifar10(False, test_augs, batch_size)   # 应用测试增广
    loss = nn.CrossEntropyLoss(reduction="none")
    trainer = torch.optim.Adam(net.parameters(), lr=lr)
    train_ch13(net, train_iter, test_iter, loss, trainer, 10, devices)
```

最后，我们使用之前定义的增广策略来训练模型：

```python
train_with_data_aug(train_augs, test_augs, net)
```

## 图像增广的进阶应用

除了本节介绍的基本增广方法外，还有许多更高级的技术可以进一步提升模型性能：

1. **自动增广（AutoAugment）**：通过强化学习自动搜索最优的增广策略组合
2. **混合增广（MixUp, CutMix）**：混合多张图像生成新样本
3. **对抗性增广**：添加微小扰动以提高模型对对抗攻击的鲁棒性
4. **特定领域增广**：针对医疗、遥感等特定领域设计的专用增广技术

这些高级技术通常在图像分类、物体检测和语义分割等任务中都能带来显著的性能提升。

## 小结

- 图像增广通过对训练数据进行随机变换，扩大数据集规模并提高模型泛化能力。
- 增广技术可分为几何变换（翻转、裁剪等）和颜色变换（亮度、对比度等）等类别。
- 在设计增广策略时，应考虑任务特点和数据集性质，选择合适的方法和参数。
- 训练时应用随机增广，而测试时通常只使用确定性变换，确保推理结果的一致性。
- 组合多种增广技术通常能获得比单一技术更好的效果。
- 现代深度学习框架提供了丰富的增广工具，方便实现各种增广策略。

## 练习

1. 在 CIFAR-10 数据集上，尝试更多的图像增广方法（如旋转、扭曲等），观察它们对模型性能的影响。
2. 探索不同增广参数对模型训练结果的影响。例如，尝试更大或更小的颜色抖动参数。
3. 比较仅使用水平翻转与组合多种增广方法的效果差异。
4. 实现一个混合增广方法（如 MixUp），并评估其性能。
5. 在一个自定义数据集上设计并测试适合该数据集特点的增广策略。

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_computer-vision/image-augmentation.md)。本篇为 D2L-x 整理的学习笔记。
