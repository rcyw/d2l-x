# 目标检测和边界框

## 从分类到定位：计算机视觉的进阶

前面的章节（例如 [AlexNet](../convolutional-modern/alexnet.md) — [GoogLeNet](../convolutional-modern/googlenet.md)）介绍了各种图像分类模型。在图像分类任务中，我们假设图像中只有一个主要物体对象，我们只关注如何识别其类别。然而，现实世界的图像通常包含多个感兴趣的目标，我们不仅想知道它们的类别，还想获取它们在图像中的精确位置。在计算机视觉领域，这类任务被称为*目标检测*（object detection）或*目标识别*（object recognition）。

### 目标检测的实际应用

目标检测已渗透到多个关键领域中：

- **自动驾驶**：通过识别拍摄到的视频图像中的车辆、行人、交通标志、道路边界和各类障碍物来规划安全的行驶路线
- **机器人技术**：使机器人能够识别、定位并与周围环境中的物体进行交互
- **安防系统**：检测异常物体或行为，如未授权人员、可疑包裹或危险情况
- **零售分析**：跟踪商店中的顾客流动和产品摆放情况
- **医学影像**：定位并标识 CT 或 MRI 扫描中的异常组织或病变

接下来的章节将介绍几种用于目标检测的深度学习方法。我们首先需要解决的关键问题是：如何精确定义和表示目标的*位置*。

```python
import torch
import sys
import os

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# Import required functions
from x.computer_vision.computer_vision import *
```

## 实例探索：识别图像中的多个对象

下面加载我们将使用的示例图像。可以看到图像左边是一只狗，右边是一只猫。它们是这张图像里的两个主要目标，我们需要同时检测它们的位置和类别。

```python
set_figsize()
img = plt.imread('../img/catdog.jpg')
plt.imshow(img);
```

## 边界框：目标位置的直观表示

### 边界框的基本概念

在目标检测中，_边界框_（bounding box）是最常用的对象位置表示方法。想象一个恰好能包围目标的矩形"盒子"，这就是边界框的直观概念。边界框的优势在于其简单性和计算效率，与精确的像素级分割相比，边界框需要的参数更少，处理速度更快。

边界框有两种主要的表示方法：

1. **角点表示法**（Corner Representation）：使用矩形左上角和右下角的坐标点 $(x_1, y_1, x_2, y_2)$ 表示
2. **中心表示法**（Center Representation）：使用矩形中心点坐标加上宽度和高度 $(x_{center}, y_{center}, width, height)$ 表示

这两种表示方法各有优势：

- 角点表示法在裁剪操作中更为直接
- 中心表示法在计算 IoU（交并比）和进行尺度变换时通常更方便

### 边界框的坐标系统

在图像处理中，坐标系统的原点通常位于图像的左上角：

- $x$轴沿水平方向向右延伸
- $y$轴沿垂直方向向下延伸
- 坐标值通常以像素为单位

![边界框坐标系统示意图](../img/bbox-coord-system.svg)

### 边界框表示法的转换

下面定义两个函数，用于在两种表示法之间进行转换：

```python
#@save
def box_corner_to_center(boxes):
    """从（左上，右下）转换到（中间，宽度，高度）"""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    cx = (x1 + x2) / 2  # 中心x坐标为两个x坐标的平均值
    cy = (y1 + y2) / 2  # 中心y坐标为两个y坐标的平均值
    w = x2 - x1  # 宽度为两个x坐标之差
    h = y2 - y1  # 高度为两个y坐标之差
    boxes = torch.stack((cx, cy, w, h), axis=-1)
    return boxes

#@save
def box_center_to_corner(boxes):
    """从（中间，宽度，高度）转换到（左上，右下）"""
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx - 0.5 * w  # 左上x = 中心x - 一半宽度
    y1 = cy - 0.5 * h  # 左上y = 中心y - 一半高度
    x2 = cx + 0.5 * w  # 右下x = 中心x + 一半宽度
    y2 = cy + 0.5 * h  # 右下y = 中心y + 一半高度
    boxes = torch.stack((x1, y1, x2, y2), axis=-1)
    return boxes
```

这两个函数接受的输入参数`boxes`可以是：

- 长度为 4 的张量（单个边界框）
- 形状为$(n, 4)$的二维张量，其中$n$是边界框的数量（批量处理多个边界框）

### 实例应用：为图像中的对象标注边界框

下面根据事先测量的坐标信息为图像中的狗和猫定义边界框：

```python
# bbox是边界框的英文缩写
dog_bbox, cat_bbox = [60.0, 45.0, 378.0, 516.0], [400.0, 112.0, 655.0, 493.0]
```

我们可以通过进行两次转换（先转换到中心表示法，再转回角点表示法）来验证我们的转换函数是否正确：

```python
boxes = torch.tensor((dog_bbox, cat_bbox))
box_center_to_corner(box_corner_to_center(boxes)) == boxes
```

### 可视化边界框

为了直观展示边界框的效果，我们定义一个辅助函数`bbox_to_rect`，将我们的边界框格式转换为 Matplotlib 可识别的格式：

```python
#@save
def bbox_to_rect(bbox, color):
    """
    将边界框(左上x,左上y,右下x,右下y)格式转换成matplotlib格式：
    ((左上x,左上y),宽,高)
    """
    return plt.Rectangle(
        xy=(bbox[0], bbox[1]), width=bbox[2]-bbox[0], height=bbox[3]-bbox[1],
        fill=False, edgecolor=color, linewidth=2)
```

现在，我们可以在原始图像上绘制边界框，直观地检验它们是否准确包围了目标对象：

```python
fig = plt.imshow(img)
fig.axes.add_patch(bbox_to_rect(dog_bbox, 'blue'))
fig.axes.add_patch(bbox_to_rect(cat_bbox, 'red'));
```

## 边界框的实际应用

### 1. 边界框的选择考量

当标注或预测边界框时，需要考虑以下几点：

- **紧密度**：边界框应尽可能紧密地包围目标，但不应裁剪目标的任何部分
- **一致性**：在数据集标注时，应保持一致的标注标准
- **特殊情况**：对于被遮挡的物体，通常标注可见部分，或估计完整的边界框

### 2. 边界框的评估指标

评估目标检测算法性能的常用指标包括：

- **IoU（交并比）**：预测框与真实框重叠区域与并集区域的比值，计算公式为：

$$IoU = \frac{Area\,of\,Overlap}{Area\,of\,Union}$$

- **精确率和召回率**：基于特定 IoU 阈值（通常为 0.5）判断检测是否正确
- **AP（Average Precision）和 mAP（mean Average Precision）**：综合评估检测性能的指标

### 3. 边界框表示方法的选择建议

- 在目标跟踪任务中，中心表示法通常更适合，因为它便于建模目标的运动
- 在标注数据或处理图像裁剪时，角点表示法更为直观
- 在模型设计中，有些网络架构可能更适合特定的表示方法

## 小结与延伸思考

- 目标检测将分类任务扩展为同时解决"是什么"和"在哪里"的问题，显著增加了视觉识别系统的实用性
- 边界框是表示目标位置的简单有效方法，有角点表示和中心表示两种主要形式
- 两种表示形式可以通过简单的数学运算相互转换，适用于不同的应用场景

### 进阶方向

- 除了矩形边界框外，还有旋转边界框和多边形等更精确的位置表示方法
- 目标检测算法通常分为两阶段（如 R-CNN 系列）和单阶段（如 YOLO、SSD）两大类
- 现代目标检测算法的核心挑战包括小目标检测、密集场景检测和实时性能

在下一节中，我们将探讨如何通过深度学习模型预测这些边界框，以实现端到端的目标检测功能。

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_computer-vision/bounding-box.md)。本篇为 D2L-x 整理的学习笔记。
