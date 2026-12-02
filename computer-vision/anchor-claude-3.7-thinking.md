# 锚框：目标检测的基础构建块

## 引言：理解目标检测的基本挑战

目标检测算法的核心任务是在图像中精确定位和识别感兴趣的对象。这一过程可分解为三个关键步骤：

1. 在图像中采样大量潜在区域
2. 判断这些区域中是否包含目标对象
3. 优化区域边界以更准确地匹配目标的*真实边界框*（ground-truth bounding box）

不同的目标检测模型采用不同的区域采样策略，本章我们将深入探讨一种被广泛应用的方法：**锚框**（anchor box）。

> 💡 **直观理解**：锚框就像是撒在图像上的"捕鱼网"，每个网格点都布置了多个不同形状大小的"网"，用来"捕获"图像中各种尺寸和形状的目标对象。

首先，设置环境并简化输出格式：

```python
import torch
import sys
import os

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# Import required functions: plt、set_figsize
from x.computer_vision.computer_vision import *

torch.set_printoptions(2)  # 精简输出精度
```

## 锚框生成：理论基础与实现

### 锚框的数学定义

假设输入图像的高度为 $h$，宽度为 $w$。锚框的基本思想是以图像的每个像素为中心，生成具有不同形状的候选框。每个锚框由两个关键参数决定：

- **缩放比** $s \in (0, 1]$：控制锚框的整体大小
- **宽高比** $r > 0$：控制锚框的形状（胖瘦）

对于给定的缩放比 $s$ 和宽高比 $r$，锚框的宽度和高度可以通过以下公式计算：

$$w_{anchor} = hs\sqrt{r}$$
$$h_{anchor} = hs/\sqrt{r}$$

### 锚框尺寸公式的推导过程

这些公式的推导基于两个设计原则：

1. **面积约束**：相同缩放比 $s$ 的不同锚框应具有相等的面积
2. **比例关系**：锚框的宽高比 $r$ 定义为 $r = w_{anchor}/h_{anchor}$

推导步骤如下：

首先，确定锚框的面积与缩放比 $s$ 的关系：
$$\text{面积} = w_{anchor} \times h_{anchor} = (hs)^2$$

**为什么面积设为 $(hs)^2$？**

这个面积公式是算法设计者精心选择的约束条件，而非数学必然结果：

1. **设计思想**：将锚框的"大小"和"形状"两个特性解耦：

   - 缩放比 $s$ 专门负责控制锚框的总体大小（面积）
   - 宽高比 $r$ 专门负责控制锚框的形状（胖瘦），而不影响面积

2. **尺度因子选择**：

   - 使用图像高度 $h$ 作为基准，使锚框尺寸与图像尺寸自适应
   - 面积与 $s^2$ 成正比，确保缩放比变化能有效调整锚框大小
   - 当 $s=1$ 时锚框面积为 $h^2$，当 $s=0.5$ 时面积减少到 $0.25h^2$，变化明显

3. **算法优势**：
   - 简化锚框生成策略：可以独立调整形状或大小参数
   - 提高检测效率：相同面积的不同形状锚框可以覆盖相似大小但形状不同的目标
   - 便于多尺度检测：通过系统地改变 $s$ 可以创建覆盖不同大小目标的锚框体系

根据宽高比的定义 $r = w_{anchor}/h_{anchor}$，可得：

$$w_{anchor} = r \times h_{anchor}$$

联立两个方程求解：

$$w_{anchor} \times h_{anchor} = (hs)^2$$
$$w_{anchor} = r \times h_{anchor}$$

代入第二个方程到第一个：

$$(r \times h_{anchor}) \times h_{anchor} = (hs)^2$$
$$r \times h_{anchor}^2 = (hs)^2$$
$$h_{anchor}^2 = \frac{(hs)^2}{r}$$
$$h_{anchor} = \frac{hs}{\sqrt{r}}$$

同理求解锚框宽度：

$$w_{anchor} = r \times h_{anchor} = r \times \frac{hs}{\sqrt{r}} = hs\sqrt{r}$$

这种设计确保了：

- 相同缩放比的锚框具有相同的面积 $(hs)^2$
- 不同宽高比的锚框具有不同的形状，适合检测各种形状的目标

> 📝 **实例解析**：假设图像高度为 $100$ 像素，设定 $s=0.5, r=2$，则锚框宽为 $100 \times 0.5 \times \sqrt{2} \approx 70.7$ 像素，高为 $100 \times 0.5 / \sqrt{2} \approx 35.4$ 像素，形成一个宽大于高的矩形框。

### 锚框组合选择策略

要为每个像素生成多个锚框，我们需要设定一系列缩放比 $\{s_1, s_2, ..., s_n\}$ 和宽高比 $\{r_1, r_2, ..., r_m\}$。理论上，我们可以使用所有可能的 $(s_i, r_j)$ 组合，产生总共 $whnm$ 个锚框，但这在计算上代价太高。

为了权衡效率和覆盖性，实践中通常只使用以下组合：

$$(s_1, r_1), (s_1, r_2), \ldots, (s_1, r_m), (s_2, r_1), (s_3, r_1), \ldots, (s_n, r_1)$$

这种策略为每个像素生成 $n+m-1$ 个锚框，而不是完整的 $nm$ 个，大大减少了计算量。

### 锚框生成算法实现

下面是生成多个锚框的 `multibox_prior` 函数实现：

```python
#@save
def multibox_prior(data, sizes, ratios):
    """生成以每个像素为中心具有不同形状的锚框"""
    in_height, in_width = data.shape[-2:]
    device, num_sizes, num_ratios = data.device, len(sizes), len(ratios)
    boxes_per_pixel = (num_sizes + num_ratios - 1)
    size_tensor = torch.tensor(sizes, device=device)
    ratio_tensor = torch.tensor(ratios, device=device)

    # 为了将锚点移动到像素的中心，需要设置偏移量。
    # 因为一个像素的高为1且宽为1，我们选择偏移我们的中心0.5
    offset_h, offset_w = 0.5, 0.5
    steps_h = 1.0 / in_height  # 在y轴上缩放步长
    steps_w = 1.0 / in_width  # 在x轴上缩放步长

    # 生成锚框的所有中心点
    center_h = (torch.arange(in_height, device=device) + offset_h) * steps_h
    center_w = (torch.arange(in_width, device=device) + offset_w) * steps_w
    shift_y, shift_x = torch.meshgrid(center_h, center_w, indexing='ij')
    shift_y, shift_x = shift_y.reshape(-1), shift_x.reshape(-1)

    # 生成"boxes_per_pixel"个高和宽，
    # 之后用于创建锚框的四角坐标(xmin,xmax,ymin,ymax)
    w = torch.cat((size_tensor * torch.sqrt(ratio_tensor[0]),
                   sizes[0] * torch.sqrt(ratio_tensor[1:])))\
                   * in_height / in_width  # 处理矩形输入
    h = torch.cat((size_tensor / torch.sqrt(ratio_tensor[0]),
                   sizes[0] / torch.sqrt(ratio_tensor[1:])))
    # 除以2来获得半高和半宽
    anchor_manipulations = torch.stack((-w, -h, w, h)).T.repeat(
                                        in_height * in_width, 1) / 2

    # 每个中心点都将有"boxes_per_pixel"个锚框，
    # 所以生成含所有锚框中心的网格，重复了"boxes_per_pixel"次
    out_grid = torch.stack([shift_x, shift_y, shift_x, shift_y],
                dim=1).repeat_interleave(boxes_per_pixel, dim=0)
    output = out_grid + anchor_manipulations
    return output.unsqueeze(0)
```

### 实例演示

让我们加载一张包含猫和狗的图像，并使用不同的缩放比和宽高比生成锚框：

```python
img = plt.imread('../img/catdog.jpg')
h, w = img.shape[:2]

print(h, w)
X = torch.rand(size=(1, 3, h, w))
Y = multibox_prior(X, sizes=[0.75, 0.5, 0.25], ratios=[1, 2, 0.5])
print(Y.shape)
```

输出：

```
561 728
torch.Size([1, 2042040, 4])
```

输出显示图像尺寸为 561×728 像素，生成的锚框张量 `Y` 形状为 [1, 2042040, 4]，表示批量大小为 1，共生成了 2,042,040 个锚框，每个锚框用 4 个坐标值表示。

我们可以改变锚框张量的形状，以便更容易查看特定像素位置的锚框：

```python
boxes = Y.reshape(h, w, 5, 4)
print(boxes[250, 250, 0, :])
```

输出：

```
tensor([0.06, 0.07, 0.63, 0.82])
```

这四个值表示以(250, 250)像素为中心的第一个锚框的坐标：左上角坐标(0.06, 0.07)和右下角坐标(0.63, 0.82)，坐标值已归一化（除以了图像宽度和高度）。

### 锚框可视化

下面定义一个函数用于在图像上绘制锚框：

```python
#@save
def show_bboxes(axes, bboxes, labels=None, colors=None):
    """显示所有边界框"""
    def _make_list(obj, default_values=None):
        if obj is None:
            obj = default_values
        elif not isinstance(obj, (list, tuple)):
            obj = [obj]
        return obj

    labels = _make_list(labels)
    colors = _make_list(colors, ['b', 'g', 'r', 'm', 'c'])
    for i, bbox in enumerate(bboxes):
        color = colors[i % len(colors)]
        rect = bbox_to_rect(bbox.detach().numpy(), color)
        axes.add_patch(rect)
        if labels and len(labels) > i:
            text_color = 'k' if color == 'w' else 'w'
            axes.text(rect.xy[0], rect.xy[1], labels[i],
                      va='center', ha='center', fontsize=9, color=text_color,
                      bbox=dict(facecolor=color, lw=0))
```

绘制以(250, 250)为中心的所有锚框：

```python
set_figsize()
bbox_scale = torch.tensor((w, h, w, h))
fig = plt.imshow(img)
show_bboxes(fig.axes, boxes[250, 250, :, :] * bbox_scale,
            ['s=0.75, r=1', 's=0.5, r=1', 's=0.25, r=1', 's=0.75, r=2',
             's=0.75, r=0.5'])
```

从可视化结果可以看到，蓝色的锚框（`s=0.75, r=1`）正好围绕着图像中的狗，这说明合适的锚框参数设置对于成功检测目标是非常重要的。

## 交并比（IoU）：精确衡量框的重叠度

### IoU 的概念与几何意义

如何衡量一个锚框与目标的真实边界框的匹配程度？这里引入**交并比**（Intersection over Union，IoU）这一度量标准。

IoU 是两个边界框的相交面积与相并面积之比：

$$IoU = \frac{|A \cap B|}{|A \cup B|}$$

其中 $A$ 和 $B$ 分别代表两个边界框覆盖的区域。

> 🔍 **生活类比**：IoU 类似于比较两块重叠领地的共享程度。想象两个农场主的土地有部分重叠，IoU 就是重叠部分占两块土地总面积（去除重复计算）的比例。例如，如果两块土地各 100 平方米，重叠部分为 50 平方米，则 IoU = 50/(100+100-50) = 0.33。

IoU 取值范围为 $[0, 1]$：

- IoU = 0：两个框完全不重叠
- IoU = 1：两个框完全重合
- 通常认为 IoU ≥ 0.5 时，两个框有较好的重叠

![交并比是两个边界框相交面积与相并面积之比。](../img/iou.svg)

### IoU 计算的代码实现

下面的 `box_iou` 函数高效计算两组边界框之间的 IoU：

```python
#@save
def box_iou(boxes1, boxes2):
    """计算两个锚框或边界框列表中成对的交并比"""
    box_area = lambda boxes: ((boxes[:, 2] - boxes[:, 0]) *
                              (boxes[:, 3] - boxes[:, 1]))
    # boxes1,boxes2,areas1,areas2的形状:
    # boxes1：(boxes1的数量,4),
    # boxes2：(boxes2的数量,4),
    # areas1：(boxes1的数量,),
    # areas2：(boxes2的数量,)
    areas1 = box_area(boxes1)
    areas2 = box_area(boxes2)
    # inter_upperlefts,inter_lowerrights,inters的形状:
    # (boxes1的数量,boxes2的数量,2)
    inter_upperlefts = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    inter_lowerrights = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    inters = (inter_lowerrights - inter_upperlefts).clamp(min=0)
    # inter_areasandunion_areas的形状:(boxes1的数量,boxes2的数量)
    inter_areas = inters[:, :, 0] * inters[:, :, 1]
    union_areas = areas1[:, None] + areas2 - inter_areas
    return inter_areas / union_areas
```

## 锚框标注：从原始图像到训练数据

为了训练目标检测模型，我们需要为每个锚框分配两种标签：

1. **类别标签**：表示锚框包含的对象类别（如猫、狗等）或背景
2. **偏移量标签**：表示从锚框到其对应真实边界框的位置调整量

这一过程涉及两个关键步骤：① 将真实边界框分配给锚框，② 根据分配结果标记锚框的类别和偏移量。

### 真实边界框与锚框的匹配算法

给定一张图像中的锚框集合 $A_1, A_2, \ldots, A_{n_a}$ 和真实边界框集合 $B_1, B_2, \ldots, B_{n_b}$ (通常 $n_a \gg n_b$)，我们需要确定每个锚框应该被分配哪个真实边界框（如果有的话）。

分配算法如下：

1. 计算每个锚框与每个真实边界框之间的 IoU，形成 IoU 矩阵 $\mathbf{X} \in \mathbb{R}^{n_a \times n_b}$。
2. 对于每个真实边界框，找到与其 IoU 最大的锚框，并将该真实边界框分配给该锚框。这确保每个真实边界框至少有一个对应的锚框。
3. 对于剩余的锚框，如果其与某个真实边界框的 IoU 超过预设阈值（如 0.5），则将该真实边界框分配给它；否则将其标记为背景。

> 📊 **算法类比**：想象这是一个"招聘过程"。每个真实边界框是一个"岗位"，每个锚框是一个"应聘者"。首先让每个岗位选择最匹配的应聘者（确保岗位有人填补），然后对于剩下的应聘者，如果他们与某个岗位匹配度够高，也安排到相应岗位，否则标记为"备选"（背景）。

下面通过一个具体例子来说明分配过程。假设我们有一组锚框 $A_1, A_2, ..., A_9$ 和真实边界框 $B_1, B_2, B_3, B_4$，并已计算出它们之间的 IoU 矩阵 $\mathbf{X}$。分配过程如下：

1. **第一轮分配**：在矩阵 $\mathbf{X}$ 中找到最大值，假设为 $x_{23}$（第 2 行第 3 列）。这表示锚框 $A_2$ 与真实边界框 $B_3$ 的 IoU 最大。我们将 $B_3$ 分配给 $A_2$，然后将矩阵 $\mathbf{X}$ 的第 2 行和第 3 列标记为已处理（在下图左侧用灰色标记）。

2. **第二轮分配**：在剩余的元素中找到最大值，假设为 $x_{71}$。这表示在剩余的配对中，锚框 $A_7$ 与真实边界框 $B_1$ 的 IoU 最大。我们将 $B_1$ 分配给 $A_7$，并标记矩阵的第 7 行和第 1 列（下图中间）。

3. **第三轮分配**：继续在剩余元素中找最大值，假设为 $x_{54}$。将真实边界框 $B_4$ 分配给锚框 $A_5$，并标记相应的行和列。

4. **第四轮分配**：最后，在剩余元素中找到最大值 $x_{92}$，将 $B_2$ 分配给 $A_9$（下图右侧）。

5. **处理剩余锚框**：此时，所有真实边界框都已分配。对于剩余的锚框 $A_1, A_3, A_4, A_6, A_8$，我们检查它们与各个真实边界框的最大 IoU 是否超过阈值（如 0.5）。如果超过，则将相应的真实边界框分配给它；否则将其标记为背景类别。

以下图示展示了此算法的工作过程：

![将真实边界框分配给锚框。](../img/anchor-label.svg)

实现代码如下：

```python
#@save
def assign_anchor_to_bbox(ground_truth, anchors, device, iou_threshold=0.5):
    """将最接近的真实边界框分配给锚框"""
    num_anchors, num_gt_boxes = anchors.shape[0], ground_truth.shape[0]
    # 位于第i行和第j列的元素x_ij是锚框i和真实边界框j的IoU
    jaccard = box_iou(anchors, ground_truth)
    # 对于每个锚框，分配的真实边界框的张量
    anchors_bbox_map = torch.full((num_anchors,), -1, dtype=torch.long,
                                  device=device)
    # 根据阈值，决定是否分配真实边界框
    max_ious, indices = torch.max(jaccard, dim=1)
    anc_i = torch.nonzero(max_ious >= iou_threshold).reshape(-1)
    box_j = indices[max_ious >= iou_threshold]
    anchors_bbox_map[anc_i] = box_j
    col_discard = torch.full((num_anchors,), -1)
    row_discard = torch.full((num_gt_boxes,), -1)
    for _ in range(num_gt_boxes):
        max_idx = torch.argmax(jaccard)
        box_idx = (max_idx % num_gt_boxes).long()
        anc_idx = (max_idx / num_gt_boxes).long()
        anchors_bbox_map[anc_idx] = box_idx
        jaccard[:, box_idx] = col_discard
        jaccard[anc_idx, :] = row_discard
    return anchors_bbox_map
```

### 锚框的类别和偏移量标注

一旦确定了锚框与真实边界框的匹配关系，我们可以：

1. 将匹配到真实边界框的锚框标记为相应的类别
2. 计算锚框到其匹配真实边界框的偏移量

对于偏移量的计算，我们采用一种标准化变换，使得不同尺寸和位置的框都能得到类似范围的偏移值，便于模型学习。

给定锚框 $A$ 和其匹配的真实边界框 $B$，其中心坐标分别为 $(x_a, y_a)$ 和 $(x_b, y_b)$，宽高分别为 $(w_a, h_a)$ 和 $(w_b, h_b)$，偏移量计算公式为：

$$
\begin{align}
\delta_x &= \frac{\frac{x_b - x_a}{w_a} - \mu_x}{\sigma_x} \\
\delta_y &= \frac{\frac{y_b - y_a}{h_a} - \mu_y}{\sigma_y} \\
\delta_w &= \frac{\log\frac{w_b}{w_a} - \mu_w}{\sigma_w} \\
\delta_h &= \frac{\log\frac{h_b}{h_a} - \mu_h}{\sigma_h}
\end{align}
$$

其中 $\mu_x = \mu_y = \mu_w = \mu_h = 0$ 是均值，$\sigma_x = \sigma_y = 0.1$ 和 $\sigma_w = \sigma_h = 0.2$ 是标准差。这些缩放因子使得网络更容易学习偏移量模式。

> 💡 **对数变换的意义**：对宽高取对数是为了捕捉相对变化而非绝对变化。例如，将宽度从 100 变为 110 像素与将宽度从 10 变为 11 像素的相对变化相同（都是增加 10%），通过取对数，这两种变化在偏移空间中的表示也会相近，使模型能够更好地泛化。

代码实现如下：

```python
#@save
def offset_boxes(anchors, assigned_bb, eps=1e-6):
    """对锚框偏移量的转换"""
    c_anc = box_corner_to_center(anchors)
    c_assigned_bb = box_corner_to_center(assigned_bb)
    offset_xy = 10 * (c_assigned_bb[:, :2] - c_anc[:, :2]) / c_anc[:, 2:]
    offset_wh = 5 * torch.log(eps + c_assigned_bb[:, 2:] / c_anc[:, 2:])
    offset = torch.cat([offset_xy, offset_wh], axis=1)
    return offset
```

结合前面的锚框分配，我们可以实现完整的标注函数 `multibox_target`：

```python
#@save
def multibox_target(anchors, labels):
    """使用真实边界框标记锚框"""
    batch_size, anchors = labels.shape[0], anchors.squeeze(0)
    batch_offset, batch_mask, batch_class_labels = [], [], []
    device, num_anchors = anchors.device, anchors.shape[0]
    for i in range(batch_size):
        label = labels[i, :, :]
        anchors_bbox_map = assign_anchor_to_bbox(
            label[:, 1:], anchors, device)
        bbox_mask = ((anchors_bbox_map >= 0).float().unsqueeze(-1)).repeat(
            1, 4)
        # 将类标签和分配的边界框坐标初始化为零
        class_labels = torch.zeros(num_anchors, dtype=torch.long,
                                   device=device)
        assigned_bb = torch.zeros((num_anchors, 4), dtype=torch.float32,
                                  device=device)
        # 使用真实边界框来标记锚框的类别。
        # 如果一个锚框没有被分配，标记其为背景（值为零）
        indices_true = torch.nonzero(anchors_bbox_map >= 0)
        bb_idx = anchors_bbox_map[indices_true]
        class_labels[indices_true] = label[bb_idx, 0].long() + 1
        assigned_bb[indices_true] = label[bb_idx, 1:]
        # 偏移量转换
        offset = offset_boxes(anchors, assigned_bb) * bbox_mask
        batch_offset.append(offset.reshape(-1))
        batch_mask.append(bbox_mask.reshape(-1))
        batch_class_labels.append(class_labels)
    bbox_offset = torch.stack(batch_offset)
    bbox_mask = torch.stack(batch_mask)
    class_labels = torch.stack(batch_class_labels)
    return (bbox_offset, bbox_mask, class_labels)
```

### 标注过程示例解析

让我们通过一个具体例子，理解锚框标注过程：

```python
ground_truth = torch.tensor([[0, 0.1, 0.08, 0.52, 0.92],  # 类别0（狗）及其边界框坐标
                         [1, 0.55, 0.2, 0.9, 0.88]])  # 类别1（猫）及其边界框坐标
anchors = torch.tensor([[0, 0.1, 0.2, 0.3], [0.15, 0.2, 0.4, 0.4],
                    [0.63, 0.05, 0.88, 0.98], [0.66, 0.45, 0.8, 0.8],
                    [0.57, 0.3, 0.92, 0.9]])  # 5个锚框

fig = plt.imshow(img)
show_bboxes(fig.axes, ground_truth[:, 1:] * bbox_scale, ['dog', 'cat'], 'k')
show_bboxes(fig.axes, anchors * bbox_scale, ['0', '1', '2', '3', '4']);
```

应用标注函数：

```python
labels = multibox_target(anchors.unsqueeze(dim=0),
                         ground_truth.unsqueeze(dim=0))
```

查看分配的类别标签：

```python
labels[2]
```

输出：

```
tensor([[0, 1, 2, 0, 2]])
```

这表示：

- 锚框 0 标记为背景（类别 0）
- 锚框 1 标记为狗（类别 1）
- 锚框 2 标记为猫（类别 2）
- 锚框 3 标记为背景（类别 0）
- 锚框 4 标记为猫（类别 2）

掩码张量（指示哪些偏移量需要计算损失）：

```python
labels[1]
```

输出：

```
tensor([[0., 0., 0., 0., 1., 1., 1., 1., 1., 1., 1., 1., 0., 0., 0., 0., 1., 1.,
         1., 1.]])
```

计算的偏移量：

```python
labels[0]
```

输出：

```
tensor([[-0.00e+00, -0.00e+00, -0.00e+00, -0.00e+00,  1.40e+00,  1.00e+01,
          2.59e+00,  7.18e+00, -1.20e+00,  2.69e-01,  1.68e+00, -1.57e+00,
         -0.00e+00, -0.00e+00, -0.00e+00, -0.00e+00, -5.71e-01, -1.00e+00,
          4.17e-06,  6.26e-01]])
```

## 非极大值抑制：精炼检测结果

在预测阶段，目标检测模型通常会生成大量候选边界框，很多可能围绕同一个目标。非极大值抑制算法可以有效地合并这些冗余预测。

### 从预测偏移量到边界框坐标

模型预测每个锚框的类别概率和偏移量。要将预测的偏移量转换回边界框坐标，我们需要进行逆变换：

```python
#@save
def offset_inverse(anchors, offset_preds):
    """根据带有预测偏移量的锚框来预测边界框"""
    anc = box_corner_to_center(anchors)
    pred_bbox_xy = (offset_preds[:, :2] * anc[:, 2:] / 10) + anc[:, :2]
    pred_bbox_wh = torch.exp(offset_preds[:, 2:] / 5) * anc[:, 2:]
    pred_bbox = torch.cat((pred_bbox_xy, pred_bbox_wh), axis=1)
    predicted_bbox = box_center_to_corner(pred_bbox)
    return predicted_bbox
```

### 非极大值抑制算法原理与实现

**非极大值抑制**（Non-Maximum Suppression，NMS）是一种精炼检测结果的技术。工作流程如下：

1. 对所有预测框按置信度（对应类别的预测概率）降序排序
2. 选择置信度最高的框 $B_1$ 作为保留框
3. 移除所有与 $B_1$ 的 IoU 超过阈值 $\epsilon$（如 0.5）的其他框
4. 在剩余框中，继续选择置信度最高的框 $B_2$ 作为下一个保留框
5. 移除所有与 $B_2$ 的 IoU 超过阈值的其他框
6. 重复步骤 4-5，直到处理完所有框

> 🧩 **算法比喻**：NMS 就像音乐选秀比赛。首先让得分最高的选手"晋级"，然后淘汰与这位选手风格过于相似的其他选手（即使他们也很优秀），接着从剩下的选手中选出下一位得分最高的，再淘汰与新晋级选手相似的参赛者，依此类推，最终留下一组各具特色的优秀选手。

NMS 实现代码：

```python
#@save
def nms(boxes, scores, iou_threshold):
    """对预测边界框的置信度进行排序"""
    B = torch.argsort(scores, dim=-1, descending=True)
    keep = []  # 保留预测边界框的指标
    while B.numel() > 0:
        i = B[0]
        keep.append(i)
        if B.numel() == 1: break
        iou = box_iou(boxes[i, :].reshape(-1, 4),
                      boxes[B[1:], :].reshape(-1, 4)).reshape(-1)
        inds = torch.nonzero(iou <= iou_threshold).reshape(-1)
        B = B[inds + 1]
    return torch.tensor(keep, device=boxes.device)
```

整合所有步骤的 `multibox_detection` 函数：

```python
#@save
def multibox_detection(cls_probs, offset_preds, anchors, nms_threshold=0.5,
                       pos_threshold=0.009999999):
    """使用非极大值抑制来预测边界框"""
    device, batch_size = cls_probs.device, cls_probs.shape[0]
    anchors = anchors.squeeze(0)
    num_classes, num_anchors = cls_probs.shape[1], cls_probs.shape[2]
    out = []
    for i in range(batch_size):
        cls_prob, offset_pred = cls_probs[i], offset_preds[i].reshape(-1, 4)
        conf, class_id = torch.max(cls_prob[1:], 0)
        predicted_bb = offset_inverse(anchors, offset_pred)
        keep = nms(predicted_bb, conf, nms_threshold)

        # 找到所有的non_keep索引，并将类设置为背景
        all_idx = torch.arange(num_anchors, dtype=torch.long, device=device)
        combined = torch.cat((keep, all_idx))
        uniques, counts = combined.unique(return_counts=True)
        non_keep = uniques[counts == 1]
        all_id_sorted = torch.cat((keep, non_keep))
        class_id[non_keep] = -1
        class_id = class_id[all_id_sorted]
        conf, predicted_bb = conf[all_id_sorted], predicted_bb[all_id_sorted]
        # pos_threshold是一个用于非背景预测的阈值
        below_min_idx = (conf < pos_threshold)
        class_id[below_min_idx] = -1
        conf[below_min_idx] = 1 - conf[below_min_idx]
        pred_info = torch.cat((class_id.unsqueeze(1),
                               conf.unsqueeze(1),
                               predicted_bb), dim=1)
        out.append(pred_info)
    return torch.stack(out)
```

### NMS 效果演示

让我们通过一个简单例子展示 NMS 的效果：

```python
anchors = torch.tensor([[0.1, 0.08, 0.52, 0.92], [0.08, 0.2, 0.56, 0.95],
                      [0.15, 0.3, 0.62, 0.91], [0.55, 0.2, 0.9, 0.88]])
offset_preds = torch.tensor([0] * anchors.numel())
cls_probs = torch.tensor([[0] * 4,  # 背景的预测概率
                      [0.9, 0.8, 0.7, 0.1],  # 狗的预测概率
                      [0.1, 0.2, 0.3, 0.9]])  # 猫的预测概率
```

绘制所有锚框及其预测类别和置信度：

```python
fig = plt.imshow(img)
show_bboxes(fig.axes, anchors * bbox_scale,
            ['dog=0.9', 'dog=0.8', 'dog=0.7', 'cat=0.9'])
```

应用非极大值抑制：

```python
output = multibox_detection(cls_probs.unsqueeze(dim=0),
                            offset_preds.unsqueeze(dim=0),
                            anchors.unsqueeze(dim=0),
                            nms_threshold=0.5)
print(output)
```

输出：

```
tensor([[[ 0.00,  0.90,  0.10,  0.08,  0.52,  0.92],
         [ 1.00,  0.90,  0.55,  0.20,  0.90,  0.88],
         [-1.00,  0.80,  0.08,  0.20,  0.56,  0.95],
         [-1.00,  0.70,  0.15,  0.30,  0.62,  0.91]]])
```

结果分析：

- 第一个和第二个框被保留：第一个框预测为狗(类别 0)，置信度 0.9；第二个框预测为猫(类别 1)，置信度 0.9
- 第三个和第四个框被抑制：标记为-1 表示背景，这是因为它们与保留框的 IoU 超过了阈值

可视化最终检测结果：

```python
fig = plt.imshow(img)
for i in output[0].detach().numpy():
    if i[0] == -1:
        continue
    label = ('dog=', 'cat=')[int(i[0])] + str(i[1])
    show_bboxes(fig.axes, [torch.tensor(i[2:]) * bbox_scale], label)
```

## 实践优化策略

在实际应用中，可以采用以下策略进一步提升目标检测性能：

1. **预过滤策略**

   - 在应用 NMS 前，先移除置信度低于阈值的候选框
   - 减少计算量，同时降低错误检测风险

2. **类别特定 NMS**

   - 对每个类别单独应用 NMS，而不是所有类别一起处理
   - 更好地处理不同类别目标重叠的情况

3. **改进的 NMS 变体**

   - **Soft-NMS**：不直接删除重叠框，而是根据 IoU 程度降低其置信度
   - **DIoU-NMS**：考虑框中心距离，更好地处理重叠目标

4. **锚框优化**

   - 基于数据集统计分析，定制锚框的尺寸和宽高比
   - 对特定应用场景，可以使用聚类方法自动确定最优锚框配置

5. **多尺度检测**
   - 使用特征金字塔结构，为不同大小的目标生成适合的锚框
   - 结合不同分辨率的特征图，提高检测性能

## 小结

- **锚框**是目标检测的基础构建块，提供了一种系统化方法来生成候选区域
- **锚框设计的核心理念**是将不同形状和大小的参考框预先定义在图像的每个位置，作为检测的起点

- **交并比(IoU)**是衡量边界框重叠程度的标准度量，是锚框匹配和 NMS 算法的核心指标

- **锚框标注过程**包括真实边界框分配和偏移量计算，为模型提供有效的监督信号

- **非极大值抑制(NMS)**算法通过消除冗余检测，生成简洁且准确的最终结果

通过合理设计锚框生成策略、标注方法和后处理技术，我们可以构建高效、准确的目标检测系统，适用于各种计算机视觉应用场景。

锚框技术的成功应用于 SSD 等经典算法中，证明了其在目标检测领域的重要性。随着技术发展，基于锚框的方法不断演进，但其核心思想仍然是现代目标检测系统的基础。
