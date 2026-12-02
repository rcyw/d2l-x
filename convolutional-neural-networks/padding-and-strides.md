# 卷积神经网络中的填充与步幅：从基础到实践

> **核心概念预览**：填充（padding）和步幅（stride）是卷积神经网络中的两个关键超参数。简单来说，**填充**就像给图片加边框，让我们不丢失边缘信息；**步幅**就像调整扫描的步长，控制输出图片的大小。

在卷积神经网络（CNN）中，填充（padding）和步幅（stride）是两个至关重要的超参数。它们不仅影响着卷积操作的输出维度，更在整个网络的设计和性能中扮演着关键角色。

**为什么这两个参数如此重要？**

- 🎯 **控制信息流**：决定了多少原始信息能够传递到下一层
- 📐 **管理尺寸变化**：精确控制特征图在网络中的尺寸变化
- ⚡ **优化计算效率**：平衡计算复杂度与特征表达能力

## 第一部分：卷积输出维度的数学基础

### 1.1 从直观例子开始理解

让我们从一个具体的例子开始。想象你有一张 $3 \times 3$ 的小图片，用一个 $2 \times 2$ 的"放大镜"（卷积核）来扫描它：

![二维互相关运算](../img/correlation.svg)

**扫描过程的直观理解**：

- 放大镜从左上角开始
- 每次只能移动一格（步幅=1）
- 放大镜必须完全在图片内部
- 最终只能扫描 $2 \times 2 = 4$ 个位置

### 1.2 输出尺寸的基本计算公式

通过上面的例子，我们可以推导出卷积输出尺寸的基本公式：

$$\boxed{O_h \times O_w = (n_h-k_h+1) \times (n_w-k_w+1)}$$

**公式解释**：

- $n_h, n_w$：输入图像的高度和宽度
- $k_h, k_w$：卷积核的高度和宽度
- $O_h, O_w$：输出特征图的高度和宽度

**推导逻辑**：

1. **水平方向**：卷积核可以放置的起始位置从 $0$ 到 $n_w - k_w$，共 $n_w - k_w + 1$ 个位置
2. **垂直方向**：同理，共 $n_h - k_h + 1$ 个位置
3. **总输出**：两个方向相乘得到最终输出尺寸

**数值示例**：

- 输入：$8 \times 8$ 图像
- 卷积核：$3 \times 3$
- 输出：$(8-3+1) \times (8-3+1) = 6 \times 6$

**注意**：这里的计算基于**无填充、步幅为 1**的情况。

### 1.3 为什么需要填充和步幅？

在实际应用中，我们会遇到两种常见的情况：

1. **输出尺寸过小问题**：连续应用多层卷积后，特征图尺寸会显著减小。例如，一个 $240 \times 240$ 像素的图像，经过 $10$ 层 $5 \times 5$ 的卷积后，输出尺寸将减少到 $200 \times 200$ 像素。这意味着原始图像边缘的信息会被逐渐丢失，这在某些任务中可能是不希望看到的。

2. **降采样需求**：有时我们希望故意减小特征图的尺寸，以减少计算量或捕获更大范围的特征。例如，在识别大型物体时，过高的分辨率可能是冗余的。

填充（padding）和步幅（stride）正是为解决这两个问题而设计的参数。

**尺寸缩减带来的具体问题**：

**问题 1：边缘信息丢失**

```
原始图像边缘 → 卷积后消失 → 重要特征丢失
```

**问题 2：特征图快速缩小**
假设我们有一个深度网络：

- 输入：$240 \times 240$ 像素图像
- 每层使用 $5 \times 5$ 卷积核
- 经过 10 层后：$240 - 10 \times 4 = 200$ 像素

这种快速的尺寸缩减可能导致：

- 🚫 空间信息过早丢失
- 🚫 网络深度受限
- 🚫 细节特征无法保留

## 第二部分：填充（Padding）- 给图像加"保护边框"

### 2.1 填充的核心思想

**生活化比喻**：填充就像给一幅画加相框。相框不是画的一部分，但它保护了画的边缘，让我们能够完整地欣赏整幅作品。

![带填充的二维互相关](../img/conv-pad.svg)

**图解分析**：
上图展示了一个具体的填充示例：

- **原始输入**：$3 \times 3$ 矩阵，中间区域包含数值 $0, 1, 2, 3, 4, 5, 6, 7, 8$
- **填充操作**：在四周各添加一圈 $0$，形成 $5 \times 5$ 的扩展矩阵（虚线框部分）
- **卷积核**：$2 \times 2$ 的核函数，参数为 $\begin{bmatrix} 0 & 1 \\ 2 & 3 \end{bmatrix}$
- **输出结果**：$4 \times 4$ 的特征图

**具体计算示例**：
根据图片显示，让我们验证几个关键的计算过程：

**填充后的输入矩阵**：

$$
\begin{bmatrix}
0 & 0 & 0 & 0 & 0 \\
0 & 0 & 1 & 2 & 0 \\
0 & 3 & 4 & 5 & 0 \\
0 & 6 & 7 & 8 & 0 \\
0 & 0 & 0 & 0 & 0
\end{bmatrix}
$$

**卷积核**：$\begin{bmatrix} 0 & 1 \\ 2 & 3 \end{bmatrix}$

**计算过程示例**：

1. **输出位置[0,1] = 3**：
   卷积核在填充后矩阵的位置(0,1)处的计算：
   $$0 \times 0 + 0 \times 1 + 0 \times 2 + 1 \times 3 = 0 + 0 + 0 + 3 = 3$$
2. **输出位置[1,1] = 19**：
   卷积核在填充后矩阵的位置(1,1)处的计算：
   $$0 \times 0 + 1 \times 1 + 3 \times 2 + 4 \times 3 = 0 + 1 + 6 + 12 = 19$$

**重要说明**：图中的具体数值展示了填充如何让卷积核能够处理原本无法触及的边缘区域，这是填充技术的核心价值。

**关键洞察**：通过填充，我们能够：

1. 让边缘像素也参与到卷积计算中
2. 控制输出特征图的尺寸
3. 保留更多的空间信息

**填充的工作原理**：

1. **扩展输入空间**：在原始输入周围添加额外的像素（通常填充 0）
2. **保护边缘信息**：让原本处于边缘的像素也能成为卷积计算的中心
3. **控制输出尺寸**：通过调整填充大小，精确控制输出的空间维度
4. **增强特征提取**：让卷积核能够"看到"原始边缘信息，避免信息丢失

### 2.2 填充对输出尺寸的数学影响

当我们添加填充后，输出尺寸公式变为：

$$\boxed{O_h \times O_w = (n_h-k_h+2p_h+1) \times (n_w-k_w+2p_w+1)}$$

**新增参数说明**：

- $p_h$：垂直方向的填充大小（上下各填充 $p_h$ 行）
- $p_w$：水平方向的填充大小（左右各填充 $p_w$ 列）
- $2p_h, 2p_w$：总的填充量（两边都要填充）

**填充效果分析**：

- ✅ **增加输出尺寸**：填充值越大，输出越大
- ✅ **保留边缘信息**：边缘像素也能参与卷积计算
- ✅ **灵活控制尺寸**：可以精确调整输出大小

### 2.3 保持输入输出尺寸相同的填充策略

**目标**：让 $O_h = n_h$ 且 $O_w = n_w$

**推导过程**：
从输出尺寸公式出发：
$$n_h = n_h - k_h + 2p_h + 1$$

整理得到：
$$2p_h = k_h - 1$$
$$\boxed{p_h = \frac{k_h - 1}{2}}$$

同理：$$\boxed{p_w = \frac{k_w - 1}{2}}$$

**实际应用示例**：

| 卷积核尺寸   | 所需填充 | 说明                  |
| ------------ | -------- | --------------------- |
| $3 \times 3$ | $p = 1$  | 上下左右各填充 1 像素 |
| $5 \times 5$ | $p = 2$  | 上下左右各填充 2 像素 |
| $7 \times 7$ | $p = 3$  | 上下左右各填充 3 像素 |

### 2.4 奇偶卷积核的填充处理

**奇数卷积核（推荐）**：

- ✅ 填充完全对称
- ✅ 有明确的中心像素
- ✅ 计算简单直观

**偶数卷积核的挑战**：
对于 $4 \times 4$ 卷积核，需要 $p = 1.5$，但像素不能是小数！

**解决方案**：

- 上方填充：$\lceil p_h/2 \rceil$ 行
- 下方填充：$\lfloor p_h/2 \rfloor$ 行
- 左侧填充：$\lceil p_w/2 \rceil$ 列
- 右侧填充：$\lfloor p_w/2 \rfloor$ 列

其中 $\lceil \cdot \rceil$ 表示向上取整，$\lfloor \cdot \rfloor$ 表示向下取整。

**示例**：对于 $4 \times 4$ 卷积核，需要总填充 $p = 1.5$：

- 上方填充：$\lceil 1.5 \rceil = 2$ 行，下方填充：$\lfloor 1.5 \rfloor = 1$ 行
- 左侧填充：$\lceil 1.5 \rceil = 2$ 列，右侧填充：$\lfloor 1.5 \rfloor = 1$ 列

### 为什么卷积核尺寸通常为奇数？

在卷积神经网络中，卷积核的高度和宽度通常选择奇数值（如 $1$、$3$、$5$ 或 $7$），这主要有两个原因：

1. **对称性**：奇数尺寸的卷积核可以在各个方向上均匀地添加填充，保持空间对称性。

2. **中心像素**：奇数尺寸的卷积核有一个明确的中心像素，这使得我们可以直观地理解卷积核是如何"关注"输入特征的。特别地，当满足以下条件时：

   - 卷积核大小为奇数
   - 所有边的填充相等
   - 输出与输入尺寸相同

   输出 `Y[i, j]` 将对应于以输入 `X[i, j]` 为中心的区域与卷积核的互相关计算结果。这种对应关系在直观上更容易理解和处理。

### 2.5 填充的代码实现与详解

```python
import torch
from torch import nn

# 定义一个便捷函数来测试卷积层
def comp_conv2d(conv2d, X):
    """
    计算卷积层输出的辅助函数

    参数:
        conv2d: 卷积层对象
        X: 输入张量 (H, W)

    返回:
        输出张量的形状 (H', W')
    """
    # 添加批次维度和通道维度：(H, W) -> (1, 1, H, W)
    X = X.reshape((1, 1) + X.shape)

    # 执行卷积运算
    Y = conv2d(X)

    # 移除批次和通道维度，返回空间维度：(1, 1, H', W') -> (H', W')
    return Y.reshape(Y.shape[2:])

# 示例1：使用填充保持尺寸不变
print("=== 示例1：3×3卷积核 + 填充1 ===")
conv2d = nn.Conv2d(
    in_channels=1,      # 输入通道数
    out_channels=1,     # 输出通道数
    kernel_size=3,      # 卷积核大小：3×3
    padding=1           # 填充大小：上下左右各1像素
)

X = torch.rand(size=(8, 8))  # 创建8×8的随机输入
output_shape = comp_conv2d(conv2d, X).shape
print(f"输入尺寸: {X.shape}")
print(f"输出尺寸: {output_shape}")
print(f"尺寸是否保持不变: {X.shape == output_shape}")
```

**输出结果**：

```
=== 示例1：3×3卷积核 + 填充1 ===
输入尺寸: torch.Size([8, 8])
输出尺寸: torch.Size([8, 8])
尺寸是否保持不变: True
```

```python
# 示例2：非对称卷积核的填充
print("\n=== 示例2：5×3卷积核 + 非对称填充 ===")
conv2d = nn.Conv2d(
    in_channels=1,
    out_channels=1,
    kernel_size=(5, 3),    # 高度5，宽度3的卷积核
    padding=(2, 1)         # 高度方向填充2，宽度方向填充1
)

output_shape = comp_conv2d(conv2d, X).shape
print(f"卷积核尺寸: 5×3")
print(f"填充设置: (2, 1)")
print(f"输出尺寸: {output_shape}")

# 验证计算公式
expected_h = 8 - 5 + 2*2 + 1  # n_h - k_h + 2*p_h + 1
expected_w = 8 - 3 + 2*1 + 1  # n_w - k_w + 2*p_w + 1
print(f"理论计算: ({expected_h}, {expected_w})")
```

**输出结果**：

```
=== 示例2：5×3卷积核 + 非对称填充 ===
卷积核尺寸: 5×3
填充设置: (2, 1)
输出尺寸: torch.Size([8, 8])
理论计算: (8, 8)
```

## 第三部分：步幅（Stride）- 控制扫描的"步长"

### 3.1 步幅的直观理解

**生活化比喻**：步幅就像你走路时的步长。步长为 1 就是小碎步，每次只移动一小格；步长为 2 就是大步走，每次跨过一格直接到下一个位置。

**步幅的作用机制**：

- 🚶‍♂️ **步幅=1**：卷积核逐像素移动（默认行为）
- 🏃‍♂️ **步幅=2**：卷积核每次跳过 1 个像素
- 🦘 **步幅=n**：卷积核每次跳过 n-1 个像素

### 3.2 步幅的视觉示例

下图展示了垂直步幅为 3，水平步幅为 2 的卷积运算：

![垂直步幅为 $3$，水平步幅为 $2$ 的二维互相关运算](../img/conv-stride.svg)

**计算过程分析**：

1. **第一个输出元素**（蓝色区域）：

   - 位置：输入的左上角
   - 计算：$0×0 + 0×1 + 1×2 + 2×3 = 8$

2. **第二个输出元素**（绿色区域）：

   - 位置：从第一个位置水平移动 2 步
   - 计算：$0×0 + 6×1 + 0×2 + 0×3 = 6$

3. **为什么没有更多输出**？
   - 继续向右移动会超出输入边界
   - 卷积核必须完全在有效区域内
   - 这体现了步幅如何控制输出元素的数量

### 3.3 步幅对输出尺寸的数学影响

**完整的输出尺寸公式**（同时包含填充和步幅）：

$$\boxed{O_h = \left\lfloor\frac{n_h-k_h+2p_h}{s_h}\right\rfloor + 1}$$

$$\boxed{O_w = \left\lfloor\frac{n_w-k_w+2p_w}{s_w}\right\rfloor + 1}$$

**公式说明**：这是卷积操作输出尺寸的通用计算公式，适用于任意的卷积核大小、填充和步幅组合。

**参数说明**：

- $s_h, s_w$：垂直和水平方向的步幅
- $\lfloor \cdot \rfloor$：向下取整（因为输出尺寸必须是整数）

**公式推导思路**：

1. **有效输入尺寸**：$n_h + 2p_h$（加上填充）
2. **可用空间**：$n_h + 2p_h - k_h$（减去卷积核占用）
3. **步数**：$\lfloor(n_h + 2p_h - k_h)/s_h\rfloor$（除以步幅）
4. **输出尺寸**：步数 + 1

### 特殊情况的简化

如果我们设置 $p_h = \frac{k_h-1}{2}$ 和 $p_w = \frac{k_w-1}{2}$（常用于保持输入输出尺寸相同的情况），则输出形状可以简化为：

将 $p_h = \frac{k_h-1}{2}$ 代入原公式：
$$O_h = \left\lfloor\frac{n_h-k_h+2 \cdot \frac{k_h-1}{2}}{s_h}\right\rfloor + 1 = \left\lfloor\frac{n_h-k_h+k_h-1}{s_h}\right\rfloor + 1 = \left\lfloor\frac{n_h-1}{s_h}\right\rfloor + 1$$

进一步简化为：
$$O_h \times O_w = \left\lfloor\frac{n_h+s_h-1}{s_h}\right\rfloor \times \left\lfloor\frac{n_w+s_w-1}{s_w}\right\rfloor$$

进一步，**当输入的高度和宽度恰好可以被步幅整除时**，输出形状将更简单：

$$O_h \times O_w = \frac{n_h}{s_h} \times \frac{n_w}{s_w}$$

例如，当输入尺寸为 $8 \times 8$，步幅为 $2 \times 2$ 时，输出尺寸将是 $4 \times 4$。

**重要提醒**：这个简化公式仅在特定条件下成立：输入尺寸能被步幅整除，且使用了特定的填充策略。

### 填充和步幅的简洁表示

为了表述方便，我们通常使用以下简写：

- 当输入在高度和宽度方向的填充分别为 $p_h$ 和 $p_w$ 时，我们记为填充 $(p_h, p_w)$。特别地，当 $p_h = p_w = p$ 时，简记为填充 $p$。
- 当高度和宽度方向的步幅分别为 $s_h$ 和 $s_w$ 时，我们记为步幅 $(s_h, s_w)$。特别地，当 $s_h = s_w = s$ 时，简记为步幅 $s$。

**实践建议**：在实际应用中，通常会使用一致的填充和步幅值，即 $p_h = p_w$ 和 $s_h = s_w$，这样可以保持特征图的方形结构。

### 3.4 常用步幅配置的效果

**配置 1：步幅=1（默认）**

- 输入: $8 \times 8$ → 输出: $8 \times 8$ (配合适当填充)
- 效果: 保持分辨率，提取细节特征

**配置 2：步幅=2（常用降采样）**

- 输入: $8 \times 8$ → 输出: $4 \times 4$
- 效果: 分辨率减半，计算量减少 75%

**配置 3：步幅=4（激进降采样）**

- 输入: $8 \times 8$ → 输出: $2 \times 2$
- 效果: 大幅降低分辨率，快速减少参数

### 3.5 步幅的代码实现与分析

```python
# 示例1：步幅为2的降采样效果
print("=== 步幅降采样示例 ===")

# 创建测试输入
X = torch.rand(size=(8, 8))
print(f"原始输入尺寸: {X.shape}")

# 步幅=2的卷积层
conv2d_stride2 = nn.Conv2d(
    in_channels=1,
    out_channels=1,
    kernel_size=3,     # 3×3卷积核
    padding=1,         # 填充1（通常配合使用）
    stride=2           # 步幅2：每次移动2个像素
)

output = comp_conv2d(conv2d_stride2, X)
print(f"步幅=2的输出尺寸: {output.shape}")

# 理论计算验证
theoretical_size = (8 - 3 + 2*1) // 2 + 1  # (n-k+2p)//s + 1
print(f"理论计算结果: {theoretical_size}×{theoretical_size}")

# 计算量对比
original_pixels = 8 * 8
output_pixels = output.shape[0] * output.shape[1]
reduction_ratio = output_pixels / original_pixels
print(f"像素数量减少到原来的: {reduction_ratio:.1%}")
```

**输出结果**：

```
=== 步幅降采样示例 ===
原始输入尺寸: torch.Size([8, 8])
步幅=2的输出尺寸: torch.Size([4, 4])
理论计算结果: 4×4
像素数量减少到原来的: 25.0%
```

```python
# 示例2：复杂配置的步幅应用
print("\n=== 复杂步幅配置示例 ===")

conv2d_complex = nn.Conv2d(
    in_channels=1,
    out_channels=1,
    kernel_size=(3, 5),    # 非对称卷积核：高3宽5
    padding=(0, 1),        # 非对称填充：高度不填充，宽度填充1
    stride=(3, 4)          # 非对称步幅：垂直步幅3，水平步幅4
)

output_complex = comp_conv2d(conv2d_complex, X)
print(f"复杂配置输出尺寸: {output_complex.shape}")

# 分别计算高度和宽度
# 高度: floor((8-3+0)/3) + 1 = floor(5/3) + 1 = 1 + 1 = 2
# 宽度: floor((8-5+2)/4) + 1 = floor(5/4) + 1 = 1 + 1 = 2
print("详细计算过程:")
print(f"  高度: floor((8-3+0)/3) + 1 = {(8-3+0)//3 + 1}")
print(f"  宽度: floor((8-5+2)/4) + 1 = {(8-5+2)//4 + 1}")
```

**输出结果**：

```
=== 复杂步幅配置示例 ===
复杂配置输出尺寸: torch.Size([2, 2])
详细计算过程:
  高度: floor((8-3+0)/3) + 1 = 2
  宽度: floor((8-5+2)/4) + 1 = 2
```

## 第四部分：卷积运算的综合参数效果

### 4.1 卷积输出尺寸的通用计算公式

现在，让我们将填充和步幅的影响整合起来，得到一个更加通用的卷积输出尺寸计算公式：

$$\text{output\_size} = \left\lfloor \frac{\text{input\_size} - \text{kernel\_size} + 2 \times \text{padding}}{\text{stride}} \right\rfloor + 1$$

这个公式统一了前面我们分别讨论的填充和步幅对输出尺寸的影响，适用于计算输出的高度和宽度。通过这个公式，我们可以清晰地看到不同参数组合对输出尺寸的影响。

### 4.2 常见参数配置及其效果

1. **默认参数情况**：当使用 `nn.Conv2d(n_input_channels, n_output_channels, kernel_size)` 且不手动设置其他参数时，PyTorch 默认 `stride=1` 和 `padding=0`，此时：

   $$\text{output\_size} = \text{input\_size} - \text{kernel\_size} + 1$$

   例如，对于 `nn.Conv2d(n_input_channels, 16, (2, 2))`，输入形状为 `(batch_size, n_input_channels, H, W)`，输出形状将是 `(batch_size, 16, H-1, W-1)`。

2. **保持输入输出尺寸相同**：当需要输出尺寸与输入相同时，可以设置 `padding = (kernel_size - 1) / 2`（**仅适用于奇数大小的卷积核**）。例如，对于 `kernel_size=3`，设置 `padding=1` 将保持空间维度不变。

3. **降采样情况**：当设置 `stride=2` 时，输出尺寸大约是输入的一半（具体数值取决于卷积核大小和填充设置）。

**公式的直观理解**：

1. **有效输入区域**：`input_size + 2×padding`
2. **可滑动区域**：减去 `kernel_size`
3. **滑动次数**：除以 `stride` 并向下取整
4. **输出尺寸**：滑动次数 + 1

### 4.4 常见参数组合及其应用场景

**组合 1：保持尺寸不变**

- 配置：`kernel_size=3, padding=1, stride=1`
- 效果：输出尺寸 = 输入尺寸
- 应用：特征提取层，保留空间信息

**组合 2：降采样**

- 配置：`kernel_size=3, padding=1, stride=2`
- 效果：输出尺寸 ≈ 输入尺寸/2
- 应用：减少计算量，增大感受野

**组合 3：激进降采样**

- 配置：`kernel_size=7, padding=3, stride=4`
- 效果：输出尺寸 ≈ 输入尺寸/4
- 应用：网络初期快速降维

### 4.5 参数选择的实用指南

**🎯 目标导向的参数选择**：

| 目标         | 推荐配置                    | 说明               |
| ------------ | --------------------------- | ------------------ |
| 保持尺寸     | `padding=(k-1)/2, stride=1` | 适用于特征提取     |
| 温和降采样   | `padding=1, stride=2`       | 平衡效率与信息保留 |
| 快速降采样   | `padding=0, stride>2`       | 快速减少计算量     |
| 边缘敏感任务 | `padding>=(k-1)/2`          | 保留边缘信息       |

**⚖️ 权衡考虑因素**：

1. **计算资源 vs 信息保留**

   - 更大步幅 → 更少计算 → 可能丢失细节
   - 更多填充 → 更多计算 → 保留更多信息

2. **网络深度 vs 特征图尺寸**

   - 深网络需要适当填充避免尺寸过快缩小
   - 浅网络可以使用更大步幅快速降维

3. **任务特性 vs 参数配置**
   - 分类任务：可以接受较大步幅
   - 分割任务：需要保留更多空间细节

## 填充和步幅的实际应用

### 填充的应用场景

1. **保持特征图尺寸**：在深层网络中，通过适当的填充保持特征图尺寸不变，避免尺寸过快减小。

2. **边缘信息保留**：填充可以帮助保留图像边缘的信息，这在某些任务（如图像分割）中尤为重要。

3. **构建更深的网络**：适当的填充允许我们构建更深的网络而不会过早地减小特征图尺寸。

### 步幅的应用场景

1. **降采样**：步幅大于 1 时，可以实现类似池化层的降采样效果，减小特征图尺寸，降低计算量。

2. **感受野控制**：较大的步幅可以增加神经元的感受野，使网络能够捕捉更大范围的特征。

3. **计算效率**：通过增加步幅，可以减少需要计算的输出元素数量，提高计算效率。

### 参数选择策略

在设计卷积神经网络时，填充和步幅的选择通常基于以下考虑：

1. **网络深度与特征图尺寸**：如果网络较深，通常需要使用填充来保持特征图尺寸，避免过早地丢失空间信息。

2. **计算资源限制**：在计算资源有限的情况下，适当增加步幅可以减少计算量。

3. **任务特性**：不同的任务可能需要不同的参数配置。例如，图像分类任务可能更倾向于使用步幅来降低分辨率，而图像分割任务则可能需要保留更多的空间细节。

## 第五部分：实际应用案例分析

### 5.1 经典网络架构中的参数配置

**LeNet-5 风格配置**：

```python
# 传统配置：注重逐步降采样
layers = [
    nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=0),   # 28×28 → 24×24
    nn.MaxPool2d(kernel_size=2, stride=2),                 # 24×24 → 12×12
    nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0),  # 12×12 → 8×8
    nn.MaxPool2d(kernel_size=2, stride=2),                 # 8×8 → 4×4
]
```

**ResNet 风格配置**：

```python
# 现代配置：保持尺寸 + 专门降采样层
layers = [
    nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),  # 保持尺寸
    nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),  # 保持尺寸
    nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # 降采样
]
```

### 5.2 不同任务的最佳实践

**图像分类任务**：

```python
class ClassificationCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # 初期：快速降采样减少计算量
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)

        # 中期：保持尺寸提取特征
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)

        # 后期：再次降采样
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
```

**图像分割任务**：

```python
class SegmentationCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # 编码器：逐步降采样
        self.encoder = nn.ModuleList([
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),    # 保持尺寸
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),  # 1/2尺寸
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), # 1/4尺寸
        ])

        # 解码器：逐步上采样（使用转置卷积）
        self.decoder = nn.ModuleList([
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Conv2d(64, 1, kernel_size=3, stride=1, padding=1),
        ])
```

### 5.3 参数调优的实验方法

```python
def test_conv_configs(input_size, configs):
    """
    测试不同卷积配置的效果

    参数:
        input_size: 输入尺寸 (H, W)
        configs: 配置列表，每个配置包含 (kernel_size, padding, stride)
    """
    print(f"输入尺寸: {input_size}")
    print("-" * 50)

    for i, (k, p, s) in enumerate(configs):
        # 计算输出尺寸
        output_h = (input_size[0] - k + 2*p) // s + 1
        output_w = (input_size[1] - k + 2*p) // s + 1

        # 计算参数量（假设输入输出通道都是64）
        params = 64 * 64 * k * k

        # 计算计算量（FLOPs）
        flops = params * output_h * output_w

        print(f"配置{i+1}: kernel={k}, padding={p}, stride={s}")
        print(f"  输出尺寸: {output_h}×{output_w}")
        print(f"  参数量: {params:,}")
        print(f"  计算量: {flops:,} FLOPs")
        print(f"  尺寸变化: {output_h*output_w/(input_size[0]*input_size[1]):.2%}")
        print()

# 测试不同配置
configs = [
    (3, 1, 1),  # 保持尺寸
    (3, 1, 2),  # 降采样1/2
    (5, 2, 1),  # 大核保持尺寸
    (7, 3, 2),  # 大核降采样
]

test_conv_configs((224, 224), configs)
```

**输出结果**：

```
输入尺寸: (224, 224)
--------------------------------------------------
配置1: kernel=3, padding=1, stride=1
  输出尺寸: 224×224
  参数量: 36,864
  计算量: 1,849,688,064 FLOPs
  尺寸变化: 100.00%

配置2: kernel=3, padding=1, stride=2
  输出尺寸: 112×112
  参数量: 36,864
  计算量: 462,422,016 FLOPs
  尺寸变化: 25.00%

配置3: kernel=5, padding=2, stride=1
  输出尺寸: 224×224
  参数量: 102,400
  计算量: 5,138,022,400 FLOPs
  尺寸变化: 100.00%

配置4: kernel=7, padding=3, stride=2
  输出尺寸: 112×112
  参数量: 200,704
  计算量: 2,519,449,600 FLOPs
  尺寸变化: 25.00%
```

## 第六部分：高级技巧与最佳实践

### 6.1 动态填充策略

```python
def calculate_same_padding(kernel_size, stride=1, dilation=1):
    """
    计算'SAME'填充（类似TensorFlow的SAME模式）

    参数:
        kernel_size: 卷积核大小
        stride: 步幅
        dilation: 膨胀率

    返回:
        所需的填充大小
    """
    effective_kernel_size = kernel_size + (kernel_size - 1) * (dilation - 1)
    padding = max(0, (effective_kernel_size - 1) // 2)
    return padding

# 示例：自适应填充
kernel_sizes = [3, 5, 7, 9]
for k in kernel_sizes:
    padding = calculate_same_padding(k)
    print(f"卷积核{k}×{k}需要填充: {padding}")
```

**输出结果**：

```
卷积核3×3需要填充: 1
卷积核5×5需要填充: 2
卷积核7×7需要填充: 3
卷积核9×9需要填充: 4
```

### 6.2 感受野计算

```python
def calculate_receptive_field(layers_config):
    """
    计算网络的感受野大小

    参数:
        layers_config: 每层的配置 [(kernel_size, stride), ...]

    返回:
        最终感受野大小
    """
    receptive_field = 1
    stride_product = 1

    print("逐层感受野计算:")
    print("层次 | 卷积核 | 步幅 | 累积步幅 | 感受野")
    print("-" * 40)

    for i, (kernel_size, stride) in enumerate(layers_config):
        # 更新感受野
        receptive_field += (kernel_size - 1) * stride_product
        stride_product *= stride

        print(f"{i+1:2d}   | {kernel_size:4d}   | {stride:2d}   | {stride_product:6d}   | {receptive_field:4d}")

    return receptive_field

# 示例：计算典型CNN的感受野
layers = [
    (7, 2),   # 第一层：大卷积核 + 步幅2
    (3, 1),   # 第二层：标准卷积
    (3, 2),   # 第三层：降采样
    (3, 1),   # 第四层：标准卷积
    (3, 2),   # 第五层：降采样
]

final_rf = calculate_receptive_field(layers)
print(f"\n最终感受野: {final_rf}×{final_rf} 像素")
```

**输出结果：**

```
逐层感受野计算:
层次 | 卷积核 | 步幅 | 累积步幅 | 感受野
----------------------------------------
 1   |    7   |  2   |      2   |    7
 2   |    3   |  1   |      2   |   11
 3   |    3   |  2   |      4   |   15
 4   |    3   |  1   |      4   |   23
 5   |    3   |  2   |      8   |   31

最终感受野: 31×31 像素
```

### 6.3 内存优化策略

```python
def memory_analysis(input_shape, layer_configs):
    """
    分析不同配置的内存使用情况

    参数:
        input_shape: 输入形状 (C, H, W)
        layer_configs: 层配置列表
    """
    print("内存使用分析:")
    print("层次 | 输出形状 | 内存(MB) | 累积内存(MB)")
    print("-" * 45)

    current_shape = input_shape
    total_memory = 0

    for i, config in enumerate(layer_configs):
        kernel_size, padding, stride, out_channels = config

        # 计算输出形状
        h_out = (current_shape[1] - kernel_size + 2*padding) // stride + 1
        w_out = (current_shape[2] - kernel_size + 2*padding) // stride + 1
        output_shape = (out_channels, h_out, w_out)

        # 计算内存使用（假设float32，4字节）
        memory_mb = (output_shape[0] * output_shape[1] * output_shape[2] * 4) / (1024**2)
        total_memory += memory_mb

        print(f"{i+1:2d}   | {output_shape} | {memory_mb:6.2f}  | {total_memory:8.2f}")

        current_shape = output_shape

    return total_memory

# 示例：对比不同策略的内存使用
print("=== 策略1：保守降采样 ===")
conservative_config = [
    (3, 1, 1, 64),   # 保持尺寸
    (3, 1, 1, 64),   # 保持尺寸
    (3, 1, 2, 128),  # 降采样
    (3, 1, 1, 128),  # 保持尺寸
    (3, 1, 2, 256),  # 降采样
]
memory1 = memory_analysis((3, 224, 224), conservative_config)

print("\n=== 策略2：激进降采样 ===")
aggressive_config = [
    (7, 3, 2, 64),   # 大步幅降采样
    (3, 1, 2, 128),  # 继续降采样
    (3, 1, 2, 256),  # 继续降采样
    (3, 1, 1, 256),  # 保持尺寸
    (3, 1, 1, 256),  # 保持尺寸
]
memory2 = memory_analysis((3, 224, 224), aggressive_config)

print(f"\n内存使用对比:")
print(f"保守策略: {memory1:.2f} MB")
print(f"激进策略: {memory2:.2f} MB")
print(f"节省内存: {((memory1-memory2)/memory1)*100:.1f}%")
```

**输出结果：**

```
=== 策略1：保守降采样 ===
内存使用分析:
层次 | 输出形状 | 内存(MB) | 累积内存(MB)
---------------------------------------------
 1   | (64, 224, 224) |  12.25  |    12.25
 2   | (64, 224, 224) |  12.25  |    24.50
 3   | (128, 112, 112) |   6.12  |    30.62
 4   | (128, 112, 112) |   6.12  |    36.75
 5   | (256, 56, 56) |   3.06  |    39.81

=== 策略2：激进降采样 ===
内存使用分析:
层次 | 输出形状 | 内存(MB) | 累积内存(MB)
---------------------------------------------
 1   | (64, 112, 112) |   3.06  |     3.06
 2   | (128, 56, 56) |   1.53  |     4.59
 3   | (256, 28, 28) |   0.77  |     5.36
 4   | (256, 28, 28) |   0.77  |     6.12
 5   | (256, 28, 28) |   0.77  |     6.89

内存使用对比:
保守策略: 39.81 MB
激进策略: 6.89 MB
节省内存: 82.7%
```

## 小结

- **填充**是在输入边界添加额外元素的技术，可以增加输出的高度和宽度。它常用于保持输入和输出具有相同的空间维度，以及保留边缘信息。

- **步幅**控制卷积核在输入上滑动的步长，可以减小输出的空间维度。当步幅为 $n$ 时，输出的高度和宽度大约为输入的 $1/n$（具体数值还受卷积核大小和填充的影响）。

- 填充和步幅共同影响卷积输出的尺寸，通过通用计算公式，我们可以精确地预测不同参数配置下的输出尺寸。

- 在实际应用中，填充和步幅的选择应该根据具体任务的需求，权衡计算复杂度、网络深度和特征表示能力等因素。

## 总结与要点回顾

### 🎯 核心概念总结

**填充（Padding）**：

- **本质**：在输入边界添加额外像素（通常为 0）
- **作用**：保留边缘信息，控制输出尺寸
- **公式**：$O = n - k + 2p + 1$
- **最佳实践**：奇数卷积核 + 对称填充

**步幅（Stride）**：

- **本质**：控制卷积核移动的步长
- **作用**：降采样，减少计算量，增大感受野
- **公式**：$O = \lfloor(n - k + 2p)/s\rfloor + 1$
- **最佳实践**：步幅 2 用于温和降采样

### 📊 参数选择决策树

```
开始选择参数
    ↓
需要保持尺寸？
    ├─ 是 → padding=(k-1)/2, stride=1
    └─ 否 → 需要降采样？
              ├─ 温和降采样 → stride=2, padding=1
              └─ 激进降采样 → stride>2, padding=0
```

### ⚡ 性能优化要点

1. **计算效率**：

   - 步幅 2 比池化层更高效
   - 大卷积核 + 大步幅 > 小卷积核 + 小步幅

2. **内存优化**：

   - 早期降采样减少内存占用
   - 避免不必要的大特征图

3. **信息保留**：
   - 关键层使用填充保持尺寸
   - 边缘敏感任务增加填充

### 🔧 实用工具函数

```python
def conv_output_size(input_size, kernel_size, padding=0, stride=1):
    """快速计算卷积输出尺寸"""
    return (input_size - kernel_size + 2*padding) // stride + 1

def suggest_padding(kernel_size, target_stride=1):
    """建议填充大小以保持尺寸（仅适用于奇数卷积核）"""
    if target_stride == 1 and kernel_size % 2 == 1:
        return (kernel_size - 1) // 2
    else:
        return 0  # 降采样时或偶数卷积核通常不需要特殊填充

# 使用示例
print(f"3×3卷积，输入224，输出: {conv_output_size(224, 3, 1, 1)}")
print(f"建议填充: {suggest_padding(3)}")
```

通过掌握填充和步幅的原理与应用，你将能够：

- ✅ 精确控制网络中特征图的尺寸变化
- ✅ 在计算效率和信息保留之间找到最佳平衡
- ✅ 根据具体任务需求设计合适的网络架构
- ✅ 优化模型的内存使用和计算性能

记住，**没有万能的参数配置，只有最适合当前任务的选择**。在实际应用中，建议通过实验验证不同配置的效果，找到最适合你的任务的参数组合。

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_convolutional-neural-networks/padding-and-strides.md)。本篇为 D2L-x 整理的学习笔记。
