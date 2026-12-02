# 大模型中的数据类型：从二进制到 FP32、BF16、FP8、INT4、Tensor Core 与 Quantization

> 本文目标：循序渐进建立一个完整的数值表示模型，理解 FP32、FP16、BF16、FP8、INT8、INT4 为什么这样设计，以及它们在大模型训练、推理、Tensor Core、HBM、GEMM、Mixed Precision 和 Quantization 中分别扮演什么角色。
>
> 推荐阅读顺序：
>
> `二进制数字 → 整数 → 二进制小数 → 浮点数 → IEEE 754 → FP32 → FP16 → BF16 → FP8 → INT8/INT4 → Tensor Core → GEMM → Mixed Precision → 大模型训练/推理 → Quantization`

阅读路径：前置阅读 [TPU、GPU 与 H200：从计算芯片到大模型训练硬件的完整入门](ai-hardware-guide.md)，后续阅读 [GEMM、Tensor Core、HBM、Roofline 与 Prefill / Decode](gemm-roofline-prefill-decode.md)。

---

# 目录

1. 为什么要从 bit 开始理解 dtype
2. bit、Byte 与二进制
3. 整数是怎么用二进制表示的
4. 二进制小数到底怎么计算
5. 十进制小数如何转换成二进制
6. 为什么不能所有数字都直接使用整数
7. 什么是浮点数
8. IEEE 754：Sign、Exponent、Fraction
9. 6.5 如何完整转换成 FP32
10. 为什么 0.1 不能被二进制浮点数精确表示
11. Dynamic Range 与 Precision
12. FP32、FP16、BF16 的 bit 分配
13. 为什么 BF16 比 FP16 更适合大模型训练
14. Overflow、Underflow 与 Loss Scaling
15. 为什么 BF16 精度更低却经常更稳定
16. FP8：E4M3 与 E5M2
17. 为什么 H100/H200/Blackwell 重视 FP8
18. INT8、INT4 与 FP8 的本质区别
19. Quantization 中 Scale 到底在做什么
20. 为什么 INT4 依然可以保存大模型权重
21. Group-wise Quantization
22. Accumulation Precision
23. Tensor Core 与 CUDA Core
24. GEMM 中 A、B、Accumulator、Output 的 dtype
25. 大模型训练中的不同 dtype
26. 大模型推理中的不同 dtype
27. Mixed Precision Training
28. 训练与推理中的常见 dtype 组合
29. dtype、HBM、Memory Bandwidth、Tensor Core 的关系
30. 重新理解 Quantization
31. 完整知识树
32. 下一阶段学习建议

---

# 1. 为什么要从 bit 开始理解 dtype

在大模型里，经常能看到：

- FP32
- FP16
- BF16
- FP8
- INT8
- INT4

很多资料会直接告诉你：

- BF16 适合训练
- INT4 适合推理
- FP8 更快
- INT8 需要 Scale
- FP16 可能 Overflow
- Tensor Core 支持低精度矩阵乘法

但如果不知道一个数字究竟如何被编码成 bit，这些结论很容易变成死记硬背。

最重要的统一模型是：

> **dtype 的本质，是规定如何解释一串 bit。**

例如：

```text
01000001
```

这 8 个 bit 本身没有天然意义。

根据解释规则不同，它可以被认为是：

```text
无符号整数：65
ASCII 字符：A
某条机器指令的一部分
一个颜色通道
某种自定义编码
```

所以：

```text
bit = 原始存储状态
dtype = 对 bit 的解释方式
```

这是理解后面所有内容的起点。

---

# 2. bit、Byte 与二进制

## 2.1 bit

一个 bit 只有两种状态：

```text
0
1
```

两个 bit：

```text
00
01
10
11
```

一共：

```text
2² = 4
```

种状态。

8 bit：

```text
2⁸ = 256
```

种状态。

---

## 2.2 Byte

通常：

```text
1 Byte = 8 bit
```

所以：

```text
FP32 = 32 bit = 4 Byte
FP16 = 16 bit = 2 Byte
BF16 = 16 bit = 2 Byte
FP8  = 8 bit  = 1 Byte
INT8 = 8 bit  = 1 Byte
INT4 = 4 bit  = 0.5 Byte
```

这就是为什么 dtype 会直接影响模型显存。

例如 70B 参数：

```text
70B × 4 Byte  ≈ 280 GB   FP32
70B × 2 Byte  ≈ 140 GB   BF16
70B × 1 Byte  ≈ 70 GB    INT8 / FP8
70B × 0.5 Byte≈ 35 GB    INT4
```

这里暂时只计算权重本身，不包括：

- Scale
- Zero Point
- KV Cache
- Workspace
- Runtime Buffer
- Optimizer State

---

# 3. 整数是怎么用二进制表示的

十进制：

```text
572
```

实际上意味着：

```text
5 × 10²
+ 7 × 10¹
+ 2 × 10⁰
```

因为：

```text
10² = 100
10¹ = 10
10⁰ = 1
```

二进制完全一样，只不过底数从 10 变成 2。

例如：

```text
1101₂
```

表示：

```text
1 × 2³
+ 1 × 2²
+ 0 × 2¹
+ 1 × 2⁰
```

计算：

```text
8 + 4 + 0 + 1 = 13
```

因此：

```text
1101₂ = 13₁₀
```

---

## 3.1 二进制整数位置

可以直接记住：

```text
...   2³   2²   2¹   2⁰
      ↓    ↓    ↓    ↓
      8    4    2    1
```

例如：

```text
10110₂
```

就是：

```text
1×16
+0×8
+1×4
+1×2
+0×1

= 22
```

---

# 4. 二进制小数到底怎么计算

这一部分非常重要，因为 IEEE 754、Mantissa、Exponent 都建立在这里。

很多人能理解：

```text
101₂ = 5
```

但看到：

```text
0.1₂
```

就开始困惑。

其实整数和小数使用完全相同的规则。

---

## 4.1 先理解十进制小数

例如：

```text
572.34
```

展开：

```text
5 × 10²
+ 7 × 10¹
+ 2 × 10⁰
+ 3 × 10⁻¹
+ 4 × 10⁻²
```

其中：

```text
10⁻¹ = 1/10  = 0.1
10⁻² = 1/100 = 0.01
```

所以十进制的位置是：

```text
... 10²  10¹  10⁰ . 10⁻¹  10⁻²  10⁻³ ...
```

---

## 4.2 二进制小数

二进制同理：

```text
... 2²  2¹  2⁰ . 2⁻¹  2⁻²  2⁻³ ...
```

具体数值：

```text
2³  = 8
2²  = 4
2¹  = 2
2⁰  = 1

2⁻¹ = 1/2  = 0.5
2⁻² = 1/4  = 0.25
2⁻³ = 1/8  = 0.125
2⁻⁴ = 1/16 = 0.0625
2⁻⁵ = 1/32 = 0.03125
```

可以形成一条完整的位置表：

```text
...  8    4    2    1  .  0.5   0.25   0.125   0.0625 ...
     │    │    │    │      │      │       │
    2³   2²   2¹   2⁰     2⁻¹   2⁻²    2⁻³     2⁻⁴
```

---

## 4.3 为什么 `0.1₂ = 0.5₁₀`

因为：

```text
0.1₂
```

小数点右边第一位表示：

```text
2⁻¹
```

所以：

```text
0.1₂
=
1 × 2⁻¹
=
1/2
=
0.5₁₀
```

因此：

```text
0.5₁₀ = 0.1₂
```

注意：

```text
0.1₁₀ ≠ 0.1₂
```

因为：

```text
0.1₁₀ = 1 × 10⁻¹ = 0.1

0.1₂  = 1 × 2⁻¹  = 0.5
```

字符串虽然都是 `0.1`，但进制不同，意义完全不同。

---

## 4.4 更多例子

### `0.01₂`

```text
0.01₂
=
0×2⁻¹ + 1×2⁻²
=
1/4
=
0.25
```

所以：

```text
0.25₁₀ = 0.01₂
```

### `0.001₂`

```text
0.001₂
=
1×2⁻³
=
1/8
=
0.125
```

所以：

```text
0.125₁₀ = 0.001₂
```

### `0.11₂`

```text
0.11₂
=
1×2⁻¹
+
1×2⁻²

=
0.5 + 0.25

=
0.75
```

所以：

```text
0.75₁₀ = 0.11₂
```

### `0.101₂`

```text
0.101₂
=
1×2⁻¹
+
0×2⁻²
+
1×2⁻³

=
0.5 + 0 + 0.125

=
0.625
```

所以：

```text
0.625₁₀ = 0.101₂
```

---

# 5. 十进制小数如何转换成二进制

整数转换通常不断除 2。

小数部分则可以：

> 不断乘 2，每次读取结果的整数部分。

---

## 5.1 例子：0.625

开始：

```text
0.625 × 2 = 1.25
```

整数部分：

```text
1
```

第一位就是 `1`。

剩余小数：

```text
0.25
```

继续：

```text
0.25 × 2 = 0.5
```

整数部分：

```text
0
```

第二位是 `0`。

继续：

```text
0.5 × 2 = 1.0
```

整数部分：

```text
1
```

第三位是 `1`。

因此：

```text
0.625₁₀ = 0.101₂
```

---

## 5.2 为什么乘 2 能读出下一位

假设：

```text
x = 0.b₁b₂b₃...₂
```

展开：

```text
x =
b₁×2⁻¹
+
b₂×2⁻²
+
b₃×2⁻³
+ ...
```

乘 2：

```text
2x =
b₁×2⁰
+
b₂×2⁻¹
+
b₃×2⁻²
+ ...
```

于是第一位 `b₁` 被推到了整数位置。

所以每乘一次 2，就能读出下一位 bit。

---

## 5.3 完整例子：6.625

分成：

```text
6 + 0.625
```

整数：

```text
6₁₀ = 110₂
```

小数：

```text
0.625₁₀ = 0.101₂
```

合起来：

```text
6.625₁₀ = 110.101₂
```

验证：

```text
110.101₂

=
1×2²
+1×2¹
+0×2⁰
+1×2⁻¹
+0×2⁻²
+1×2⁻³

=
4+2+0+0.5+0+0.125

=
6.625
```

---

# 6. 为什么不能所有数字都直接使用整数

假设有 INT8：

```text
-128 ~ 127
```

它可以自然表示：

```text
3
50
-100
```

但不能自然表示：

```text
0.13
0.001
100000
```

一种方案是规定：

```text
真实值 = integer × 0.01
```

那么：

```text
13 → 0.13
35 → 0.35
```

这已经很像 Quantization。

但这里有一个根本矛盾。

如果 Scale 很小：

```text
Scale = 0.01
```

可以表示很精细的小数，但最大值只有：

```text
127 × 0.01 = 1.27
```

如果 Scale 很大：

```text
Scale = 1000
```

可以表示：

```text
127000
```

但最小刻度变成：

```text
1000
```

于是：

```text
0.1
0.01
1.5
```

都无法细致表达。

也就是说固定 bit 下存在：

```text
Range
VS
Precision
```

的冲突。

浮点数就是为了解决这个问题。

---

# 7. 什么是浮点数

先看十进制科学计数法：

```text
123000000
=
1.23 × 10⁸
```

而：

```text
0.00000123
=
1.23 × 10⁻⁶
```

我们把数字拆成：

```text
有效数字 × 数量级
```

二进制浮点数一样，只不过底数变成 2：

```text
有效数字 × 2^Exponent
```

例如：

```text
110.1₂
=
1.101₂ × 2²
```

为什么？

因为：

```text
1.101 × 2
=
11.01

再 ×2
=
110.1
```

所以 `×2²` 就是二进制小数点向右移动两位。

因此：

> Floating Point 的本质，就是让小数点的位置通过 Exponent 动态移动。

---

# 8. IEEE 754：Sign、Exponent、Fraction

现代浮点数一般可以理解为三部分：

```text
┌──────┬────────────┬────────────────────────┐
│ Sign │  Exponent  │ Fraction / Significand │
└──────┴────────────┴────────────────────────┘
```

---

## 8.1 Sign

表示正负：

```text
0 = 正
1 = 负
```

只需要一个 bit。

---

## 8.2 Exponent

Exponent 决定：

```text
× 2^多少
```

也就是数量级。

例如：

```text
1.101 × 2²
```

指数是：

```text
2
```

Exponent bit 越多：

```text
可以覆盖的数量级越广
```

这叫：

```text
Dynamic Range
```

---

## 8.3 Fraction / Significand

例如：

```text
1.101101...
```

后面保留越多 bit：

```text
数字越精细
```

这决定：

```text
Precision
```

工程中经常把 Fraction/Mantissa 混着叫。

严格来说：

- 存储字段通常叫 Fraction
- 完整有效数叫 Significand
- “Mantissa”是常见但略不严格的说法

---

# 9. 6.5 如何完整转换成 FP32

先把：

```text
6.5₁₀
```

转换成二进制。

整数部分：

```text
6 = 110₂
```

小数：

```text
0.5 = 0.1₂
```

所以：

```text
6.5 = 110.1₂
```

规范化：

```text
110.1₂
=
1.101₂ × 2²
```

于是：

```text
Sign        = 0
Exponent    = 2
Significand = 1.101
```

---

## 9.1 FP32 bit 分配

FP32：

```text
1 + 8 + 23 = 32 bit
```

结构：

```text
S EEEEEEEE FFFFFFFFFFFFFFFFFFFFFFF
1    8                23
```

---

## 9.2 Sign

6.5 是正数：

```text
Sign = 0
```

---

## 9.3 Exponent Bias

FP32 的 Exponent 并不是直接保存 2。

它使用 Bias：

```text
Bias = 127
```

实际指数：

```text
2
```

保存：

```text
2 + 127 = 129
```

129 的二进制：

```text
10000001₂
```

所以：

```text
Exponent = 10000001
```

---

## 9.4 Fraction

规范化形式：

```text
1.101
```

前面的 `1` 对 normal number 是默认存在的，不需要真的存。

所以只保存：

```text
101
```

后面补 0：

```text
10100000000000000000000
```

最终：

```text
0 | 10000001 | 10100000000000000000000
```

这就是 6.5 的 FP32 编码。

十六进制：

```text
0x40D00000
```

---

# 10. 为什么 0.1 不能被二进制浮点数精确表示

使用刚才的小数转换方法。

开始：

```text
0.1 × 2 = 0.2  → 0
0.2 × 2 = 0.4  → 0
0.4 × 2 = 0.8  → 0
0.8 × 2 = 1.6  → 1
0.6 × 2 = 1.2  → 1
0.2 × 2 = 0.4  → 0
...
```

开始循环：

```text
0.2 → 0.4 → 0.8 → 0.6 → 0.2
```

于是：

```text
0.1₁₀
=
0.0001100110011001100110011...₂
```

是无限循环二进制小数。

FP32 只有有限 Fraction bits：

```text
23 bit
```

所以只能：

```text
截断或舍入
```

因此计算机保存的不是数学意义上的精确 `0.1`，而是：

> 最接近 0.1 的某个可表示浮点数。

这就是经典：

```text
0.1 + 0.2
```

可能不严格等于：

```text
0.3
```

的根本原因。

---

## 10.1 为什么 0.5 可以精确表示

因为：

```text
0.5 = 1/2 = 2⁻¹
```

所以：

```text
0.1₂
```

一位就结束。

同理：

```text
0.25  = 1/4 = 2⁻² = 0.01₂
0.125 = 1/8 = 2⁻³ = 0.001₂
0.625 = 5/8       = 0.101₂
```

一般来说，如果一个分数约分后分母只包含 2 的因子，就能有限表示成二进制小数。

---

# 11. Dynamic Range 与 Precision

这是理解所有 FP dtype 的核心。

## 11.1 Dynamic Range

回答：

> 一个 dtype 能表示从多小到多大的数量级？

主要由：

```text
Exponent bits
```

决定。

---

## 11.2 Precision

回答：

> 两个非常接近的数字能不能区分？

主要由：

```text
Fraction bits
```

决定。

例如：

```text
1.0
1.0000001
```

想区分这种差距，就需要更多 Fraction bits。

---

## 11.3 bit budget 冲突

固定 bit 数：

```text
         bit budget
             │
      ┌──────┴───────┐
      ↓              ↓
 Exponent bits   Fraction bits
      │              │
      ↓              ↓
Dynamic Range    Precision
```

所以：

> 更多 Exponent → 更大的 Range  
> 更多 Fraction → 更高的 Precision

同样的 bit 预算下，两者需要做取舍。

---

# 12. FP32、FP16、BF16 的 bit 分配

| dtype | Sign | Exponent | Fraction | 总 bit |
|---|---:|---:|---:|---:|
| FP32 | 1 | 8 | 23 | 32 |
| FP16 | 1 | 5 | 10 | 16 |
| BF16 | 1 | 8 | 7 | 16 |

画出来：

```text
FP32

S EEEEEEEE FFFFFFFFFFFFFFFFFFFFFFF
1    8                23
```

```text
FP16

S EEEEE FFFFFFFFFF
1   5       10
```

```text
BF16

S EEEEEEEE FFFFFFF
1    8        7
```

最关键的区别：

```text
FP16：
5 exponent
10 fraction

BF16：
8 exponent
7 fraction
```

也就是：

```text
FP16 更偏 Precision

BF16 更偏 Dynamic Range
```

---

# 13. 为什么 BF16 比 FP16 更适合大模型训练

FP16 和 BF16 都是 16 bit。

但它们的设计哲学完全不同。

---

## 13.1 FP16

```text
1 Sign
5 Exponent
10 Fraction
```

优点：

```text
Fraction 多
→ 精度比较高
```

缺点：

```text
Exponent 少
→ Range 比较窄
```

---

## 13.2 BF16

```text
1 Sign
8 Exponent
7 Fraction
```

优点：

```text
Exponent 和 FP32 一样是 8 bit
→ Range 接近 FP32
```

缺点：

```text
Fraction 只有 7 bit
→ Precision 比 FP16 低
```

---

## 13.3 类比

FP16：

```text
一把刻度非常细的尺子
但是测量范围比较短
```

BF16：

```text
一把刻度略粗的尺子
但是能测量非常大的范围
```

深度学习训练往往更怕：

```text
数字直接超出范围
```

而不是：

```text
有一点 rounding noise
```

所以 BF16 经常更加稳定。

---

# 14. Overflow、Underflow 与 Loss Scaling

## 14.1 Overflow

FP16 最大有限值大约：

```text
65504
```

如果某次计算得到：

```text
100000
```

可能变成：

```text
Inf
```

然后：

```text
Inf
 ↓
后续计算
 ↓
NaN
```

训练可能直接崩溃。

---

## 14.2 Underflow

反过来，数字太小：

```text
0.00000000000001
```

如果 dtype 无法表达，可能舍入为：

```text
0
```

对于 Gradient 尤其危险。

假设：

```text
gradient = 0.00000001
```

低精度下变成：

```text
gradient = 0
```

那么：

```text
W = W - lr × gradient
```

就变成：

```text
W = W
```

这个方向没有学习到任何东西。

---

## 14.3 Loss Scaling

经典 FP16 Mixed Precision Training 会使用 Loss Scaling。

例如真实梯度：

```text
0.00000001
```

太小。

先放大 Loss：

```text
Loss × 65536
```

梯度也相应放大：

```text
0.00000001 × 65536
≈ 0.00065536
```

进入 FP16 更容易表达的区域。

之后再缩回来。

可以理解成：

```text
先放大数值范围
      ↓
低精度计算
      ↓
再除回原比例
```

这个思想与 Quantization Scale 已经非常接近。

---

# 15. 为什么 BF16 精度更低却经常更稳定

一个很常见的误解：

```text
Precision 越高
训练一定越稳定
```

并不完全成立。

训练有两类错误：

```text
A. 数字被轻微舍入
B. 数字直接 Overflow / Underflow
```

很多深度学习任务能容忍：

```text
轻微 rounding noise
```

因为训练本身就是：

```text
大规模统计优化
+
SGD 噪声
+
海量参数
```

但是：

```text
Inf
NaN
大量 Gradient = 0
```

通常会造成更严重的问题。

所以 BF16：

```text
牺牲一些 Precision
换取大得多的 Dynamic Range
```

这往往是非常划算的工程选择。

---

# 16. FP8：E4M3 与 E5M2

FP8：

```text
8 bit
```

还需要同时保存：

```text
Sign
Exponent
Fraction
```

因此 bit 非常紧张。

目前 AI 中常见两种格式：

```text
E4M3
E5M2
```

---

## 16.1 E4M3

```text
S EEEE FFF
```

也就是：

```text
1 Sign
4 Exponent
3 Fraction
```

特点：

```text
Fraction 稍多
→ Precision 相对更好

Exponent 较少
→ Range 较小
```

---

## 16.2 E5M2

```text
S EEEEE FF
```

也就是：

```text
1 Sign
5 Exponent
2 Fraction
```

特点：

```text
Exponent 更多
→ Range 更大

Fraction 更少
→ Precision 更低
```

---

## 16.3 为什么需要两种格式

本质还是：

```text
Range
VS
Precision
```

经典 FP8 Training Recipe 中常见思路：

```text
Forward:
Weight / Activation
→ E4M3

Backward:
Gradient
→ E5M2
```

因为 Gradient 往往更加需要 Dynamic Range。

不过现代 Block Scaling / MXFP8 等技术会让具体 recipe 更灵活。

---

# 17. 为什么 H100/H200/Blackwell 重视 FP8

大模型 Transformer 最昂贵的操作之一：

```text
GEMM
```

也就是矩阵乘法。

FP8 相比 BF16：

```text
BF16 = 2 Byte
FP8  = 1 Byte
```

理论上意味着：

```text
同样 HBM 容量
可以存更多元素

同样 HBM Bandwidth
可以搬更多元素
```

而支持 FP8 的 Tensor Core 又可以提供更高矩阵计算吞吐。

所以 FP8 同时优化：

```text
              FP8
        ┌──────┼──────┐
        ↓      ↓      ↓
     Storage   HBM   Compute
               BW   Tensor Core
```

Hopper H100/H200 以及 Blackwell 都重点强化低精度 AI 计算，就是这个原因。

---

# 18. INT8、INT4 与 FP8 的本质区别

INT8：

```text
8 bit integer
```

自己没有：

```text
Exponent
Fraction
```

例如 signed INT8：

```text
-128 ~ 127
```

而 FP8 本身每个数字里有：

```text
Sign
Exponent
Fraction
```

因此两者最大的概念差异之一是：

```text
FP8：
每个值自己拥有数量级信息

INT8：
每个值只是整数编号
真实数量级通常依靠外部 Scale
```

---

## 18.1 一个简单例子

假设：

```text
Scale = 0.01
```

INT8 中：

```text
q = 35
```

代表真实值：

```text
x ≈ 35 × 0.01
  = 0.35
```

所以：

```text
35
```

本身只是整数 code。

只有结合：

```text
Scale
```

才知道它代表真实数轴上的哪个值。

---

## 18.2 INT 与 FP 的数轴区别

假设 INT8 Scale 固定：

```text
Scale = 0.1
```

可以得到：

```text
... -0.3 -0.2 -0.1 0 0.1 0.2 0.3 ...
```

格子间距相对均匀。

而 Floating Point：

```text
很小的数附近
格子间距很细

很大的数附近
格子间距变大
```

因为 Exponent 会改变刻度。

所以浮点数是一种非均匀数轴。

---

# 19. Quantization 中 Scale 到底在做什么

这是非常重要的理解。

量化中经常：

```text
q = round(x / Scale)

x ≈ q × Scale
```

以前可能只是把 Scale 看成一个公式参数。

现在可以理解成：

> **Scale 决定整数编码中的“一个格子”在真实数轴上到底有多大。**

例如 INT4：

```text
-7 -6 -5 -4 -3 -2 -1 0 1 2 3 4 5 6 7
```

如果：

```text
Scale = 1
```

真实数值：

```text
-7 ... 7
```

如果：

```text
Scale = 0.01
```

真实数值：

```text
-0.07 ... 0.07
```

如果：

```text
Scale = 100
```

真实数值：

```text
-700 ... 700
```

所以：

```text
INT code
```

负责：

```text
我是第几个格子
```

Scale 负责：

```text
格子的物理尺寸
```

---

## 19.1 Scale 弥补了 INT 缺少什么能力

Float 每个值都有：

```text
Exponent
```

所以每个数字自己知道数量级。

Quantized INT 没有 Exponent。

于是使用：

```text
Shared Scale
```

给一整组整数共享数量级信息。

可以形成这个对比：

```text
Floating Point:

[value exponent][fraction]
[value exponent][fraction]
[value exponent][fraction]
[value exponent][fraction]
```

Quantized Integer：

```text
             shared scale
                  │
       ┌──────────┼──────────┐
       ↓          ↓          ↓
      int        int        int
```

从这个角度看：

> Scale 某种意义上是在为一组整数提供共享的“Exponent-like range information”。

它不是 IEEE Exponent，但思想非常接近。

---

# 20. 为什么 INT4 依然可以保存大模型权重

INT4 只有：

```text
2⁴ = 16
```

种 code。

signed 场景可以大致理解成：

```text
-8 ~ 7
```

听起来只有十几个数，似乎无法保存几十亿模型参数。

关键是：

> 模型不是所有 Weight 共用同一组 16 个真实值。

而是结合：

```text
Group-wise Quantization
```

每个局部 group 拥有自己的 Scale。

---

# 21. Group-wise Quantization

例如一组 Weight：

```text
[0.12, 0.31, -0.41, 0.64, ...]
```

假设最大绝对值：

```text
0.7
```

使用对称 INT4：

```text
-7 ~ 7
```

则：

```text
Scale = 0.7 / 7 = 0.1
```

量化：

```text
0.12 → round(0.12 / 0.1) = 1
0.31 → 3
-0.41 → -4
0.64 → 6
```

恢复：

```text
1  × 0.1 = 0.1
3  × 0.1 = 0.3
-4 × 0.1 = -0.4
6  × 0.1 = 0.6
```

于是：

| 原始值 | INT4 | 反量化 |
|---:|---:|---:|
| 0.12 | 1 | 0.10 |
| 0.31 | 3 | 0.30 |
| -0.41 | -4 | -0.40 |
| 0.64 | 6 | 0.60 |

有误差，但信息仍然被保留下来。

---

## 21.1 为什么不能整个 Tensor 只用一个 Scale

假设 Weight：

```text
0.01
0.02
0.05
...
100
```

其中 `100` 是 outlier。

为了容纳 100，Scale 可能需要很大。

结果普通的小值：

```text
0.01
0.02
0.05
```

全部可能 round 成：

```text
0
```

于是大量信息丢失。

如果每 128 个 Weight 一个 Scale：

```text
Group 1:
[-0.5, 0.6]
Scale A

Group 2:
[-0.08, 0.07]
Scale B

Group 3:
[-3.2, 3.5]
Scale C
```

每个局部区域都有自己的刻度尺。

这就是：

```text
Per-Tensor
   ↓
Per-Channel
   ↓
Group-wise
```

越来越精细的原因。

---

## 21.2 Scale 也会占空间

假设：

```text
Group Size = 128
```

128 个 INT4：

```text
128 × 4 bit
=
512 bit
=
64 Byte
```

再加一个 FP16 Scale：

```text
2 Byte
```

总共：

```text
66 Byte
```

原始 BF16：

```text
128 × 2 Byte
=
256 Byte
```

实际压缩：

```text
256 / 66
≈ 3.88×
```

不是严格 4×。

因为：

```text
Scale / Zero Point / metadata
```

都有额外开销。

---

# 22. Accumulation Precision

矩阵乘法：

```text
C = A × B
```

一个元素：

```text
C[i,j]
=
A[i,0]×B[0,j]
+
A[i,1]×B[1,j]
+
...
```

如果 K=4096：

```text
一个 C[i,j]
要把 4096 个乘积加起来
```

于是这里有两个不同 dtype 问题：

```text
Multiply 用什么 dtype？

Accumulator 用什么 dtype？
```

它们不一定相同。

---

## 22.1 为什么累加需要更高精度

假设：

```text
0.001
```

加 10000 次：

```text
理论结果 = 10
```

如果每一次都使用极低精度：

```text
multiply
→ round
→ add
→ round
→ add
→ round
...
```

误差会持续积累。

所以常见设计：

```text
low precision multiply
+
higher precision accumulate
```

例如：

```text
FP16 × FP16
→ FP32 accumulate
```

或：

```text
FP8 × FP8
→ FP16 / FP32 accumulate
```

---

## 22.2 INT8 为什么通常 INT32 accumulate

最大 INT8：

```text
127
```

一次乘法：

```text
127 × 127 = 16129
```

已经超过 INT8 范围。

如果再加 4096 次：

```text
16129 × 4096
≈ 66,064,384
```

所以常见：

```text
INT8 × INT8
→ INT32 accumulate
```

---

# 23. Tensor Core 与 CUDA Core

## 23.1 CUDA Core

可以粗略理解为：

```text
通用算术计算单元
```

适合：

```text
加法
乘法
FMA
整数操作
通用 kernel 运算
```

---

## 23.2 Tensor Core

Tensor Core 是专门针对：

```text
Matrix Multiply-Accumulate
```

优化的硬件路径。

抽象形式：

```text
D = A × B + C
```

它不是单独做一个标量乘法，而更像：

```text
拿 A 的一个 tile
×
B 的一个 tile
+
Accumulator tile
```

示意：

```text
┌─────────────────────────┐
│       Tensor Core       │
│                         │
│      A tile × B tile    │
│             +           │
│      accumulator tile   │
└─────────────────────────┘
```

Transformer 大量操作本质是矩阵乘法：

- Q projection
- K projection
- V projection
- Attention output projection
- MLP up projection
- MLP down projection

因此天然非常适合 Tensor Core。

---

# 24. GEMM 中 A、B、Accumulator、Output 的 dtype

GEMM：

```text
General Matrix Multiplication
```

典型：

```text
C = A × B
```

形状：

```text
A[M,K]
B[K,N]
C[M,N]
```

在 Transformer Linear 中：

```text
A = Activation X
B = Weight W
C = Output Y
```

也就是：

```text
Y = XW
```

---

## 24.1 BF16 Training

```text
A           BF16
B           BF16
Accumulator FP32
Output      BF16
```

---

## 24.2 FP16 Training

```text
A           FP16
B           FP16
Accumulator FP32
Output      FP16
```

---

## 24.3 FP8 Training

典型思想：

```text
A           FP8
B           FP8
Accumulator FP16/FP32 class
Output      BF16/FP16
```

具体组合依赖：

- GPU generation
- cuBLAS / CUTLASS kernel
- Transformer Engine recipe
- Framework

---

## 24.4 INT8 Inference

```text
A           INT8
B           INT8
Accumulator INT32
Output      FP16/BF16/INT8
```

通常中间还会：

```text
rescale / dequantize
```

---

# 25. 大模型训练中的不同 dtype

训练至少涉及：

```text
Weight
Activation
Gradient
Optimizer State
Accumulator
```

这些对象的数值需求完全不同。

---

## 25.1 Weight

Weight 需要反复更新：

```text
W ← W - learning_rate × gradient
```

如果精度太低：

```text
W = 1.0000
update = 0.00001
```

可能得到：

```text
1.0000 + 0.00001
≈ 1.0000
```

更新被舍掉。

因此经典 FP16 AMP 常保留：

```text
FP32 master weights
```

现代 BF16 训练是否有独立 FP32 master copy，取决于具体框架和 optimizer。

---

## 25.2 Activation

Activation 是每层中间结果。

规模大致跟：

```text
Batch
× Sequence
× Hidden
× Layers
```

相关。

所以 Activation 变成低 dtype 可以显著减少：

```text
显存
+
HBM traffic
```

常见：

```text
BF16
FP16
FP8
```

---

## 25.3 Gradient

Gradient 可能：

```text
非常大
也可能非常小
```

所以 Dynamic Range 很重要。

这也是 BF16 比 FP16 更适合训练的重要原因之一。

---

## 25.4 Optimizer State

Adam 通常还有：

```text
m = first moment
v = second moment
```

这些数值状态通常对误差更加敏感。

因此常见：

```text
FP32 optimizer states
```

---

# 26. 大模型推理中的不同 dtype

推理没有：

```text
Backward
Gradient
Optimizer State
```

所以主要看：

```text
Weight
Activation
KV Cache
```

---

## 26.1 Weight

推理阶段 Weight 固定。

因此可以离线：

```text
Calibration
GPTQ
AWQ
Group-wise Quantization
```

所以 Weight 非常适合：

```text
INT8
INT4
FP8
```

---

## 26.2 Activation

Activation 每个请求、每个 token 都会变化。

因此动态分布更加复杂。

常见：

```text
BF16
FP16
FP8
INT8
```

直接 INT4 Activation 通常比 Weight 更困难。

---

## 26.3 KV Cache

KV Cache 大致随：

```text
Batch
× Sequence Length
× Layers
× KV Heads
× Head Dim
```

增长。

长上下文：

```text
8K
32K
128K
1M
```

时 KV Cache 会占据大量 HBM。

所以：

```text
BF16 KV Cache
→ FP8
→ INT8
→ 更低 bit
```

具有很大价值。

---

# 27. Mixed Precision Training

Mixed Precision 不是：

```text
整个模型全部 model.half()
```

真正含义：

> 根据不同 Tensor、Operation、阶段的数值敏感度，使用不同 dtype。

考虑因素包括：

```text
Dynamic Range
Precision
Memory
HBM Bandwidth
Tensor Core
Numerical Stability
```

例如：

```text
Weight storage       BF16
Activation           BF16
FP8 GEMM input       FP8
Accumulator          FP32
Gradient             BF16
Optimizer state      FP32
```

这才是真正的 Mixed Precision。

---

## 27.1 一个训练数据流

```text
              Parameters
                 BF16
                   │
             cast / scale
                   ↓
               FP8 Weight
                   │
                   │
Activation BF16 → FP8
                   │
                   ↓
          ┌────────────────┐
          │  Tensor Core   │
          │                │
          │ FP8 × FP8      │
          │       ↓        │
          │ Accumulator    │
          │ FP16 / FP32    │
          └───────┬────────┘
                  ↓
              BF16 Output
                  │
              next layer
```

Backward：

```text
Loss
 ↓
Gradient
 ↓
BF16 / FP8 / FP32-sensitive paths
 ↓
GEMM
 ↓
higher precision accumulation
 ↓
Optimizer FP32 states
 ↓
Weight update
```

因此：

> “FP8 Training”并不等于“整个模型都存成 FP8”。

很多时候只是：

```text
主要 GEMM input
使用 FP8
```

而主权重、输出、optimizer state 等仍保持更高精度。

---

# 28. 训练与推理中的常见 dtype 组合

这不是绝对规则，只是常见工程倾向。

| dtype | Training | Weight | Activation | Gradient | KV Cache | Inference |
|---|---|---|---|---|---|---|
| FP32 | 关键路径 | 偶尔 | 少 | 累加/敏感路径 | 极少 | 较少 |
| FP16 | 可以 | ✓ | ✓ | 注意 Range | ✓ | ✓ |
| BF16 | 非常常见 | ✓ | ✓ | ✓ | ✓ | 非常常见 |
| FP8 | 新一代训练 | ✓ | ✓ | 可使用特定 recipe | ✓ | 很重要 |
| INT8 | 较少作为主训练 dtype | ✓ | ✓ | 较少 | ✓ | 很常见 |
| INT4 | 普通训练少见 | 非常重要 | 较难 | 少 | 有实现 | 非常重要 |

---

# 29. dtype、HBM、Memory Bandwidth、Tensor Core 的关系

低精度为什么如此重要，不是单纯：

```text
bit 少
```

而是同时优化三个方向。

---

## 29.1 Storage

```text
FP32 = 4 Byte
BF16 = 2 Byte
FP8  = 1 Byte
INT4 = 0.5 Byte
```

模型更小。

---

## 29.2 HBM Bandwidth

假设 HBM 每秒能够传输固定 Byte 数。

那么同样带宽：

```text
FP32
每个元素 4 Byte

BF16
每个元素 2 Byte

FP8
每个元素 1 Byte
```

低 dtype 可以传输更多元素。

所以：

```text
lower dtype
→ less bytes per tensor
→ less HBM traffic
```

---

## 29.3 Compute

Tensor Core 对：

```text
FP16
BF16
FP8
INT8
INT4
```

等低精度矩阵乘法拥有专用高吞吐路径。

于是：

```text
              Low Precision
                    │
       ┌────────────┼────────────┐
       ↓            ↓            ↓
     Storage       HBM         Tensor Core
                  Bandwidth      Compute
```

这是大模型低精度技术的完整价值链。

---

# 30. 重新理解 Quantization

学习 Floating Point 后，可以更深入理解 Quantization。

---

## 30.1 Floating Point

每一个值：

```text
Sign
+
Exponent
+
Fraction
```

所以每个值自己携带：

```text
Range information
+
Precision information
```

---

## 30.2 Quantized Integer

每个值：

```text
tiny integer code
```

一组值共享：

```text
Scale
```

示意：

```text
                 Scale
                   │
       ┌───────────┼───────────┐
       ↓           ↓           ↓
      INT4        INT4        INT4
```

---

## 30.3 Group-wise Quantization

可以暂时建立一个 mental model：

```text
Group
┌──────────────────────────┐
│ Scale = 0.012            │
│                          │
│ q1 =  3                  │
│ q2 = -5                  │
│ q3 =  1                  │
│ q4 =  7                  │
└──────────────────────────┘
```

类似：

```text
shared range information
+
many tiny local codes
```

它不是 IEEE 浮点格式。

但设计思想上与：

```text
Exponent + Fraction
```

具有相似性。

---

## 30.4 FP8 其实也经常有 Scale

另一个常见误区：

```text
FP8 有 Exponent
所以 FP8 不需要 Scale
```

不准确。

FP8 自己有 Exponent，因此比 INT8 自带更多 range 能力。

但 FP8 总共只有 8 bit。

为了让 tensor 更好地落入 FP8 的有效范围，工程中仍大量使用：

```text
Per-Tensor Scale
Block Scale
Current Scaling
Delayed Scaling
MXFP8
```

所以现代低精度 AI 越来越常见一种结构：

```text
tiny local value
+
shared scale
```

这一点和 Group-wise INT4 的设计哲学非常相似。

---

# 31. 完整知识树

```text
Data Type
│
├── 1. Bits
│   ├── bit
│   ├── Byte
│   ├── binary
│   └── encoding
│
├── 2. Binary Integer
│   ├── positional notation
│   ├── unsigned
│   ├── signed
│   └── two's complement
│
├── 3. Binary Fraction
│   ├── 2⁻¹ = 0.5
│   ├── 2⁻² = 0.25
│   ├── 2⁻³ = 0.125
│   ├── decimal → binary
│   └── repeating binary fraction
│
├── 4. Fixed Point
│   ├── integer code
│   ├── fixed scale
│   └── Range vs Precision
│
├── 5. Floating Point
│   ├── Sign
│   ├── Exponent
│   │   └── Dynamic Range
│   ├── Fraction / Significand
│   │   └── Precision
│   ├── Normal
│   ├── Subnormal
│   ├── Zero
│   ├── Inf
│   └── NaN
│
├── 6. FP32
│   ├── 1 / 8 / 23
│   ├── Bias = 127
│   └── 6.5 example
│
├── 7. FP16
│   ├── 1 / 5 / 10
│   ├── higher fraction precision
│   ├── smaller range
│   ├── overflow
│   ├── underflow
│   └── loss scaling
│
├── 8. BF16
│   ├── 1 / 8 / 7
│   ├── FP32-like range
│   ├── lower precision
│   └── LLM training
│
├── 9. FP8
│   ├── E4M3
│   ├── E5M2
│   ├── Scale
│   ├── Per-Tensor Scaling
│   ├── Block Scaling
│   └── Transformer Engine
│
├── 10. Integer Quantization
│   ├── INT8
│   ├── INT4
│   ├── Scale
│   ├── Zero Point
│   ├── Per-Tensor
│   ├── Per-Channel
│   └── Group-wise
│
├── 11. GPU
│   ├── CUDA Core
│   ├── Tensor Core
│   ├── HBM
│   └── Memory Bandwidth
│
├── 12. GEMM
│   ├── A dtype
│   ├── B dtype
│   ├── Multiply dtype
│   ├── Accumulator dtype
│   └── Output dtype
│
├── 13. Accumulation
│   ├── FP16×FP16 → FP32
│   ├── FP8×FP8 → higher precision
│   └── INT8×INT8 → INT32
│
├── 14. Mixed Precision Training
│   ├── Weight
│   ├── Activation
│   ├── Gradient
│   ├── Accumulator
│   ├── Optimizer State
│   ├── Master Weight
│   └── Loss Scaling
│
├── 15. LLM Training
│   ├── BF16
│   ├── FP8
│   ├── Tensor Core
│   └── FP32-sensitive paths
│
├── 16. LLM Inference
│   ├── Weight dtype
│   ├── Activation dtype
│   ├── KV Cache dtype
│   ├── W8A8
│   ├── W4A16
│   └── FP8 inference
│
└── 17. Quantization
    ├── continuous values
    ├── limited bit representation
    ├── Range / Precision tradeoff
    ├── Scale
    ├── Group-wise
    └── efficient LLM execution
```

---

# 32. 最终 Mental Model

以后看到任何 dtype，建议自动问：

```text
1. 总共有多少 bit？

2. Exponent 有多少 bit？
   → Dynamic Range 如何？

3. Fraction / Integer code 有多少 bit？
   → Precision 如何？

4. 有没有 Scale？
   → Range information 是每个 value 自己拥有，
     还是一组 value 共享？

5. 这个 dtype 用在哪里？
   → Weight Storage
   → Activation
   → Gradient
   → Optimizer State
   → KV Cache
   → Tensor Core GEMM
   → Accumulator
```

例如有人说：

```text
FP8 GEMM
```

应该继续追问：

```text
A 是 E4M3 还是 E5M2？

B 是什么格式？

Scale 是 Per-Tensor 还是 Block-wise？

Accumulator 是 FP16 还是 FP32？

Output 是 BF16、FP16 还是 FP8？

Weight 原来就存 FP8，
还是 GEMM 前从 BF16 cast 到 FP8？
```

到这一步，才算真正进入工程层面的低精度理解。

---

# 33. 一张统一主线图

```text
                         NUMBER REPRESENTATION
                                  │
                                  ↓
                                Bits
                                  │
                  ┌───────────────┴───────────────┐
                  ↓                               ↓
              Integer                         Floating
                  │                               │
          no exponent                     Sign + Exp + Frac
                  │                               │
                  │                    ┌──────────┼─────────┐
                  │                    ↓          ↓         ↓
                  │                  FP32       FP16      BF16
                  │                               │
                  │                               ↓
                  │                              FP8
                  │                           E4M3/E5M2
                  │
                  ↓
             Quantization
                  │
          q = round(x / S)
                  │
        ┌─────────┴─────────┐
        ↓                   ↓
      INT8                INT4
        │                   │
        ↓                   ↓
   Per-Tensor          Group-wise
   Per-Channel         Quantization
        │                   │
        └─────────┬─────────┘
                  ↓
                Scale
                  │
                  ↓
       shared range information
                  │
                  ↓
             Low Precision
                  │
        ┌─────────┼─────────┐
        ↓         ↓         ↓
      Memory    HBM BW    Compute
                            │
                            ↓
                       Tensor Core
                            │
                            ↓
                           GEMM
                            │
            ┌───────────────┴──────────────┐
            ↓                              ↓
         Training                       Inference
            │                              │
  ┌─────────┼─────────┐          ┌─────────┼────────┐
  ↓         ↓         ↓          ↓         ↓        ↓
Weight Activation Gradient     Weight Activation KV Cache
  ↓         ↓         ↓          ↓         ↓        ↓
BF16    BF16/FP8 BF16/FP8    INT4/8   BF16/FP8 FP8/INT8
            │                              │
            └──────────────┬───────────────┘
                           ↓
                   Mixed Precision
```

---

# 34. 下一阶段推荐学习什么

下一步非常推荐进入：

# GEMM、Tensor Core、HBM 与 Roofline Model

因为现在已经理解：

```text
dtype
 ↓
bit 数
 ↓
memory
 ↓
bandwidth
 ↓
Tensor Core
 ↓
GEMM
```

接下来需要真正回答：

1. Transformer 中到底哪些地方是 GEMM？
2. GEMM 中 M、N、K 是什么？
3. Token 数为什么影响 M？
4. Hidden Size 为什么影响 K 和 N？
5. 什么是 FLOP？
6. 什么是 FLOPS / TFLOPS？
7. 什么是 Arithmetic Intensity？
8. 什么是 Compute Bound？
9. 什么是 Memory Bound？
10. Roofline Model 是什么？
11. 为什么 Prefill 通常比 Decode 更容易 Compute Bound？
12. 为什么 Decode 很容易 Memory Bound？
13. 为什么 INT4 对 Decode 往往特别有价值？
14. 为什么模型缩小 4 倍，不代表推理速度一定加速 4 倍？
15. SGLang 中 dtype、KV Cache、Batching、Prefill/Decode 与 GPU 性能怎样连接起来？

把这一阶段学完以后：

```text
Quantization
+
FP32/BF16/FP8/INT4
+
HBM
+
Memory Bandwidth
+
Tensor Core
+
GEMM
+
Prefill
+
Decode
+
SGLang
```

就会真正连成一个完整的大模型训练与推理性能模型。

---

# 35. 最后总结

整个章节最应该记住的不是某张 dtype 表，而是下面几条逻辑：

```text
bit 数是有限的
      ↓
必须在 Range 与 Precision 之间取舍
      ↓
Float 使用 Exponent + Fraction
      ↓
BF16 用更多 Exponent 换取大 Range
      ↓
FP8 进一步减少 bit
      ↓
INT8 / INT4 干脆没有 Exponent
      ↓
使用 Scale 提供共享 Range 信息
      ↓
Group-wise 让 Scale 更局部
      ↓
低 dtype 减少 Storage 与 HBM traffic
      ↓
Tensor Core 提供低精度矩阵计算吞吐
      ↓
训练和推理根据数值敏感性使用不同 dtype
      ↓
Mixed Precision
      ↓
Quantization
```

最统一的一句话是：

> **所有低精度技术，本质上都在解决同一个问题：在有限 bit 预算下，尽可能保留神经网络真正需要的信息，同时减少存储、内存带宽和计算成本。**
