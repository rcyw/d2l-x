# GEMM、Tensor Core、HBM、Arithmetic Intensity、Roofline 与 LLM Prefill / Decode

> 从矩阵乘法出发，逐步建立 GPU 计算、内存系统与大模型推理性能的统一模型。

前置阅读：[大模型中的数据类型：FP32、BF16、FP8、INT8 与 INT4](data-types-and-quantization.md)。

---

## 0. 这篇文档要解决什么问题

在学习了 bit、Byte、IEEE 754、FP32、FP16、BF16、FP8、INT8、INT4、量化、Tensor Core、Mixed Precision、HBM 等概念之后，下一步最重要的不是继续记更多硬件名词，而是把这些概念连起来。

这一阶段最核心的问题是：

> **大模型为什么有时候受 GPU 算力限制，有时候却受显存带宽限制？**

进一步说：

- 为什么 Transformer 到处都是矩阵乘法？
- 为什么 GPU 特别擅长 GEMM？
- 为什么 GEMM 经常写成约 $2MNK$ FLOPs？
- 为什么 GPU 标称几百甚至上千 TFLOPS，模型却不一定跑得快？
- 为什么 HBM 容量和 HBM Bandwidth 是两回事？
- 为什么 INT4 不仅省显存，还可能让 Decode 更快？
- 为什么 Prefill 更像“大 GEMM”，而 Decode 更像 GEMV / 小 GEMM？
- 为什么 Continuous Batching 可以显著提升 GPU 利用率？
- Arithmetic Intensity 到底在衡量什么？
- Roofline Model 为什么能统一解释 Compute Bound 和 Memory Bound？
- SGLang / vLLM 这些 Serving Engine 到底是在优化什么？

整篇文档的主线可以先压缩成一句话：

> **GPU 推理性能，本质上是在研究：从内存搬来的每 1 Byte 数据，能够让计算单元做多少计算，以及计算系统和内存系统谁先成为瓶颈。**

---

# 1. 先建立整体模型

先不要看公式。

假设 Transformer 中有一个 Linear：

\[
X[\text{tokens}, \text{hidden}]
\times
W[\text{hidden}, \text{output}]
=
Y[\text{tokens}, \text{output}]
\]

例如：

\[
X[1024,4096]
\times
W[4096,11008]
=
Y[1024,11008]
\]

从 GPU 的视角看，大致发生：

```text
                     Model Weight
                          │
                          ▼
                    ┌───────────┐
                    │    HBM    │
                    │ 大、离计算远│
                    └─────┬─────┘
                          │
                   Memory Bandwidth
                          │
                          ▼
                         L2
                          │
                          ▼
                 Shared Memory / L1
                          │
                          ▼
                      Register
                          │
                          ▼
                 ┌────────────────┐
                 │  Tensor Core   │
                 │  Matrix MMA    │
                 └───────┬────────┘
                         │
                         ▼
                     Output Y
```

这里可能出现两种完全不同的瓶颈。

### 情况 A：算不过来

```text
HBM 很快地把数据送过来
        │
        ▼
Tensor Core 已经满负荷
        │
        ▼
还有大量计算没有完成
```

这叫：

**Compute Bound**

也就是：

> 数据够，计算单元不够快。

---

### 情况 B：数据送不过来

```text
Tensor Core 算完当前数据
        │
        ▼
      等待……
        │
        ▼
HBM 中下一批数据还没送到
```

这叫：

**Memory Bound**

也就是：

> 计算能力有富余，但数据搬运速度跟不上。

---

后面要学习的 Arithmetic Intensity 与 Roofline Model，就是为了回答：

> **某个 workload 到底更接近 Compute Bound，还是 Memory Bound？**

---

# 2. Scalar、Vector、Matrix、Tensor

## 2.1 Scalar：标量

一个单独的数字：

\[
3.14
\]

可以看成一个 Scalar。

---

## 2.2 Vector：向量

一维排列：

\[
\mathbf{x}
=
[1,2,3]
\]

可以理解成一个 Vector。

shape 可以写成：

\[
[3]
\]

或者在具体数学语境中区分行向量和列向量。

---

## 2.3 Matrix：矩阵

二维排列：

\[
A =
\begin{bmatrix}
1 & 2 & 3\\
4 & 5 & 6
\end{bmatrix}
\]

它有：

- 2 行
- 3 列

所以 shape 是：

\[
[2,3]
\]

---

## 2.4 Tensor：张量

Tensor 是更加一般化的概念。

可以粗略建立：

```text
Scalar
  │
  └── 0-D Tensor

Vector
  │
  └── 1-D Tensor

Matrix
  │
  └── 2-D Tensor

更高维数组
  │
  └── N-D Tensor
```

例如 Transformer 的 hidden states 经常是：

\[
X[B,S,H]
\]

其中：

- $B$：Batch Size
- $S$：Sequence Length
- $H$：Hidden Size

这就是一个三维 Tensor。

---

# 3. 为什么神经网络特别依赖矩阵乘法

先看最简单的神经元。

假设输入：

\[
x_1,x_2,x_3
\]

权重：

\[
w_1,w_2,w_3
\]

一个神经元会做：

\[
y
=
x_1w_1+x_2w_2+x_3w_3
\]

例如：

\[
x=[2,3,4]
\]

\[
w=[5,6,7]
\]

那么：

\[
y
=
2\times5+3\times6+4\times7
\]

一步一步算：

\[
2\times5=10
\]

\[
3\times6=18
\]

\[
4\times7=28
\]

所以：

\[
y=10+18+28=56
\]

这就是一个 **Dot Product，点积**。

问题在于真实神经网络不是只有一个神经元。

假设：

- 输入 feature 数：4096
- 输出 feature 数：11008

那么每个输出 feature 都需要一组 4096 个权重。

于是 Weight 自然组织成矩阵：

\[
W[4096,11008]
\]

如果一次又有 1024 个 token：

\[
X[1024,4096]
\]

那么整个 Linear 可以一次写成：

\[
X[1024,4096]
\times
W[4096,11008]
=
Y[1024,11008]
\]

也就是说：

> 大量彼此相似的点积，被统一组织成了一次大规模矩阵乘法。

这正是 GPU 最擅长的 workload 之一。

---

# 4. 从头完整算一次矩阵乘法

考虑：

\[
A=
\begin{bmatrix}
1&2&3\\
4&5&6
\end{bmatrix}
\]

所以：

\[
A\in\mathbb{R}^{2\times3}
\]

再定义：

\[
B=
\begin{bmatrix}
7&8\\
9&10\\
11&12
\end{bmatrix}
\]

所以：

\[
B\in\mathbb{R}^{3\times2}
\]

现在计算：

\[
C=AB
\]

shape：

\[
[2,3]\times[3,2]
\rightarrow
[2,2]
\]

因此：

\[
C=
\begin{bmatrix}
?&?\\
?&?
\end{bmatrix}
\]

---

## 4.1 计算 $C_{0,0}$

取 A 的第一行：

\[
[1,2,3]
\]

取 B 的第一列：

\[
\begin{bmatrix}
7\\
9\\
11
\end{bmatrix}
\]

做点积：

\[
C_{0,0}
=
1\times7
+
2\times9
+
3\times11
\]

逐项：

\[
1\times7=7
\]

\[
2\times9=18
\]

\[
3\times11=33
\]

所以：

\[
C_{0,0}
=
7+18+33
=
58
\]

---

## 4.2 计算 $C_{0,1}$

A 第一行：

\[
[1,2,3]
\]

B 第二列：

\[
\begin{bmatrix}
8\\
10\\
12
\end{bmatrix}
\]

于是：

\[
C_{0,1}
=
1\times8
+
2\times10
+
3\times12
\]

即：

\[
8+20+36=64
\]

所以：

\[
C_{0,1}=64
\]

---

## 4.3 计算 $C_{1,0}$

A 第二行：

\[
[4,5,6]
\]

B 第一列：

\[
\begin{bmatrix}
7\\
9\\
11
\end{bmatrix}
\]

于是：

\[
C_{1,0}
=
4\times7
+
5\times9
+
6\times11
\]

逐项：

\[
4\times7=28
\]

\[
5\times9=45
\]

\[
6\times11=66
\]

所以：

\[
C_{1,0}
=
28+45+66
=
139
\]

---

## 4.4 计算 $C_{1,1}$

\[
C_{1,1}
=
4\times8
+
5\times10
+
6\times12
\]

即：

\[
32+50+72=154
\]

最终：

\[
C=
\begin{bmatrix}
58&64\\
139&154
\end{bmatrix}
\]

---

# 5. 为什么矩阵乘法的一个输出元素就是 Dot Product

观察：

\[
C_{i,j}
\]

它本质上等于：

> A 的第 $i$ 行，与 B 的第 $j$ 列做点积。

一般形式：

\[
C_{i,j}
=
\sum_{k=1}^{K} A_{i,k}B_{k,j}
\]

例如：

\[
C_{0,0}
=
1\times7+2\times9+3\times11
\]

就是：

\[
[1,2,3]
\cdot
[7,9,11]
\]

所以：

> **矩阵乘法可以看成大量 Dot Product 的集合。**

如果结果矩阵是：

\[
C[M,N]
\]

那么一共有：

\[
M\times N
\]

个输出元素，也就有大约 $MN$ 个 Dot Product。

---

# 6. GEMM 是什么

GEMM 全称：

**General Matrix Multiply**

经典 BLAS 定义常写成：

\[
C
=
\alpha AB+\beta C
\]

其中：

- $A,B,C$ 是矩阵
- $\alpha,\beta$ 是标量

深度学习工程中，人们经常比较宽松地把“大规模高性能矩阵乘法”直接称为 GEMM。

例如：

```python
Y = X @ W
```

通常底层最终会映射到类似：

- cuBLAS
- cuBLASLt
- CUTLASS
- Triton kernel
- Framework 自定义 fused kernel

所以在 LLM 语境下，可以先建立：

> **GEMM ≈ GPU 高度优化的大规模矩阵乘法。**

---

# 7. 理解 GEMM 中的 M、N、K

标准形式：

\[
A[M,K]
\times
B[K,N]
=
C[M,N]
\]

图示：

```text
                        N
              ┌─────────────────┐
              │                 │
              │        B        │
            K │                 │
              │                 │
              └─────────────────┘

        K
   ┌──────────────┐
 M │      A       │
   └──────────────┘

              ↓

                        N
              ┌─────────────────┐
            M │        C        │
              └─────────────────┘
```

三个维度分别意味着什么？

### M

A 有多少行，同时也是输出 C 有多少行。

在 Transformer Linear 中，它经常对应：

> 一次参与这个 Linear 计算的 token 数。

---

### K

A 的列数，同时也是 B 的行数。

它是每一次 Dot Product 的长度。

Transformer 中经常对应：

> 输入 feature 数，也就是 hidden dimension。

---

### N

B 的列数，同时也是输出 C 的列数。

Transformer 中经常对应：

> 输出 feature 数。

---

# 8. Linear 如何对应 GEMM

Transformer 的 Linear：

\[
X[\text{tokens},\text{hidden}]
\times
W[\text{hidden},\text{output}]
\]

对应：

\[
A[M,K]\times B[K,N]
\]

所以：

\[
M=\text{tokens}
\]

\[
K=\text{hidden}
\]

\[
N=\text{output}
\]

例如：

\[
X[1024,4096]
\times
W[4096,11008]
\]

对应：

\[
M=1024
\]

\[
K=4096
\]

\[
N=11008
\]

这个映射后面非常重要，因为 Prefill 与 Decode 的本质区别之一，就是 $M$ 很不一样。

---

# 9. 为什么 GEMM 的计算量与 $M\times N\times K$ 成正比

结果：

\[
C[M,N]
\]

一共有：

\[
MN
\]

个元素。

每个元素：

\[
C_{i,j}
\]

都需要长度为 $K$ 的 Dot Product。

也就是说，每个输出元素需要处理：

\[
K
\]

组乘法与累加。

因此总工作量大约与：

\[
M\times N\times K
\]

成正比。

这就是为什么 GEMM 的时间复杂度通常写成：

\[
O(MNK)
\]

---

# 10. 为什么常说 GEMM 大约需要 $2MNK$ FLOPs

这一节非常重要。

不要直接背：

\[
2MNK
\]

我们一步一步推。

---

## 10.1 一个长度为 K 的 Dot Product

假设：

\[
K=3
\]

Dot Product：

\[
a_1b_1+a_2b_2+a_3b_3
\]

需要：

### 乘法

\[
a_1b_1
\]

\[
a_2b_2
\]

\[
a_3b_3
\]

一共 3 次乘法。

### 加法

把三个数加起来：

\[
x_1+x_2+x_3
\]

实际上只需要两次加法：

\[
(x_1+x_2)+x_3
\]

所以：

- 3 次 multiplication
- 2 次 addition

总共：

\[
3+2=5
\]

个浮点操作。

---

## 10.2 一般 K

如果 Dot Product 长度为 $K$：

- multiplication：$K$ 次
- addition：$K-1$ 次

所以严格计数：

\[
K+(K-1)
\]

即：

\[
2K-1
\]

---

## 10.3 结果中有 MN 个元素

矩阵 $C[M,N]$ 有：

\[
MN
\]

个元素。

所以严格按照普通点积写法，总操作量是：

\[
MN(2K-1)
\]

展开：

\[
2MNK-MN
\]

---

## 10.4 为什么工程上近似成 $2MNK$

真实 LLM GEMM 的 $K$ 通常很大，例如：

\[
K=4096
\]

此时：

\[
2K-1=8191
\]

而：

\[
2K=8192
\]

两者差别很小。

因此性能工程里通常直接写：

\[
\boxed{\text{FLOPs}\approx2MNK}
\]

---

## 10.5 FMA / MAC 为什么也会带来这个“2”

GPU 大量做：

\[
a\times b+c
\]

这类操作叫：

- FMA：Fused Multiply-Add
- MAC：Multiply-Accumulate

从 FLOP 计数习惯看：

- 乘法算 1 FLOP
- 加法算 1 FLOP

所以：

\[
a\times b+c
\]

通常记作：

\[
2\text{ FLOPs}
\]

于是长度 $K$ 的累加可以近似看成 $K$ 次乘加：

\[
K\times2=2K
\]

总共有 $MN$ 个输出：

\[
MN\times2K
=
2MNK
\]

因此 $2MNK$ 不是凭空来的。

---

# 11. FLOP、FLOPs、FLOPS、TFLOPS

这些词非常容易混。

## 11.1 FLOP：一次浮点操作

FLOP：

**Floating Point Operation**

例如：

\[
3.0\times5.0
\]

可以视为 1 次浮点乘法。

---

## 11.2 FLOPs：常用来表达工作量

例如：

> 这个 GEMM 大约需要 92 billion FLOPs。

它表示：

> 一共需要多少计算。

这是**任务规模**。

---

## 11.3 FLOPS：每秒计算能力

FLOPS 可以理解为：

\[
\frac{\text{Floating Point Operations}}{\text{Second}}
\]

也就是：

> 每秒能够执行多少浮点操作。

这是**速度**。

---

## 11.4 TFLOPS

前缀 Tera：

\[
1\text{ Tera}=10^{12}
\]

所以：

\[
1\text{ TFLOPS}
=
10^{12}\text{ FLOPS}
\]

也就是每秒大约：

\[
1,000,000,000,000
\]

次浮点操作。

---

# 12. GPU 标称几百或几千 TFLOPS 到底是什么意思

假设一块 GPU 某种低精度 Tensor Core 峰值为：

\[
1000\text{ TFLOPS}
\]

意思不是：

> 所有程序都能稳定达到 1000 TFLOPS。

真正含义更接近：

> 在特定 dtype、特定 Tensor Core 指令、满足足够并行度、数据供应充分、矩阵 shape 合适等条件时，理论峰值计算吞吐可以达到这个量级。

真实 LLM 性能还会受到：

- HBM Bandwidth
- L2 / Shared Memory / Register 数据复用
- kernel launch
- kernel shape
- quantization / dequantization
- Attention
- KV Cache
- Softmax
- RMSNorm
- RoPE
- sampling
- communication
- scheduler
- padding
- memory layout

等影响。

所以：

\[
\text{Peak TFLOPS}
\neq
\text{Real GEMM TFLOPS}
\neq
\text{Model Tokens/s}
\]

---

# 13. Transformer 中哪些地方本质上是 GEMM

Transformer 中 Linear 占据了极大量计算。

---

## 13.1 Q Projection

\[
Q=XW_Q
\]

如果：

\[
X[T,H]
\]

\[
W_Q[H,H_Q]
\]

则：

\[
Q[T,H_Q]
\]

---

## 13.2 K Projection

\[
K=XW_K
\]

---

## 13.3 V Projection

\[
V=XW_V
\]

---

## 13.4 Attention Output Projection

Attention 结果还会经过：

\[
O=AW_O
\]

---

## 13.5 MLP Up Projection

例如：

\[
X[T,4096]
\times
W_{\text{up}}[4096,11008]
\]

得到：

\[
Y[T,11008]
\]

---

## 13.6 Gate Projection

SwiGLU 一类结构经常还有：

\[
G=XW_{\text{gate}}
\]

---

## 13.7 Down Projection

最后：

\[
Z[T,11008]
\times
W_{\text{down}}[11008,4096]
\]

重新映射回 hidden size。

---

## 13.8 结构图

```text
                           X
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
             WQ           WK           WV
              │            │            │
              ▼            ▼            ▼
              Q            K            V
              └────────────┬────────────┘
                           │
                       Attention
                           │
                           ▼
                          WO
                           │
                           ▼
                          X'
                           │
                 ┌─────────┴─────────┐
                 ▼                   ▼
              W_up                W_gate
                 │                   │
                 └─────────┬─────────┘
                           │
                         SwiGLU
                           │
                           ▼
                        W_down
                           │
                           ▼
                         output
```

其中 WQ、WK、WV、WO、W_up、W_gate、W_down 都对应 Linear / GEMM。

---

# 14. hidden=4096、intermediate=11008：实际算一次

假设：

\[
T=1024
\]

\[
H=4096
\]

\[
I=11008
\]

MLP Up Projection：

\[
X[1024,4096]
\times
W_{\text{up}}[4096,11008]
\]

所以：

\[
M=1024
\]

\[
K=4096
\]

\[
N=11008
\]

---

## 14.1 输出元素数量

输出：

\[
Y[1024,11008]
\]

元素数量：

\[
1024\times11008
=
11,272,192
\]

---

## 14.2 每个输出元素的工作量

每个元素做长度为 4096 的 Dot Product。

工程近似：

\[
2K
=
2\times4096
=
8192\text{ FLOPs}
\]

---

## 14.3 总 FLOPs

\[
11,272,192\times8192
=
92,341,796,864
\]

所以：

\[
\boxed{\approx92.34\text{ GFLOPs}}
\]

仅仅是：

> 一个 Transformer layer 中的一次 Up Projection。

这就是为什么 Transformer 如此依赖高性能 GEMM。

---

# 15. Batch Size、Sequence Length 为什么影响 M

模型 hidden states 常写成：

\[
X[B,S,H]
\]

Linear 计算时，可以把前两个维度视为 token 维度：

\[
X[B\times S,H]
\]

所以：

\[
M=B\times S
\]

例如：

\[
B=4
\]

\[
S=2048
\]

那么：

\[
M=4\times2048=8192
\]

Linear 变成：

\[
[8192,4096]
\times
[4096,11008]
\]

这已经是一个很大的 GEMM。

所以：

> Batch Size 和一次处理的 Sequence Token 数，本质上都会影响 M。

---

# 16. Hidden Size 与 Intermediate Size 为什么影响 K 和 N

以 hidden size：

\[
H=4096
\]

intermediate size：

\[
I=11008
\]

为例。

### Q Projection

\[
X[T,4096]
\times
W_Q[4096,4096]
\]

所以：

\[
K=4096,\quad N=4096
\]

### MLP Up

\[
X[T,4096]
\times
W_{\text{up}}[4096,11008]
\]

所以：

\[
K=4096,\quad N=11008
\]

### MLP Down

\[
X[T,11008]
\times
W_{\text{down}}[11008,4096]
\]

所以：

\[
K=11008,\quad N=4096
\]

因此可以建立一个重要直觉：

- $M$：更受“这一次一起处理多少 token”影响
- $K,N$：更多由模型架构本身决定

---

# 17. GPU 为什么要 Tile / Tiling

假设：

\[
A[8192,4096]
\]

\[
B[4096,11008]
\]

这两个矩阵太大，不可能全部同时放进 Register 或 Shared Memory。

GPU 会把矩阵拆成小块：

```text
A:

┌──────┬──────┬──────┬──────┐
│Tile  │Tile  │Tile  │Tile  │
├──────┼──────┼──────┼──────┤
│Tile  │Tile  │Tile  │Tile  │
├──────┼──────┼──────┼──────┤
│Tile  │Tile  │Tile  │Tile  │
└──────┴──────┴──────┴──────┘
```

然后不断做：

```text
A Tile
   ×
B Tile
   ↓
C Tile
```

典型思想：

```text
HBM
 │
 │ load
 ▼
L2
 │
 ▼
Shared Memory
 │
 │ reuse
 ▼
Registers
 │
 ▼
Tensor Core
 │
 │ repeatedly accumulate
 ▼
C Tile
```

为什么这样做？

核心是：

> **让从 HBM 搬来的一份数据被重复使用很多次。**

这个词非常重要：

**Data Reuse**

它直接影响 Arithmetic Intensity。

---

# 18. Tensor Core 到底是什么

Tensor Core 不是“更快的普通 CPU Core”。

它是专门针对矩阵类 Multiply-Accumulate 设计的硬件。

抽象地理解：

\[
D=A\times B+C
\]

但这里的 $A,B,C,D$ 不是单个标量，而是小型 Matrix Tile。

也就是说它更像：

```text
A Tile ──┐
         │
         ▼
    ┌───────────┐
    │ Tensor    │
    │ Core MMA  │
    └─────┬─────┘
         ▲
         │
B Tile ──┘
         │
         ▼
    Accumulate
         │
         ▼
      C Tile
```

MMA：

**Matrix Multiply-Accumulate**

不同 GPU 架构支持不同 dtype，例如：

- TF32
- FP16
- BF16
- FP8
- INT8
- FP4 / NVFP4 等

Tensor Core 的价值是：

> 用大量专门硬件并行执行矩阵乘加，而不是把所有乘法、加法都当普通标量运算处理。

---

# 19. CUDA Core 与 Tensor Core 分别扮演什么角色

可以粗略把一个 SM 想象成：

```text
┌────────────────────────────────┐
│               SM               │
│                                │
│  CUDA Cores                    │
│  Tensor Cores                  │
│  Load / Store Units            │
│  Warp Scheduler                │
│  Registers                     │
│  Shared Memory / L1            │
│  Special Function Units        │
│                                │
└────────────────────────────────┘
```

一个 GEMM kernel 并不是：

> Tensor Core 独自完成所有事情。

实际还需要：

- thread / warp 调度
- 地址计算
- global memory load
- shared memory load/store
- register 管理
- loop
- epilogue
- activation / scale 等额外操作

可以建立：

```text
CUDA execution machinery
        │
        ├── 地址计算
        ├── 数据搬运
        ├── 控制逻辑
        ├── elementwise
        └── epilogue
                │
                ▼
          Tensor Core
                │
                └── 高吞吐 Matrix MMA
```

---

# 20. Thread、Warp、Thread Block 与 Tensor Core

先只建立整体模型。

CUDA 的基本层级：

```text
Thread
  │
  ▼
32 Threads
  │
  ▼
Warp
  │
  ▼
多个 Warp
  │
  ▼
Thread Block
  │
  ▼
SM
```

图：

```text
GPU
│
├── SM
│   │
│   ├── Thread Block
│   │   │
│   │   ├── Warp
│   │   │   ├── Thread
│   │   │   ├── Thread
│   │   │   └── ... ×32
│   │   │
│   │   └── Warp
│   │
│   └── Thread Block
│
└── SM
```

重要的是：

> Tensor Core 一般不是“一个 CUDA Thread 独占一个 Tensor Core”。

而是：

> 一组线程按照特定协作方式组织矩阵 tile，并发起 MMA 类指令，由 Tensor Core 执行矩阵乘加。

Hopper、Blackwell 等架构的具体 MMA / WGMMA、warp-group 组织方式可以以后再深入。

当前只需要理解：

```text
Threads / Warps
      │
      ├── 组织数据
      ├── 搬运 tile
      ├── 发起矩阵指令
      ▼
Tensor Core
      │
      └── 执行高吞吐 matrix multiply-accumulate
```

---

# 21. 什么是 HBM

HBM：

**High Bandwidth Memory**

关键词不是只有 Memory，而是：

**High Bandwidth**

原因是 GPU 拥有极高并行计算能力。

如果 Tensor Core 每秒能够做数量极其庞大的计算，就必须有一个足够高吞吐的内存系统持续提供：

- Weight
- Activation
- KV Cache
- Intermediate results

否则计算单元会等待数据。

所以 GPU 数据中心产品通常使用 HBM，而不是简单复制 CPU 使用的普通 DDR 内存体系。

---

# 22. GPU Memory Hierarchy

可以先建立：

```text
       容量更大
          ▲
          │
          │        HBM
          │         │
          │         ▼
          │        L2
          │         │
          │         ▼
          │  Shared Memory / L1
          │         │
          │         ▼
          │     Registers
          │
          └──────────────────► 越靠近计算单元

                                 更低延迟
                                 更高局部带宽
                                 更小容量
```

另一种从计算单元往外看：

```text
Tensor Core / CUDA Core
          ▲
          │
       Register
          ▲
          │
Shared Memory / L1
          ▲
          │
          L2
          ▲
          │
         HBM
```

---

## 22.1 为什么越近越快，却越小

本质上是硬件成本与面积权衡。

如果想让存储：

- 非常大
- 非常快
- 非常低延迟
- 非常便宜
- 离计算单元非常近

这些目标无法同时无限满足。

因此形成分层：

| 层级 | 相对容量 | 相对延迟 | 距计算单元 |
|---|---:|---:|---|
| Register | 最小 | 最低 | 最近 |
| Shared Memory / L1 | 小 | 很低 | 很近 |
| L2 | 中等 | 较低 | 较远 |
| HBM | 最大 | 更高 | 最远 |

关键优化思想：

> 从 HBM 搬进来的数据，尽可能在 L2、Shared Memory、Register 中重复利用，而不是反复回 HBM 读取。

---

# 23. Memory Bandwidth 是什么

假设：

\[
\text{HBM Bandwidth}=3\text{ TB/s}
\]

这里的 TB/s 是：

**Terabytes per second**

如果使用十进制单位：

\[
1\text{ TB}=10^{12}\text{ Byte}
\]

所以：

\[
3\text{ TB/s}
=
3\times10^{12}\text{ Byte/s}
\]

即：

\[
3,000,000,000,000\text{ Byte/s}
\]

也可以粗略理解为：

\[
3000\text{ GB/s}
\]

重要：

\[
3\text{ TB/s}
\]

不是说：

> GPU 有 3 TB 显存。

而是：

> 理论上每秒可以在 HBM 与 GPU 计算体系之间传输约 3 TB 数据。

---

# 24. HBM Capacity 与 Memory Bandwidth 是两个完全不同的问题

可以用仓库类比。

### HBM Capacity

类似：

> 仓库到底有多大。

比如：

\[
80\text{ GB}
\]

表示：

> 大概能存多少模型、KV Cache 和中间状态。

它主要回答：

> **放不放得下？**

---

### Memory Bandwidth

类似：

> 仓库每秒能把多少货物搬到生产线。

例如：

\[
3\text{ TB/s}
\]

主要回答：

> **送得够不够快？**

---

所以：

```text
HBM Capacity
    │
    └── 模型能不能装进去？

Memory Bandwidth
    │
    └── 数据能不能足够快送给计算单元？
```

一个模型“放得下”完全不代表它“跑得快”。

---

# 25. 什么是 Memory Traffic

考虑：

\[
Y=XW
\]

最简单的理想模型中，至少涉及：

1. 从 HBM 读取 $X$
2. 从 HBM 读取 $W$
3. 把结果 $Y$ 写回

所以：

```text
             HBM
              │
       ┌──────┴──────┐
       │             │
     read X        read W
       │             │
       └──────┬──────┘
              ▼
          GPU Compute
              │
              ▼
           output Y
              │
           write Y
              ▼
             HBM
```

这些在内存系统中移动的数据量，就是 Memory Traffic 的重要组成部分。

真实 kernel 还可能有：

- cache hit / miss
- tile reuse
- intermediate
- scale
- zero point
- dequantization
- layout conversion
- padding
- extra reads/writes

所以：

> **Tensor Size 不等于真实 Memory Traffic。**

但 Tensor Size 是理解 Traffic 的第一步。

---

# 26. 为什么 Quantization 不仅省显存，还减少 Memory Traffic

假设一个模型有：

\[
7\times10^9
\]

个参数，也就是约 7B 参数。

---

## 26.1 BF16 Weight

BF16：

\[
16\text{ bit}=2\text{ Byte}
\]

所以理论 Weight Size：

\[
7\times10^9\times2
\]

等于：

\[
14\times10^9\text{ Byte}
\]

约：

\[
14\text{ GB}
\]

---

## 26.2 INT8 Weight

INT8：

\[
8\text{ bit}=1\text{ Byte}
\]

所以：

\[
7\times10^9\times1
=
7\text{ GB}
\]

---

## 26.3 INT4 Weight

INT4：

\[
4\text{ bit}
=
0.5\text{ Byte}
\]

所以：

\[
7\times10^9\times0.5
=
3.5\text{ GB}
\]

---

## 26.4 汇总

| Weight dtype | 每参数字节数 | 7B 原始 Weight 理论大小 |
|---|---:|---:|
| BF16 | 2 Byte | $\approx14$ GB |
| INT8 | 1 Byte | $\approx7$ GB |
| INT4 | 0.5 Byte | $\approx3.5$ GB |

实际量化模型还需要：

- scale
- group metadata
- packing
- alignment

所以真实大小通常不会与理论值完全相同。

但核心因果关系成立：

```text
更低 bit
   │
   ▼
每参数 Byte 更少
   │
   ├── HBM Capacity 压力下降
   │
   └── Weight Memory Traffic 下降
```

---

# 27. Compute Bound

Compute Bound 意味着：

> 数据已经能及时供应，但计算单元本身成为主要瓶颈。

生活类比：

```text
仓库送菜非常快
       │
       ▼
厨房已经堆满原料
       │
       ▼
厨师忙到极限
```

此时增加送菜速度意义不大。

更有帮助的是：

- 更强 Tensor Core
- 更多有效并行计算
- 更低精度、更高 Tensor Core throughput
- 更优 GEMM kernel

---

# 28. Memory Bound

Memory Bound 意味着：

> 计算单元本来还能继续算，但数据没有及时送到。

生活类比：

```text
厨师做完一道
    │
    ▼
等原料
    │
    ▼
再做一道
    │
    ▼
继续等原料
```

此时增加厨师数量作用有限。

更有帮助的是：

- 更高 HBM Bandwidth
- 更少 Memory Traffic
- Quantization
- 更好的 caching / tiling
- Batching 提升 Weight Reuse

---

# 29. Arithmetic Intensity 是什么

Arithmetic Intensity：

\[
\boxed{
\text{Arithmetic Intensity}
=
\frac{\text{FLOPs}}{\text{Bytes}}
}
\]

单位：

\[
\text{FLOP/Byte}
\]

不要只背公式。

它真正表达：

> **平均每从内存系统搬 1 Byte 数据，可以做多少计算。**

例如某 workload：

\[
100\text{ FLOPs}
\]

需要搬：

\[
10\text{ Byte}
\]

那么：

\[
\text{AI}
=
\frac{100}{10}
=
10\text{ FLOP/Byte}
\]

含义：

> 平均每搬 1 Byte，可以完成 10 FLOPs 计算。

---

# 30. 从小矩阵完整计算一次 Arithmetic Intensity

继续前面的：

\[
A[2,3]
\times
B[3,2]
=
C[2,2]
\]

假设全部使用 BF16。

BF16 每元素：

\[
2\text{ Byte}
\]

---

## 30.1 A 的数据量

A 有：

\[
2\times3=6
\]

个元素。

所以：

\[
6\times2=12\text{ Byte}
\]

---

## 30.2 B 的数据量

B 有：

\[
3\times2=6
\]

个元素。

所以：

\[
6\times2=12\text{ Byte}
\]

---

## 30.3 C 的数据量

C 有：

\[
2\times2=4
\]

个元素。

如果输出 BF16：

\[
4\times2=8\text{ Byte}
\]

---

## 30.4 理想最小 Traffic

先做一个理想化假设：

- A 只从 HBM 读一次
- B 只从 HBM 读一次
- C 只写一次
- 不考虑额外 cache line、metadata、intermediate

那么：

\[
\text{Bytes}
=
12+12+8
=
32
\]

---

## 30.5 FLOPs

严格点积计数：

一个输出元素：

\[
3\text{ multiplication}
+
2\text{ addition}
=
5\text{ FLOPs}
\]

C 一共有 4 个输出：

\[
4\times5=20\text{ FLOPs}
\]

所以严格计数：

\[
\text{AI}
=
\frac{20}{32}
=
0.625\text{ FLOP/Byte}
\]

---

## 30.6 使用工程近似 $2MNK$

这里：

\[
M=2,\quad N=2,\quad K=3
\]

所以：

\[
2MNK
=
2\times2\times2\times3
=
24\text{ FLOPs}
\]

于是：

\[
\text{AI}
\approx
\frac{24}{32}
=
0.75\text{ FLOP/Byte}
\]

两者为什么不同？

因为：

\[
2MNK
\]

本身就是常用的工程近似 / FMA 性能计数方式。

---

# 31. dtype 为什么改变 Arithmetic Intensity

还是相同矩阵和相同计算。

计算 FLOPs 基本不变，但 dtype 会改变 Bytes。

---

## 31.1 FP32

FP32：

\[
4\text{ Byte/element}
\]

A：

\[
6\times4=24\text{ Byte}
\]

B：

\[
6\times4=24\text{ Byte}
\]

C：

\[
4\times4=16\text{ Byte}
\]

总：

\[
24+24+16=64\text{ Byte}
\]

使用 $24$ FLOPs 近似：

\[
\text{AI}
=
\frac{24}{64}
=
0.375\text{ FLOP/Byte}
\]

---

## 31.2 BF16

总 Bytes：

\[
32
\]

所以：

\[
\text{AI}
=
\frac{24}{32}
=
0.75
\]

---

## 31.3 为什么低 bit 可能提高 AI

如果同样的逻辑工作量需要搬更少 Byte：

\[
\text{AI}
=
\frac{\text{FLOPs}}{\text{Bytes}}
\]

分母下降，AI 就可能上升。

于是：

```text
FP32
  │
  ▼
BF16
  │
  ▼
FP8 / INT8
  │
  ▼
INT4 / FP4
```

在合适的 kernel 和硬件支持下，Memory Traffic 可以显著下降。

当然真实量化还需要考虑：

- scale
- group size
- dequantization
- accumulation dtype
- output dtype

因此不能机械地认为 bit 数减半就一定使真实 AI 精确翻倍。

---

# 32. 大 GEMM 为什么 Arithmetic Intensity 更高

这是理解 Prefill 与 Decode 的关键。

假设 Weight：

\[
W[K,N]
\]

---

## 32.1 只有 1 个 token

\[
X[1,K]\times W[K,N]
\]

Weight 很大，但只为一个 token 服务。

可以想象：

```text
整个 W
  │
  ▼
服务 1 个 token
```

---

## 32.2 一次 1024 个 token

\[
X[1024,K]\times W[K,N]
\]

同样一块 Weight Tile 可以参与很多 token 的计算：

```text
               Weight Tile
                    │
          ┌─────────┼─────────┐
          │         │         │
          ▼         ▼         ▼
       token 1   token 2   token 3 ...
          ...
       token 1024
```

于是：

> 搬同样一份 Weight，可以产生更多 FLOPs。

因此：

\[
\frac{\text{FLOPs}}{\text{Bytes}}
\]

变大。

也就是 Arithmetic Intensity 上升。

---

# 33. 一个更真实的 Linear AI 示例

还是：

\[
K=4096,\quad N=11008
\]

假设 BF16 输入、Weight 和输出，并用一个理想化模型：

\[
\text{Traffic}
\approx
\text{read }X
+
\text{read }W
+
\text{write }Y
\]

---

## 33.1 Decode-like：$M=1$

FLOPs：

\[
2\times1\times4096\times11008
=
90,177,536
\]

约：

\[
0.0902\text{ GFLOPs}
\]

理想 Bytes：

\[
1\times4096\times2
+
4096\times11008\times2
+
1\times11008\times2
\]

约：

\[
90.21\text{ MB}
\]

所以：

\[
\text{AI}
\approx
1.0\text{ FLOP/Byte}
\]

---

## 33.2 Prefill-like：$M=1024$

FLOPs：

\[
2\times1024\times4096\times11008
\]

约：

\[
92.34\text{ GFLOPs}
\]

理想 Bytes：

\[
1024\times4096\times2
+
4096\times11008\times2
+
1024\times11008\times2
\]

约：

\[
121.11\text{ MB}
\]

所以：

\[
\text{AI}
\approx
762.46\text{ FLOP/Byte}
\]

注意这不是说真实硬件一定得到这个值，而是为了展示一个极其重要的趋势：

> **M 从 1 变成 1024 时，Weight 并没有变成 1024 倍，但计算量大幅增长，因此 Weight reuse 极大提升。**

---

# 34. Roofline Model 是什么

Roofline Model 用非常简洁的方式把：

- 计算能力
- 内存带宽
- Arithmetic Intensity

放进同一个模型。

它回答：

> 对于一个 Arithmetic Intensity 为 $I$ 的 workload，这块 GPU 理论上最多能达到多高的计算吞吐？

---

# 35. Roofline 中的两个“屋顶”

## 35.1 Compute Roof

GPU Tensor Core / CUDA Core 存在最大理论计算吞吐：

\[
P_{\text{compute}}
\]

例如：

\[
1000\text{ TFLOPS}
\]

无论数据复用多么完美，计算性能都不可能无限上升。

所以图上是一条水平线。

---

## 35.2 Memory Bandwidth Roof

假设：

\[
BW
\]

表示 Memory Bandwidth。

Arithmetic Intensity：

\[
I
=
\frac{\text{FLOPs}}{\text{Bytes}}
\]

那么：

\[
BW\times I
\]

单位是：

\[
\frac{\text{Byte}}{\text{s}}
\times
\frac{\text{FLOP}}{\text{Byte}}
\]

Byte 消掉：

\[
=
\frac{\text{FLOP}}{\text{s}}
\]

也就是 FLOPS。

因此：

\[
P_{\text{memory}}
=
BW\times I
\]

---

# 36. Roofline 的完整核心公式

workload 的性能既不能：

- 超过 Compute Peak
- 也不能超过当前 AI 下内存带宽能支持的计算量

所以：

\[
\boxed{
P
\le
\min
\left(
P_{\text{compute}},
BW\times I
\right)
}
\]

更通俗地说：

> 两个上限中，哪个先碰到，哪个就成为瓶颈。

---

# 37. 为什么 Roofline 的左边是斜线

假设：

\[
BW=3\text{ TB/s}
\]

也就是：

\[
3\times10^{12}\text{ Byte/s}
\]

---

## AI = 1

\[
I=1\text{ FLOP/Byte}
\]

那么内存系统最多支撑：

\[
3\times10^{12}
\times
1
=
3\times10^{12}\text{ FLOP/s}
\]

即：

\[
3\text{ TFLOPS}
\]

---

## AI = 10

\[
3\times10^{12}
\times
10
=
30\times10^{12}
\]

所以：

\[
30\text{ TFLOPS}
\]

---

## AI = 100

\[
300\text{ TFLOPS}
\]

因此 Arithmetic Intensity 越高：

> 相同 Memory Bandwidth 可以支撑越高的 FLOPS。

于是图上形成上升斜线。

直到碰到 Compute Roof。

---

# 38. 简化 Roofline ASCII 图

```text
Performance
FLOPS
  ▲
  │
  │                            Compute Roof
  │                     ───────────────────────
  │                   /
  │                 /
  │               /
  │             /
  │           /
  │         /
  │       /
  │     /
  │   /
  │ /
  └────────────────────────────────────────────►
              Arithmetic Intensity
                 FLOPs / Byte

       Memory Bound                Compute Bound
```

左边：

- Arithmetic Intensity 低
- 每搬 1 Byte 只做少量计算
- HBM Bandwidth 更容易成为限制

右边：

- Arithmetic Intensity 高
- 数据搬进来后反复复用
- 最终 Tensor Core 满载
- Compute Peak 成为限制

---

# 39. Ridge Point：从 Memory Bound 到 Compute Bound 的分界

分界点满足：

\[
BW\times I_{\text{ridge}}
=
P_{\text{compute}}
\]

所以：

\[
I_{\text{ridge}}
=
\frac{P_{\text{compute}}}{BW}
\]

例如：

\[
P_{\text{compute}}=1000\text{ TFLOPS}
\]

\[
BW=4\text{ TB/s}
\]

那么：

\[
I_{\text{ridge}}
=
\frac{1000\times10^{12}}
{4\times10^{12}}
\]

即：

\[
250\text{ FLOP/Byte}
\]

含义：

- AI 明显低于 250：更容易 Memory Bound
- AI 明显高于 250：更容易 Compute Bound

注意真实 GPU 的 Peak、dtype、kernel efficiency 都会影响实际 ridge point，但这个模型非常有价值。

---

# 40. 为什么大而“厚”的 GEMM 更容易 Compute Bound

所谓“大而厚”，通常意味着：

\[
M,N,K
\]

都比较大。

例如：

\[
[8192,4096]
\times
[4096,11008]
\]

这种 GEMM 有：

- 大量输出元素
- 很长 Dot Product
- 大量 Tile
- A/B Tile 可以反复复用
- Tensor Core 有足够工作可做

于是：

\[
\text{FLOPs}
\]

相对于：

\[
\text{Bytes}
\]

增长得很快。

因此 Arithmetic Intensity 高，更容易靠近 Compute Roof。

---

# 41. GEMM 与 GEMV 的区别

GEMM：

**General Matrix-Matrix Multiply**

例如：

\[
A[M,K]\times B[K,N]
\]

其中 $M$ 可以很大。

---

GEMV：

**General Matrix-Vector Multiply**

例如：

\[
x[1,K]\times W[K,N]
\]

可以把它看成：

\[
M=1
\]

的特殊矩阵乘法。

---

# 42. 为什么 GEMV / 小 Batch 更容易 Memory Bound

考虑：

\[
x[1,4096]
\times
W[4096,11008]
\]

Weight：

\[
4096\times11008
\]

非常大。

但它只为：

\[
1
\]

个 token 服务。

也就是：

```text
搬很大的 Weight
      │
      ▼
只做 1 个 token 对应的计算
```

Weight Reuse 很低。

因此 Arithmetic Intensity 通常很低。

这就是为什么：

> GEMV 或极小 M 的 GEMM 特别容易受 Memory Bandwidth 限制。

---

# 43. Prefill 是什么

用户给模型一个 Prompt。

例如 tokenizer 后：

\[
S=2048
\]

个输入 token。

模型必须先处理这 2048 个 token，并为后面的自回归 Decode 建立 KV Cache。

这个阶段叫：

**Prefill**

流程：

```text
Prompt Tokens
     │
     ▼
┌───────────┐
│ Prefill   │
│ 处理整个输入 │
└─────┬─────┘
      │
      ├── 产生 hidden states
      ├── 建立 KV Cache
      └── 得到第一个输出位置的 logits
```

---

# 44. Prefill 中 Linear 的 shape

如果：

\[
S=2048
\]

\[
H=4096
\]

那么一个 Up Projection：

\[
X[2048,4096]
\times
W[4096,11008]
\]

这里：

\[
M=2048
\]

所以是一个相当大的 GEMM。

Weight Tile 可以被大量 token 重复利用。

因此：

- Weight Reuse 高
- Arithmetic Intensity 高
- Tensor Core 更容易被充分利用

---

# 45. Decode 是什么

Prefill 完成后，模型开始自回归生成。

例如：

```text
Prompt
   │
   ▼
Prefill
   │
   ▼
Token #1
   │
   ▼
Decode step
   │
   ▼
Token #2
   │
   ▼
Decode step
   │
   ▼
Token #3
```

每一个 Decode step：

> 每个活跃请求通常只新增 1 个 token。

如果 Batch Size 为 1，则 Linear 的输入可能变成：

\[
X[1,4096]
\]

所以：

\[
X[1,4096]
\times
W[4096,11008]
\]

这里：

\[
M=1
\]

这已经非常接近 GEMV。

---

# 46. Prefill vs Decode 的核心 shape 差异

## Prefill

单请求：

\[
X[S,H]
\times
W[H,N]
\]

例如：

\[
[2048,4096]
\times
[4096,11008]
\]

---

## Decode：Batch=1

\[
X[1,H]
\times
W[H,N]
\]

例如：

\[
[1,4096]
\times
[4096,11008]
\]

---

## Decode：Batch=B

多个活跃请求一起算：

\[
X[B,H]
\times
W[H,N]
\]

例如：

\[
[64,4096]
\times
[4096,11008]
\]

因此：

> Continuous Batching 可以把很多“小 $M$”请求合并成一个更大的 $M$。

---

# 47. 为什么 Prefill 更容易利用 Tensor Core

Prefill 通常：

\[
M=S
\]

或者在多个请求合并后：

\[
M=\sum_i S_i
\]

$M$ 可以非常大。

于是：

- tile 数多
- GPU 并行度高
- Weight Reuse 高
- Arithmetic Intensity 高
- Tensor Core 更容易保持繁忙

所以 Prefill 中的大型 Linear 往往具有很强的 GEMM 特征。

---

# 48. 为什么 Decode 经常不是缺算力，而是缺 Weight Bandwidth

Batch=1 Decode：

\[
X[1,H]\times W[H,N]
\]

计算当前 token 仍然需要使用整个 Transformer 的各层权重。

虽然 Weight 本身没有变化，但：

> 每个新 token 的 activation 都需要再次穿过整套模型。

从宏观直觉看：

```text
Token #1
   │
   ├── 读取大量 Weight
   ▼
  Compute

Token #2
   │
   ├── 再次使用大量 Weight
   ▼
  Compute

Token #3
   │
   ├── 再次使用大量 Weight
   ▼
  Compute
```

真实 GPU 中会有：

- L2 cache
- tile reuse
- fused kernel
- prefetch

等机制，因此不能机械地说“每一个 token 恰好从 HBM 完整读取整个模型一次”。

但是对于 Batch 很小的大模型 Decode，下面这个第一近似非常重要：

> **每 token 所需要的 Weight Bytes 与 HBM Bandwidth 对 Decode 吞吐具有很强影响。**

---

# 49. 7B 模型的 BF16 / INT8 / INT4 Weight 大小

忽略 embedding 特殊结构、quant metadata 等细节，7B 参数的理论 Weight 大小：

### BF16

\[
7\times10^9\times2
=
14\times10^9\text{ Byte}
\]

约：

\[
14\text{ GB}
\]

### INT8

\[
7\times10^9\times1
=
7\text{ GB}
\]

### INT4

\[
7\times10^9\times0.5
=
3.5\text{ GB}
\]

汇总：

| dtype | 理论 7B Weight Size |
|---|---:|
| BF16 | $\approx14$ GB |
| INT8 | $\approx7$ GB |
| INT4 | $\approx3.5$ GB |

---

# 50. 用 3 TB/s HBM 做一个极简 Decode 上限估算

假设：

\[
BW=3\text{ TB/s}
\]

即：

\[
3000\text{ GB/s}
\]

再极度理想化地假设：

> 每生成一个 token 的主要成本，就是读取一次全部 Weight。

这不是实际 benchmark，只用于建立带宽直觉。

---

## BF16

Weight：

\[
14\text{ GB/token}
\]

理论带宽上限：

\[
\frac{3000\text{ GB/s}}
{14\text{ GB/token}}
\]

单位中的 GB 消掉：

\[
=
\frac{3000}{14}\text{ token/s}
\]

约：

\[
214\text{ token/s}
\]

---

## INT8

\[
\frac{3000}{7}
\approx429\text{ token/s}
\]

---

## INT4

\[
\frac{3000}{3.5}
\approx857\text{ token/s}
\]

这解释了：

> 为什么 Weight-only INT4 对低 Batch Decode 特别有吸引力。

---

# 51. 为什么 INT4 Weight-only Quantization 对 Decode 特别重要

Decode 的一个典型问题是：

```text
Weight 很大
   │
   ▼
每个 step 都要大量使用
   │
   ▼
M 又很小
   │
   ▼
Weight Reuse 不够高
   │
   ▼
Memory Bandwidth 压力大
```

INT4：

```text
BF16 2 Byte
   │
   ▼
INT4 0.5 Byte
```

理论 Weight Bytes 约缩小：

\[
\frac{2}{0.5}=4
\]

倍。

于是：

```text
Weight Traffic ↓
       │
       ▼
相同 HBM Bandwidth
可以服务更多 token
```

这正好攻击 Decode 的主要瓶颈之一。

---

# 52. 为什么 BF16 → INT4 不一定严格 4× 加速

因为：

\[
\text{Decode Time}
\neq
\text{Weight Read Time}
\]

完整 Decode 还有：

- KV Cache Read
- Attention
- RMSNorm
- RoPE
- activation
- dequantization
- kernel launch
- scheduler
- sampling
- communication
- non-GEMM operations

假设原始总时间：

\[
100\text{ ms}
\]

其中：

- Weight Traffic：60 ms
- 其他：40 ms

INT4 假设让 Weight 部分理想缩短 4 倍：

\[
60\text{ ms}\rightarrow15\text{ ms}
\]

新的总时间：

\[
15+40=55\text{ ms}
\]

实际 speedup：

\[
\frac{100}{55}
\approx1.82
\]

而不是 4 倍。

这就是一个非常典型的系统性能规律：

> 只优化整体时间中的一部分，整体加速不会等于该部分的局部加速倍数。

---

# 53. 除了 Weight Bandwidth，还有什么限制 Decode

Decode 的真实时间可能受到：

1. **KV Cache Bandwidth**
2. **Attention kernel**
3. **Kernel launch overhead**
4. **Dequantization**
5. **GPU 间通信**
6. **Serving scheduler**
7. **Sampling**
8. **RMSNorm / RoPE / Softmax**
9. **Memory layout / packing**
10. **Load imbalance**
11. **Batch composition**
12. **CPU-GPU orchestration**

因此：

> LLM 推理性能不能只用一个 TFLOPS 或一个 TB/s 指标解释。

---

# 54. KV Cache Bandwidth 是什么

Decode 时，新 token 的 Query 需要和历史 Key 做 Attention。

假设当前已有：

\[
L
\]

个历史 token。

则当前 Query 需要访问历史：

\[
K_1,K_2,\ldots,K_L
\]

再根据 Attention Score 使用：

\[
V_1,V_2,\ldots,V_L
\]

所以：

```text
Current Query
      │
      ▼
读取历史 K Cache
      │
      ▼
计算 Attention Score
      │
      ▼
读取历史 V Cache
      │
      ▼
得到 Attention Output
```

随着 Context Length：

\[
L
\]

增长，需要访问的 KV 数据也增长。

于是：

\[
L\uparrow
\]

通常意味着：

\[
\text{KV Cache Traffic}\uparrow
\]

因此在长上下文 Decode 中：

> KV Cache Bandwidth 会越来越重要。

---

# 55. GQA、MQA、MLA 为什么会影响 Decode

这些技术的一个重要目标，就是降低 KV Cache 开销。

### MHA

每个 Query Head 通常有独立 K/V Head。

KV Cache 较大。

### GQA

多个 Query Head 共享较少的 K/V Head。

因此：

\[
\text{KV Cache Size}\downarrow
\]

\[
\text{KV Bandwidth}\downarrow
\]

### MQA

进一步共享 K/V。

### MLA

采用更压缩的 latent 表示，进一步改变 KV Cache 的存储与带宽需求。

因此 GQA / MQA / MLA 并不仅仅是“Attention 数学结构不同”。

它们还直接影响：

> **Decode 的 Memory System 压力。**

---

# 56. 为什么 Prefill 随 Prompt Length 增长会表现得不同

Linear 的计算通常随 token 数近似线性增长。

例如：

\[
X[S,H]\times W[H,N]
\]

其 FLOPs：

\[
\approx2SHN
\]

对于固定 $H,N$：

\[
\text{FLOPs}\propto S
\]

但是 Attention 中：

\[
QK^T
\]

如果：

\[
Q[S,d]
\]

\[
K^T[d,S]
\]

那么：

\[
QK^T[S,S]
\]

其中出现：

\[
S\times S
\]

的 attention score 结构。

这也是为什么 Prompt Length 增长时，Prefill 中 Attention 的行为与普通 Linear 完全不同。

---

# 57. 为什么 FlashAttention 是后续必须学习的主题

普通 Attention 如果天真实现，可能产生大量中间矩阵以及 HBM 读写。

FlashAttention 的核心突破之一，不只是：

> “减少 FLOPs”。

更重要的是：

> **通过 Tiling、Online Softmax 等方式减少 HBM 与片上存储之间的数据移动。**

也就是说它直接延续了这一阶段的核心主线：

\[
\text{Memory Traffic}
\rightarrow
\text{Arithmetic Intensity}
\rightarrow
\text{Performance}
\]

---

# 58. Continuous Batching 是什么

Serving 系统中，请求并不是同时开始、同时结束的。

例如：

```text
Request A：生成 20 token
Request B：生成 500 token
Request C：生成 73 token
Request D：生成 1000 token
```

如果固定 Batch：

> 可能需要等待最长请求，或者不断浪费槽位。

Continuous Batching 则会动态维护活跃请求。

例如：

```text
Step 1:
A B C D

Step 2:
A B C D

C 完成

Step 3:
A B E D

A 完成

Step 4:
F B E D
```

不断：

- 移除完成请求
- 加入新请求
- 维持足够多 active tokens

---

# 59. Batching 为什么能把 GEMV 重新变成更大的 GEMM

四个请求分别执行：

\[
[1,H]\times W
\]

如果完全分开：

```text
Request 1: [1,H] × W
Request 2: [1,H] × W
Request 3: [1,H] × W
Request 4: [1,H] × W
```

合并后：

\[
[4,H]\times W
\]

此时：

\[
M=4
\]

如果有 64 个 active requests：

\[
[64,H]\times W
\]

于是：

- $M$ 变大
- Weight Reuse 提升
- Arithmetic Intensity 提升
- Tensor Core 利用率通常提升

所以可以把 Continuous Batching 理解成：

> **Serving Engine 主动改变 GEMM shape，让 Decode workload 更适合 GPU。**

---

# 60. 为什么 Batch 不能无限大

更大的 Batch 往往有利于：

- GPU utilization
- Weight reuse
- throughput

但 Batch 也会带来：

- 排队时间
- KV Cache 占用
- scheduler 复杂度
- 单请求延迟
- 更大的单 iteration 时长

因此 Serving 系统必须权衡：

\[
\text{Throughput}
\]

和：

\[
\text{Latency}
\]

不能只追求 tokens/s。

---

# 61. Throughput、Latency、TTFT、TPOT

## 61.1 Throughput

表示系统整体吞吐。

例如：

\[
10000\text{ tokens/s}
\]

表示：

> 系统每秒总共处理 / 生成多少 token。

---

## 61.2 Latency

一个请求从进入系统到得到结果所经历的时间。

---

## 61.3 TTFT

TTFT：

**Time To First Token**

流程：

```text
Request
   │
   ▼
Queue / Schedule
   │
   ▼
Prefill
   │
   ▼
First Output Token
```

从请求进入到得到第一个 token 的时间，就是 TTFT。

因此：

> Prefill 性能对 TTFT 影响很大。

---

## 61.4 TPOT

TPOT：

**Time Per Output Token**

例如：

```text
token #1
   │
   │ 30 ms
   ▼
token #2
   │
   │ 30 ms
   ▼
token #3
```

输出 token 之间的平均间隔，就是 TPOT 的核心含义。

因此：

> Decode 性能对 TPOT 影响很大。

---

# 62. Prefill vs Decode 对比表

| 维度 | Prefill | Decode |
|---|---|---|
| 处理内容 | Prompt 中大量 token | 每个活跃请求每步新增 1 token |
| 单请求典型 $M$ | 大 | 1 |
| Linear shape | $[S,H]\times[H,N]$ | $[1,H]\times[H,N]$ |
| Batch 后 | 可处理大量 prompt tokens | $[B,H]\times[H,N]$ |
| 更像 | 大 GEMM | GEMV / 小 GEMM |
| Weight Reuse | 高 | 小 Batch 时低 |
| Arithmetic Intensity | 通常较高 | 通常较低 |
| Tensor Core 利用率 | 更容易高 | 小 Batch 时较难 |
| 典型瓶颈 | Compute、Attention IO 等 | Weight BW、KV BW 等 |
| Context 影响 | Attention 成本随 Prompt 增长明显 | KV Cache Traffic 随 Context 增长 |
| 主要用户指标 | TTFT | TPOT |

注意：

> “Prefill = Compute Bound、Decode = Memory Bound” 是非常有用的第一层直觉，但不是绝对定律。

实际还取决于：

- 模型大小
- GPU
- batch
- sequence length
- dtype
- kernel
- quantization
- attention implementation
- parallelism

---

# 63. Compute Bound vs Memory Bound 对比表

| 维度 | Compute Bound | Memory Bound |
|---|---|---|
| 主要瓶颈 | 计算单元 | 数据搬运 |
| Tensor Core 状态 | 接近满载 | 可能等待数据 |
| Arithmetic Intensity | 通常高 | 通常低 |
| 常见 workload | 大 GEMM | GEMV、小 Batch Decode |
| 增加 Compute Peak | 更有帮助 | 可能帮助有限 |
| 增加 HBM BW | 可能收益有限 | 很有帮助 |
| Quantization | 可提高低精度 compute | 可显著降低 Traffic |
| Batching | 增加并行度 | 尤其可提升 Weight Reuse |
| 典型优化 | Tensor Core / kernel | BW / traffic / caching |

---

# 64. Quantization、Batching、KV Optimization、Tensor Parallel 各自解决什么

## 64.1 Quantization

例如：

\[
BF16\rightarrow INT8\rightarrow INT4
\]

主要影响：

```text
dtype
  │
  ▼
Bytes / element
  │
  ├── Tensor Size
  ├── HBM Capacity
  └── Memory Traffic
```

如果硬件支持低精度 Tensor Core，还可能提升计算吞吐。

---

## 64.2 Batching

主要改变：

\[
M
\]

例如：

\[
[1,K]\times[K,N]
\]

变成：

\[
[B,K]\times[K,N]
\]

作用：

- Weight Reuse 提升
- Arithmetic Intensity 提升
- Tensor Core utilization 提升
- Throughput 提升

---

## 64.3 KV Cache Optimization

包括：

- KV Quantization
- Paged KV Cache
- GQA / MQA / MLA
- Prefix Cache
- RadixAttention

主要解决：

- KV Capacity
- KV fragmentation
- KV Memory Traffic
- 重复 Prefill

---

## 64.4 Tensor Parallel

当模型太大，或希望多 GPU 并行计算：

```text
                 W
      ┌──────────┼──────────┐
      ▼          ▼          ▼
    GPU0       GPU1       GPU2
```

把一个大矩阵切到多块 GPU。

主要获得：

- 更多总 HBM Capacity
- 更多 aggregate Memory Bandwidth
- 更多 aggregate Compute

但也引入 GPU 间通信。

---

# 65. Tensor Parallel 为什么增加通信

假设 Weight 沿输出维切分：

```text
                 W
┌─────────┬─────────┬─────────┬─────────┐
│  GPU0   │  GPU1   │  GPU2   │  GPU3   │
└─────────┴─────────┴─────────┴─────────┘
```

不同 GPU 会计算不同部分：

\[
Y_0,Y_1,Y_2,Y_3
\]

后续层可能需要：

- AllReduce
- AllGather
- ReduceScatter

来交换或组合结果。

GPU 间通信依赖：

- NVLink
- NVSwitch
- PCIe
- InfiniBand
- Ethernet

因此：

> 多 GPU 带来的不是纯计算收益，还会引入通信成本。

---

# 66. 为什么多 GPU 不等于线性加速

假设单 GPU：

\[
100\text{ ms}
\]

两张 GPU 如果完美均分计算：

\[
50\text{ ms}
\]

但增加：

\[
15\text{ ms}
\]

通信和同步。

总时间：

\[
50+15=65\text{ ms}
\]

speedup：

\[
\frac{100}{65}
\approx1.54\times
\]

而不是：

\[
2\times
\]

随着 GPU 数量增加，还可能出现：

- communication
- synchronization
- load imbalance
- collective latency
- scheduler overhead

所以 Scaling 很难完全线性。

---

# 67. H100 与 H200：为什么更大 HBM 和更高 Bandwidth 对 LLM 重要

以 NVIDIA 官方当前规格中的 H100 SXM 与 H200 SXM 为例：

| GPU | HBM Capacity | HBM Bandwidth |
|---|---:|---:|
| H100 SXM | 80 GB | 3.35 TB/s |
| H200 SXM | 141 GB | 4.8 TB/s |

H200 的主要变化之一，是在 Hopper 计算架构基础上显著强化内存系统。

这对 LLM 推理有两类直接价值。

---

## 67.1 Capacity：更容易放下模型与 KV Cache

更多 HBM：

\[
80\text{ GB}\rightarrow141\text{ GB}
\]

意味着：

- 更大的模型可以单卡放下
- 更大的 Batch / KV Cache
- 某些场景可以减少 Tensor Parallel

减少 TP 又可能减少 GPU 间通信。

---

## 67.2 Bandwidth：Memory-bound Decode 更受益

如果某个 Decode workload 主要受 Weight / KV Bandwidth 限制：

\[
BW\uparrow
\]

就可以直接提高 Roofline 左侧的 Memory Roof。

因此：

> H200 对 LLM 的价值不仅是“能放更大的模型”，还包括“能更快地搬数据”。

---

# 68. Blackwell 为什么继续强化 FP8 / FP4、Tensor Core 与内存系统

Blackwell 延续的主线非常清楚：

```text
更低 dtype
   +
更强 Tensor Core
   +
更大的 HBM
   +
更高 Memory Bandwidth
   +
更强 GPU Interconnect
```

例如 NVIDIA 当前企业架构资料中，B200 SXM 可配置 180 GB HBM3e，单 GPU Memory Bandwidth 可达约 8 TB/s；Blackwell Tensor Core 同时强化 FP8/FP6 与 FP4 / NVFP4 等低精度路径。

这些看似是不同特性，其实都可以放到 Roofline 中：

### 更高 Tensor Core Peak

抬高：

\[
P_{\text{compute}}
\]

也就是 Compute Roof。

### 更高 HBM Bandwidth

抬高：

\[
BW
\]

也就是 Memory Roof 的斜率。

### FP4 / NVFP4

降低 Tensor Byte 数：

\[
\text{Bytes}\downarrow
\]

有机会提高有效 Arithmetic Intensity，同时降低 Capacity 压力。

所以新架构不是只在“堆 TFLOPS”。

而是在同时优化：

> **Compute、Memory、dtype、communication。**

---

# 69. 为什么 Prefill GPU 与 Decode GPU 的理想属性可能不同

Prefill 更偏向：

- 大 GEMM
- 高 Arithmetic Intensity
- Tensor Core Compute
- Attention Compute / IO

Decode 更偏向：

- Weight Bandwidth
- KV Cache Bandwidth
- HBM Capacity
- Batching Efficiency

因此大规模 Serving 中会研究：

**Prefill-Decode Disaggregation**

概念上：

```text
        Requests
           │
           ▼
     Prefill Workers
           │
           │ transfer KV state
           ▼
      Decode Workers
           │
           ▼
       Generated Tokens
```

也就是说：

> 让不同机器 / GPU 池针对不同 workload 特征优化。

---

# 70. SGLang / vLLM 到底在优化什么

现在可以把 Serving Engine 理解得更深入。

它不只是：

> “帮你调用模型”。

它在做大量资源调度和数据布局工作。

例如：

- Continuous Batching
- KV Cache 管理
- Prefix Caching
- Paged KV / RadixAttention
- Quantization
- Tensor Parallel
- Kernel selection
- Prefill / Decode scheduling

目标是让：

```text
Request workload
      │
      ▼
更适合 GPU 的 shape
      │
      ▼
更高 Weight Reuse
      │
      ▼
更高 Arithmetic Intensity
      │
      ▼
更好的 HBM / Tensor Core 利用率
      │
      ▼
更高 Throughput
```

同时还必须控制：

- TTFT
- TPOT
- latency
- fairness

---

# 71. 从 SGLang 看整个执行链

```text
                    User Requests
                          │
                          ▼
                ┌───────────────────┐
                │ SGLang Scheduler  │
                └─────────┬─────────┘
                          │
                 Continuous Batching
                          │
             ┌────────────┴────────────┐
             ▼                         ▼
         Prefill                    Decode
             │                         │
        Large GEMM                Small GEMM
             │                     / GEMV-ish
             └────────────┬────────────┘
                          ▼
                Transformer Layers
                          │
                 Q/K/V/O + MLP
                          │
                          ▼
                         GEMM
                          │
             ┌────────────┴────────────┐
             ▼                         ▼
        Tensor Core                HBM System
          FLOPS                  Memory Traffic
             │                     Bandwidth
             └────────────┬────────────┘
                          ▼
                Arithmetic Intensity
                          │
                          ▼
                    Roofline Model
                 ┌────────┴────────┐
                 ▼                 ▼
           Memory Bound       Compute Bound
```

---

# 72. 从 dtype 到 SGLang 的完整因果链

现在把前面所有概念串起来。

```text
dtype
  │
  │ BF16 / FP8 / INT8 / INT4
  ▼
Bytes per Element
  │
  ▼
Tensor Size
  │
  ├────────────────────┐
  ▼                    ▼
HBM Capacity       Memory Traffic
                       │
                       ▼
                Memory Bandwidth
                       │
                       ▼
                数据供应速度
                       │
                       ▼
                     GEMM
                       │
                       ▼
                     FLOPs
                       │
                       ▼
                 Tensor Core
                       │
                       ▼
               FLOPs 与 Bytes 比值
                       │
                       ▼
              Arithmetic Intensity
                       │
                       ▼
                Roofline Model
               ┌───────┴───────┐
               ▼               ▼
        Memory Bound      Compute Bound
               │               │
               └───────┬───────┘
                       ▼
                LLM Inference
               ┌───────┴───────┐
               ▼               ▼
            Prefill          Decode
            M 较大           M 较小
            GEMM             GEMV-ish
               │               │
               │         ┌─────┴─────────┐
               │         ▼               ▼
               │   Quantization       Batching
               │         │               │
               │         └──────┬────────┘
               │                ▼
               │           AI / BW 改善
               │
               └────────┬───────┘
                        ▼
                  SGLang / vLLM
                        │
                        ▼
             Scheduling + KV Management
                        │
                        ▼
               Throughput / Latency
```

---

# 73. 从 GPU 硬件到 LLM 推理的统一架构图

```text
┌──────────────────────────────────────────────────────────────┐
│                        User Requests                         │
└──────────────────────────────┬───────────────────────────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ SGLang / vLLM       │
                    │ Scheduler           │
                    │ Continuous Batching │
                    │ KV Management       │
                    └──────────┬──────────┘
                               │
                ┌──────────────┴──────────────┐
                │                             │
                ▼                             ▼
           ┌─────────┐                   ┌─────────┐
           │ Prefill │                   │ Decode  │
           └────┬────┘                   └────┬────┘
                │                             │
          many tokens                  few new tokens
                │                             │
                ▼                             ▼
          Large GEMM                   GEMV / Small GEMM
                │                             │
                └──────────────┬──────────────┘
                               ▼
                     Transformer Layers
              ┌────────────────────────────────┐
              │ Q / K / V Projection           │
              │ Attention Output Projection    │
              │ MLP Up / Gate / Down           │
              └──────────────┬─────────────────┘
                             ▼
                            GEMM
                             │
                  ┌──────────┴───────────┐
                  │                      │
                  ▼                      ▼
               Compute                 Memory
                  │                      │
             Tensor Core                │
                  │                      │
                FLOPS                    │
                  │                      │
                  │                  Register
                  │                      ▲
                  │              Shared Memory
                  │                      ▲
                  │                     L2
                  │                      ▲
                  │                     HBM
                  │                      ▲
                  │               Memory Bandwidth
                  │                      │
                  └──────────┬───────────┘
                             ▼
                    Arithmetic Intensity
                             │
                             ▼
                       Roofline Model
                   ┌─────────┴─────────┐
                   ▼                   ▼
              Memory Bound        Compute Bound
```

---

# 74. 完整知识树

```text
LLM GPU Performance
│
├── 1. Math Foundation
│   ├── Scalar
│   ├── Vector
│   ├── Matrix
│   ├── Tensor
│   ├── Dot Product
│   ├── Matrix Multiplication
│   ├── GEMV
│   └── GEMM
│       ├── M
│       ├── N
│       ├── K
│       └── ~2MNK FLOPs
│
├── 2. Compute
│   ├── FLOP
│   ├── FLOPS
│   ├── TFLOPS
│   ├── FMA / MAC / MMA
│   ├── CUDA Core
│   └── Tensor Core
│       ├── FP16
│       ├── BF16
│       ├── FP8
│       ├── INT8
│       └── FP4 / NVFP4
│
├── 3. GPU Execution
│   ├── Thread
│   ├── Warp
│   ├── Thread Block
│   ├── SM
│   ├── Tile
│   └── Tiling
│
├── 4. GPU Memory
│   ├── Register
│   ├── Shared Memory / L1
│   ├── L2
│   └── HBM
│       ├── Capacity
│       ├── Bandwidth
│       └── Memory Traffic
│
├── 5. Performance Model
│   ├── Arithmetic Intensity
│   │   └── FLOPs / Bytes
│   │
│   └── Roofline
│       ├── Memory Roof
│       ├── Compute Roof
│       ├── Ridge Point
│       ├── Memory Bound
│       └── Compute Bound
│
├── 6. Transformer
│   ├── Q Projection
│   ├── K Projection
│   ├── V Projection
│   ├── O Projection
│   ├── MLP Up
│   ├── MLP Gate
│   ├── MLP Down
│   └── Attention
│
├── 7. Inference
│   ├── Prefill
│   │   ├── many tokens
│   │   ├── large M
│   │   ├── large GEMM
│   │   ├── high reuse
│   │   └── TTFT
│   │
│   └── Decode
│       ├── one token / request / step
│       ├── small M
│       ├── GEMV-ish
│       ├── Weight Bandwidth
│       ├── KV Bandwidth
│       └── TPOT
│
├── 8. Optimization
│   ├── Quantization
│   │   ├── Weight Size ↓
│   │   ├── Traffic ↓
│   │   └── Low Precision Compute
│   │
│   ├── Continuous Batching
│   │   ├── M ↑
│   │   ├── Weight Reuse ↑
│   │   └── Arithmetic Intensity ↑
│   │
│   ├── KV Cache Optimization
│   ├── FlashAttention
│   ├── Kernel Fusion
│   └── Prefix Caching
│
└── 9. Distributed
    ├── Tensor Parallel
    ├── AllReduce
    ├── AllGather
    ├── ReduceScatter
    ├── NVLink
    ├── NVSwitch
    └── Communication Bottleneck
```

---

# 75. 这一阶段最应该真正理解的 12 句话

## 1

Transformer 的 Linear 本质上是矩阵乘法：

\[
XW
\]

---

## 2

在：

\[
A[M,K]\times B[K,N]
\]

中：

- 输出有 $MN$ 个元素
- 每个元素是长度 $K$ 的 Dot Product

所以计算规模和：

\[
MNK
\]

成正比。

---

## 3

每个 Dot Product 大约有：

\[
K
\]

次乘法和：

\[
K
\]

量级的加法。

因此 GEMM 工程上常近似：

\[
\boxed{2MNK\text{ FLOPs}}
\]

---

## 4

Tensor Core 擅长做矩阵 Multiply-Accumulate。

但是 Tensor Core 再快，也需要数据持续供应。

---

## 5

HBM Capacity 回答：

> 放不放得下？

Memory Bandwidth 回答：

> 数据送得够不够快？

---

## 6

Memory Traffic 是真正穿过内存层级的数据量。

模型大小只是理解它的第一步。

---

## 7

Arithmetic Intensity：

\[
\boxed{
I=\frac{\text{FLOPs}}{\text{Bytes}}
}
\]

表示：

> 每搬 1 Byte 数据，可以完成多少计算。

---

## 8

AI 低：

> 更容易 Memory Bound。

AI 高：

> 更容易 Compute Bound。

---

## 9

Roofline：

\[
\boxed{
P\le
\min(P_{\text{compute}},BW\times I)
}
\]

把 Compute Peak、Memory Bandwidth 与 Arithmetic Intensity 统一起来。

---

## 10

Prefill：

- 一次处理很多 token
- $M$ 大
- 更像大 GEMM
- Weight Reuse 高
- Tensor Core 更容易吃满

---

## 11

Decode：

- 每个请求每步只新增一个 token
- 小 Batch 时 $M$ 很小
- 更像 GEMV
- Weight Reuse 较差
- 常受 Weight / KV Bandwidth 限制

---

## 12

SGLang / vLLM 的大量优化，本质上都在改变：

- 哪些 token 一起算
- 什么时候算
- 数据放在哪里
- 数据搬多少
- Weight 能被复用多少次
- KV Cache 如何管理

最终目标：

> **把 GPU 的 HBM Bandwidth、HBM Capacity 和 Tensor Core Compute 尽可能转化成真实的 tokens/s，同时控制 TTFT 与 TPOT。**

---

# 76. 下一阶段推荐学习主题

这一阶段结束后，最自然的下一阶段是：

# Attention、KV Cache、FlashAttention、PagedAttention 与 RadixAttention

因为当前已经掌握：

```text
dtype
  ↓
GEMM
  ↓
Tensor Core
  ↓
HBM
  ↓
Memory Bandwidth
  ↓
Arithmetic Intensity
  ↓
Roofline
  ↓
Prefill / Decode
```

下一步应该回答：

1. Attention 中 $QK^T$ 到底怎么计算？
2. 为什么 Attention 和普通 Linear 的 IO 特征不同？
3. 为什么 Prefill Attention 会出现 $S\times S$？
4. 为什么 Decode 要保存 KV Cache？
5. KV Cache 的大小到底如何计算？
6. 为什么 Context 越长，Decode 越容易受到 KV Bandwidth 影响？
7. FlashAttention 为什么重点减少 HBM IO，而不只是减少 FLOPs？
8. Online Softmax 为什么能让 FlashAttention 不保存完整 Attention Matrix？
9. PagedAttention 为什么解决 KV 内存管理和碎片问题？
10. SGLang RadixAttention 为什么能复用 Prefix KV Cache？
11. Prefix Cache、Continuous Batching 和 Scheduler 如何共同影响 TTFT、TPOT、Throughput？

---

# 77. 下一阶段新会话提示词

可以直接复制下面这段：

> 我已经系统学习了大模型 GPU 性能基础，包括 Vector、Matrix、Tensor、Dot Product、Matrix Multiplication、GEMM、GEMV、M/N/K、$2MNK$ FLOPs、FLOP/FLOPS/TFLOPS、Tile/Tiling、Tensor Core、CUDA Core、Thread、Warp、Thread Block、SM、HBM、GPU Memory Hierarchy、Memory Bandwidth、Memory Traffic、Arithmetic Intensity、Roofline Model、Compute Bound、Memory Bound，以及这些概念如何解释 Transformer Linear、Prefill、Decode、Continuous Batching、Quantization、Tensor Parallel 和 SGLang。
>
> 接下来请循序渐进深入介绍 **Attention、KV Cache、FlashAttention、PagedAttention 和 SGLang RadixAttention**。
>
> 请先从普通 Attention 的 Q/K/V、$QK^T$、Softmax、$PV$ 完整计算过程开始，用非常小的矩阵一步一步计算，不要直接堆公式。然后解释 Attention 在 Prefill 和 Decode 中的 shape、FLOPs、Memory Traffic；为什么普通 Attention 会产生大量 HBM IO；FlashAttention 为什么通过 Tiling 和 Online Softmax 减少 HBM Traffic；KV Cache 为什么需要保存 K/V；KV Cache 大小如何计算；MHA/GQA/MQA/MLA 如何影响 KV Cache；长上下文 Decode 为什么逐渐受到 KV Cache Bandwidth 限制。之后介绍 PagedAttention、vLLM 的 KV Cache 管理、SGLang RadixAttention / Prefix Cache、Continuous Batching，以及它们如何结合 GPU Memory Hierarchy 和 Serving Scheduler。
>
> 依然请先建立通俗、完整、正确的整体模型，再逐渐进入公式和工程实现。遇到 FLOPs、Byte、Bandwidth、KV Cache Size 等计算时，请像之前讲二进制和 $2MNK$ 一样，把每一步为什么这样算都展开。请大量使用 ASCII 图、小矩阵、具体数字、Transformer shape、表格与 LaTeX 数学公式，并始终解释“为什么”。

---

# 78. 硬件规格说明

文档中 H100 / H200 / Blackwell 的规格用于帮助建立性能直觉，不应把单个数字当成不同 SKU、稀疏 / 稠密计算模式和不同 dtype 下都完全相同的固定值。

截至 2026 年 8 月，NVIDIA 官方资料中可见：

- H100 SXM：80 GB GPU Memory，3.35 TB/s GPU Memory Bandwidth。
- H200 SXM：141 GB HBM3e，4.8 TB/s GPU Memory Bandwidth。
- NVIDIA 当前 HGX 企业资料列出的 B200 SXM：180 GB HBM3e，Memory Bandwidth 最高约 8 TB/s。
- Blackwell Tensor Core 支持包括 FP8/FP6、FP4 / NVFP4 在内的低精度计算路径。

工程分析时，应始终确认：

- 具体 GPU SKU
- SXM / PCIe 形态
- dtype
- dense / sparse 规格
- 是否使用 Tensor Core
- 实际 kernel efficiency

而不是只看一个“峰值 TFLOPS”。

---

# 79. 最终总图：从一个数字到一个 Token

```text
bit / dtype
    │
    ▼
每个元素占多少 Byte
    │
    ▼
Tensor / Weight / KV Cache Size
    │
    ├───────────────────────┐
    ▼                       ▼
HBM Capacity           Memory Traffic
                            │
                            ▼
                      HBM Bandwidth
                            │
                            ▼
                     数据送到 GPU Core
                            │
                            ▼
Matrix / GEMM ───────► Tensor Core
    │                       │
    │                       ▼
    └──────────────► FLOPs / TFLOPS
                            │
                            ▼
                  Arithmetic Intensity
                            │
                            ▼
                      Roofline Model
                   ┌────────┴────────┐
                   ▼                 ▼
             Memory Bound       Compute Bound
                   │                 │
                   └────────┬────────┘
                            ▼
                       Transformer
                   ┌────────┴────────┐
                   ▼                 ▼
                Prefill            Decode
                 M 大               M 小
              大 GEMM            GEMV-ish
                   │                 │
                   │          Weight / KV BW
                   │                 │
                   └────────┬────────┘
                            ▼
                       Batching
                       Quantization
                       KV Optimization
                       Tensor Parallel
                            │
                            ▼
                      SGLang / vLLM
                            │
                            ▼
              TTFT / TPOT / Throughput
                            │
                            ▼
                       User Token
```

如果真正理解了这张图，那么这一阶段的核心目标就已经完成了。
