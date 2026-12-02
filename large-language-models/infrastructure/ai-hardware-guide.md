# TPU、GPU 与 H200：从计算芯片到大模型训练硬件的完整入门

> 目标：建立一套可以长期使用的 AI 硬件认知框架。  
> 看完之后，你应该能够理解：
>
> - CPU、GPU、TPU 分别是什么；
> - 为什么大模型训练主要依赖 GPU / TPU；
> - H100、H200、B200、RTX 5090 等型号到底有什么区别；
> - 消费级 GPU、工作站 GPU、数据中心 GPU 如何分类；
> - 为什么显存容量、显存带宽、Tensor Core、NVLink 都很重要；
> - GPU 硬件与 Transformer、SGLang、Megatron、FSDP、MoE 等软件之间是什么关系。

配套阅读：[大模型中的数据类型：FP32、BF16、FP8、INT8 与 INT4](data-types-and-quantization.md)。

---

# 1. 先建立整体地图

先不要急着背 `H100`、`H200`、`B200` 这些型号。

先把计算硬件分成几个大类：

```text
计算芯片
│
├── CPU
│   └── 通用计算
│
├── GPU
│   ├── 消费级 GPU
│   │   └── RTX 5090 / RTX 5080 / RTX 4090 ...
│   │
│   ├── 专业工作站 GPU
│   │   └── RTX PRO / 过去的 RTX A 系列 ...
│   │
│   ├── 数据中心通用 / 推理 GPU
│   │   └── T4 / L4 / L40S ...
│   │
│   └── 数据中心 AI / HPC GPU
│       └── A100 → H100 → H200 → B200 → B300 ...
│
└── AI 专用 ASIC
    └── Google TPU
        └── TPU v4 → v5e/v5p → v6e → TPU7x ...
```

可以先记住一句话：

> **CPU 是“少量但非常强的通用核心”，GPU 是“大量并行计算核心”，TPU 是“进一步针对机器学习矩阵计算定制的专用芯片”。**

---

# 2. 为什么先有 CPU，后来又需要 GPU？

## 2.1 CPU 擅长什么？

CPU 的全称是：

```text
Central Processing Unit
中央处理器
```

CPU 是通用计算的核心。

它需要处理：

- 操作系统；
- 数据库；
- Web 服务；
- 编译器；
- 文件系统；
- 网络协议栈；
- 各种控制逻辑；
- 分支判断；
- 系统调用；
- 用户应用。

因此 CPU 的单个核心通常设计得非常复杂。

可以粗略理解成：

```text
CPU Core

┌─────────────────────────────┐
│ 强大的单线程执行能力          │
│ 分支预测                     │
│ Out-of-Order Execution      │
│ 大量 Cache                  │
│ SIMD                        │
│ 复杂控制逻辑                 │
└─────────────────────────────┘
```

CPU 更像：

> 少量非常聪明、什么都会做的工人。

---

# 3. GPU 为什么会出现？

GPU 的全称是：

```text
Graphics Processing Unit
图形处理器
```

GPU 最早主要用于图形计算。

例如游戏渲染一帧画面时，可能要同时处理：

- 数百万个像素；
- 数百万个三角形；
- 光照；
- 纹理；
- 阴影；
- 矩阵变换；
- 向量运算。

这些任务有一个共同特点：

> **很多计算彼此独立，可以同时执行。**

例如：

```text
像素 1 → 计算颜色
像素 2 → 计算颜色
像素 3 → 计算颜色
像素 4 → 计算颜色
...
```

如果让 CPU 一个一个算，会比较慢。

于是 GPU 采用了另一种思路：

```text
GPU

Core Core Core Core Core Core
Core Core Core Core Core Core
Core Core Core Core Core Core
Core Core Core Core Core Core
...
```

也就是：

> 不追求每一个核心都像 CPU 核心那么复杂，而是放入大量适合并行执行的计算单元。

因此可以把 CPU 和 GPU 粗略类比成：

```text
CPU
=
少量高级工程师

GPU
=
大量流水线工人
```

这个比喻不严格，但对建立第一层认知很有帮助。

---

# 4. 为什么 GPU 后来特别适合 AI？

深度学习模型中大量操作本质上都是：

```text
矩阵 × 矩阵
```

例如一个简单的线性层：

```text
Y = XW
```

其中：

```text
X = 输入 / Activation
W = 模型参数
Y = 输出
```

Transformer 里面更是大量存在这种运算。

例如 Attention 中：

```text
Q = XWq
K = XWk
V = XWv
```

FFN 中：

```text
H = XW1
Y = HW2
```

因此可以非常粗略地说：

```text
大模型计算
≈
大量矩阵乘法
+
大量数据搬运
+
大量 GPU 间通信
```

矩阵乘法内部有大量：

```text
乘法
加法
乘法
加法
乘法
加法
...
```

而且可以大规模并行。

这恰好是 GPU 的强项。

---

# 5. GPU 内部为什么又出现 Tensor Core？

普通 GPU 本身已经很适合并行计算。

但 NVIDIA 发现：

> 深度学习越来越多的时间花在矩阵乘法上。

于是 GPU 中又增加了一类专门面向矩阵运算的计算单元：

```text
Tensor Core
```

可以先把 NVIDIA 数据中心 GPU 粗略理解成：

```text
GPU
│
├── 通用计算单元
│
├── Tensor Core
│   └── 专门加速矩阵运算 / AI
│
├── Cache
│
├── HBM / GDDR 显存
│
├── Memory Controller
│
└── NVLink / PCIe
```

Tensor Core 对大模型非常重要，因为它能够高效处理：

```text
FP32
TF32
FP16
BF16
FP8
FP4
...
```

等不同精度的矩阵计算。

所以以后看到：

```text
BF16 Tensor TFLOPS
FP8 Tensor TFLOPS
FP4 Tensor TFLOPS
```

本质上都是在描述：

> GPU 的矩阵计算硬件，在不同数值精度下能够提供多大的吞吐能力。

---

# 6. TPU 是什么？

TPU 的全称是：

```text
Tensor Processing Unit
张量处理单元
```

TPU 是 Google 为机器学习工作负载设计的一类专用加速芯片。

它和传统 GPU 最大的思想区别是：

```text
CPU
↓
非常通用

GPU
↓
通用并行计算 + 强 AI 加速

TPU
↓
更进一步针对机器学习 / Tensor / Matrix 运算定制
```

TPU 属于：

```text
ASIC
Application-Specific Integrated Circuit
应用专用集成电路
```

所谓 ASIC，就是：

> 为某一类特定任务专门设计芯片，而不是像 CPU 一样尽可能通用。

---

# 7. CPU、GPU、TPU 的关系

可以先用两个维度理解。

## 7.1 通用程度

```text
通用程度

CPU
████████████████████

GPU
████████████

TPU
██████
```

CPU 最通用。

TPU 的设计目标更加专一。

---

## 7.2 针对 AI 的硬件定制程度

可以粗略反过来理解：

```text
AI 专用程度

CPU
████

GPU
████████████

TPU
████████████████
```

注意：

这并不意味着：

```text
TPU 一定比 GPU 快
```

实际性能还依赖：

- 模型结构；
- Batch Size；
- Sequence Length；
- 编译器；
- 软件框架；
- 内存带宽；
- 集群拓扑；
- 通信效率；
- Kernel 实现；
- 数据精度；
- 模型是否适合该硬件。

---

# 8. GPU 和 TPU 的软件栈有什么区别？

NVIDIA GPU 最典型的软件栈是：

```text
PyTorch
   │
   ↓
CUDA
   │
   ├── cuBLAS
   ├── cuDNN
   ├── NCCL
   └── CUDA Runtime
   │
   ↓
NVIDIA GPU
```

例如：

```text
PyTorch
   ↓
CUDA
   ↓
H200
```

TPU 的典型路径更接近：

```text
JAX / PyTorch
      │
      ↓
     XLA
      │
      ↓
     TPU
```

因此 TPU 和 GPU 不只是芯片不同：

> **它们背后的编译器、运行时和软件生态也不同。**

---

# 9. 为什么 NVIDIA GPU 在大模型领域如此常见？

NVIDIA 的优势不只是芯片性能。

一个非常关键的原因是：

```text
CUDA 生态
```

围绕 CUDA 已经形成了大量基础设施：

```text
PyTorch
TensorFlow
JAX CUDA Backend

cuBLAS
cuDNN
NCCL

FlashAttention
Triton
CUTLASS

Megatron
DeepSpeed
FSDP

vLLM
SGLang
TensorRT-LLM
...
```

因此很多 AI 软件首先针对 NVIDIA GPU 优化。

所以选择 GPU 时，不能只比较：

```text
TFLOPS
```

还必须考虑：

```text
软件生态
开发成本
Kernel 支持
分布式通信
框架兼容性
```

---

# 10. H200 到底是什么？

H200 是 NVIDIA 的：

> **数据中心 AI / HPC GPU。**

它不是普通游戏显卡。

H200 属于：

```text
NVIDIA Hopper Architecture
```

同一代比较重要的产品包括：

```text
H100
H200
```

H200 的主要场景是：

```text
大模型训练
大模型推理
HPC
科学计算
数据中心 AI
多 GPU 集群
```

---

# 11. NVIDIA 数据中心 GPU 的代际关系

可以先建立这条非常重要的时间线：

```text
NVIDIA Data Center AI GPU

Ampere
  │
  └── A100
       │
       ↓
Hopper
  │
  ├── H100
  └── H200
       │
       ↓
Blackwell
  │
  └── B200
       │
       ↓
Blackwell Ultra
  │
  └── B300
       │
       ↓
后续架构
```

学习大模型基础设施时，最常遇到的是：

```text
A100
H100
H200
B200
B300
```

---

# 12. A100 是什么？

A100 是 NVIDIA Ampere 架构时期非常重要的一代数据中心 AI GPU。

A100 曾经长期作为：

```text
大模型训练
HPC
数据中心 AI
```

的主力硬件。

很多今天仍然运行的大模型训练集群依然使用：

```text
A100 40GB
A100 80GB
```

因此看到：

```text
8 × A100
64 × A100
512 × A100
```

依然很正常。

---

# 13. H100 相比 A100 做了什么？

H100 进入 Hopper 架构。

一个非常重要的新方向是：

```text
Transformer Engine
+
FP8
```

为什么？

因为 Transformer 已经成为大模型的核心架构。

于是 GPU 直接针对 Transformer 计算模式进行优化。

可以粗略理解成：

```text
A100
│
│ Ampere
↓
H100
│
├── Hopper
├── 更强 Tensor Core
├── FP8
├── Transformer Engine
└── 更高 HBM 带宽
```

---

# 14. H100 和 H200 的关系

这是非常重要的一点。

很多人看到：

```text
H100
↓
H200
```

会下意识认为：

> H200 就是计算能力翻倍的 H100。

实际上并不是这么简单。

H100 和 H200 都属于 Hopper 世代。

H200 最大的增强之一是：

> **Memory System，也就是显存容量和显存带宽。**

典型 SXM 版本可以粗略理解成：

| 指标 | H100 SXM | H200 SXM |
|---|---:|---:|
| 架构 | Hopper | Hopper |
| 显存 | 80 GB | 141 GB |
| 显存类型 | HBM3 | HBM3e |
| 显存带宽 | 约 3.35 TB/s | 约 4.8 TB/s |
| AI 计算核心 | Hopper Tensor Core | Hopper Tensor Core |

因此：

```text
H100
80GB HBM3
约 3.35 TB/s
    │
    │ 大幅加强 Memory System
    ↓
H200
141GB HBM3e
约 4.8 TB/s
```

可以先把 H200 理解为：

> **一张特别针对大模型内存容量和内存带宽需求强化的 Hopper GPU。**

---

# 15. 为什么 H200 要重点升级显存？

因为大模型越来越大。

假设模型有：

```text
70B Parameters
```

也就是：

```text
700 亿参数
```

如果模型使用 BF16 保存权重：

```text
BF16 ≈ 2 Bytes / Parameter
```

那么只算参数：

```text
70B × 2 Bytes
≈ 140 GB
```

也就是说：

```text
70B BF16 权重
≈
140GB
```

这时：

```text
H100 80GB
↓
单卡装不下

H200 141GB
↓
容量已经非常接近
```

当然实际运行时还需要：

- KV Cache；
- Activation；
- CUDA Workspace；
- Runtime Buffer；
- 临时 Tensor；
- Framework Overhead。

因此：

```text
141GB
```

不意味着可以无额外开销地完整运行一个理论上 140GB 的模型。

但这个例子能够非常直观地说明：

> 为什么 80GB → 141GB 对大模型来说非常重要。

---

# 16. 显存容量到底决定什么？

可以先记：

> **显存容量决定“能不能装得下”。**

GPU 显存中可能需要存：

```text
模型参数
Activation
Gradient
Optimizer State
KV Cache
Temporary Buffer
Communication Buffer
```

训练和推理的显存构成还不完全一样。

---

# 17. 推理时显存主要放什么？

大模型推理时通常包括：

```text
GPU Memory
│
├── Model Weights
├── KV Cache
├── Activation
├── Runtime Workspace
└── Temporary Buffer
```

尤其长上下文推理中：

```text
KV Cache
```

可能占用大量显存。

这也是为什么 SGLang、vLLM 等推理框架会非常关注：

```text
KV Cache 管理
Paged Attention
Prefix Cache
Memory Pool
```

---

# 18. 训练时显存压力为什么更大？

训练时除了模型参数，还可能需要：

```text
Parameters
+
Gradients
+
Optimizer States
+
Activations
```

例如 Adam Optimizer 还需要维护额外状态。

因此一个 70B 模型：

```text
模型权重 ≈ 140GB
```

并不意味着：

```text
训练只需要 140GB
```

真实训练需要的显存可能远高于模型参数本身。

所以才会需要：

```text
FSDP
ZeRO
Tensor Parallel
Pipeline Parallel
Activation Checkpointing
CPU Offload
```

等技术。

---

# 19. 显存带宽又是什么？

显存容量回答的是：

```text
装不装得下？
```

显存带宽回答的是：

```text
数据搬得够不够快？
```

可以用厨房做类比。

```text
Tensor Core
=
厨师

HBM
=
仓库

Memory Bandwidth
=
仓库向厨师送食材的速度
```

假设：

```text
厨师每秒可以做 1000 份菜
```

但是仓库：

```text
每秒只能送 200 份原料
```

那么最终：

```text
厨师大量时间都在等待
```

在 GPU 中也是一样。

---

# 20. 什么是 Memory-Bound？

如果计算单元很快：

```text
Tensor Core 非常强
```

但是数据从显存读取太慢：

```text
HBM → GPU Core
```

GPU 就可能出现：

```text
Memory-Bound
```

也就是：

> 性能瓶颈主要来自内存带宽，而不是计算单元。

LLM 推理中的很多阶段都会非常关注 Memory Bandwidth。

尤其：

```text
Decode
```

阶段经常具有较强的 Memory-Bound 特征。

---

# 21. Prefill 和 Decode 为什么对 GPU 的需求不同？

大模型推理可以粗略分成：

```text
Prompt
  │
  ↓
Prefill
  │
  ↓
Decode
  │
  ↓
逐 Token 生成
```

## Prefill

Prefill 一次处理大量输入 Token。

往往可以形成较大的矩阵计算：

```text
大矩阵 × 大矩阵
```

因此通常更容易：

```text
Compute-Bound
```

也就是比较吃 Tensor Core 算力。

---

## Decode

Decode 通常一次生成一个或者少量 Token。

此时频繁需要读取：

```text
模型权重
KV Cache
```

矩阵形状也更小。

于是很多情况下更容易：

```text
Memory-Bound
```

所以：

> H200 更大的 HBM 容量和更高的 HBM 带宽，对大模型推理尤其有价值。

---

# 22. HBM 是什么？

HBM：

```text
High Bandwidth Memory
高带宽内存
```

高端 AI GPU 通常使用 HBM。

例如：

```text
A100
→ HBM2e

H100
→ HBM3

H200
→ HBM3e

B200
→ HBM3e
```

HBM 的核心特点不是单纯追求容量，而是：

> **提供非常高的内存带宽。**

---

# 23. HBM 和 GDDR 有什么区别？

消费级显卡经常使用：

```text
GDDR
```

例如：

```text
RTX 5090
→ GDDR7
```

数据中心顶级 AI GPU 经常使用：

```text
HBM
```

可以粗略理解：

| 项目 | GDDR | HBM |
|---|---|---|
| 常见场景 | 游戏 / 消费显卡 | AI / HPC |
| 成本 | 相对低 | 非常高 |
| 封装复杂度 | 相对低 | 高 |
| 总线宽度 | 较窄 | 非常宽 |
| 带宽 | 高 | 极高 |
| 高端 AI 使用 | 较少 | 非常常见 |

因此高端 AI GPU 往往愿意付出很高成本使用：

```text
HBM
```

原因就是：

> AI 的算力增长越来越容易受到“数据搬运速度”的限制。

---

# 24. 为什么不能只看 TFLOPS？

TFLOPS 描述的是一种计算吞吐能力。

但是实际 AI 性能大致可以理解成：

```text
实际性能
≈
计算能力
×
利用率
```

而利用率又受到很多因素影响：

```text
显存容量
显存带宽
GPU 间通信
Kernel 实现
矩阵形状
Batch Size
并行策略
软件框架
网络
```

因此：

```text
GPU A 的 TFLOPS > GPU B
```

并不一定意味着：

```text
真实 LLM 性能一定更快
```

---

# 25. BF16、FP16、FP8、FP4 是什么？

这些表示不同的数值精度。

可以粗略记：

```text
FP32
≈ 4 Bytes

FP16 / BF16
≈ 2 Bytes

FP8
≈ 1 Byte

FP4
≈ 0.5 Byte
```

假设模型有：

```text
70B Parameters
```

仅权重理论大小：

```text
FP32
70B × 4
≈ 280 GB

BF16
70B × 2
≈ 140 GB

FP8
70B × 1
≈ 70 GB

4-bit
70B × 0.5
≈ 35 GB
```

因此降低精度可以带来：

```text
显存占用下降
+
内存带宽压力下降
+
Tensor Core 吞吐提升
```

---

# 26. 为什么不能无限降低精度？

因为数值精度降低会带来：

```text
量化误差
数值范围缩小
Overflow
Underflow
训练不稳定
模型精度下降
```

所以：

```text
FP32
↓
BF16
↓
FP8
↓
FP4
```

并不是简单地：

```text
越低越好
```

而是需要算法、硬件和软件共同保证：

```text
性能
+
精度
+
稳定性
```

之间的平衡。

---

# 27. B200 是什么？

B200 是 NVIDIA Blackwell 架构的数据中心 AI GPU。

可以粗略建立：

```text
A100
  ↓
H100
  ↓
H200
  ↓
B200
```

B200 相比 Hopper 世代，进一步加强：

```text
AI Tensor Compute
FP4
HBM
NVLink
Transformer / LLM 工作负载
```

而且显存继续增大。

典型 B200 配置拥有比 H200 更大的 HBM 容量。

可以先把 B200 理解成：

> NVIDIA 从 Hopper 进入 Blackwell 后，为新一代超大模型训练和推理准备的数据中心 GPU。

---

# 28. B300 又是什么？

B300 属于：

```text
Blackwell Ultra
```

可以理解成：

```text
B200
  ↓
进一步升级
  ↓
B300
```

它继续强化：

- 大模型训练；
- 推理；
- Reasoning；
- 更大显存；
- 更高吞吐；
- 更强系统级互联。

因此 NVIDIA AI GPU 的学习主线可以暂时记成：

```text
A100
↓
H100
↓
H200
↓
B200
↓
B300
```

---

# 29. RTX 5090 是什么？

RTX 5090 也是 GPU。

但它属于：

```text
GeForce
消费级 GPU
```

而不是：

```text
数据中心 AI GPU
```

RTX 5090 主要设计目标包括：

```text
游戏
3D Rendering
视频
Creator
本地 AI
个人开发
```

它同样具有：

```text
CUDA Core
Tensor Core
```

因此也可以运行：

```text
PyTorch
CUDA
Transformers
llama.cpp
Diffusion
LoRA
本地 LLM
```

---

# 30. 为什么 RTX 5090 也能跑 AI？

因为：

```text
RTX
```

并不是只能打游戏。

现代 RTX GPU 同样包含强大的 Tensor Core 和 CUDA 支持。

所以消费级 GPU 经常被用于：

```text
AI 学习
本地推理
小模型训练
LoRA
QLoRA
Stable Diffusion
Embedding
开发测试
```

例如：

```text
RTX 3090
RTX 4090
RTX 5090
```

在 AI 开发者群体里都很常见。

---

# 31. RTX 5090 和 H200 有什么根本区别？

可以先看定位：

| 项目 | RTX 5090 | H200 |
|---|---|---|
| 产品定位 | 消费级 GPU | 数据中心 AI/HPC GPU |
| 主要用途 | 游戏、创作、本地 AI | 大模型训练、推理、HPC |
| 显存 | 32GB GDDR7 | 141GB HBM3e |
| 内存体系 | GDDR | HBM |
| GPU 互联 | 主要 PCIe | NVLink / 数据中心系统 |
| 多 GPU 集群 | 不是核心设计 | 核心使用场景 |
| 数据中心可靠性 | 不是重点 | 重要 |
| 服务器密度 | 非主要目标 | 非常重要 |
| 价格 | 高端消费产品 | 企业级数据中心产品 |

所以：

> RTX 5090 和 H200 虽然都叫 GPU，但本质上是完全不同的产品类别。

---

# 32. 为什么不能说 RTX 5090 和 B200 都是 Blackwell，所以差不多？

因为：

```text
Architecture
```

只描述某一代技术体系。

同一架构下仍然可以有完全不同定位的产品。

类似：

```text
Intel CPU
│
├── Laptop CPU
├── Desktop CPU
└── Xeon Server CPU
```

它们都可能使用同一代 CPU 微架构，但：

```text
功耗
核心数
内存
I/O
可靠性
服务器能力
```

完全不同。

GPU 也是一样。

---

# 33. GPU 可以主要分成哪些类型？

学习 AI 时，可以先分成四类。

---

## 33.1 第一类：消费级 GPU

典型：

```text
RTX 3090
RTX 4090
RTX 5090
RTX 5080
RTX 5070
...
```

主要场景：

```text
Gaming
3D
视频
本地 AI
个人开发
小规模训练
```

特点：

```text
性价比高
容易购买
适合个人开发
显存通常比数据中心卡小
没有顶级数据中心互联能力
```

---

## 33.2 第二类：专业工作站 GPU

典型：

```text
RTX PRO
过去的 RTX A 系列
```

场景：

```text
CAD
工业设计
3D Rendering
数字孪生
专业视觉
AI Workstation
```

它们通常处于：

```text
消费级 GPU
        │
        ↓
专业工作站 GPU
        │
        ↓
数据中心 GPU
```

之间。

---

## 33.3 第三类：数据中心推理 / 通用 GPU

典型：

```text
T4
L4
L40
L40S
```

主要面向：

```text
AI Inference
视频处理
图形
虚拟工作站
企业 AI
```

例如可以粗略理解：

```text
数据中心 GPU
│
├── L4 / L40S
│   └── 推理 / 视频 / 图形 / 通用企业 workload
│
└── H100 / H200 / B200
    └── 大规模 AI / HPC
```

---

## 33.4 第四类：数据中心 AI / HPC GPU

这类就是：

```text
A100
H100
H200
B200
B300
```

主要用于：

```text
LLM Pretraining
SFT
RL
LLM Inference
HPC
Scientific Computing
大型 GPU Cluster
```

这是研究大模型 Infrastructure 时最重要的一类。

---

# 34. AMD 也有 AI GPU

AI 数据中心 GPU 并不是只有 NVIDIA。

AMD 有：

```text
AMD Instinct
```

系列。

例如：

```text
MI250
MI300X
MI325X
MI350X
MI355X
...
```

这些产品通常对标 NVIDIA 的数据中心 AI GPU。

例如：

```text
NVIDIA
H100 / H200 / B200

AMD
MI300X / MI325X / MI350 系列
```

---

# 35. NVIDIA CUDA 和 AMD ROCm

软件生态上可以先记：

```text
NVIDIA
   │
   ↓
CUDA
```

AMD 对应：

```text
AMD
 │
 ↓
ROCm
```

于是：

```text
PyTorch
├── CUDA Backend → NVIDIA
└── ROCm Backend → AMD
```

对于 AI Infrastructure 来说：

> 软件兼容性和生态成熟度，经常和硬件性能同样重要。

---

# 36. H200 真的是“一张显卡”吗？

日常口语会说：

```text
一张 H200
```

但严格来说，需要区分：

```text
GPU Chip
GPU Module
PCIe Card
SXM Module
HGX Baseboard
DGX System
```

例如数据中心 GPU 经常不是传统意义上：

```text
插在桌面主板里的显卡
```

而可能使用：

```text
SXM
```

模块安装在专门的 HGX 底板上。

---

# 37. PCIe GPU 和 SXM GPU 是什么？

常见有两种形态。

## PCIe

更像传统扩展卡：

```text
CPU
 │
 │ PCIe
 ↓
GPU
```

优点：

```text
通用
容易集成到服务器
```

---

## SXM

SXM 是 NVIDIA 数据中心 GPU 常用的高性能模块形态。

特点是：

```text
更高功耗空间
更高性能
更强 GPU-GPU 互联
适合 HGX / DGX
```

可以粗略理解：

```text
SXM GPU
   │
   ↓
HGX Baseboard
   │
   ├── GPU
   ├── GPU
   ├── GPU
   ├── GPU
   ├── GPU
   ├── GPU
   ├── GPU
   └── GPU
```

---

# 38. 什么是 HGX？

HGX 可以理解成：

> NVIDIA 面向数据中心多 GPU 服务器的一套高性能 GPU 平台 / Baseboard 体系。

例如：

```text
HGX H100
HGX H200
HGX B200
```

典型结构：

```text
┌──────────────────────────────────┐
│               HGX                │
│                                  │
│ GPU ─ GPU ─ GPU ─ GPU            │
│  │     │     │     │             │
│  └──── NVSwitch ────┘            │
│  │     │     │     │             │
│ GPU ─ GPU ─ GPU ─ GPU            │
│                                  │
└──────────────────────────────────┘
```

---

# 39. 什么是 DGX？

DGX 是 NVIDIA 提供的完整 AI Server / System。

可以粗略理解：

```text
HGX
=
核心 GPU 平台

DGX
=
基于 GPU 平台构建好的完整 NVIDIA AI 服务器
```

例如某些 DGX 系统：

```text
8 × H100
```

或者：

```text
8 × H200
```

---

# 40. 什么是 NVLink？

当模型大到一张 GPU 装不下时：

```text
Model
 │
 ├── GPU0
 ├── GPU1
 ├── GPU2
 └── GPU3
```

GPU 之间必须频繁交换数据。

如果只通过传统 PCIe：

```text
GPU
 ↓
PCIe
 ↓
CPU / PCIe Fabric
 ↓
GPU
```

带宽和延迟可能成为瓶颈。

因此 NVIDIA 提供：

```text
NVLink
```

用于 GPU 之间高速通信。

可以理解成：

> 专门为高性能 GPU-GPU 通信设计的高速互联。

---

# 41. 什么是 NVSwitch？

如果只有两个 GPU：

```text
GPU0 ←→ GPU1
```

直接 NVLink 比较简单。

但是服务器有：

```text
8 GPUs
```

时，连接关系会复杂很多。

于是需要：

```text
NVSwitch
```

它有点类似：

```text
GPU 世界里的高速交换机
```

形成：

```text
GPU0 ─┐
GPU1 ─┤
GPU2 ─┤
GPU3 ─┤
      ├── NVSwitch
GPU4 ─┤
GPU5 ─┤
GPU6 ─┤
GPU7 ─┘
```

于是多个 GPU 可以进行高带宽通信。

---

# 42. 为什么大模型训练不能只看单卡性能？

因为大模型很容易超过单卡容量。

例如：

```text
模型参数
  │
  ├── GPU0
  ├── GPU1
  ├── GPU2
  └── GPU3
```

此时系统性能由很多因素共同决定：

```text
训练性能
≈
GPU 计算能力
+
HBM 容量
+
HBM 带宽
+
GPU-GPU 带宽
+
节点间网络
+
并行算法
+
软件 Kernel 效率
```

所以：

> 大模型训练本质上已经是一个分布式系统问题，而不仅仅是“买一张更快的显卡”。

---

# 43. 一台机器放不下怎么办？

假设：

```text
Node 0
8 × H200

Node 1
8 × H200
```

单机内部：

```text
NVLink
NVSwitch
```

跨机器则需要：

```text
InfiniBand
RoCE
高速 Ethernet
```

最终：

```text
Node 0
┌─────────────────┐
│ GPU GPU GPU GPU │
│ GPU GPU GPU GPU │
│    NVSwitch     │
└───────┬─────────┘
        │
        │ InfiniBand / RoCE
        │
┌───────┴─────────┐
│ GPU GPU GPU GPU │
│ GPU GPU GPU GPU │
│    NVSwitch     │
└─────────────────┘
Node 1
```

---

# 44. 为什么会有 Tensor Parallel？

假设一个矩阵太大：

```text
W
```

一张 GPU 放不下或者计算不够快。

可以切成：

```text
W0 | W1 | W2 | W3
```

分别放到：

```text
GPU0
GPU1
GPU2
GPU3
```

这就是 Tensor Parallel 的基本思想之一。

于是 GPU 之间需要频繁通信。

因此：

```text
NVLink
```

非常重要。

---

# 45. 为什么会有 Pipeline Parallel？

Transformer 有很多层：

```text
Layer 0
Layer 1
Layer 2
...
Layer 79
```

可以切成：

```text
GPU0
Layer 0-19

GPU1
Layer 20-39

GPU2
Layer 40-59

GPU3
Layer 60-79
```

这就是 Pipeline Parallel 的直观思想。

---

# 46. 为什么会有 FSDP？

训练时：

```text
Parameters
Gradients
Optimizer States
```

全部复制到每张 GPU 会非常浪费显存。

于是 FSDP 将这些状态：

```text
Shard
```

到不同 GPU：

```text
GPU0
Parameter Shard 0

GPU1
Parameter Shard 1

GPU2
Parameter Shard 2

GPU3
Parameter Shard 3
```

因此可以训练远大于单卡显存容量的模型。

---

# 47. 为什么会有 Expert Parallel？

MoE：

```text
Mixture of Experts
```

有很多 Expert：

```text
Expert 0
Expert 1
Expert 2
...
Expert 63
```

可以把不同 Expert 放到不同 GPU：

```text
GPU0 → Expert 0-7
GPU1 → Expert 8-15
GPU2 → Expert 16-23
...
```

这就涉及：

```text
Expert Parallel
```

同时也会产生大量：

```text
All-to-All Communication
```

因此网络和 GPU 互联非常重要。

---

# 48. GPU 硬件和 Megatron 是什么关系？

Megatron 主要解决：

> 如何将超大 Transformer 模型分布到大量 GPU 上训练。

它会使用：

```text
Tensor Parallel
Pipeline Parallel
Data Parallel
Expert Parallel
Sequence Parallel
Context Parallel
```

这些并行方式。

这些算法最终都依赖：

```text
GPU
HBM
NVLink
NVSwitch
InfiniBand
NCCL
```

所以学习 Megatron 时必须理解 GPU 硬件。

---

# 49. GPU 硬件和 SGLang 是什么关系？

SGLang 是大模型推理系统。

推理中核心问题包括：

```text
Model Weights
KV Cache
Prefill
Decode
Batching
Scheduling
Memory Management
```

这些都和 GPU 硬件直接相关。

例如：

```text
H200
141GB HBM
```

意味着：

```text
可以容纳更大模型
+
更多 KV Cache
+
更多并发请求
```

更高 HBM 带宽则有利于：

```text
Decode
```

等 Memory-Bound 工作负载。

---

# 50. GPU 硬件和 RL 是什么关系？

大模型 RL 通常不仅有训练。

还包括：

```text
Rollout
Inference
Training
Reward
LogProb
Reference Model
```

例如一个 Agent RL 系统可能：

```text
Prompt
  ↓
SGLang Rollout
  ↓
Trajectory
  ↓
Reward / Verifier
  ↓
AReaL Training
  ↓
Update Model
```

于是 GPU 集群同时要承担：

```text
推理
+
训练
```

两类完全不同的负载。

因此 H100 / H200 / B200 的：

```text
显存
带宽
计算能力
GPU 互联
```

都会直接影响 RL 系统吞吐。

---

# 51. TPU 型号如何理解？

Google TPU 也有代际。

可以先记成：

```text
TPU v4
   ↓
TPU v5
├── v5e
└── v5p
   ↓
TPU v6e
   ↓
TPU7x
```

不同型号一般会在：

```text
矩阵算力
HBM
内存带宽
互联
训练效率
推理效率
```

等方面持续升级。

---

# 52. TPU 为什么经常以 Pod 的形式出现？

大型 AI 训练往往不是：

```text
1 个 TPU
```

而是：

```text
大量 TPU
```

组成高速互联集群。

Google 将这种体系做成：

```text
TPU Pod
```

可以粗略理解成：

```text
TPU ─ TPU ─ TPU ─ TPU
 │     │     │     │
TPU ─ TPU ─ TPU ─ TPU
 │     │     │     │
...
```

重点并不是单芯片，而是：

> **整个大规模 AI 计算系统。**

这和 NVIDIA：

```text
HGX
DGX
NVLink
NVSwitch
InfiniBand
```

背后的思路其实非常类似。

---

# 53. 为什么现代 AI 芯片越来越强调“系统”而不是“单卡”？

因为模型规模不断增大：

```text
7B
70B
400B
671B MoE
1T+
```

单颗芯片越来越无法独立完成整个模型。

所以竞争逐渐从：

```text
谁的 GPU 单卡快？
```

变成：

```text
谁能够让几千、
几万、
几十万颗加速器
高效一起工作？
```

因此现代 AI 基础设施真正竞争的是：

```text
Chip
+
HBM
+
Interconnect
+
Network
+
Compiler
+
Runtime
+
Distributed Framework
+
Storage
+
Datacenter
```

---

# 54. 以后比较一张 GPU，应该看哪些指标？

建议固定按照下面 8 个维度看。

---

## 54.1 Architecture

例如：

```text
Ampere
Hopper
Blackwell
```

它告诉你：

> GPU 属于哪一代技术。

---

## 54.2 GPU Memory Capacity

例如：

```text
24GB
32GB
80GB
141GB
180GB
```

回答：

> 模型和运行时数据装不装得下？

---

## 54.3 Memory Type

例如：

```text
GDDR6
GDDR7
HBM3
HBM3e
```

---

## 54.4 Memory Bandwidth

例如：

```text
1 TB/s
3 TB/s
4.8 TB/s
```

回答：

> GPU 每秒能够从显存读取 / 写入多少数据？

---

## 54.5 Tensor Compute

重点看：

```text
BF16
FP16
FP8
FP4
```

不同精度下的 Tensor Core 性能。

---

## 54.6 GPU Interconnect

例如：

```text
PCIe
NVLink
Infinity Fabric
```

回答：

> 多 GPU 之间能多快交换数据？

---

## 54.7 Network

跨节点还要看：

```text
InfiniBand
RoCE
Ethernet
```

---

## 54.8 Software Ecosystem

例如：

```text
CUDA
ROCm
XLA
```

这个往往决定：

```text
你的软件到底能不能高效运行。
```

---

# 55. 一个非常实用的 GPU 判断方法

以后看到一个陌生型号，例如：

```text
H200
```

不要马上搜索：

```text
H200 强不强？
```

而应该依次问：

```text
1. 它是什么架构？
2. 它是什么产品定位？
3. 有多少显存？
4. 什么显存？
5. 显存带宽是多少？
6. BF16 / FP8 / FP4 性能如何？
7. 支持什么 GPU-GPU 互联？
8. 软件生态是什么？
9. 单卡形态还是多卡系统？
10. 最适合 Training 还是 Inference？
```

这样可以快速理解几乎所有 AI GPU。

---

# 56. 常见 NVIDIA GPU 产品地图

可以先建立：

```text
NVIDIA GPU
│
├── Consumer
│   │
│   ├── RTX 3090
│   ├── RTX 4090
│   ├── RTX 5090
│   └── ...
│
├── Workstation
│   │
│   └── RTX PRO
│
├── Datacenter Inference / Graphics
│   │
│   ├── T4
│   ├── L4
│   └── L40S
│
└── Datacenter AI / HPC
    │
    ├── A100
    ├── H100
    ├── H200
    ├── B200
    └── B300
```

---

# 57. 常见 AMD AI GPU 地图

```text
AMD
│
└── Instinct
    │
    ├── MI250
    ├── MI300X
    ├── MI325X
    ├── MI350X
    └── MI355X
```

软件生态：

```text
ROCm
```

---

# 58. Google TPU 地图

```text
Google TPU
│
├── TPU v4
│
├── TPU v5
│   ├── v5e
│   └── v5p
│
├── TPU v6e
│
└── TPU7x
```

软件体系重点：

```text
XLA
JAX
PyTorch TPU
```

---

# 59. GPU、TPU 和 CPU 的最终整体模型

```text
                         Compute
                            │
          ┌─────────────────┼─────────────────┐
          │                 │                 │
         CPU               GPU               TPU
          │                 │                 │
      通用计算           并行计算          AI 专用 ASIC
          │                 │                 │
      少量强核心        大量计算单元      Matrix Engine
          │                 │                 │
   OS / DB / Server     Graphics + AI      ML Workload
                            │
                  ┌─────────┴─────────┐
                  │                   │
               Consumer           Datacenter
                  │                   │
               RTX 5090        A100/H100/H200
                                    B200/B300
```

---

# 60. 四个最重要的 GPU 指标

如果只能记住四个概念，记这四个：

```text
算力
+
显存容量
+
显存带宽
+
GPU 互联
```

它们分别回答：

```text
算力
→ 算得有多快？

显存容量
→ 装不装得下？

显存带宽
→ 数据喂不喂得上？

GPU 互联
→ 多卡能不能高效一起算？
```

这四句话非常重要。

---

# 61. 为什么 H200 的升级值得特别记住？

可以将 H100 → H200 理解成：

```text
H100
│
├── Hopper
├── 80GB HBM3
└── 高 AI 计算能力
    │
    │
    │ 重点强化内存系统
    ↓
H200
│
├── Hopper
├── 141GB HBM3e
└── 更高 Memory Bandwidth
```

所以：

> H200 的核心价值之一，不只是“更多 FLOPS”，而是让超大模型拥有更大的 HBM 空间以及更高的数据访问带宽。

---

# 62. 为什么未来 AI 硬件越来越强调 HBM？

GPU Tensor Core 算得越来越快。

如果：

```text
Compute ↑↑↑
```

但：

```text
Memory Bandwidth
```

增长跟不上，就会出现：

```text
GPU Core
   │
   ↓
等待数据
```

因此：

```text
HBM
```

已经成为高端 AI 加速器非常核心的一部分。

未来 AI 芯片的竞争并不只是：

```text
更多 Tensor Core
```

而是：

```text
Tensor Core
+
HBM
+
先进封装
+
GPU Interconnect
+
Network
```

一起竞争。

---

# 63. 一个大模型训练 Cluster 的完整硬件视角

现在把所有概念拼起来：

```text
                         Training Cluster

          ┌────────────────────────────────┐
          │             Node 0             │
          │                                │
CPU ───── │ H200 H200 H200 H200            │
PCIe      │ H200 H200 H200 H200            │
          │        │                       │
          │    NVSwitch                    │
          └────────┬───────────────────────┘
                   │
                   │ InfiniBand / RoCE
                   │
          ┌────────┴───────────────────────┐
          │             Node 1             │
          │                                │
CPU ───── │ H200 H200 H200 H200            │
PCIe      │ H200 H200 H200 H200            │
          │        │                       │
          │    NVSwitch                    │
          └────────────────────────────────┘
```

软件层可能是：

```text
PyTorch
   │
Megatron / FSDP / AReaL
   │
NCCL
   │
CUDA
   │
H200
   │
NVLink / NVSwitch
   │
InfiniBand
```

这就是“大模型 Infrastructure”真正的整体视角。

---

# 64. 和大模型训练软件的映射

| 软件 / 技术 | 硬件上主要解决什么问题 |
|---|---|
| CUDA | 使用 NVIDIA GPU |
| NCCL | GPU 间集合通信 |
| Megatron | 超大模型多 GPU 并行 |
| FSDP | 参数、梯度、Optimizer State 分片 |
| Tensor Parallel | 一个 Tensor / Layer 分到多 GPU |
| Pipeline Parallel | 不同 Layer 分到不同 GPU |
| Expert Parallel | MoE Expert 分到不同 GPU |
| SGLang | GPU 上高效推理、KV Cache、调度 |
| vLLM | GPU 推理与 KV Cache 管理 |
| AReaL | RL Rollout / Training 编排 |
| InfiniBand | 跨服务器 GPU 高速通信 |

---

# 65. 以后看到“8 × H200”应该怎么理解？

看到：

```text
8 × H200
```

不要只理解成：

```text
8 张显卡
```

更准确的理解应该是：

```text
一个高性能 GPU 节点
│
├── 8 个 H200 GPU
├── 每卡约 141GB HBM
├── GPU 之间通过高速互联连接
├── 通常还有 NVSwitch
├── CPU
├── 大量系统内存
├── 高速 NIC
└── 高功率电源 / 散热
```

如果按 141GB 粗略计算：

```text
8 × 141GB
=
1128GB
```

即：

```text
约 1.1TB GPU Memory
```

但需要注意：

> 多卡显存并不会自动像普通内存一样形成一个完全透明的 1.1TB 地址空间。

软件需要通过：

```text
Tensor Parallel
FSDP
Pipeline Parallel
```

等方式显式利用这些 GPU。

---

# 66. 最容易产生的几个误区

## 误区 1：GPU 就是显卡

不完全正确。

```text
GPU
```

是计算处理器。

```text
Graphics Card
```

是包含：

```text
GPU
显存
供电
PCB
散热
接口
```

等完整组件的产品。

而数据中心 GPU 甚至可能是：

```text
SXM Module
```

而不是传统显卡形态。

---

## 误区 2：H200 数字比 H100 大，所以所有性能都翻倍

错误。

H200 的重要升级之一主要集中在：

```text
HBM 容量
+
HBM 带宽
```

它和 H100 仍然属于 Hopper 世代。

---

## 误区 3：显存越大，GPU 一定越快

错误。

例如：

```text
显存容量
```

主要决定：

```text
装不装得下
```

而性能还受到：

```text
Tensor Core
Memory Bandwidth
Kernel
Interconnect
```

影响。

---

## 误区 4：TFLOPS 最大就是最好

错误。

真实 AI workload 可能是：

```text
Compute-Bound
```

也可能是：

```text
Memory-Bound
```

甚至：

```text
Communication-Bound
```

---

## 误区 5：一台服务器 8 张卡就是 8 倍性能

错误。

多 GPU 需要通信。

最终可能受到：

```text
NVLink
NVSwitch
PCIe
NCCL
InfiniBand
并行策略
```

限制。

---

# 67. 一个非常重要的性能模型

以后可以使用这套思维：

```text
LLM Performance
        │
        ├── Compute
        │    └── Tensor Core
        │
        ├── Memory
        │    ├── HBM Capacity
        │    └── HBM Bandwidth
        │
        ├── Communication
        │    ├── NVLink
        │    ├── NVSwitch
        │    └── InfiniBand / RoCE
        │
        └── Software
             ├── CUDA
             ├── NCCL
             ├── Kernel
             ├── Megatron
             ├── FSDP
             ├── SGLang
             └── Scheduler
```

这比简单看：

```text
GPU 型号
```

有用得多。

---

# 68. 一句话理解几种常见硬件

## CPU

> 什么都能做，但不适合用大量核心执行超大规模矩阵运算。

## GPU

> 大规模并行计算设备，是现代 AI 训练和推理的主力硬件。

## Tensor Core

> GPU 内专门针对矩阵乘法和 AI 运算优化的硬件单元。

## TPU

> Google 为机器学习专门设计的 ASIC 加速器。

## RTX 5090

> 高端消费级 GPU，可以做非常强的本地 AI，但不是数据中心训练卡。

## A100

> Ampere 世代经典数据中心 AI GPU。

## H100

> Hopper 世代旗舰 AI GPU，引入 FP8 / Transformer Engine 等重要能力。

## H200

> Hopper 世代，重点提升 HBM 容量和带宽，更适合超大模型。

## B200

> Blackwell 世代数据中心 AI GPU，进一步强化低精度 AI、显存和互联能力。

## B300

> Blackwell Ultra 世代进一步强化训练、推理和 Reasoning 工作负载。

---

# 69. 最终知识地图

```text
                               AI Hardware
                                    │
        ┌───────────────────────────┼──────────────────────────┐
        │                           │                          │
       CPU                         GPU                        ASIC
        │                           │                          │
    通用计算                ┌───────┴────────┐                TPU
                            │                │                 │
                        Consumer         Datacenter           Google
                            │                │
                       RTX 5090      ┌───────┴─────────────┐
                                    │                     │
                                  L4/L40S          A/H/B Series
                                                        │
                                                       A100
                                                        ↓
                                                       H100
                                                        ↓
                                                       H200
                                                        ↓
                                                       B200
                                                        ↓
                                                       B300
```

AMD：

```text
Datacenter AI Accelerator

NVIDIA
A100 → H100 → H200 → B200 → B300

AMD
MI250 → MI300X → MI325X → MI350X / MI355X

Google
TPU v4 → TPU v5 → TPU v6e → TPU7x
```

---

# 70. 最后应该真正记住什么？

如果只留下一个大模型硬件模型，记住：

```text
GPU Performance
=
Compute
+
Memory
+
Communication
+
Software
```

进一步展开：

```text
Compute
→ Tensor Core
→ BF16 / FP8 / FP4

Memory
→ HBM Capacity
→ HBM Bandwidth

Communication
→ NVLink
→ NVSwitch
→ InfiniBand / RoCE

Software
→ CUDA
→ NCCL
→ PyTorch
→ Megatron
→ FSDP
→ SGLang
```

以及下面这句话：

> **算力决定“算得有多快”，显存容量决定“装不装得下”，显存带宽决定“数据喂不喂得上”，GPU 互联决定“多张卡能不能高效一起算”。**

理解了这四件事之后，再去学习：

```text
H100
H200
B200
Megatron
FSDP
Tensor Parallel
Pipeline Parallel
SGLang
Prefill
Decode
KV Cache
MoE
Expert Parallel
```

这些概念会容易很多。

---

# 71. 推荐的下一阶段学习顺序

如果继续沿着“大模型基础设施”学习，推荐顺序：

```text
第一阶段
GPU 基础
│
├── GPU Architecture
├── CUDA Core
├── Tensor Core
├── SM
└── Warp / Thread / Block

第二阶段
GPU Memory
│
├── HBM
├── Global Memory
├── Shared Memory
├── L2 Cache
├── Memory Bandwidth
└── Memory-Bound / Compute-Bound

第三阶段
CUDA 执行模型
│
├── Kernel
├── Thread
├── Warp
├── Block
└── Grid

第四阶段
大模型 Kernel
│
├── GEMM
├── FlashAttention
├── RMSNorm
├── Softmax
└── Triton

第五阶段
多 GPU
│
├── PCIe
├── NVLink
├── NVSwitch
├── NCCL
└── InfiniBand / RoCE

第六阶段
分布式训练
│
├── Data Parallel
├── Tensor Parallel
├── Pipeline Parallel
├── FSDP
├── Sequence Parallel
├── Context Parallel
└── Expert Parallel

第七阶段
推理系统
│
├── Prefill
├── Decode
├── KV Cache
├── Continuous Batching
├── SGLang
└── vLLM
```

这条路线最终会把：

```text
GPU 硬件
→ CUDA
→ Transformer
→ 分布式训练
→ 大模型推理
→ RL Infrastructure
```

完整地串起来。
