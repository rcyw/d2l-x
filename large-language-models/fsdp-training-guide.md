# 大模型训练中的 FSDP：从零开始循序渐进理解

> FSDP = Fully Sharded Data Parallel，中文常译为“完全分片数据并行”。  
> 它的核心作用是：**在数据并行训练中，把模型参数、梯度和优化器状态切分到多张 GPU 上，从而显著降低单卡显存压力，让更大的模型、更大的 batch size 或更长的序列训练成为可能。**

---

## 目录

1. [一句话理解 FSDP](#1-一句话理解-fsdp)
2. [为什么大模型训练会显存爆炸](#2-为什么大模型训练会显存爆炸)
3. [普通数据并行 DDP 的问题](#3-普通数据并行-ddp-的问题)
4. [FSDP 的核心思想](#4-fsdp-的核心思想)
5. [只有参数分片，模型如何正常计算](#5-只有参数分片模型如何正常计算)
6. [FSDP 一次训练 step 的完整流程](#6-fsdp-一次训练-step-的完整流程)
7. [用生活类比理解 FSDP](#7-用生活类比理解-fsdp)
8. [FSDP 和 ZeRO 的关系](#8-fsdp-和-zero-的关系)
9. [FSDP 的主要作用](#9-fsdp-的主要作用)
10. [FSDP 的代价和局限](#10-fsdp-的代价和局限)
11. [FSDP、DDP、TP、PP 的区别](#11-fsdpddptppp-的区别)
12. [什么时候应该使用 FSDP](#12-什么时候应该使用-fsdp)
13. [FSDP 常见组合方案](#13-fsdp-常见组合方案)
14. [FSDP 的常见配置点](#14-fsdp-的常见配置点)
15. [常见误区](#15-常见误区)
16. [面试或汇报时的简洁表达](#16-面试或汇报时的简洁表达)
17. [最终总结](#17-最终总结)
18. [参考资料](#18-参考资料)

---

## 1. 一句话理解 FSDP

**FSDP** 是 **Fully Sharded Data Parallel** 的缩写。

它可以理解为：

```text
数据并行 + 模型状态完全分片
```

普通数据并行中，每张 GPU 都保存完整的模型参数、完整的梯度和完整的优化器状态。FSDP 则不同，它会把这些模型状态切成若干份，分散保存到多张 GPU 上。

也就是说：

```text
DDP：每张 GPU 都有完整模型状态
FSDP：每张 GPU 只保存一部分模型状态
```

FSDP 的核心价值是：

```text
用 GPU 之间的通信，换取更低的单卡显存占用
```

它不是单纯为了加速，而是首先为了解决大模型训练中的显存瓶颈。

---

## 2. 为什么大模型训练会显存爆炸

训练一个大模型时，GPU 显存里不仅仅存放模型权重。

通常显存中至少包含以下几类内容：

| 显存内容 | 英文名 | 作用 |
|---|---|---|
| 参数 | Parameters | 模型权重，例如 Transformer 中的注意力层权重、MLP 权重 |
| 梯度 | Gradients | 反向传播计算得到，用来更新参数 |
| 优化器状态 | Optimizer States | Adam、AdamW 等优化器保存的一阶矩、二阶矩、动量等状态 |
| 激活值 | Activations | 前向传播过程中的中间结果，反向传播时需要使用 |
| 临时 Buffer | Temporary Buffers | 通信、算子执行、CUDA kernel 等过程中产生的临时显存 |
| 显存碎片 | Fragmentation | 显存分配和释放造成的不连续空间 |

其中，FSDP 主要优化的是前三类：

```text
参数 Parameters
梯度 Gradients
优化器状态 Optimizer States
```

这三类通常也被称为 **model states**，即模型状态。

### 2.1 为什么优化器状态很占显存

以 Adam 或 AdamW 为例，训练时不仅需要保存参数本身，还需要保存额外状态，例如：

```text
参数本身
梯度
一阶矩 m
二阶矩 v
可能还会有 fp32 master weights
```

因此，一个模型训练时的显存占用通常远远大于“模型权重文件大小”。

### 2.2 一个直观例子：7B 模型

假设模型有 70 亿参数，即 7B parameters。

如果使用 BF16 或 FP16，每个参数大约占 2 bytes。

那么参数本身大约需要：

```text
7B × 2 bytes ≈ 14 GB
```

但是训练时还需要梯度和优化器状态：

```text
参数：约 14 GB
梯度：约 14 GB
Adam 一阶矩：可能约 28 GB，如果用 fp32
Adam 二阶矩：可能约 28 GB，如果用 fp32
fp32 master weights：可能约 28 GB
```

实际配置不同，显存估算会不同，但可以看出一个关键事实：

```text
模型权重本身只有十几 GB，训练显存需求却可能达到几十 GB 甚至上百 GB。
```

所以，大模型训练经常遇到这样的问题：

```text
模型推理可以放进显存，但训练放不下。
```

这是因为训练比推理多了梯度、优化器状态和大量激活值。

---

## 3. 普通数据并行 DDP 的问题

在理解 FSDP 前，需要先理解普通数据并行，也就是 **DDP**。

DDP 的全称是：

```text
Distributed Data Parallel
```

它的基本思路是：

```text
每张 GPU 保存一份完整模型
每张 GPU 处理不同的数据 batch
反向传播后同步梯度
每张 GPU 各自更新模型参数
```

例如有 4 张 GPU：

```text
GPU 0：完整模型 + batch 0
GPU 1：完整模型 + batch 1
GPU 2：完整模型 + batch 2
GPU 3：完整模型 + batch 3
```

每张 GPU 算出自己的梯度之后，通过通信把梯度同步，保证所有 GPU 上的模型参数保持一致。

### 3.1 DDP 的优点

DDP 的优点非常明显：

```text
实现简单
训练速度容易扩展
每张卡计算不同数据
适合模型本身能放进单卡显存的场景
```

如果模型不大，DDP 是非常常见、非常实用的训练方式。

### 3.2 DDP 的核心问题

DDP 的问题也很明显：

```text
每张 GPU 都要保存完整模型状态
```

也就是说，每张 GPU 上都有：

```text
100% 参数
100% 梯度
100% 优化器状态
```

如果使用 4 张 GPU，DDP 的显存结构大概是：

```text
GPU 0：100% 参数 + 100% 梯度 + 100% 优化器状态
GPU 1：100% 参数 + 100% 梯度 + 100% 优化器状态
GPU 2：100% 参数 + 100% 梯度 + 100% 优化器状态
GPU 3：100% 参数 + 100% 梯度 + 100% 优化器状态
```

因此，DDP 可以解决“算得慢”的问题，但不能根本解决“单卡显存放不下模型状态”的问题。

可以这样概括：

```text
DDP 主要解决：计算吞吐不足
FSDP 主要解决：单卡显存不足
```

---

## 4. FSDP 的核心思想

FSDP 的核心思想是：

```text
不要让每张 GPU 都保存完整模型状态，而是把模型状态切分到多张 GPU 上。
```

假设有 4 张 GPU，FSDP 会将模型状态切成 4 份。

原来 DDP 的方式是：

```text
GPU 0：100% 参数 + 100% 梯度 + 100% 优化器状态
GPU 1：100% 参数 + 100% 梯度 + 100% 优化器状态
GPU 2：100% 参数 + 100% 梯度 + 100% 优化器状态
GPU 3：100% 参数 + 100% 梯度 + 100% 优化器状态
```

FSDP 的方式是：

```text
GPU 0：25% 参数 + 25% 梯度 + 25% 优化器状态
GPU 1：25% 参数 + 25% 梯度 + 25% 优化器状态
GPU 2：25% 参数 + 25% 梯度 + 25% 优化器状态
GPU 3：25% 参数 + 25% 梯度 + 25% 优化器状态
```

这就是 **sharding**，中文通常叫“分片”。

### 4.1 FSDP 中 Fully 的含义

FSDP 里的 Fully，强调的是“完全分片”。

也就是说，不只是优化器状态分片，也不只是梯度分片，而是把主要模型状态都分片：

```text
参数分片
梯度分片
优化器状态分片
```

所以 FSDP 可以理解为：

```text
Fully Sharded = 参数、梯度、优化器状态都被切分
Data Parallel = 每张 GPU 仍然处理不同数据
```

它本质上仍属于数据并行范式，只是把普通数据并行中的冗余模型状态拆开了。

---

## 5. 只有参数分片，模型如何正常计算

这里有一个关键问题：

```text
如果每张 GPU 只有一部分参数，那前向传播怎么计算完整的一层？
```

答案是：

```text
FSDP 会在真正需要计算某一层时，临时把该层参数 all-gather 成完整参数。
```

### 5.1 all-gather 是什么

假设某一层参数被切成 4 份：

```text
GPU 0：参数 shard A
GPU 1：参数 shard B
GPU 2：参数 shard C
GPU 3：参数 shard D
```

当这一层需要进行 forward 计算时，每张 GPU 都需要完整参数：

```text
完整参数 = shard A + shard B + shard C + shard D
```

于是 FSDP 会进行一次通信操作，让每张 GPU 都临时拿到完整参数：

```text
GPU 0：A + B + C + D
GPU 1：A + B + C + D
GPU 2：A + B + C + D
GPU 3：A + B + C + D
```

这个过程叫做：

```text
all-gather
```

### 5.2 用完就释放

FSDP 的关键不是永远不出现完整参数，而是：

```text
平时只保存参数分片
计算当前层时临时聚合完整参数
当前层计算完成后释放完整参数
继续只保存本地参数分片
```

可以把它理解成一种“按需加载”的机制。

### 5.3 为什么要按层 wrap

实际使用 FSDP 时，通常会对模型中的若干层进行包裹，例如 Transformer block。

这样做的意义是：

```text
只在计算当前 FSDP 单元时聚合该单元的参数
计算完该单元就释放
避免一次性聚合整个模型参数
```

如果一次性聚合整个模型，显存峰值会非常高，失去 FSDP 的意义。

因此，FSDP 的 wrapping 策略非常重要。

---

## 6. FSDP 一次训练 step 的完整流程

下面用一个简化的训练 step 来理解 FSDP。

假设模型是一个 Transformer，有很多层：

```text
Embedding
Transformer Block 1
Transformer Block 2
Transformer Block 3
...
LM Head
```

FSDP 会把模型参数切分到多张 GPU 上。

### 6.1 初始状态

训练开始前，每张 GPU 只保存自己的参数分片、梯度分片和优化器状态分片。

```text
GPU 0：参数 shard 0，优化器状态 shard 0
GPU 1：参数 shard 1，优化器状态 shard 1
GPU 2：参数 shard 2，优化器状态 shard 2
GPU 3：参数 shard 3，优化器状态 shard 3
```

此时每张 GPU 并没有完整模型参数。

### 6.2 Forward 阶段

当执行前向传播时，FSDP 会按层或按 FSDP 包裹单元执行。

对于某一个 Transformer Block：

```text
1. all-gather 当前 Block 的参数
2. 每张 GPU 临时获得当前 Block 的完整参数
3. 执行当前 Block 的 forward
4. 释放当前 Block 的完整参数
5. 继续下一个 Block
```

流程可以表示为：

```text
Block 1 参数分片
    ↓ all-gather
Block 1 完整参数
    ↓ forward
释放 Block 1 完整参数
    ↓
Block 2 参数分片
    ↓ all-gather
Block 2 完整参数
    ↓ forward
释放 Block 2 完整参数
```

这样可以避免整个模型参数同时出现在单张 GPU 显存中。

### 6.3 Backward 阶段

反向传播时，也需要用到参数。

所以 backward 阶段也会类似地进行：

```text
1. all-gather 当前层参数
2. 计算当前层 backward
3. 得到当前层梯度
4. 对梯度进行 reduce-scatter
5. 每张 GPU 只保留自己负责的梯度分片
```

### 6.4 reduce-scatter 是什么

普通 DDP 中，梯度同步通常使用 all-reduce：

```text
每张 GPU 最终都得到完整的同步后梯度
```

FSDP 中则常用 reduce-scatter：

```text
先把各 GPU 的梯度聚合
再把聚合后的梯度切分
每张 GPU 只保留其中一片
```

可以理解为：

```text
DDP：同步后，每张卡都有完整梯度
FSDP：同步后，每张卡只有梯度的一部分
```

### 6.5 Optimizer Step 阶段

优化器更新参数时，每张 GPU 只更新自己负责的参数分片。

```text
GPU 0：用梯度 shard 0 更新参数 shard 0
GPU 1：用梯度 shard 1 更新参数 shard 1
GPU 2：用梯度 shard 2 更新参数 shard 2
GPU 3：用梯度 shard 3 更新参数 shard 3
```

优化器状态也只保留对应分片。

### 6.6 一个完整 step 的抽象流程

可以把 FSDP 的一次训练 step 简化成：

```text
Forward:
    对每个 FSDP 单元：
        all-gather 参数
        forward 计算
        释放完整参数

Backward:
    对每个 FSDP 单元：
        all-gather 参数
        backward 计算
        reduce-scatter 梯度
        释放完整参数和完整梯度

Optimizer:
    每张 GPU 使用本地梯度分片
    更新本地参数分片
    更新本地优化器状态分片
```

---

## 7. 用生活类比理解 FSDP

可以把一个大模型想象成一本特别厚的百科全书。

### 7.1 DDP 的做法

DDP 相当于每个人桌上都有完整一套百科全书。

```text
优点：每个人查资料都很方便
缺点：每个人都需要一张特别大的桌子
```

对应到 GPU 训练中就是：

```text
每张 GPU 都有完整模型状态
显存压力很大
```

### 7.2 FSDP 的做法

FSDP 相当于每个人只保存百科全书的一部分。

```text
人 A：第 1-3 卷
人 B：第 4-6 卷
人 C：第 7-9 卷
人 D：第 10-12 卷
```

当大家需要查某一章内容时，就临时互相借阅，凑出完整章节。

查完以后，各自把书还回去，只保留自己负责的那几卷。

对应到 GPU 训练中就是：

```text
平时只保存参数分片
计算时临时 all-gather 完整参数
计算完释放完整参数
```

### 7.3 类比总结

```text
DDP：每个人都有完整书，查得快，但桌子要很大
FSDP：每个人只有部分书，桌子压力小，但需要频繁互相借书
```

所以 FSDP 的本质是：

```text
用通信换显存
```

---

## 8. FSDP 和 ZeRO 的关系

理解 FSDP 时，经常会看到另一个概念：**ZeRO**。

ZeRO 的全称是：

```text
Zero Redundancy Optimizer
```

它的核心目标也是减少数据并行中的冗余模型状态。

### 8.1 ZeRO 的三个阶段

可以粗略理解为：

| 方法 | 切分内容 | 说明 |
|---|---|---|
| ZeRO-1 | 优化器状态 | 每张 GPU 不再保存完整优化器状态 |
| ZeRO-2 | 优化器状态 + 梯度 | 在 ZeRO-1 基础上进一步切分梯度 |
| ZeRO-3 | 优化器状态 + 梯度 + 参数 | 模型状态基本完全分片 |

### 8.2 FSDP 与 ZeRO-3 的关系

FSDP 的思想和 ZeRO-3 非常接近。

都可以理解为：

```text
把参数、梯度、优化器状态全部切分到多张 GPU 上
```

因此，可以粗略地说：

```text
FSDP ≈ PyTorch 生态中的 ZeRO-3 风格实现
```

不过在具体实现、API、checkpoint、参数管理、通信调度等方面，不同框架会有所区别。

### 8.3 为什么叫 Zero Redundancy

普通 DDP 中存在大量冗余：

```text
每张 GPU 都保存完整参数
每张 GPU 都保存完整梯度
每张 GPU 都保存完整优化器状态
```

这些副本在数据并行中是重复的。

ZeRO 和 FSDP 的目标就是减少这种冗余。

---

## 9. FSDP 的主要作用

### 9.1 作用一：训练更大的模型

这是 FSDP 最重要的作用。

如果不用 FSDP，每张 GPU 都要保存完整模型状态。模型稍大时，单卡可能直接 OOM。

使用 FSDP 后，模型状态会分布到多张 GPU 上。

理想情况下，模型状态的单卡显存占用大致可以从：

```text
完整模型状态显存
```

降低为：

```text
完整模型状态显存 / GPU 数量
```

例如 4 张 GPU 时，每张 GPU 理论上只需要保存约 1/4 的参数、梯度和优化器状态。

不过这只是理想化估计，实际显存还包括：

```text
激活值
临时 all-gather 出来的完整参数
通信 buffer
CUDA 临时空间
显存碎片
```

所以实际不会完美等于除以 GPU 数量。

### 9.2 作用二：支持更大的 batch size

如果模型本身可以训练，但显存非常紧张，FSDP 节省出来的显存可以用来增加 batch size。

更大的 batch size 可能带来：

```text
更高的训练吞吐
更稳定的梯度估计
更好的 GPU 利用率
```

当然，batch size 变大后学习率、warmup、优化器设置等也可能需要相应调整。

### 9.3 作用三：支持更长的 sequence length

在大语言模型中，sequence length，也就是上下文长度，对显存影响非常大。

长上下文会带来更多激活值和注意力计算开销。

FSDP 主要节省模型状态显存，因此可以释放部分显存给更长的上下文。

例如：

```text
原来只能训练 2K context
使用 FSDP 后，可能可以尝试 4K、8K 或更长 context
```

具体能提升多少取决于模型大小、batch size、attention 实现、activation checkpointing 等因素。

### 9.4 作用四：降低优化器状态显存

对 AdamW 这类优化器来说，优化器状态往往非常占显存。

FSDP 会把优化器状态也切分，因此对训练大模型非常关键。

相比只切参数，切优化器状态通常能带来更明显的显存收益。

### 9.5 作用五：保留相对自然的训练代码风格

虽然 FSDP 内部有复杂的分片、聚合、通信和释放逻辑，但从训练循环看，仍然接近普通 PyTorch 训练：

```python
for batch in dataloader:
    optimizer.zero_grad()
    output = model(batch)
    loss = compute_loss(output)
    loss.backward()
    optimizer.step()
```

用户主要需要改变的是模型包装、初始化、checkpoint 和混合精度等配置。

---

## 10. FSDP 的代价和局限

FSDP 不是免费午餐。

它通过减少显存换来了额外通信和实现复杂度。

### 10.1 代价一：通信更多

FSDP 在 forward 和 backward 中需要频繁通信：

```text
forward 前：all-gather 参数
backward 中：all-gather 参数
backward 后：reduce-scatter 梯度
```

因此，FSDP 对 GPU 间通信能力要求更高。

如果是单机多卡：

```text
NVLink 通常优于普通 PCIe
高速互联越好，FSDP 越容易发挥效果
```

如果是多机多卡：

```text
InfiniBand 或其他高速网络会非常重要
```

网络较慢时，FSDP 可能显著拖慢训练速度。

### 10.2 代价二：配置更复杂

相比 DDP，FSDP 需要考虑更多配置。

例如：

```text
哪些层需要被 FSDP wrap
是否使用 auto wrap policy
是否使用 mixed precision
是否开启 activation checkpointing
是否使用 CPU offload
checkpoint 如何保存和加载
optimizer 在什么时候初始化
state_dict 使用 full 还是 sharded
```

这些配置会影响：

```text
显存占用
训练速度
checkpoint 文件大小
恢复训练复杂度
多机稳定性
```

### 10.3 代价三：显存峰值仍可能很高

虽然 FSDP 平时只保存参数分片，但计算某一层时需要临时 all-gather 完整参数。

因此显存中仍会短暂出现完整参数。

如果 wrap 粒度太粗，例如一次包裹整个大模型，那么一次 all-gather 的参数量过大，峰值显存仍然可能爆炸。

所以 FSDP 的 wrap 粒度很重要。

### 10.4 代价四：FSDP 主要省 model states，不直接省 activation

FSDP 主要切分：

```text
参数
梯度
优化器状态
```

但 activation 显存并不会因为 FSDP 自动大幅降低。

长序列、大 batch、大模型层数都会产生很多 activation。

因此在 LLM 训练中，经常需要组合：

```text
FSDP + activation checkpointing
```

activation checkpointing 的思路是：

```text
前向传播时少存一些中间激活
反向传播时重新计算这些激活
用更多计算换更少显存
```

### 10.5 代价五：调试难度更高

FSDP 会改变参数的存储方式，参数可能以分片形式存在。

这会影响：

```text
模型权重查看
checkpoint 保存加载
梯度检查
自定义模块兼容性
部分手写 optimizer 或 hook
```

一些在单卡或 DDP 中正常工作的代码，迁移到 FSDP 后可能需要适配。

---

## 11. FSDP、DDP、TP、PP 的区别

大模型训练中常见的并行方式有多种，容易混淆。

下面是一个简化对比。

| 技术 | 全称 | 主要解决什么 | 简单理解 |
|---|---|---|---|
| DDP | Distributed Data Parallel | 提升训练吞吐 | 每张 GPU 一份完整模型，数据分开跑 |
| FSDP | Fully Sharded Data Parallel | 降低模型状态显存 | 参数、梯度、优化器状态分片 |
| TP | Tensor Parallel | 单层太大或矩阵乘法太重 | 把一个大矩阵运算切到多张 GPU |
| PP | Pipeline Parallel | 模型层数很多，整体太大 | 不同层放在不同 GPU 上流水执行 |
| Activation Checkpointing | 激活检查点 | 降低激活显存 | 少存中间结果，反向时重算 |

### 11.1 DDP 和 FSDP 的区别

DDP：

```text
每张 GPU 都保存完整模型
每张 GPU 处理不同数据
同步完整梯度
```

FSDP：

```text
每张 GPU 只保存模型状态的一部分
每张 GPU 仍然处理不同数据
计算时临时聚合参数
梯度同步后继续保持分片
```

一句话区别：

```text
DDP 复制模型，FSDP 切分模型状态。
```

### 11.2 FSDP 和 Tensor Parallel 的区别

FSDP 主要切的是模型状态存储：

```text
参数怎么存
梯度怎么存
优化器状态怎么存
```

Tensor Parallel 主要切的是计算本身：

```text
一个大矩阵乘法拆给多张 GPU 算
```

例如一个很大的线性层：

```text
Y = XW
```

Tensor Parallel 可能会把 W 按列或按行切开，让多张 GPU 共同完成这一层计算。

### 11.3 FSDP 和 Pipeline Parallel 的区别

Pipeline Parallel 是把不同层放到不同 GPU 上。

例如：

```text
GPU 0：Embedding + Block 1-8
GPU 1：Block 9-16
GPU 2：Block 17-24
GPU 3：Block 25-32 + LM Head
```

这适合模型层数很多、整体无法放到单卡或单组 GPU 的场景。

FSDP 则是每张 GPU 都参与数据并行，但每张 GPU 只保存模型状态分片。

### 11.4 实际训练中的组合

实际大模型训练可能会组合多种方式：

```text
小模型：DDP
中大型模型：FSDP
更大模型：FSDP + TP
超大模型：FSDP + TP + PP + Activation Checkpointing
```

---

## 12. 什么时候应该使用 FSDP

### 12.1 适合使用 FSDP 的情况

以下场景通常适合考虑 FSDP：

```text
模型训练时单卡或 DDP 显存不足
AdamW 优化器状态太大
想训练更大的模型
想用更大的 batch size
想支持更长的 sequence length
多卡之间通信条件较好
正在训练或微调 7B、13B、30B、70B 等大模型
```

### 12.2 不一定需要 FSDP 的情况

以下场景不一定需要 FSDP：

```text
模型较小，DDP 已经训练良好
显存不是瓶颈
通信环境较差
训练主要瓶颈是数据加载或 CPU 预处理
模型结构非常特殊，FSDP 适配成本较高
```

### 12.3 一个实用判断

可以用下面这个经验判断：

```text
如果 DDP 能稳定跑，并且显存够用，优先用 DDP。
如果 DDP 因为显存不足跑不了，再考虑 FSDP。
如果 FSDP 仍然不够，再考虑 FSDP + TP / PP / checkpointing 等组合。
```

---

## 13. FSDP 常见组合方案

### 13.1 FSDP + Mixed Precision

混合精度训练通常使用 BF16 或 FP16 来降低显存和提升速度。

常见组合：

```text
参数计算：BF16 / FP16
梯度通信：BF16 / FP16
部分优化器状态：FP32
```

在大模型训练中，BF16 通常更稳定，尤其是在支持 BF16 的 GPU 上。

### 13.2 FSDP + Activation Checkpointing

FSDP 省的是模型状态显存，而 activation checkpointing 省的是激活显存。

两者组合非常常见：

```text
FSDP：减少参数、梯度、优化器状态显存
Activation Checkpointing：减少前向中间激活显存
```

这是一种典型的“通信 + 重算”换显存方案。

### 13.3 FSDP + CPU Offload

CPU offload 是把部分状态卸载到 CPU 内存中。

它可以进一步降低 GPU 显存占用，但代价是：

```text
CPU-GPU 数据传输增加
训练速度可能明显下降
对 PCIe 带宽敏感
```

CPU offload 更适合显存特别紧张、速度不是首要目标的场景。

### 13.4 FSDP + Tensor Parallel

如果单个层太大，或者单个矩阵乘法本身无法高效放在一张 GPU 上，可以引入 Tensor Parallel。

组合方式大致是：

```text
Tensor Parallel：切分单层计算
FSDP：切分模型状态
```

这在更大规模模型训练中很常见。

### 13.5 FSDP + Pipeline Parallel

如果模型层数很多，可以用 Pipeline Parallel 把不同层放到不同 GPU 组上。

再在每个 pipeline stage 内使用 FSDP。

这种组合通常出现在非常大规模训练系统中。

---

## 14. FSDP 的常见配置点

实际使用 FSDP 时，下面这些配置非常关键。

### 14.1 Wrap 策略

FSDP 需要决定哪些模块被包裹。

常见做法是按 Transformer block 包裹：

```text
FSDP(TransformerBlock 1)
FSDP(TransformerBlock 2)
FSDP(TransformerBlock 3)
...
```

这样每次只 all-gather 一个 block 的参数，而不是整个模型参数。

### 14.2 Auto Wrap Policy

手动包裹每一层比较麻烦，因此常使用 auto wrap policy。

它可以按规则自动选择需要 FSDP 包裹的模块。

常见规则包括：

```text
按参数量阈值包裹
按模块类型包裹，例如 TransformerBlock
按层级结构包裹
```

### 14.3 Mixed Precision

混合精度会影响：

```text
显存占用
训练速度
数值稳定性
通信量
```

常见选择：

```text
BF16：稳定性较好，适合支持 BF16 的硬件
FP16：显存省，但可能需要 loss scaling
FP32：稳定但显存和速度压力更大
```

### 14.4 Optimizer 初始化时机

在某些 FSDP 实现中，optimizer 应该在模型被 FSDP 包裹之后再创建。

原因是：

```text
FSDP 包裹后，参数对象和存储形式可能发生变化
optimizer 需要拿到 FSDP 管理后的参数
```

如果顺序错误，可能导致 optimizer 管理的参数不是最终训练参数。

### 14.5 Checkpoint 策略

FSDP 下 checkpoint 有多种保存方式。

常见包括：

```text
Full state dict：保存完整模型权重
Sharded state dict：每张 GPU 保存自己的分片
Local state dict：保存本地视角下的状态
```

选择哪种取决于：

```text
是否需要单机加载
是否需要跨并行度恢复
checkpoint 文件大小
保存和加载速度
部署方式
```

### 14.6 Prefetch 和通信重叠

为了提高性能，FSDP 可能会使用参数预取和通信计算重叠。

核心目标是：

```text
在当前层计算时，提前准备下一层需要的参数
尽量减少 GPU 等待通信的时间
```

这类优化会影响训练吞吐和显存峰值。

---

## 15. 常见误区

### 15.1 误区一：FSDP 会让训练一定更快

不一定。

FSDP 的首要目标是省显存，而不是无条件提速。

它增加了通信开销。如果通信瓶颈很严重，FSDP 可能比 DDP 慢。

正确理解是：

```text
FSDP 让原本放不下的模型可以训练
训练速度是否更快取决于模型规模、网络带宽、wrap 策略和 batch size
```

### 15.2 误区二：FSDP 可以解决所有显存问题

不完全。

FSDP 主要减少模型状态显存，但 activation 仍然可能很大。

如果长上下文训练时仍然 OOM，可能还需要：

```text
activation checkpointing
更小 batch size
flash attention
sequence parallel
更细粒度并行
```

### 15.3 误区三：GPU 数量翻倍，显存压力一定减半

这是理想情况，不是实际情况。

实际训练还有额外开销：

```text
临时 all-gather 参数
通信 buffer
activation
CUDA workspace
显存碎片
```

所以显存不会完美按 GPU 数量线性下降。

### 15.4 误区四：FSDP 等于模型并行

FSDP 属于数据并行范式下的模型状态分片。

它和 Tensor Parallel、Pipeline Parallel 不同。

更准确地说：

```text
FSDP 是 sharded data parallel，不是传统意义上的 tensor/model parallel。
```

### 15.5 误区五：FSDP 下每张 GPU 永远没有完整参数

不准确。

FSDP 平时只保存参数分片，但在计算某个 FSDP 单元时，会临时 all-gather 出完整参数。

正确表述是：

```text
FSDP 不长期保存完整参数，只在需要计算时短暂聚合完整参数。
```

---

## 16. 面试或汇报时的简洁表达

如果需要在面试、技术分享或项目汇报中解释 FSDP，可以这样说：

> FSDP 是 Fully Sharded Data Parallel，是一种分片数据并行训练方法。普通 DDP 会在每张 GPU 上保存完整的参数、梯度和优化器状态，因此大模型训练时显存开销很高。FSDP 会把这些模型状态切分到多张 GPU 上，平时每张卡只保存自己的分片；在 forward 和 backward 需要计算某一层时，再通过 all-gather 临时聚合完整参数，用完后释放；反向传播后通过 reduce-scatter 得到梯度分片，每张卡只更新自己负责的参数分片。它的核心作用是用通信换显存，从而支持更大模型、更大 batch size 或更长上下文的训练。

也可以进一步压缩成一句话：

> FSDP 的本质是在数据并行中切分参数、梯度和优化器状态，降低单卡显存占用，代价是增加 GPU 间通信。

---

## 17. 最终总结

FSDP 可以从以下几个层次理解：

### 17.1 从目的看

```text
解决大模型训练中的单卡显存瓶颈
```

### 17.2 从方法看

```text
把参数、梯度、优化器状态切分到多张 GPU 上
```

### 17.3 从执行过程看

```text
平时只保存分片
计算当前层时 all-gather 完整参数
计算完成后释放完整参数
反向传播后 reduce-scatter 梯度
每张 GPU 更新自己的参数分片
```

### 17.4 从代价看

```text
减少显存占用
增加通信开销
增加配置和调试复杂度
```

### 17.5 从适用场景看

```text
当 DDP 因为显存不足无法训练大模型时，FSDP 是非常重要的选择。
```

最终可以用一句话总结：

> **FSDP 的作用是：在数据并行训练中，把每张 GPU 上重复保存的参数、梯度和优化器状态切分开，平时只保存本地分片，计算某一层时再临时聚合完整参数，用完释放，从而用更多通信换取更低显存，帮助训练更大的模型。**

---

## 18. 参考资料

以下资料可作为进一步学习 FSDP 的参考：

1. [PyTorch FSDP Tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
2. [Introducing PyTorch Fully Sharded Data Parallel API](https://pytorch.org/blog/introducing-pytorch-fully-sharded-data-parallel-api/)
3. [FairScale: OSS, SDP, FSDP Deep Dive](https://fairscale.readthedocs.io/en/latest/deep_dive/oss_sdp_fsdp.html)

---

## 附录：核心术语速查表

| 术语 | 含义 |
|---|---|
| FSDP | Fully Sharded Data Parallel，完全分片数据并行 |
| DDP | Distributed Data Parallel，分布式数据并行 |
| Shard | 分片，把完整对象切成多份 |
| Parameter | 模型参数，也就是权重 |
| Gradient | 梯度，反向传播计算得到 |
| Optimizer State | 优化器状态，如 Adam 的一阶矩、二阶矩 |
| Activation | 前向传播中间结果，反向传播需要使用 |
| All-gather | 各 GPU 交换分片，临时拼出完整数据 |
| Reduce-scatter | 先聚合再切分，每张 GPU 只保留结果的一部分 |
| ZeRO | Zero Redundancy Optimizer，减少数据并行冗余状态的技术 |
| TP | Tensor Parallel，张量并行 |
| PP | Pipeline Parallel，流水线并行 |
| CPU Offload | 把部分状态卸载到 CPU 内存 |
| Mixed Precision | 混合精度训练，例如 BF16 / FP16 |
| Activation Checkpointing | 激活检查点，用重算换显存 |

