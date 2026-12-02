# 3B / 4B 模型、BF16 / FP8 精度与训练条件：循序渐进介绍

## 目录

1. [3B、4B 模型是什么意思](#1-3b4b-模型是什么意思)
2. [参数量越大意味着什么](#2-参数量越大意味着什么)
3. [参数量和显存的关系](#3-参数量和显存的关系)
4. [FP32、FP16、BF16、FP8 是什么](#4-fp32fp16bf16fp8-是什么)
5. [BF16 和 FP8 的核心区别](#5-bf16-和-fp8-的核心区别)
6. [为什么大模型训练常用 BF16](#6-为什么大模型训练常用-bf16)
7. [FP8 为什么更快，但也更难](#7-fp8-为什么更快但也更难)
8. [推理、微调、全参训练、预训练的区别](#8-推理微调全参训练预训练的区别)
9. [训练 3B / 4B 模型需要哪些条件](#9-训练-3b--4b-模型需要哪些条件)
10. [3B / 4B 模型适合什么场景](#10-3b--4b-模型适合什么场景)
11. [结合 Agentic RL / SWE RL 如何理解](#11-结合-agentic-rl--swe-rl-如何理解)
12. [推荐实践路径](#12-推荐实践路径)
13. [总结](#13-总结)

---

# 1. 3B、4B 模型是什么意思？

在大模型领域，经常会看到：

- 3B 模型
- 4B 模型
- 7B 模型
- 32B 模型
- 70B 模型

这里的 **B = Billion = 十亿**。

所以：

| 说法 | 含义 |
|---|---|
| 3B 模型 | 大约 30 亿个参数 |
| 4B 模型 | 大约 40 亿个参数 |
| 7B 模型 | 大约 70 亿个参数 |
| 32B 模型 | 大约 320 亿个参数 |
| 70B 模型 | 大约 700 亿个参数 |

这里的“参数”可以简单理解成模型内部的**可学习权重**。

一个 Transformer 大模型内部有大量矩阵，例如：

```text
输入 token
   ↓
Embedding
   ↓
Transformer Layer 1
   ↓
Transformer Layer 2
   ↓
...
   ↓
Transformer Layer N
   ↓
输出 token 概率
```

每一层里面会有很多权重矩阵，例如：

```text
Wq / Wk / Wv / Wo
FFN / MLP 权重
LayerNorm 权重
Embedding 权重
输出头权重
```

这些矩阵中的数字加起来，就是模型参数量。

所以需要注意：

```text
3B 模型不是 3GB 文件。
3B 的意思是模型大约有 30 亿个参数。
```

---

# 2. 参数量越大意味着什么？

一般情况下，模型参数量越大，模型的表达能力上限可能越高。

但是不能简单理解为：

```text
4B 一定比 3B 强
7B 一定比 4B 强
70B 一定比 32B 强
```

模型能力不仅由参数量决定，还受很多因素影响：

| 因素 | 说明 |
|---|---|
| 参数量 | 3B、4B、7B、32B、70B |
| 训练数据质量 | 数据质量非常关键 |
| 训练 token 数量 | 模型训练时看过多少文本、代码、数学、工具轨迹 |
| 模型结构 | Dense、MoE、MLA、GQA、Linear Attention 等 |
| 上下文长度 | 8K、32K、128K、1M 等 |
| 后训练方法 | SFT、RLHF、DPO、GRPO、SWE RL 等 |
| 推理策略 | temperature、top_p、tool use、thinking budget 等 |
| 评测任务 | 通用问答、代码、数学、Agent、SWE-bench 等 |

更准确的说法是：

```text
在数据、训练方法、模型结构、后训练质量接近的情况下，
参数量越大，模型通常上限越高，但成本也越高。
```

也就是说：

```text
参数量决定模型容量的一部分；
数据和训练方法决定这个容量有没有被有效利用。
```

---

# 3. 参数量和显存的关系

模型参数本质上是一堆数字。

这些数字用什么格式存储，会直接影响显存占用。

常见格式如下：

| 数值格式 | 每个参数占用 |
|---|---|
| FP32 | 4 bytes |
| BF16 | 2 bytes |
| FP16 | 2 bytes |
| FP8 | 1 byte |
| INT8 | 1 byte |
| INT4 | 0.5 byte |

只看模型权重本身，可以粗略估算：

```text
模型权重显存 ≈ 参数量 × 每个参数字节数
```

## 3.1 以 3B 模型为例

3B 模型大约有 30 亿个参数。

如果使用 BF16：

```text
3B × 2 bytes ≈ 6GB
```

如果使用 FP8：

```text
3B × 1 byte ≈ 3GB
```

如果使用 FP32：

```text
3B × 4 bytes ≈ 12GB
```

## 3.2 以 4B 模型为例

4B 模型大约有 40 亿个参数。

如果使用 BF16：

```text
4B × 2 bytes ≈ 8GB
```

如果使用 FP8：

```text
4B × 1 byte ≈ 4GB
```

如果使用 FP32：

```text
4B × 4 bytes ≈ 16GB
```

## 3.3 注意：权重显存不等于实际显存

上面的估算只包含**模型权重本身**。

实际推理还需要：

```text
模型权重
+ KV Cache
+ activation 临时中间结果
+ runtime buffer
+ CUDA / 框架开销
```

实际训练还需要：

```text
模型权重
+ gradient
+ optimizer states
+ activation
+ communication buffer
+ checkpoint buffer
```

所以：

```text
推理显存 < 训练显存
```

而且训练显存通常比推理显存大很多。

---

# 4. FP32、FP16、BF16、FP8 是什么？

这些都是**浮点数格式**，也就是用来表示小数的数字格式。

可以先这样理解：

```text
FP32：精度高，显存大，训练稳定，但慢
FP16：显存减半，速度快，但数值范围较小
BF16：显存减半，数值范围接近 FP32，训练更稳定
FP8 ：显存更省，速度更快，但训练更难
```

---

## 4.1 FP32

FP32 = 32-bit floating point。

一个 FP32 数字使用 32 个 bit 表示，也就是 4 bytes。

特点：

```text
优点：精度高，数值稳定
缺点：显存占用大，计算成本高
```

早期深度学习训练大量使用 FP32。

但是在大模型训练中，如果全程使用 FP32，显存和计算成本会非常高。

---

## 4.2 FP16

FP16 = 16-bit floating point。

一个 FP16 数字使用 16 个 bit 表示，也就是 2 bytes。

相比 FP32：

```text
显存减半
计算更快
但数值范围更小
```

FP16 曾经是混合精度训练的主流格式。

但是在大模型训练中，FP16 容易遇到数值稳定性问题，例如：

```text
overflow
underflow
NaN
Inf
loss 爆炸
梯度异常
```

因此，很多现代大模型训练更偏向使用 BF16。

---

## 4.3 BF16

BF16 = Brain Floating Point 16。

它也是 16-bit，一个数字占 2 bytes。

但是 BF16 和 FP16 的内部结构不同。

可以简单理解为：

```text
FP16：精度稍高一些，但数值范围较小
BF16：精度稍低一些，但数值范围接近 FP32
```

这对大模型训练非常重要。

因为大模型训练时，activation、gradient、attention score、loss 等数值可能变化很大。如果数值范围不够，就容易训练不稳定。

BF16 的优势是：

```text
显存接近 FP16
速度接近 FP16
数值范围接近 FP32
训练稳定性更好
```

因此，现在很多 LLM 训练默认使用：

```text
BF16 mixed precision
```

也就是：

```text
大部分矩阵计算使用 BF16
部分数值敏感操作使用 FP32
```

例如：

```text
权重：BF16
activation：BF16
部分梯度：BF16 / FP32 混合
optimizer states：通常 FP32
LayerNorm / softmax / loss：可能使用 FP32
```

---

## 4.4 FP8

FP8 = 8-bit floating point。

一个 FP8 数字只占 1 byte。

相比 BF16：

```text
BF16：2 bytes
FP8 ：1 byte
```

所以 FP8 理论上可以带来：

```text
权重显存更小
显存带宽压力更低
矩阵乘法更快
训练吞吐更高
```

但是 FP8 的问题也很明显：

```text
精度更低
数值范围更有限
训练更容易不稳定
需要 scaling / calibration
不是所有算子都适合 FP8
强依赖 GPU 和训练框架支持
```

所以大模型中的 FP8 通常不是“所有东西都用 FP8”，而是：

```text
部分 GEMM 矩阵乘法使用 FP8
部分权重或 activation 使用 FP8
敏感算子仍然使用 BF16 / FP32
```

例如：

```text
Attention softmax：可能仍然使用 FP32
LayerNorm：可能仍然使用 BF16 / FP32
Loss 计算：通常使用 FP32
Optimizer states：通常使用 FP32
部分权重 / activation / GEMM：使用 FP8
```

---

# 5. BF16 和 FP8 的核心区别

| 维度 | BF16 | FP8 |
|---|---|---|
| 每个数字大小 | 2 bytes | 1 byte |
| 显存占用 | 较低 | 更低 |
| 计算速度 | 快 | 更快，取决于硬件 |
| 数值稳定性 | 较好 | 更难 |
| 训练难度 | 中等 | 更高 |
| 硬件要求 | A100 / H100 / TPU / 昇腾等常见支持 | 更依赖新硬件 |
| 框架成熟度 | 很成熟 | 正在快速普及 |
| 常见用途 | LLM 训练主流格式 | 高性能训练 / 推理优化 |
| 是否适合初学 | 适合 | 不建议一开始就用 |

可以这样记：

```text
BF16：大模型训练的稳定默认选择
FP8 ：大模型训练和推理的性能优化选择
```

---

# 6. 为什么大模型训练常用 BF16？

原因是 BF16 在成本和稳定性之间取得了很好的平衡。

## 6.1 相比 FP32，BF16 更省

FP32 一个参数占 4 bytes。

BF16 一个参数占 2 bytes。

所以 BF16 可以让权重显存大约减半。

例如 4B 模型：

```text
FP32 权重 ≈ 16GB
BF16 权重 ≈ 8GB
```

## 6.2 相比 FP16，BF16 更稳定

FP16 虽然也是 2 bytes，但数值范围比 BF16 小。

大模型训练时，很多地方都可能出现较大或较小的数值：

```text
attention score
activation
gradient
loss scale
optimizer update
```

BF16 数值范围接近 FP32，所以更不容易出现：

```text
NaN
Inf
梯度爆炸
loss 异常
```

因此，在 LLM 训练中，BF16 通常是更稳妥的默认选择。

---

# 7. FP8 为什么更快，但也更难？

FP8 的核心优势来自两个方面：

```text
每个数字更小
矩阵乘法更快
```

## 7.1 显存占用更低

BF16 每个参数 2 bytes。

FP8 每个参数 1 byte。

所以从权重角度看：

```text
FP8 理论上比 BF16 省一半显存
```

## 7.2 显存带宽压力更小

大模型训练和推理中，经常不是单纯计算不够，而是显存带宽压力很大。

FP8 数字更小，意味着同样时间内可以搬运更多数据。

这对大规模矩阵乘法有利。

## 7.3 训练更容易不稳定

但是 FP8 精度更低，数值表达能力更弱。

因此需要配套机制，例如：

```text
scaling
amax history
calibration
per-tensor scale
per-channel scale
FP8 recipe
敏感算子回退 BF16 / FP32
```

所以 FP8 不是简单地把 dtype 改成 fp8 就可以了。

它需要硬件、框架、算子库和训练策略一起支持。

---

# 8. 推理、微调、全参训练、预训练的区别

当我们说“训练 3B / 4B 模型”时，需要先区分到底是哪种任务。

不同任务的资源差别非常大。

---

## 8.1 推理 Inference

推理只是加载模型，让它回答问题。

流程是：

```text
输入 prompt
   ↓
模型前向计算
   ↓
生成 token
   ↓
输出回答
```

推理资源最低。

3B / 4B 模型如果做 INT4 量化，在个人电脑或消费级 GPU 上通常可以尝试。

例如：

```text
3B INT4 权重 ≈ 1.5GB
4B INT4 权重 ≈ 2GB
```

但实际推理还需要 KV Cache。

上下文越长、并发越高，KV Cache 占用越大。

---

## 8.2 LoRA / QLoRA 微调

LoRA / QLoRA 是个人或小团队最适合入门的训练方式。

它不是更新全部模型参数，而是在模型旁边加一些小的可训练矩阵。

可以理解为：

```text
原模型参数：冻结
LoRA 参数：训练
```

结构上类似：

```text
原始权重 W：不动
新增低秩矩阵 A / B：训练
```

优点：

```text
显存需求低
训练速度快
数据量要求较低
适合领域微调
适合指令微调
适合代码风格微调
适合小规模实验
```

对于 3B / 4B 模型，LoRA 微调通常可以用：

```text
单张 24GB GPU
单张 48GB GPU
或者更大的云 GPU
```

QLoRA 会进一步降低显存需求，因为底座模型可以用量化形式加载，只训练少量 LoRA 参数。

---

## 8.3 全参数微调 Full Fine-tuning

全参数微调会更新模型的所有参数。

例如 4B 模型：

```text
40 亿参数全部参与训练
```

这比 LoRA 贵很多。

训练时需要保存：

```text
模型权重
梯度
优化器状态
activation
通信 buffer
临时 tensor
```

如果使用 AdamW，全参训练中每个参数可能对应多个状态：

```text
weight
gradient
Adam m
Adam v
master weight
```

粗略估算，BF16 全参训练时，单个参数可能需要：

```text
12 ~ 16 bytes / parameter
```

那么 4B 模型仅参数相关状态可能就是：

```text
4B × 12 bytes = 48GB
4B × 16 bytes = 64GB
```

这还不包括 activation、通信 buffer、临时 tensor。

所以全参训练 3B / 4B 模型，通常需要：

```text
多张高显存 GPU
FSDP / ZeRO
分布式训练框架
activation checkpointing
稳定的数据管线
```

---

## 8.4 从零预训练 Pretraining

从零预训练是最贵的。

模型一开始是随机初始化参数：

```text
随机初始化
   ↓
看海量 token
   ↓
学习语言、代码、知识、推理模式
   ↓
得到 base model
```

这需要：

```text
海量高质量数据
大量 GPU
长时间训练
分布式训练系统
故障恢复能力
高质量 tokenizer
模型结构设计
数据清洗和去重
checkpoint 管理
评测体系
```

对于个人来说，从零预训练 3B / 4B 模型通常不现实。

对公司来说，也需要比较完整的训练基础设施。

---

# 9. 训练 3B / 4B 模型需要哪些条件？

训练模型不是只有 GPU，还需要完整的工程体系。

可以分成七类条件。

---

## 9.1 条件一：算力

训练主要依赖 GPU。

常见 GPU 包括：

```text
NVIDIA A100 40GB / 80GB
NVIDIA H100 / H200
NVIDIA L40S
RTX 4090 24GB
RTX 6000 Ada 48GB
A800 / H800
国产 AI 加速卡
```

不同任务的资源要求不同：

| 任务 | 资源要求 |
|---|---|
| 3B / 4B 推理 | 单卡 / Mac / 消费级 GPU 可尝试 |
| 3B / 4B LoRA | 单张 24GB GPU 起步更现实 |
| 3B / 4B QLoRA | 16GB ~ 24GB 也可能尝试 |
| 3B / 4B 全参 SFT | 通常需要多卡或 80GB 级 GPU |
| 3B / 4B 从零预训练 | 多机多卡更现实 |
| 30B+ 全参训练 | 明显进入集群级别 |

---

## 9.2 条件二：显存

显存主要被这些部分占用：

```text
模型权重
梯度
优化器状态
activation
KV Cache
通信 buffer
临时 tensor
```

推理显存大致是：

```text
推理显存 ≈ 模型权重 + KV Cache + runtime buffer
```

训练显存大致是：

```text
训练显存 ≈ 权重 + 梯度 + 优化器状态 + activation + buffer
```

3B / 4B 的 BF16 权重本身并不算特别大：

```text
3B BF16 ≈ 6GB
4B BF16 ≈ 8GB
```

但是训练时远不止权重。

全参训练时，3B / 4B 可能需要几十 GB 到上百 GB 的显存，具体取决于：

```text
sequence length
global batch size
micro batch size
optimizer
是否使用 ZeRO
是否使用 FSDP
是否使用 tensor parallel
是否使用 activation checkpointing
```

---

## 9.3 条件三：数据

不同训练阶段需要不同类型的数据。

### 9.3.1 预训练数据

预训练数据用于让模型学习语言、代码和知识。

常见来源：

```text
网页文本
书籍
论文
代码仓库
问答数据
数学数据
多语言数据
领域数据
```

要求：

```text
规模大
质量高
去重
去毒
去隐私
去污染
格式统一
比例合理
```

### 9.3.2 SFT 数据

SFT = Supervised Fine-tuning。

SFT 数据用于让模型学习“如何回答”。

典型格式：

```text
instruction -> response
问题 -> 答案
任务描述 -> 解法
代码 issue -> patch
工具调用轨迹 -> 最终回答
```

SFT 数据规模通常比预训练数据小很多，但质量要求更高。

### 9.3.3 RL 数据

RL 数据用于让模型通过 reward 优化行为。

在 SWE RL / Agentic RL 场景中，数据通常包括：

```text
任务 instance
Agent rollout / trajectory
sandbox 执行记录
verifier 结果
reward
old logprob
模型输出 tokens
工具调用记录
terminal output
```

一个典型链路是：

```text
任务 instance
   ↓
Agent rollout / trajectory
   ↓
Sandbox 执行
   ↓
Verifier 检查
   ↓
Reward 计算
   ↓
RL Trainer 更新模型
```

---

## 9.4 条件四：训练框架

常见训练框架包括：

```text
PyTorch
Transformers
DeepSpeed
Megatron-LM
FSDP
Accelerate
TRL
verl
AReaL
Colossal-AI
```

如果只是 LoRA 微调，常见组合是：

```text
transformers
peft
trl
accelerate
bitsandbytes
```

如果是大规模全参训练，常见组合是：

```text
Megatron-LM
DeepSpeed
FSDP
Ray
NCCL
SGLang / vLLM rollout
AReaL / verl RL training
```

对于 Agentic RL / SWE RL，链路通常更复杂：

```text
SGLang 负责 rollout 推理
Agent Harness 负责跑任务
Sandbox 负责执行和验证
Reward / Verifier 负责打分
AReaL / Megatron 负责训练更新
```

---

## 9.5 条件五：分布式训练能力

当单卡放不下模型或 batch 时，就需要分布式训练。

常见并行方式：

| 并行方式 | 作用 |
|---|---|
| Data Parallel | 多卡处理不同 batch |
| Tensor Parallel | 把大矩阵切到多张卡上 |
| Pipeline Parallel | 把模型层切到多张卡上 |
| Expert Parallel | MoE 模型中切专家 |
| ZeRO | 切 optimizer / gradient / parameter |
| FSDP | 分片参数、梯度、优化器状态 |

可以这样理解：

```text
Data Parallel：切数据
Tensor Parallel：切矩阵
Pipeline Parallel：切层
Expert Parallel：切专家
ZeRO / FSDP：切训练状态
```

3B / 4B 模型不算特别大。

但如果训练时同时有：

```text
长上下文
大 batch
全参训练
RL 训练
多样本 rollout
高并发 sandbox
```

那么分布式复杂度会快速上升。

---

## 9.6 条件六：存储和数据管线

训练不仅吃 GPU，也吃存储和 IO。

需要：

```text
高速数据读取
数据 shuffle
数据去重
数据格式转换
checkpoint 保存
checkpoint 恢复
日志和指标存储
```

常见数据格式包括：

```text
jsonl
parquet
arrow
mmap binary
webdataset
```

Checkpoint 也会占用大量存储。

例如 4B 模型：

```text
BF16 权重 ≈ 8GB
加上 optimizer states 可能几十 GB
多个 checkpoint 很快就是数百 GB
```

如果是多机多卡训练，还需要考虑：

```text
共享存储
对象存储
断点恢复
checkpoint 合并
checkpoint 转换
```

---

## 9.7 条件七：评测体系

训练完不代表模型一定变好了。

需要建立评测体系。

通用模型常看：

```text
通用问答能力
代码能力
数学能力
指令跟随能力
长上下文能力
工具调用能力
安全性
幻觉率
领域任务表现
```

SWE / Agentic RL 场景还需要看：

```text
SWE-bench
SWE-bench Verified
SWE-bench Multilingual
Terminal-Bench
内部 issue benchmark
sandbox verifier
pass rate
trajectory 质量
reward 分布
rollout 成功率
工具调用成功率
```

完整闭环应该是：

```text
数据
   ↓
训练
   ↓
checkpoint
   ↓
部署
   ↓
评测
   ↓
分析
   ↓
再训练
```

---

# 10. 3B / 4B 模型适合什么场景？

3B / 4B 是一个很有价值的模型尺寸。

它比 1B / 2B 更强，又比 7B / 14B 更便宜。

适合场景包括：

```text
本地推理
边缘设备
低成本 API 服务
代码补全
轻量 Agent
领域问答
RAG
工具调用小模型
学生模型 distillation
小规模 RL 实验
```

不太适合的场景包括：

```text
强复杂推理
大型 SWE 自动修复
长链路 Agent planning
超长上下文多轮复杂任务
高难数学证明
复杂多文件代码修改
```

不过需要注意：

如果训练数据、蒸馏、SFT、RL 做得很好，3B / 4B 模型也可以在特定任务上非常强。

---

# 11. 结合 Agentic RL / SWE RL 如何理解？

结合你之前关注的 Agent Harness、Sandbox、SWE RL，可以这样理解。

## 11.1 3B / 4B 在 SWE RL 中的位置

3B / 4B 模型可以作为：

```text
轻量 policy model
学生模型 student model
蒸馏目标模型
小规模 RL 实验模型
本地 Agent 推理模型
```

它的优势是：

```text
训练成本低
rollout 成本低
迭代速度快
适合验证 RL pipeline
适合调试 Agent Harness / Sandbox / Reward
```

但它的限制是：

```text
复杂 SWE case 解题能力有限
长链路 planning 能力有限
复杂 repo 理解能力有限
长上下文能力可能不足
```

所以在工程验证阶段，3B / 4B 很适合用来跑通链路：

```text
模型服务
   ↓
Agent Harness
   ↓
Sandbox
   ↓
Trajectory
   ↓
Verifier / Reward
   ↓
RL Trainer
   ↓
更新模型
```

但如果目标是冲击 SWE-bench 高分，通常需要更大的模型、更好的后训练、更强的 agent 策略。

---

## 11.2 BF16 / FP8 在 SWE RL 中的位置

SWE RL 中通常有两类主要计算：

```text
rollout 推理
训练更新
```

### Rollout 推理阶段

Rollout 阶段关注：

```text
高并发
长上下文
KV Cache
decode throughput
tool call 延迟
sandbox 执行时间
```

这个阶段可以使用：

```text
BF16 推理
FP8 KV Cache
INT8 / INT4 量化
PagedAttention
Continuous batching
```

### 训练更新阶段

训练阶段关注：

```text
logprob 计算
policy gradient
old logprob / new logprob 对比
reward
KL
梯度稳定性
optimizer states
```

这个阶段通常更偏向 BF16，因为训练稳定性更重要。

FP8 可以用于部分 GEMM 加速，但需要框架和硬件支持。

---

# 12. 推荐实践路径

结合你的背景，可以按下面路径实践。

---

## 12.1 第一阶段：本地推理

目标：

```text
理解模型大小、量化、上下文长度、KV Cache
```

可以使用：

```text
Ollama
llama.cpp
MLX
vLLM
SGLang
```

建议尝试：

```text
3B / 4B / 7B
INT4 / INT8 / BF16
不同上下文长度
不同 batch / 并发
```

观察指标：

```text
内存占用
首 token 延迟
decode tokens/s
上下文长度对内存的影响
并发对吞吐的影响
```

---

## 12.2 第二阶段：LoRA / QLoRA 微调

目标：

```text
理解训练数据、loss、batch size、gradient accumulation、checkpoint
```

可以做：

```text
3B / 4B 模型的指令微调
代码风格微调
领域问答微调
小规模 Agent 轨迹微调
```

关注点：

```text
显存
学习率
数据格式
训练 loss
eval loss
过拟合
checkpoint 保存
LoRA rank
target modules
```

---

## 12.3 第三阶段：全参数 SFT

目标：

```text
理解完整训练成本
```

重点学习：

```text
FSDP
DeepSpeed ZeRO
Megatron
activation checkpointing
bf16 mixed precision
checkpoint shard
分布式训练恢复
```

这个阶段最好使用云 GPU。

---

## 12.4 第四阶段：Agentic RL / SWE RL

目标：

```text
理解 rollout、trajectory、reward、old logprob、policy update
```

核心链路：

```text
模型服务
   ↓
Agent Harness
   ↓
Sandbox
   ↓
Trajectory
   ↓
Verifier / Reward
   ↓
RL Trainer
   ↓
更新模型
```

需要重点理解：

```text
trajectory.jsonl
result.json
old logprob
new logprob
reward
advantage
KL
GRPO / PPO
rollout worker
actor model
reference model
policy update
```

在这个阶段，下面这些概念会真正连起来：

```text
3B / 4B 参数量
BF16 / FP8 数值格式
SGLang rollout
AReaL / Megatron training
Agent Harness
Sandbox
Verifier
Reward
SWE-bench / Terminal-Bench
```

---

# 13. 总结

可以用一句话总结：

```text
3B / 4B 是模型参数规模；
BF16 / FP8 是参数和计算使用的数值精度；
训练模型需要 GPU、显存、数据、训练框架、分布式系统、存储管线和评测闭环。
```

更工程化地说：

```text
3B / 4B 决定模型有多大；
BF16 / FP8 决定每个参数多占显存、计算多快、训练多稳；
训练条件决定你能不能把这个模型真正训起来。
```

对于实践来说：

```text
推理：从 3B / 4B INT4 开始
微调：从 LoRA / QLoRA 开始
全参训练：需要云 GPU 和分布式框架
从零预训练：需要公司级训练基础设施
SWE RL：需要模型服务 + Agent Harness + Sandbox + Verifier + RL Trainer
```

最终可以形成这样的认知：

```text
模型大小是容量问题；
数字精度是成本和稳定性问题；
训练条件是工程系统问题；
评测闭环是模型是否真的变好的判断问题。
```
