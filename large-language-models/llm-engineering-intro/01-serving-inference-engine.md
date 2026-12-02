# 第 1 篇：大模型 Serving 与推理工程入门

> 前置知识：已经初步理解 Transformer、token、attention、logits、next token prediction、KV cache。  
> 本文目标：把“模型如何生成一个答案”升级到“模型如何稳定、高效地服务很多用户”。

---

## 0. 这一课学什么？

本文假设你已经了解大模型推理的基本流程：

```text
用户输入
  ↓
tokenizer
  ↓
Transformer
  ↓
logits
  ↓
采样下一个 token
  ↓
重复生成
```

这篇文章要回答一个更工程化的问题：

```text
如果不是一个人问模型，
而是 100 个、1000 个、10000 个用户同时问模型，
系统应该怎么跑？
```

这就是 **LLM Serving / 推理服务 / 推理工程**。

你会在本篇理解这些概念：

```text
Serving
Inference Engine
OpenAI-compatible API
Prefill
Decode
KV cache
Batching
Continuous batching
Scheduler
PagedAttention
Prefix caching
RadixAttention
Tensor parallelism
Quantization
Streaming
Structured output
Latency
Throughput
TTFT
TPOT
SGLang
vLLM
TGI
TensorRT-LLM
```

---

## 1. 先用一句话理解 Serving

**Serving 就是把一个已经训练好的大模型，变成可以被应用调用的在线服务。**

也就是说：

```text
模型权重文件
  ↓
推理服务框架
  ↓
HTTP API / OpenAI-compatible API
  ↓
产品、Agent、RAG、SWE 系统、RL rollout 系统
```

大模型本身只是“能力”。  
Serving 系统负责让这个能力真的可以被很多人、很多程序稳定调用。

---

## 2. 为什么不能直接用 Python 脚本跑模型？

你当然可以这样跑一个模型：

```text
加载模型
输入 prompt
生成答案
打印结果
```

这适合学习和实验。

但真实系统中会遇到很多问题：

```text
多个用户同时请求怎么办？
一个用户要生成 10 个 token，另一个要生成 5000 个 token，怎么调度？
GPU 显存不够怎么办？
重复的 system prompt 每次都重算，浪费怎么办？
怎么流式返回 token？
怎么限制输出 JSON？
怎么统计延迟和吞吐？
怎么多 GPU 跑一个大模型？
怎么给 RL 系统高速生成 rollout？
```

所以需要专门的 serving 框架，例如：

```text
SGLang
vLLM
Hugging Face TGI
TensorRT-LLM
Triton Inference Server
```

其中，SGLang 官方把自己定位为大语言和多模态模型的高性能 serving framework；vLLM、TGI、TensorRT-LLM 也都是围绕高性能推理与服务展开的工具。

参考：
- SGLang 官方文档：https://docs.sglang.io/
- vLLM 官方文档：https://docs.vllm.ai/en/latest/
- Hugging Face TGI 文档：https://huggingface.co/docs/text-generation-inference/index
- NVIDIA TensorRT-LLM 文档：https://docs.nvidia.com/tensorrt-llm/index.html

---

## 3. 单次推理 vs 在线 Serving

### 3.1 单次推理

单次推理像这样：

```text
我问一个问题
  ↓
模型生成一个回答
  ↓
结束
```

特点：

```text
简单
请求数量少
不用考虑复杂调度
不太关心高并发
```

---

### 3.2 在线 Serving

在线 Serving 像这样：

```text
用户 A：写一封邮件
用户 B：解释一段代码
用户 C：分析一个 PDF
用户 D：生成 JSON
用户 E：SWE Agent 正在请求下一步 patch
用户 F：RL 系统正在请求 rollout
...
```

这些请求同时进来，模型服务要决定：

```text
哪些请求先进 GPU？
哪些请求可以合并成一个 batch？
哪些请求已经完成？
哪些请求还要继续生成？
哪些请求可以复用历史 KV cache？
哪些请求会占太多上下文？
哪些请求需要流式输出？
```

这就是推理工程的核心。

---

## 4. 大模型推理分两段：Prefill 和 Decode

这是理解 serving 的第一个关键点。

### 4.1 Prefill 是什么？

**Prefill 指的是：模型先读取完整输入 prompt，并为这段 prompt 建立 KV cache。**

例如：

```text
用户输入：
“请阅读下面这段合同，然后提取甲方、乙方、生效日期、违约条款……”
```

模型需要先把这整段输入读进去。

这个阶段的特点：

```text
输入 token 很多
可以并行计算
主要是在处理 prompt
通常比较吃计算
```

你可以把 prefill 理解成：

```text
先读题
先看材料
先建立上下文记忆
```

---

### 4.2 Decode 是什么？

**Decode 指的是：模型一个 token 一个 token 地生成答案。**

例如：

```text
第 1 步生成：“甲”
第 2 步生成：“方”
第 3 步生成：“为”
第 4 步生成：“……”
```

这个阶段的特点：

```text
每次只生成一个新 token
每一步都要参考前面的上下文
依赖 KV cache
生成越长，decode 时间越长
```

你可以把 decode 理解成：

```text
读完题之后，开始一个字一个字写答案
```

---

### 4.3 为什么 prefill / decode 很重要？

因为不同请求的瓶颈不同。

```text
长 prompt、短答案：
  prefill 占比高

短 prompt、长答案：
  decode 占比高

RAG：
  通常 prefill 很重，因为要塞很多文档

聊天：
  多轮历史会让 prefill 变重

代码生成：
  decode 可能很长，因为输出代码多

SWE Agent：
  prefill 和 decode 都可能很重，因为既要读代码上下文，又要生成 patch
```

Serving 框架要优化的，就是这些阶段的整体效率。

---

## 5. KV cache：推理工程的核心资源

如果你已经了解 KV cache 的基础概念，这里我们从 serving 角度再讲一次。

在 Transformer 里，每个 token 都会产生 Key 和 Value。后续生成 token 时，需要回看前面的 token。如果每次都重新计算前面所有 token，就会非常浪费。

所以模型会缓存前面 token 的 Key / Value：

```text
prompt tokens
  ↓
计算 K/V
  ↓
存入 KV cache
  ↓
后续生成 token 时直接复用
```

### 5.1 KV cache 为什么重要？

因为它直接影响：

```text
速度
显存占用
最大并发数
最大上下文长度
batch 能放多少请求
```

当用户很多、上下文很长时，显存里不只是模型权重，还有大量 KV cache。

你可以把 GPU 显存想象成：

```text
显存
├── 模型权重
├── 当前 batch 的激活/临时计算
└── 所有请求的 KV cache
```

很多时候，模型权重是固定的，但 KV cache 会随着：

```text
并发请求数增加
上下文长度增加
生成长度增加
```

而快速增长。

---

## 6. 为什么上下文越长，服务越贵？

假设有两个请求：

```text
请求 A：100 个 token 输入，生成 100 个 token
请求 B：10000 个 token 输入，生成 100 个 token
```

它们都只生成 100 个 token，但 B 明显更贵。

原因是：

```text
B 的 prefill 更长
B 的 KV cache 更大
B 会占更多显存
B 会让 batch 调度更困难
```

所以很多服务会限制：

```text
max context length
max input tokens
max output tokens
max total tokens
```

这不是故意为难用户，而是因为上下文长度直接决定系统成本。

---

## 7. Batch：把多个请求合起来跑

GPU 擅长并行计算。  
如果一次只服务一个请求，GPU 可能吃不满。

于是可以把多个请求合成一个 batch：

```text
请求 A
请求 B
请求 C
请求 D
  ↓
合成一个 batch
  ↓
GPU 一起处理
```

### 7.1 静态 batching 的问题

传统 batch 方式像这样：

```text
A 生成 20 个 token
B 生成 100 个 token
C 生成 1000 个 token
```

如果它们在同一个 batch 里，A 很快结束，但 batch 可能还在等 C。

这就像：

```text
一辆车上有人 5 分钟到站，有人 2 小时到站；
但车必须等所有人都到终点才换下一批乘客。
```

这会浪费资源。

---

## 8. Continuous batching：动态合批

**Continuous batching 的核心思想是：每一步生成时都重新调度 batch。**

也就是说：

```text
某个请求结束了
  ↓
立刻把它移出 batch
  ↓
新的请求马上加入 batch
```

这样 GPU 不需要等整批请求全部结束。

流程大概是：

```text
第 1 轮生成：
  A B C D 在 batch 里

A 完成
  ↓
第 2 轮生成：
  B C D E 在 batch 里

D 完成
  ↓
第 3 轮生成：
  B C E F 在 batch 里
```

Hugging Face 的 continuous batching 文档也把它描述为：在每个 generation step 动态重新调度 batch，请求完成后新请求立即加入，而不是等待整个 batch 完成。

### 8.1 类比

静态 batching 像：

```text
一班电梯必须等所有人都到同一层才重新载人
```

Continuous batching 像：

```text
电梯每到一层都有人下，有人上
```

这更适合在线服务。

---

## 9. Scheduler：推理服务的大脑

Serving 框架里通常有一个 scheduler，负责决定：

```text
哪些请求进入 batch
每个请求分配多少 token 预算
哪些请求优先
哪些请求暂停
哪些请求继续
哪些请求因为超长被拒绝
哪些请求复用已有 cache
```

你可以把 scheduler 理解成：

```text
GPU 调度员
```

它的目标通常包括：

```text
让 GPU 尽量满载
降低用户等待时间
避免某些长请求拖死系统
控制显存使用
提高整体吞吐
```

---

## 10. PagedAttention：像操作系统分页一样管理 KV cache

PagedAttention 是很多现代推理系统都会提到的概念。它的直觉是：

```text
不要把 KV cache 当成一整块连续大内存来管理；
而是把它切成很多小块，像操作系统管理内存页一样管理。
```

为什么有用？

因为不同请求长度不同：

```text
A：短上下文
B：中等上下文
C：超长上下文
```

如果显存管理很粗糙，就容易产生浪费和碎片。

PagedAttention 的思想可以帮助更灵活地管理 KV cache，让 serving 系统支持更多并发、更长上下文和更高显存利用率。

你可以类比为：

```text
不是每个用户都预定一整栋楼；
而是每个用户需要多少房间，就按房间分配。
```

---

## 11. Prefix caching：复用相同前缀

很多请求的前半部分是一样的。

例如聊天产品：

```text
system prompt:
“你是一个专业、严谨、友好的 AI 助手……”
```

每个用户都带着同一个 system prompt。

例如 RAG：

```text
固定任务说明 + 文档模板 + 用户问题
```

例如 SWE Agent：

```text
固定工具说明 + 固定代码修改规则 + 当前 issue
```

如果每次都重新计算相同前缀，就很浪费。

**Prefix caching 的思想是：相同的前缀算过一次后，后面请求可以复用。**

流程：

```text
请求 1：
system prompt + 用户问题 A
  ↓
计算 system prompt 的 KV cache

请求 2：
system prompt + 用户问题 B
  ↓
复用 system prompt 的 KV cache
  ↓
只计算后面不同的部分
```

---

## 12. RadixAttention：SGLang 里很重要的前缀复用思路

SGLang 的一个核心特点是 **RadixAttention / prefix caching**。

你不需要一开始理解所有底层细节，只要先记住：

```text
RadixAttention 是为了更好地复用多个请求之间相同或相似的前缀 KV cache。
```

为什么叫 radix？  
可以粗略理解成它用类似“前缀树”的方式组织可复用的 token 前缀。

类比：

```text
很多句子都以同一段开头：
“你是一个专业的助手。请根据以下规则……”
“你是一个专业的助手。请根据以下文档……”
“你是一个专业的助手。请根据以下代码……”
```

系统可以把共同的开头保存起来，不必每次重算。

这对于以下场景尤其有用：

```text
RAG：很多请求共享模板和文档前缀
Agent：工具说明和系统提示经常重复
SWE Agent：代码修改规则、工具协议、仓库说明可能重复
RL rollout：大量 prompt 模板相似
多轮对话：历史前缀可以被复用
```

---

## 13. Latency 和 Throughput：两个最重要的指标

### 13.1 Latency：延迟

Latency 是用户等待多久。

常见延迟指标：

```text
总延迟：
  从用户发送请求到完整答案返回

TTFT：
  Time To First Token
  从请求开始到第一个 token 出来的时间

TPOT：
  Time Per Output Token
  每生成一个 token 平均耗时
```

对聊天产品来说，TTFT 很重要。  
因为用户看到第一个 token 之后，会感觉系统已经开始工作。

### 13.2 Throughput：吞吐

Throughput 是系统单位时间能处理多少工作。

常见吞吐指标：

```text
requests / second
tokens / second
output tokens / second
concurrent users
```

推理系统经常要在两者之间取平衡：

```text
低延迟：
  用户体验好，但可能 GPU 利用率不高

高吞吐：
  GPU 利用率高，但单个用户可能等更久
```

---

## 14. Streaming：为什么答案可以边生成边显示？

你使用 ChatGPT 或其他聊天产品时，会看到文字逐步出现。

这是因为模型本来就是一个 token 一个 token 生成的。Serving 系统可以把每个新 token 立刻发给前端：

```text
生成 token 1 → 发送给用户
生成 token 2 → 发送给用户
生成 token 3 → 发送给用户
...
```

Streaming 的好处：

```text
用户更快看到反馈
长答案体验更好
前端可以实时显示
```

它并不一定让模型“总生成时间”变短，但会让用户感觉更快。

---

## 15. OpenAI-compatible API：为什么很重要？

很多框架都支持 OpenAI-compatible API，例如：

```text
/v1/chat/completions
/v1/completions
/v1/embeddings
```

它的意义是：

```text
你的应用代码可以用类似 OpenAI API 的方式调用本地或私有模型
```

例如你原来调用云端模型：

```text
App → OpenAI API
```

现在可以变成：

```text
App → SGLang / vLLM / TGI / TensorRT-LLM 本地服务
```

应用层代码改动会少很多。

这对以下场景很有用：

```text
企业私有部署
本地模型实验
Agent 框架接入
RAG 系统接入
SWE Agent 接入
RL rollout 服务接入
```

---

## 16. 多 GPU：为什么一个模型要拆开跑？

有些模型太大，单张 GPU 放不下。

例如：

```text
7B 模型：可能一张高显存 GPU 就能跑
70B 模型：通常需要多张 GPU
MoE 大模型：可能需要复杂并行
```

多 GPU 不是简单地“复制一份模型”，而是有不同策略。

---

## 17. Tensor Parallelism：把模型的一层拆到多张 GPU

**Tensor parallelism 可以理解为：把模型里的大矩阵计算切开，让多张 GPU 一起算。**

例如一个很大的线性层：

```text
输入 x × 巨大权重 W
```

可以把 W 切成几份：

```text
GPU 1 算 W 的一部分
GPU 2 算 W 的一部分
GPU 3 算 W 的一部分
GPU 4 算 W 的一部分
```

最后再把结果合起来。

适用场景：

```text
模型太大，单卡放不下
想提升单个请求的推理速度
大模型服务
```

缺点：

```text
GPU 之间需要通信
通信本身也有成本
配置更复杂
```

Hugging Face TGI 的 tensor parallelism 文档也用“把权重矩阵按列切开，多 GPU 分别计算再拼接结果”的方式解释这个概念。

---

## 18. Data Parallelism：复制多份模型服务更多请求

**Data parallelism 可以理解为：每张 GPU 或每组 GPU 放一份模型，分别处理不同请求。**

例如：

```text
GPU 组 1：服务用户 A/B/C
GPU 组 2：服务用户 D/E/F
GPU 组 3：服务用户 G/H/I
```

适用场景：

```text
单份模型已经可以放进一组 GPU
用户请求很多
想提高整体吞吐
```

类比：

```text
不是把一个厨师拆成几个人，
而是开多个厨房同时接单。
```

---

## 19. Pipeline Parallelism：把模型层按顺序分到不同 GPU

**Pipeline parallelism 可以理解为：前几层在 GPU 1，中间几层在 GPU 2，后几层在 GPU 3。**

流程：

```text
token 进入 GPU 1
  ↓
经过前几层
  ↓
传给 GPU 2
  ↓
经过中间几层
  ↓
传给 GPU 3
  ↓
经过后几层
```

适用场景：

```text
模型太大
需要把层切开
```

缺点：

```text
流水线调度复杂
可能有等待气泡
延迟可能受影响
```

---

## 20. Expert Parallelism：MoE 模型常见

一些模型是 MoE，也就是 Mixture of Experts。

可以简单理解为：

```text
模型里有很多专家
每个 token 只路由到其中一部分专家
```

Expert parallelism 就是把不同 expert 放到不同 GPU 上。

适用场景：

```text
DeepSeek-MoE / Mixtral / 大型 MoE 模型
```

---

## 21. Quantization：用更低精度减少显存和成本

模型权重原本可能是：

```text
FP32
FP16
BF16
```

量化后可能是：

```text
INT8
INT4
FP8
GPTQ
AWQ
```

量化的直觉是：

```text
用更少的字节表示模型参数
```

好处：

```text
模型占用显存更少
可以在更小 GPU 上运行
吞吐可能更高
成本更低
```

代价：

```text
可能有精度损失
不同模型、不同任务影响不同
部分量化方式需要校准或转换
```

你可以把它理解为图片压缩：

```text
原图很大，很清晰
压缩后更小，加载更快
但可能损失一点细节
```

---

## 22. Speculative Decoding：让小模型帮大模型加速

Speculative decoding 可以粗略理解为：

```text
小模型先猜几个 token
大模型检查这些 token 是否可以接受
如果接受，就一次前进多个 token
如果不接受，就纠正
```

类比：

```text
助理先起草一句话
老板快速审阅
没问题就直接通过
有问题就改
```

目标：

```text
减少大模型逐 token 生成的等待
提升生成速度
```

但它不是所有场景都一定有效，效果取决于：

```text
小模型和大模型的匹配程度
任务类型
生成长度
系统实现
```

---

## 23. Structured Output：让模型按格式输出

很多业务不想要自由文本，而是想要：

```json
{
  "name": "Alice",
  "risk_level": "low",
  "reason": "..."
}
```

Serving 框架可能支持：

```text
JSON schema
regex
grammar
function calling
tool call schema
```

作用是：

```text
减少解析失败
让模型输出更稳定
方便后端程序处理
```

适用场景：

```text
信息抽取
合同分析
客服工单分类
工具调用
Agent 行动选择
SWE Agent 输出 patch / command / test plan
```

---

## 24. Stop sequence：让模型知道哪里停

模型默认只知道继续预测下一个 token。  
但服务系统需要告诉它什么时候停止。

常见停止条件：

```text
生成到 eos token
达到 max_new_tokens
遇到 stop sequence
输出满足 JSON schema
工具调用完成
```

例如你希望模型输出到：

```text
</answer>
```

就停止，可以设置 stop sequence。

---

## 25. Serving 框架在系统中的位置

一个真实应用通常是这样：

```text
用户
  ↓
前端
  ↓
业务后端
  ↓
RAG / Agent / Workflow
  ↓
LLM Serving Framework
  ↓
GPU 上的大模型
```

Serving 框架不是完整产品，它只是中间非常关键的一层。

---

## 26. SGLang 是什么角色？

SGLang 可以理解为：

```text
高性能大模型 serving 框架
+
适合结构化生成和复杂 LLM 程序的推理系统
```

它常见能力包括：

```text
OpenAI-compatible API
RadixAttention / prefix caching
continuous batching
multi-GPU parallelism
structured output
量化
多 LoRA
面向 RL rollout 的集成
```

你可以记住：

```text
SGLang 很适合：
  复杂 prompt 流程
  RAG
  Agent
  结构化输出
  多轮调用
  RL rollout
```

---

## 27. vLLM 是什么角色？

vLLM 也是非常常见的大模型推理和 serving 框架。

你可以记住：

```text
vLLM 很适合：
  高吞吐在线 serving
  OpenAI-compatible API
  PagedAttention
  continuous batching
  广泛模型支持
  和许多应用框架集成
```

它和 SGLang 有重叠，因为它们都解决高性能推理问题。  
新手阶段不必急着判断“谁一定更好”，而是先理解：

```text
它们都是让模型高效服务请求的基础设施。
```

---

## 28. Hugging Face TGI 是什么角色？

TGI 是 Hugging Face 的 Text Generation Inference。

它可以理解为：

```text
面向 Hugging Face 生态的大模型文本生成服务工具
```

常见能力包括：

```text
模型 serving
tensor parallelism
token streaming
continuous batching
Flash Attention / Paged Attention
量化
logits warper，例如 temperature、top-p、top-k
结构化输出 / tool-use 相关能力
```

如果你的模型和部署生态主要围绕 Hugging Face，TGI 是常见选择之一。

---

## 29. TensorRT-LLM 是什么角色？

TensorRT-LLM 是 NVIDIA 的 LLM 推理优化工具。

你可以理解为：

```text
面向 NVIDIA GPU 的高性能推理优化和部署工具链
```

它通常更贴近：

```text
NVIDIA GPU
TensorRT engine
高性能优化
生产级部署
低延迟 / 高吞吐
```

如果你有明确的 NVIDIA 生产部署需求，TensorRT-LLM 会是重要技术路线之一。

---

## 30. SGLang / vLLM / TGI / TensorRT-LLM 简单对比

| 框架 | 新手理解 | 常见用途 |
|---|---|---|
| SGLang | 高性能 serving + 复杂 LLM 程序 / 结构化生成 | Agent、RAG、RL rollout、结构化输出、多轮流程 |
| vLLM | 高吞吐 LLM serving 引擎 | OpenAI-compatible API、本地/云端模型服务、大规模请求 |
| TGI | Hugging Face 生态的文本生成服务 | Hugging Face 模型部署、流式生成、并行推理 |
| TensorRT-LLM | NVIDIA GPU 推理优化工具链 | NVIDIA 生产部署、极致性能优化 |

注意：  
这个表是学习用的粗略理解，不是绝对排名。实际选择要看：

```text
模型类型
硬件
团队经验
是否需要结构化输出
是否需要 RL rollout
是否需要 Kubernetes
是否需要特定量化
是否需要特定 API
性能目标
运维能力
```

---

## 31. 一个完整 serving 请求发生了什么？

假设用户问：

```text
请帮我解释这段代码为什么报错。
```

一个服务请求可能经历：

```text
1. 用户请求进入 HTTP API
2. 服务解析 messages
3. tokenizer 把文本变成 token
4. scheduler 判断请求能不能进入 batch
5. prefill 阶段读取 prompt
6. 写入 KV cache
7. decode 阶段逐 token 生成
8. 采样策略决定每个下一个 token
9. streaming 把 token 发回用户
10. 遇到停止条件后结束
11. 释放或保留 KV cache
12. 记录指标：延迟、tokens/s、显存、错误码
```

这就是一次大模型 serving 的基本生命周期。

---

## 32. 为什么 serving 会影响 Agent？

Agent 经常不是调用一次模型，而是调用很多次：

```text
用户目标
  ↓
模型思考
  ↓
调用工具
  ↓
观察工具结果
  ↓
再次调用模型
  ↓
继续调用工具
  ↓
最终回答
```

这意味着：

```text
一次用户任务 = 多次 LLM 请求
```

如果 serving 慢，Agent 就慢。  
如果 serving 贵，Agent 成本就高。  
如果 serving 不稳定，Agent 就容易失败。

所以 Agent 系统很依赖 serving 基础设施。

---

## 33. 为什么 serving 会影响 RAG？

RAG 流程是：

```text
用户问题
  ↓
检索相关文档
  ↓
把文档塞进 prompt
  ↓
模型生成回答
```

RAG 的特点：

```text
prompt 通常很长
prefill 很重
KV cache 占用大
很多请求可能共享模板
```

因此 RAG 特别需要关注：

```text
上下文长度
prefill 成本
prefix caching
batching
引用文档数量
max output tokens
```

---

## 34. 为什么 serving 会影响 SWE Agent？

SWE Agent 是软件工程 Agent，例如：

```text
读 GitHub issue
搜索代码库
打开文件
生成 patch
运行测试
读取失败日志
再次修改
```

它的特点：

```text
上下文可能很长
工具调用次数多
模型调用次数多
输出可能是代码或 patch
需要结构化命令
经常需要多次尝试
```

所以 SWE Agent 对 serving 的要求包括：

```text
长上下文能力
低 TTFT
稳定 streaming
结构化输出
高吞吐
多轮历史管理
较低成本
```

---

## 35. 为什么 serving 会影响 AReaL / RL rollout？

AReaL 这类 RL 后训练系统需要让模型不断生成样本：

```text
prompt
  ↓
模型生成答案
  ↓
reward 打分
  ↓
训练器更新模型
  ↓
继续生成
```

其中“模型生成答案”就是 rollout。

如果 rollout 慢，整个 RL 训练就慢。

所以 RL 系统需要高性能 serving backend：

```text
SGLang
vLLM
其他推理引擎
```

它们负责快速生成大量答案，AReaL 负责组织训练、奖励、权重同步和异步调度。

---

## 36. Serving 中最常见的配置参数

不同框架参数名不完全一样，但概念类似。

### 36.1 model path

模型在哪里：

```text
本地路径
Hugging Face model id
私有模型仓库
```

### 36.2 dtype

模型用什么精度跑：

```text
fp16
bf16
fp8
int8
int4
```

### 36.3 max model length

最大上下文长度：

```text
4096
8192
32768
128k
```

### 36.4 tensor parallel size

使用多少张 GPU 拆一个模型：

```text
tp=1：单卡
tp=2：两卡切模型
tp=4：四卡切模型
```

### 36.5 GPU memory utilization

允许服务占用多少显存。

如果设置太高：

```text
可能更充分使用 GPU
但 OOM 风险更高
```

如果设置太低：

```text
更安全
但吞吐可能下降
```

### 36.6 max number of sequences

同时处理多少请求 / 序列。

越大：

```text
吞吐可能更高
显存压力更大
调度更复杂
```

---

## 37. 推理服务里的常见错误

### 37.1 OOM

OOM = Out Of Memory，显存不够。

常见原因：

```text
模型太大
上下文太长
并发太高
KV cache 太大
batch 太大
量化不够
```

解决方向：

```text
减少 max context length
减少 max output tokens
减少并发
使用更小模型
使用量化
增加 GPU
调整 parallelism
```

---

### 37.2 TTFT 很高

原因可能是：

```text
prompt 太长
prefill 太慢
请求排队太久
batch 调度拥堵
GPU 已经满载
```

解决方向：

```text
减少 prompt 长度
减少 RAG 塞入文档数量
优化 prefix caching
增加 serving 副本
优化 batch 策略
```

---

### 37.3 tokens/s 很低

原因可能是：

```text
模型太大
硬件不够
batch 太小
GPU 利用率低
采样或结构化约束太复杂
```

解决方向：

```text
增加 batch
使用更合适的模型
使用量化
使用 speculative decoding
优化 serving 框架配置
```

---

### 37.4 输出格式经常错

原因可能是：

```text
prompt 不清楚
没有使用 schema / regex / grammar
temperature 太高
模型本身能力不足
```

解决方向：

```text
使用 structured output
降低 temperature
增加格式示例
使用更强模型
后端做校验和重试
```

---

## 38. 你应该怎么建立工程直觉？

请记住这几组关系。

### 38.1 上下文越长，prefill 越贵

```text
更多输入 token
  ↓
更多计算
  ↓
更大 KV cache
  ↓
更高显存压力
```

### 38.2 输出越长，decode 越贵

```text
更多输出 token
  ↓
更多生成 step
  ↓
更长等待时间
```

### 38.3 并发越高，KV cache 越大

```text
更多用户同时生成
  ↓
更多请求的 KV cache 同时存在
  ↓
显存压力增加
```

### 38.4 Batch 越大，不一定每个人越快

```text
大 batch：
  GPU 利用率高
  总吞吐好
  但单个请求可能排队更久
```

### 38.5 Serving 优化的本质

```text
减少重复计算
提高 GPU 利用率
更聪明地管理显存
更聪明地调度请求
控制输出
减少排队
```

---

## 39. 一个简化的成本模型

大模型服务成本大致来自：

```text
模型大小
上下文长度
输出长度
并发数
GPU 类型
推理框架效率
量化方式
是否复用 cache
是否需要多次调用
```

可以简化成：

```text
成本 ≈ 输入 token 成本 + 输出 token 成本 + 显存占用成本 + 排队/调度成本
```

在很多场景里：

```text
长文档 RAG：
  输入 token 成本很高

代码生成：
  输出 token 成本可能很高

Agent：
  多次调用导致总成本很高

RL rollout：
  大量样本导致总成本很高

SWE Agent：
  长上下文 + 多轮调用 + 代码输出，成本都可能高
```

---

## 40. 从产品角度看 serving

假设你在做一个 AI 产品，你需要回答：

```text
用户最多等几秒能看到第一个 token？
完整回答平均多久？
一个 GPU 可以同时服务多少用户？
每天能生成多少 token？
高峰期怎么办？
模型崩了怎么办？
请求超长怎么办？
输出 JSON 错了怎么办？
成本是否可控？
```

这些都不是模型训练本身的问题，而是 serving 和系统工程的问题。

---

## 41. 从研究角度看 serving

如果你在做 RL、Agent、SWE 研究，你也需要 serving。

因为你的实验可能需要：

```text
生成大量样本
并行跑多个 agent
评测多个模型
跑长上下文任务
进行多轮工具调用
控制输出格式
统计每个模型的 token 速度和成功率
```

没有高效 serving，研究迭代会很慢。

---

## 42. 本篇的核心图

请把下面这张图记住：

```text
                 ┌────────────────────┐
                 │  用户 / Agent / RL  │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ OpenAI-compatible  │
                 │ API / HTTP Server  │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │      Scheduler     │
                 │ batching / queue   │
                 └─────────┬──────────┘
                           │
            ┌──────────────┴──────────────┐
            ▼                             ▼
     ┌──────────────┐              ┌──────────────┐
     │   Prefill    │              │    Decode    │
     │ read prompt  │              │ token by token│
     └──────┬───────┘              └──────┬───────┘
            │                             │
            ▼                             ▼
     ┌──────────────────────────────────────────┐
     │              KV Cache                    │
     │ prefix cache / paged memory / reuse      │
     └────────────────────┬─────────────────────┘
                          │
                          ▼
                 ┌────────────────────┐
                 │ GPU Model Runtime  │
                 │ SGLang/vLLM/TGI/...│
                 └────────────────────┘
```

---

## 43. 你现在应该能听懂这些句子

学完本篇后，你应该可以理解：

```text
这个 RAG 系统 TTFT 很高，可能是 prefill 太重。
```

```text
这个 Agent 很慢，不一定是模型差，可能是多轮调用太多。
```

```text
增加 batch 可以提高吞吐，但可能影响单个用户延迟。
```

```text
长上下文不是免费的，它会增加 KV cache 显存占用。
```

```text
SGLang 的 prefix caching 对共享 prompt 的任务很有用。
```

```text
RL rollout 需要高吞吐 serving，不然训练数据生成太慢。
```

```text
SWE Agent 成本高，是因为长上下文、多轮工具调用和代码输出叠加了。
```

---

## 44. 小练习

### 练习 1：判断瓶颈

场景：

```text
用户上传一份 200 页 PDF，让模型总结。
```

可能瓶颈是什么？

提示：

```text
输入很长
prefill 很重
KV cache 大
RAG 文档选择很重要
```

---

### 练习 2：判断瓶颈

场景：

```text
用户输入一句话，让模型写一篇 3000 字文章。
```

可能瓶颈是什么？

提示：

```text
输入短
输出长
decode 很重
TPOT 很重要
```

---

### 练习 3：判断优化方向

场景：

```text
很多用户都用同一个 system prompt 和同一套工具说明。
```

可能优化方向是什么？

提示：

```text
prefix caching
RadixAttention
复用 KV cache
```

---

### 练习 4：判断系统选择

场景：

```text
你要训练一个 RL reasoning 模型，需要每天生成大量数学题答案。
```

需要关注什么？

提示：

```text
rollout throughput
tokens/s
batching
权重同步
AReaL + SGLang/vLLM
```

---

## 45. 新手阶段最重要的 10 个概念

按优先级记：

```text
1. Serving：把模型变成可调用服务
2. Prefill：读 prompt
3. Decode：逐 token 生成
4. KV cache：缓存历史 token 的 K/V
5. Continuous batching：动态合批
6. Scheduler：请求调度器
7. Prefix caching：复用相同前缀
8. PagedAttention：更高效管理 KV cache
9. Latency / Throughput：延迟和吞吐
10. OpenAI-compatible API：让应用方便接入本地模型
```

---

## 46. 本篇和其他知识的关系

```text
Transformer / 推理过程（前置知识）
  ↓
你理解模型如何生成 token

Serving / 推理工程（本篇）
  ↓
你理解如何让模型服务很多请求

RAG（第 2 篇）
  ↓
你理解长上下文和 prefill 为什么重要

Agent（第 3 篇）
  ↓
你理解多轮模型调用为什么贵

微调与后训练（第 4 篇）
  ↓
你理解 rollout 为什么需要高吞吐推理后端
```

---

## 47. 推荐接下来学什么？

建议接下来阅读第 2 篇：RAG 检索增强生成。

原因是：

```text
RAG 是最常见的大模型应用形态之一
它能把模型和私有知识库连接起来
它会自然用到 embedding、向量数据库、检索、重排、长上下文、prompt 拼接
它和 serving 的 prefill、KV cache、上下文长度密切相关
```

第 2 篇会覆盖：

```text
什么是 RAG
为什么 RAG 不等于训练模型
embedding 是什么
向量数据库是什么
chunk 是什么
retrieval 是什么
rerank 是什么
context injection 是什么
如何评估 RAG
RAG 为什么会 hallucination
Graph RAG / Agentic RAG 是什么
RAG 和 SWE / Agent / RL 的关系
```

---

## 48. 本文参考资料

官方资料：

- SGLang Documentation  
  https://docs.sglang.io/

- vLLM Documentation  
  https://docs.vllm.ai/en/latest/

- Hugging Face Text Generation Inference  
  https://huggingface.co/docs/text-generation-inference/index

- Hugging Face Transformers Continuous Batching  
  https://huggingface.co/docs/transformers/continuous_batching

- Hugging Face TGI Tensor Parallelism  
  https://huggingface.co/docs/text-generation-inference/conceptual/tensor_parallelism

- NVIDIA TensorRT-LLM Documentation  
  https://docs.nvidia.com/tensorrt-llm/index.html

---

## 49. 本篇总结

一句话总结：

**Serving 是把大模型从“能生成答案”变成“能稳定、高效、低成本服务很多请求”的工程系统。**

你可以把它记成：

```text
模型负责智能
Serving 负责调度
GPU 负责计算
KV cache 负责记忆
Scheduler 负责排队
Batching 负责吞吐
Streaming 负责体验
API 负责接入
```

如果你理解了本篇，后面学习 RAG（第 2 篇）、Agent（第 3 篇）、微调与后训练（第 4 篇）时，会更容易明白它们为什么都离不开高性能推理服务。
