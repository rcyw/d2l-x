# SGLang 与 AReaL 入门笔记

> 面向之前没有太多大模型训练 / RL / SWE 经验的读者。  
> 本文把前面对话内容整理成一份新的 Markdown 文档，重点解释：SGLang 是什么、AReaL 是什么、它们分别有什么用，以及它们和大模型训练、RL、SWE / 软件工程 Agent 的关系。

---

## 目录

1. [先看总览：SGLang 和 AReaL 分别是什么](#1-先看总览sglang-和-areal-分别是什么)
2. [大模型完整流程：从训练到部署](#2-大模型完整流程从训练到部署)
3. [什么是 SGLang](#3-什么是-sglang)
4. [SGLang 的核心用途](#4-sglang-的核心用途)
5. [SGLang 和 RL / SWE 的关系](#5-sglang-和-rl--swe-的关系)
6. [什么是 AReaL](#6-什么是-areal)
7. [AReaL 的核心用途](#7-areal-的核心用途)
8. [AReaL 的异步 RL 是什么意思](#8-areal-的异步-rl-是什么意思)
9. [AReaL 和 SGLang 如何配合](#9-areal-和-sglang-如何配合)
10. [大模型训练步骤：从零开始理解](#10-大模型训练步骤从零开始理解)
11. [RL 后训练：用奖励让模型变强](#11-rl-后训练用奖励让模型变强)
12. [SWE / 软件工程 Agent 是什么](#12-swe--软件工程-agent-是什么)
13. [把 SGLang、AReaL、RL、SWE 放在一张图里](#13-把-sglangarealrlswe-放在一张图里)
14. [新手学习路线](#14-新手学习路线)
15. [常见误区](#15-常见误区)
16. [参考资料](#16-参考资料)

---

## 1. 先看总览：SGLang 和 AReaL 分别是什么

### 一句话总结

**SGLang 是大模型推理与服务框架。**  
它主要负责把已经训练好的模型高效地跑起来，做成 API 服务，让模型更快、更省 GPU、更稳定地对外提供回答。

**AReaL 是大模型强化学习后训练框架 / RL 基础设施。**  
它主要负责组织大模型 RL 训练流程，让模型根据奖励信号继续变强，尤其适合 reasoning、agent、工具调用、代码和软件工程任务。

---

### 类比理解

假设大模型是一个学生：

| 概念 | 类比 | 作用 |
|---|---|---|
| 大模型 | 学生本人 | 已经具备一定知识和能力 |
| 预训练 | 读很多书、做很多基础题 | 学语言、知识、代码结构 |
| SFT | 看标准答案和示范解法 | 学会听指令、按格式回答 |
| RL 后训练 | 根据奖励和反馈继续练习 | 学会更好地推理、用工具、完成任务 |
| SGLang | 考场调度系统 / 答题服务窗口 | 让学生快速、稳定地回答很多人的问题 |
| AReaL | 训练营 / 强化训练流水线 | 根据做题结果继续训练学生 |
| SWE Agent | 软件工程实战任务 | 让模型读代码、修 bug、写 patch、跑测试 |

---

### 最重要的区别

```text
SGLang：负责“让模型高效回答”
AReaL：负责“用回答结果继续训练模型”
```

更完整一点：

```text
模型生成答案
  ↓
奖励函数判断答案好坏
  ↓
AReaL 用 RL 算法更新模型
  ↓
SGLang / vLLM 继续生成更多答案
  ↓
模型逐渐变得更会推理、更会用工具、更会完成任务
```

---

## 2. 大模型完整流程：从训练到部署

大模型系统通常可以分成这些阶段：

```text
数据收集
  ↓
预训练 Pretraining
  ↓
监督微调 SFT
  ↓
偏好学习 / RL 后训练
  ↓
评测 Evaluation
  ↓
部署 / 推理服务 Serving
  ↓
真实应用：聊天、写代码、RAG、Agent、SWE
```

SGLang 和 AReaL 的位置不同：

```text
预训练 / SFT / RL 后训练 / 评测 / 部署
                    ↑          ↑
                  AReaL      SGLang
```

也可以这样理解：

| 阶段 | 主要目标 | 常见工具 / 框架 | SGLang / AReaL 的位置 |
|---|---|---|---|
| 预训练 | 让模型学基础语言、知识、代码 | PyTorch、Megatron、DeepSpeed 等 | 通常不是它们的主场 |
| SFT | 让模型学会听指令 | 训练框架、数据管线 | AReaL 可以支持，但不是唯一用途 |
| RL 后训练 | 用奖励信号优化模型 | AReaL、verl、OpenRLHF 等 | AReaL 的核心主场 |
| Rollout | 让模型大量生成答案用于训练 | SGLang、vLLM 等 | SGLang 可作为 rollout backend |
| 部署 Serving | 把模型变成可用 API | SGLang、vLLM、TGI 等 | SGLang 的核心主场 |
| SWE Agent | 读代码、改代码、跑测试 | Agent 框架 + 模型服务 | SGLang 负责推理，AReaL 可负责训练 |

---

## 3. 什么是 SGLang

### 3.1 一句话理解 SGLang

**SGLang 是一个大模型推理与服务框架。**

它不是一个模型，也不是主要用来从零训练大模型的框架。它的核心用途是：

```text
把已经训练好的 Llama / Qwen / DeepSeek / VLM 等模型
  ↓
高效部署成 API 服务
  ↓
支持聊天、结构化输出、RAG、Agent、RL rollout 等场景
```

---

### 3.2 SGLang 解决的问题

大模型生成答案时，不是一次性生成完整文章，而是一个 token 一个 token 地生成。

例如：

```text
用户：什么是二分查找？
模型：二 → 分 → 查 → 找 → 是 → 一 → 种 → ...
```

每生成一个 token，GPU 都要做大量计算。用户越多、上下文越长、模型越大，成本越高。

SGLang 主要解决这些问题：

```text
怎样让模型生成更快？
怎样让 GPU 利用率更高？
怎样让多个用户请求一起高效处理？
怎样复用已经算过的上下文？
怎样让模型输出合法 JSON / 固定格式？
怎样把本地模型变成 OpenAI 风格 API？
```

---

### 3.3 SGLang 的两个层面

SGLang 可以拆成两个部分理解：

```text
SGLang
├── Backend Runtime：高性能推理服务引擎
└── Frontend Language：写结构化 LLM 程序的 Python DSL
```

#### Backend Runtime

这是 SGLang 最常用、最重要的部分。它负责：

```text
加载模型
管理 GPU 显存
批处理请求
复用 KV cache
多 GPU 并行
量化推理
流式输出
OpenAI-compatible API
```

#### Frontend Language

这是更像“编程语言”的部分。它让你用 Python 写复杂的大模型调用流程，例如：

```python
@function
def basic_qa(s, question):
    s += system("You are a helpful assistant.")
    s += user(question)
    s += assistant(gen("answer", max_tokens=512))
```

普通 prompt 是直接发一句话给模型；SGLang frontend 更像是把多轮对话、分支、并行、格式约束写成程序。

---

## 4. SGLang 的核心用途

### 用途 1：部署聊天模型

例如你想部署一个公司内部 ChatGPT 风格助手：

```text
用户问题
  ↓
SGLang server
  ↓
Qwen / Llama / DeepSeek
  ↓
返回答案
```

这时 SGLang 就是模型服务器。

---

### 用途 2：提升推理速度和吞吐

SGLang runtime 支持很多推理优化，例如：

```text
RadixAttention
Prefix caching
KV cache reuse
Continuous batching
多 GPU 并行
Speculative decoding
Paged attention
量化
多 LoRA batching
```

其中一个重要概念是 **KV cache 复用**。

很多请求的前半部分是相同的，例如：

```text
相同 system prompt
相同 RAG 文档
相同聊天历史
相同任务说明
```

如果每个请求都从头算一遍，就很浪费。KV cache 复用可以把已经算过的上下文结果缓存起来，后续请求直接复用。

---

### 用途 3：结构化输出

很多业务不希望模型随便写一段自然语言，而是希望它输出固定格式，例如：

```json
{
  "name": "Alice",
  "age": 23,
  "risk_level": "low"
}
```

SGLang 支持 constrained decoding，可以限制模型输出：

```text
必须符合 JSON schema
必须匹配正则表达式
必须从某些选项里选择
```

这对信息抽取、合同分析、表单生成、API 参数生成很有用。

---

### 用途 4：RAG 问答系统

RAG 是 Retrieval-Augmented Generation，检索增强生成。

流程是：

```text
用户提问
  ↓
检索相关文档
  ↓
把文档放进 prompt
  ↓
模型基于文档回答
```

RAG 经常有大量重复 prompt 模板和长上下文，SGLang 的 prefix / KV cache 复用会比较有价值。

---

### 用途 5：Agent 系统

Agent 不是只问一次模型，而是会循环执行：

```text
思考
  ↓
调用工具
  ↓
观察结果
  ↓
继续思考
  ↓
输出最终答案
```

这类任务会频繁调用模型，可能还会并行尝试多个路径。SGLang 可以作为背后的高性能模型服务框架。

---

### 用途 6：RL 后训练中的 rollout backend

RL 后训练需要大量生成样本：

```text
prompt
  ↓
模型生成多个答案
  ↓
reward model / rule / judge 打分
  ↓
训练器更新模型权重
  ↓
再生成、再打分、再更新
```

这里“模型生成多个答案”的过程叫 **rollout**。

SGLang 可以负责高效 rollout，也就是快速生成训练样本。

---

## 5. SGLang 和 RL / SWE 的关系

### 5.1 SGLang 和 RL 的关系

RL 训练时，模型需要不断生成答案：

```text
题目：求这个方程的解
模型答案 A：……
模型答案 B：……
模型答案 C：……
奖励函数：谁答对了，谁得高分
训练器：让模型更倾向于高分答案
```

这可能要生成几百万、几千万甚至更多条回答，所以需要一个强大的生成后端。

SGLang 在 RL 里可以做：

```text
快速 rollout
权重更新后重新加载或热更新
训练和推理共用 GPU 时释放 / 恢复显存
暂停慢请求，避免拖垮整批任务
尽量减少训练 - 推理不一致
大规模 rollout server 负载均衡
```

注意：SGLang 通常不负责“梯度更新”，也就是不直接负责训练模型参数。它更多负责“生成训练样本”。

---

### 5.2 SGLang 和 SWE 的关系

SWE 在这里一般指 **Software Engineering，软件工程任务**。

例如：

```text
读 GitHub issue
理解代码库
定位 bug
生成 patch
运行测试
根据失败日志继续修改
```

SGLang 不会直接让模型变得更会写代码，但它可以让代码 Agent 跑得更快、更稳定。

一个 SWE Agent 的流程可能是：

```text
读取 issue
  ↓
分析代码库
  ↓
生成修复方案
  ↓
生成 patch
  ↓
运行测试
  ↓
失败后继续改
```

这些步骤会频繁调用模型。SGLang 可以作为背后的模型服务框架。

---

## 6. 什么是 AReaL

### 6.1 一句话理解 AReaL

**AReaL 是一个大模型强化学习后训练框架 / RL 基础设施。**

它不是一个模型，也不是主要用来部署聊天 API 的 serving 框架。它的作用是：

```text
帮助你用 RL 方法训练大模型
尤其是训练数学推理、代码推理、工具调用、搜索 agent、客服 agent、软件工程 agent 等任务
```

---

### 6.2 AReaL 在大模型流程中的位置

大模型流程：

```text
预训练 Pretraining
  ↓
监督微调 SFT
  ↓
强化学习 / 偏好优化 RL, GRPO, PPO, DPO...
  ↓
评测 Evaluation
  ↓
部署 Serving
```

AReaL 主要在第三步：**强化学习 / 后训练**。

它可以支持的训练方式包括：

```text
GRPO
PPO
DAPO
RLOO
DPO
SFT
Distillation
Reward modeling
```

可以这样理解：

```text
GRPO / PPO / DPO / RLOO：训练算法
AReaL：把这些算法大规模跑起来的系统
SGLang / vLLM：负责生成 rollout 的推理引擎
```

---

## 7. AReaL 的核心用途

### 用途 1：训练数学推理模型

例如训练模型做数学题：

```text
题目：一个苹果 3 元，买 5 个多少钱？
模型输出解题过程
奖励函数检查最终答案是否正确
正确给高分，错误给低分
模型根据奖励继续更新
```

这种任务特别适合 RL，因为“答案是否正确”比较容易验证。

---

### 用途 2：训练代码推理模型

代码任务也适合 RL：

```text
给模型一个编程题 / bug / issue
  ↓
模型生成代码或 patch
  ↓
运行单元测试
  ↓
测试通过：高奖励
测试失败：低奖励
  ↓
模型根据奖励继续训练
```

这里的奖励函数可以来自测试结果。

---

### 用途 3：训练工具调用 Agent

很多任务需要模型使用工具，例如：

```text
搜索工具
Python 解释器
计算器
浏览器
数据库
代码测试工具
```

普通 SFT 只能教模型模仿示范。RL 可以让模型通过结果学习：

```text
工具用对了，任务完成了 → 奖励高
工具乱用，任务失败了 → 奖励低
```

---

### 用途 4：训练多轮 Agent

真实任务往往不是一问一答，而是一整条 trajectory：

```text
用户目标
  ↓
模型思考
  ↓
调用工具
  ↓
看到结果
  ↓
继续思考
  ↓
再调用工具
  ↓
最终完成任务
```

AReaL 可以组织这种多轮 trajectory 的收集、打分和训练。

---

### 用途 5：训练搜索 Agent / 客服 Agent / 业务 Agent

搜索 Agent 示例：

```text
用户问一个复杂问题
模型决定搜索什么
读取搜索结果
继续搜索或总结
最后回答
```

客服 Agent 示例：

```text
用户提出退款 / 改签 / 查询订单
模型调用系统工具
检查业务规则
给出解决方案
```

这些任务都可以定义奖励：

```text
是否完成任务？
是否调用了正确工具？
是否违反业务规则？
用户是否满意？
```

---

## 8. AReaL 的异步 RL 是什么意思

AReaL 的一个核心特点是 **fully asynchronous RL**，即完全异步强化学习训练。

---

### 8.1 传统同步 RL

传统同步 RL 的流程通常是：

```text
生成一批答案
  ↓
等全部生成完
  ↓
算奖励
  ↓
训练一步
  ↓
再生成下一批
```

类比成考试：

```text
所有学生必须等最后一个人交卷
老师才能开始批改
```

问题是：

```text
快的人已经做完了，但必须等最慢的人
GPU 可能空等
整体效率变低
```

---

### 8.2 AReaL 的异步 RL

AReaL 的异步方式更像流水线工厂：

```text
rollout worker 1：一直生成
rollout worker 2：一直生成
rollout worker 3：一直生成
reward service：持续打分
training worker：凑够数据就训练
```

流程是：

```text
有人不断生产样本
有人不断检查质量
有人不断更新模型
```

好处是：

```text
不用所有人等最慢的那条输出
推理和训练可以重叠进行
GPU 利用率更高
整体吞吐更高
```

---

### 8.3 异步带来的新问题：staleness

异步训练会带来一个问题：训练数据可能来自旧版本模型。

例如：

```text
当前模型已经训练到 v10
但某个 rollout 是 v7 模型生成的
```

这叫：

```text
staleness：样本滞后
off-policyness：数据不是当前策略生成的
```

如果完全不管，训练可能不稳定。

AReaL 会通过一些机制控制这个问题，例如：

```text
限制样本最多落后多少个版本
使用 modified / decoupled PPO objective
必要时重新计算 logprobs
过滤太旧的数据
```

---

## 9. AReaL 和 SGLang 如何配合

AReaL 和 SGLang 经常可以搭配使用。

一个简化版 RL 系统如下：

```text
数据集 / prompts
  ↓
Rollout Workers
  用 SGLang / vLLM 让模型生成答案、工具调用轨迹、代码 patch 等
  ↓
Reward
  规则奖励 / 测试是否通过 / reward model / human preference
  ↓
Trainer
  用 GRPO / PPO / DPO / RLOO 等算法更新模型
  ↓
Weight Sync
  把新模型权重同步给 rollout workers
  ↓
继续生成下一轮数据
```

可以记成：

```text
生成 → 打分 → 更新 → 同步 → 再生成
```

其中：

| 部分 | 作用 | 常见工具 |
|---|---|---|
| Rollout | 让模型生成答案 / 行动轨迹 | SGLang、vLLM |
| Reward | 判断结果好坏 | 规则、测试、Reward Model、LLM Judge |
| Training | 根据奖励更新模型 | AReaL、verl、OpenRLHF 等 |
| Serving | 部署模型给用户用 | SGLang、vLLM、TGI 等 |

---

## 10. 大模型训练步骤：从零开始理解

### 第 1 步：准备数据

模型不是凭空聪明的，它靠大量数据学习语言、代码、知识和推理模式。

数据可能包括：

```text
网页文本
书籍
论文
代码
问答数据
数学题
对话数据
工具调用轨迹
GitHub issue / PR / patch
```

这一步很重要的是清洗：

```text
去重
过滤低质量内容
去掉有害内容
处理版权和隐私风险
```

---

### 第 2 步：Tokenizer

模型不能直接看汉字或英文单词，它看到的是 token。

例如：

```text
“今天北京天气怎么样？”
  ↓
[今天, 北京, 天气, 怎么样, ？]
```

真实 tokenizer 会更复杂，可能把一个词拆成多个 token。

---

### 第 3 步：预训练 Pretraining

预训练的目标很简单：

```text
给前面的 token，预测下一个 token
```

例如：

```text
输入：The capital of France is
目标：Paris
```

模型通过海量文本反复练习，学会语言、知识、代码结构和一些推理模式。

这一步非常贵，通常需要大量 GPU、数据和工程能力。普通个人或小团队一般不会从零预训练大模型，而是使用已有开源模型。

---

### 第 4 步：监督微调 SFT

预训练模型会“续写”，但不一定会“听指令”。

SFT 的做法是给它很多示范：

```text
用户：请解释什么是二分查找
助手：二分查找是一种……
```

模型学习：

```text
用户问问题时，助手应该怎样回答
用户要求固定格式时，助手应该怎样遵守
用户让模型写代码时，助手应该怎样组织代码
```

---

### 第 5 步：偏好学习 / RL 后训练

SFT 之后，模型可能已经会回答，但答案质量、风格、安全性、推理深度还可以继续优化。

常见方式包括：

```text
人类偏好数据
奖励模型 Reward Model
DPO / IPO / ORPO 等偏好优化
PPO / GRPO 等 RL 方法
```

RL 的核心循环是：

```text
1. 给模型一批 prompt
2. 模型生成多个答案
3. 奖励函数给每个答案打分
4. 训练算法根据分数更新模型
5. 重复
```

---

### 第 6 步：评测

评测要看模型是不是真的变好了。

常见维度包括：

```text
通用知识
数学推理
代码能力
长上下文
工具调用
安全性
真实软件工程任务
```

SWE-bench 这类任务会测试模型能否根据真实 GitHub issue 修改代码并通过测试。

---

### 第 7 步：部署上线

训练好之后，模型权重只是一个大文件。要让用户使用，还需要 serving 系统：

```text
模型权重
  ↓
SGLang / vLLM / TGI / TensorRT-LLM 等 serving 框架
  ↓
API
  ↓
产品
```

SGLang 主要就在这一步发挥作用。

---

## 11. RL 后训练：用奖励让模型变强

RL 后训练可以用一句话理解：

```text
让模型自己尝试，然后根据结果好坏继续学习
```

---

### 11.1 一个数学 RL 例子

```text
题目：2 + 3 = ?
模型答案 A：5
模型答案 B：6
奖励函数：答案 A 正确，奖励高；答案 B 错误，奖励低
训练器：让模型以后更倾向于生成正确答案
```

---

### 11.2 一个代码 RL 例子

```text
任务：修复一个函数 bug
模型生成 patch
运行测试
测试通过：奖励高
测试失败：奖励低
训练器更新模型
```

---

### 11.3 一个 Agent RL 例子

```text
任务：帮用户查找某个资料并总结
模型决定调用搜索工具
读取搜索结果
继续搜索或总结
最终回答
奖励函数判断任务是否完成、答案是否正确、工具是否合理
```

---

### 11.4 Rollout 是什么

Rollout 指模型在当前策略下生成答案或行动轨迹。

在普通问答中，rollout 可能是一段答案：

```text
prompt → answer
```

在 Agent 中，rollout 可能是一整条轨迹：

```text
prompt → thought → tool call → observation → thought → final answer
```

SGLang 常常负责高效 rollout，AReaL 常常负责基于 rollout 做训练。

---

## 12. SWE / 软件工程 Agent 是什么

SWE 在这里一般指 **Software Engineering**，也就是软件工程任务。

典型任务包括：

```text
读代码库
理解 GitHub issue
定位 bug
修改文件
生成 patch
运行测试
分析失败日志
继续修复
```

---

### 12.1 SWE Agent 的基本流程

```text
GitHub issue + 代码仓库
  ↓
模型分析问题
  ↓
模型定位相关文件
  ↓
模型生成修改方案
  ↓
模型写 patch
  ↓
运行测试
  ↓
测试通过：任务完成
  ↓
测试失败：继续修改
```

---

### 12.2 SWE 和 RL 如何结合

SWE 任务很适合做 RL，因为可以用测试结果作为奖励：

```text
测试全部通过 → 高奖励
关键测试通过 → 部分奖励
测试失败 → 低奖励
代码无法运行 → 很低奖励
```

一个 SWE RL 流程可以这样看：

```text
真实 GitHub issue + 代码库
  ↓
模型生成 patch
  ↓
运行测试
  ↓
测试通过给高奖励
  ↓
测试失败给低奖励或部分奖励
  ↓
AReaL 用这些奖励更新模型
```

---

### 12.3 SGLang 和 AReaL 在 SWE 中的角色

```text
SWE 任务 = 训练任务环境
测试结果 = reward signal
SGLang / vLLM = 生成 patch 的推理后端
AReaL = 组织 RL 训练的系统
```

也就是说：

```text
SGLang 让 SWE Agent 跑得更快
AReaL 让 SWE Agent 通过训练变得更强
```

---

## 13. 把 SGLang、AReaL、RL、SWE 放在一张图里

```text
                   ┌──────────────────────┐
                   │      数据 / Prompts    │
                   └──────────┬───────────┘
                              │
                              ▼
                   ┌──────────────────────┐
                   │   Rollout / 生成样本   │
                   │   SGLang / vLLM       │
                   └──────────┬───────────┘
                              │
                              ▼
                   ┌──────────────────────┐
                   │   Reward / 打分        │
                   │   规则 / 测试 / RM     │
                   └──────────┬───────────┘
                              │
                              ▼
                   ┌──────────────────────┐
                   │   RL Training         │
                   │   AReaL / verl 等      │
                   └──────────┬───────────┘
                              │
                              ▼
                   ┌──────────────────────┐
                   │   更新后的模型权重      │
                   └──────────┬───────────┘
                              │
                              ▼
                   ┌──────────────────────┐
                   │   部署 / Serving       │
                   │   SGLang              │
                   └──────────────────────┘
```

如果是 SWE 场景，可以把 reward 换成测试结果：

```text
GitHub issue + repo
  ↓
模型生成 patch
  ↓
运行测试
  ↓
测试结果作为 reward
  ↓
AReaL 训练模型
  ↓
SGLang 继续高效生成新 patch
```

---

## 14. 新手学习路线

建议按这个顺序学习。

### 第一阶段：先懂大模型推理

目标：知道模型如何生成答案。

需要理解：

```text
token
prompt
completion
context length
temperature
max tokens
streaming
```

---

### 第二阶段：懂模型服务 Serving

目标：知道如何把模型变成 API。

需要理解：

```text
SGLang / vLLM 是什么
OpenAI-compatible API 是什么
为什么需要 batching
为什么需要 KV cache
为什么 GPU 显存很重要
```

---

### 第三阶段：懂结构化输出

目标：知道如何让模型输出固定格式。

需要理解：

```text
JSON output
JSON schema
regex constraint
constrained decoding
信息抽取
函数调用 / tool calling
```

---

### 第四阶段：懂 RAG 和 Agent

目标：知道模型如何结合外部知识和工具。

需要理解：

```text
RAG
检索
向量数据库
工具调用
多轮 trajectory
Agent loop
```

---

### 第五阶段：懂 RL 后训练

目标：知道如何用奖励训练模型。

需要理解：

```text
rollout
reward
policy
logprob
PPO
GRPO
DPO
off-policy
staleness
```

---

### 第六阶段：懂 SWE / 软件工程 Agent

目标：知道模型如何完成真实代码任务。

需要理解：

```text
GitHub issue
代码库理解
patch generation
unit tests
SWE-bench
测试结果作为 reward
```

---

### 第七阶段：再看大规模分布式训练

目标：理解为什么 AReaL 这类系统重要。

需要理解：

```text
rollout workers
training workers
reward workers
weight sync
异步训练
GPU 利用率
分布式调度
Ray / Slurm
FSDP / Megatron
```

---

## 15. 常见误区

### 误区 1：SGLang 是模型

不是。

```text
Qwen / Llama / DeepSeek 是模型
SGLang 是运行这些模型的推理和服务框架
```

---

### 误区 2：SGLang 主要用来训练模型

不准确。

```text
SGLang 的核心是推理 / serving
在 RL 训练中，它可以作为 rollout backend
但通常不负责梯度更新
```

---

### 误区 3：AReaL 是部署框架

不准确。

```text
AReaL 的核心是 RL 后训练
不是主要用来给用户提供聊天 API
```

---

### 误区 4：RL 就是让模型随便试错

不是。

RL 需要明确的奖励信号和稳定的训练算法：

```text
模型尝试
  ↓
奖励函数打分
  ↓
算法根据分数更新模型
  ↓
控制训练稳定性
```

---

### 误区 5：SWE Agent 等于普通代码补全

不是。

普通代码补全可能只是根据上下文写几行代码。SWE Agent 更接近真实软件工程流程：

```text
理解 issue
阅读代码
定位 bug
修改多个文件
运行测试
根据失败日志迭代
```

---

## 16. 参考资料

以下链接来自前面对话中提到的官方文档、论文或相关项目页面：

### SGLang

- [SGLang 官方文档](https://docs.sglang.ai/)
- [SGLang GitHub 仓库](https://github.com/sgl-project/sglang)
- [SGLang 前端语言教程](https://docs.sglang.ai/references/frontend/frontend_tutorial.html)
- [SGLang 基础请求教程](https://docs.sglang.io/docs/basic_usage/send_request)
- [SGLang 安装文档](https://docs.sglang.io/docs/get-started/install)
- [SGLang for RL 文档](https://docs.sglang.io/docs/advanced_features/sglang_for_rl)
- [SGLang 论文：Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)

### AReaL

- [AReaL GitHub 仓库](https://github.com/areal-project/AReaL)
- [AReaL / inclusionAI 仓库页面](https://github.com/inclusionai/areal)
- [AReaL Quickstart](https://github.com/areal-project/AReaL/blob/main/docs/en/tutorial/quickstart.md)
- [AReaL 异步 RL 文档](https://github.com/areal-project/AReaL/blob/main/docs/en/algorithms/async.md)
- [AReaL Agentic RL 文档](https://github.com/inclusionAI/AReaL/blob/main/docs/en/tutorial/agentic_rl.md)
- [AReaL 论文页面](https://arxiv.org/html/2505.24298v5)

### SWE / 软件工程评测

- [SWE-bench 官网](https://www.swebench.com/SWE-bench/)

---

## 最后总结

可以用下面几句话记住整件事：

```text
训练框架：负责“把模型教聪明”
SGLang：负责“让聪明模型高效干活”
AReaL：负责“用 RL 让模型继续变强”
RL：让模型通过奖励信号学习
SWE：软件工程任务场景，比如读代码、修 bug、写 patch
SWE Agent：执行这些软件工程任务的智能体
```

更短一点：

```text
SGLang 是推理发动机。
AReaL 是 RL 训练流水线。
SWE 是软件工程任务场景。
RL 是让模型根据结果好坏继续进步的方法。
```
