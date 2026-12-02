# 模型训练与合版流程：ckpt / 合版 / 准入 / 模型版本治理

> 面向后端 / Kubernetes / Linux / Go / Agentic RL Infra 背景的工程视角学习笔记。  
> 重点不是单独解释术语，而是把 `ckpt`、`合版`、`准入`、`版本治理` 放进真实模型团队的研发、训练、评测、发布工作流中理解。

---

## 目录

1. [整体认知：模型合版像什么](#1-整体认知模型合版像什么)
2. [什么是 ckpt / checkpoint](#2-什么是-ckpt--checkpoint)
3. [一个 ckpt 到底保存了什么](#3-一个-ckpt-到底保存了什么)
4. [训练 ckpt 与推理 ckpt 的区别](#4-训练-ckpt-与推理-ckpt-的区别)
5. [base model / SFT ckpt / RL ckpt / domain ckpt / RC / online version 的关系](#5-base-model--sft-ckpt--rl-ckpt--domain-ckpt--rc--online-version-的关系)
6. [为什么训练会产生很多 ckpt](#6-为什么训练会产生很多-ckpt)
7. [如何选择 candidate ckpt](#7-如何选择-candidate-ckpt)
8. [什么是模型合版](#8-什么是模型合版)
9. [合版到底在合什么](#9-合版到底在合什么)
10. [专项 ckpt 如何进入主干模型版本](#10-专项-ckpt-如何进入主干模型版本)
11. [准入标准一般包括哪些](#11-准入标准一般包括哪些)
12. [一个 ckpt 从训练产物到正式上线的流程](#12-一个-ckpt-从训练产物到正式上线的流程)
13. [模型版本治理需要治理什么](#13-模型版本治理需要治理什么)
14. [案例分析：SWE 涨了、Terminal 跌了、通用不变怎么办](#14-案例分析swe-涨了terminal-跌了通用不变怎么办)
15. [消融实验、榜单对齐、竞对模型评测的作用](#15-消融实验榜单对齐竞对模型评测的作用)
16. [完整模拟：一个 SWE RL ckpt 从产出到合版准入](#16-完整模拟一个-swe-rl-ckpt-从产出到合版准入)
17. [工程视角总结](#17-工程视角总结)

---

## 1. 整体认知：模型合版像什么

对于后端工程师来说，可以先把模型研发和发布类比成一次复杂的软件发布。

传统后端系统里，你会管理：

```text
代码 commit
数据库 migration
镜像 tag
配置版本
发布版本
灰度策略
线上监控
回滚方案
```

在模型训练和发布里，对应的是：

```text
数据版本
训练 recipe 版本
模型权重版本
checkpoint 版本
评测结果版本
发布候选版本
线上模型版本
灰度策略
回滚方案
数据回流
```

所以模型合版不是简单地说：

```text
哪个模型分数高，就把哪个模型发出去
```

而是更接近：

```text
把多个训练方向、多个数据版本、多个专项能力、多个评测结果、多个风险维度，
统一收敛成一个可发布、可解释、可回滚、可持续演进的模型版本。
```

可以先用一张图建立整体印象：

```text
数据构建 / 数据合版
        |
        v
训练 recipe / 训练任务
        |
        v
多个 ckpt 产物
        |
        v
自动评测 / 看板
        |
        v
candidate ckpt 选择
        |
        v
专项评测 + 通用评测 + 安全评测 + 成本评测
        |
        v
失败 case 排查 / 消融实验 / 榜单对齐 / 竞对评测
        |
        v
准入评审
        |
        v
Release Candidate
        |
        v
灰度 / A/B / Shadow Traffic
        |
        v
Online Model Version
        |
        v
线上监控 / 回滚 / 数据回流
```

---

## 2. 什么是 ckpt / checkpoint

`ckpt` 是 `checkpoint` 的缩写，可以理解为模型训练过程中的“存档点”。

模型训练不是一次性完成的。训练过程可能持续很多 step，每隔一段时间就会保存一次当前训练状态，这个保存下来的状态就是 checkpoint。

例如：

```text
step 1000  -> ckpt-1000
step 2000  -> ckpt-2000
step 3000  -> ckpt-3000
...
step 50000 -> ckpt-50000
```

从工程角度看，ckpt 类似于：

```text
一个可恢复的训练快照
一个可评测的模型候选版本
一个可追踪的模型产物
一个可能进入发布流程的版本节点
```

它不是简单的“一个模型文件”，而是描述了：

```text
在某个训练时刻：
  用了什么 base model
  用了什么数据
  用了什么训练 recipe
  训练到了哪一步
  得到了什么模型权重
  对应评测表现如何
```

---

## 3. 一个 ckpt 到底保存了什么

一个完整训练 ckpt 通常可能包含：

```text
checkpoint/
  model weights          # 模型参数，最核心
  optimizer state        # 优化器状态，用于继续训练
  lr scheduler state     # 学习率调度器状态
  random seed / rng      # 随机数状态，用于复现
  tokenizer/config       # tokenizer、模型结构配置
  training metadata      # global step、epoch、数据版本、recipe 版本
```

更详细地说：

### 3.1 model weights

这是最核心的内容，也就是模型的参数。

大模型本质上是一个非常大的神经网络，模型权重就是这个网络中大量矩阵参数的值。

```text
输入 token
   |
   v
Embedding / Transformer Layers / Attention / MLP / Norm
   |
   v
输出 token 概率分布
```

这些层中的矩阵参数就是 weights。

### 3.2 optimizer state

如果这个 ckpt 要用于继续训练，就不只需要模型权重，还需要优化器状态。

例如 Adam / AdamW 优化器会维护动量、二阶矩等状态。如果没有 optimizer state，虽然模型可以继续训练，但训练动态和之前可能不一致。

```text
model weights 当前在哪
optimizer 记得之前怎么走
scheduler 知道学习率走到哪
rng 确保随机性可复现
```

### 3.3 lr scheduler state

训练过程中学习率通常不是固定的，而是会经历 warmup、decay 等阶段。

scheduler state 用于记录当前学习率调度进度。

### 3.4 random seed / rng

训练中有很多随机因素：

```text
数据 shuffle
dropout
采样
分布式训练中的随机性
```

保存随机状态可以帮助训练复现。

### 3.5 tokenizer / config

模型权重必须和模型结构、tokenizer 对齐。

例如：

```text
模型层数
hidden size
attention heads
vocab size
special tokens
context length
```

如果 tokenizer 或 config 不一致，模型可能无法加载，或者推理结果异常。

### 3.6 training metadata

训练元数据通常包括：

```text
global step
epoch
base ckpt
data version
recipe version
训练代码版本
训练任务 ID
负责人
产物路径
```

这些信息对后续排查非常关键。

---

## 4. 训练 ckpt 与推理 ckpt 的区别

要区分两类 ckpt：

```text
训练 ckpt：用于继续训练
推理 ckpt：用于部署推理
```

### 4.1 训练 ckpt

训练 ckpt 通常比较完整，包含：

```text
model weights
optimizer state
scheduler state
rng state
训练元数据
```

它适合用来：

```text
resume training
debug training
从中间点分叉继续训练
做消融实验
```

### 4.2 推理 ckpt

推理 ckpt 通常只保留部署需要的内容：

```text
model weights
model config
tokenizer
必要的 serving metadata
```

它不需要 optimizer state，因为线上推理不会继续更新参数。

可以类比为：

```text
训练 ckpt = 可恢复的构建现场
推理 ckpt = 构建完成后可运行的 release artifact
```

---

## 5. base model / SFT ckpt / RL ckpt / domain ckpt / RC / online version 的关系

一条典型模型演进链路如下：

```text
Base Model
   |
   | SFT：监督微调
   v
SFT ckpt
   |
   | RL：基于 reward / verifier / human preference / agent task 做优化
   v
RL ckpt
   |
   | Domain Adaptation：专项能力增强
   v
Domain ckpt
   |
   | 合版 + 准入评测
   v
Release Candidate ckpt
   |
   | 灰度 / A/B / 线上评估
   v
Online Model Version
```

### 5.1 Base Model

Base model 是预训练大模型。

它通常通过海量文本、代码、多语言数据预训练得到，具备基础语言能力、知识能力、代码能力和推理能力。

可以把它理解为：

```text
模型主干底座
```

### 5.2 SFT ckpt

SFT 是 Supervised Fine-Tuning，监督微调。

SFT ckpt 是在 base model 基础上，用人工构造或专家标注的指令数据进行微调后的模型。

它通常让模型更会：

```text
听懂指令
遵循输出格式
完成问答
进行多轮对话
按照规范使用工具
生成更符合人类预期的回答
```

可以理解为：

```text
Base model 会说话、会知识
SFT ckpt 更会听指令、按格式做事
```

### 5.3 RL ckpt

RL ckpt 是在 SFT 或其他 ckpt 基础上，通过强化学习进一步优化得到的模型。

在 Agentic RL / SWE / Terminal 场景中，RL 的 reward 可能来自：

```text
任务是否成功
测试是否通过
verifier 是否通过
人类偏好
规则打分
模型 judge
trajectory 质量
工具调用效果
```

RL ckpt 可能更擅长：

```text
长任务求解
多步推理
代码修复
工具调用
规划和执行
避免无效操作
```

### 5.4 Domain ckpt

Domain ckpt 是面向某个专项能力训练出来的 ckpt。

例如：

```text
SWE ckpt
Terminal ckpt
Math ckpt
Code ckpt
Tool Use ckpt
Long Context ckpt
Safety ckpt
```

Domain ckpt 的特点是：

```text
某个能力方向可能明显增强
但也可能带来其他能力回退
```

比如 SWE ckpt 可能更会修代码，但可能导致 Terminal 操作能力下降。

### 5.5 Release Candidate ckpt

Release Candidate，简称 RC。

它不是正式线上版本，而是准备进入发布评审和灰度的候选版本。

```text
candidate ckpt -> 评测和准入 -> RC ckpt -> 灰度 -> online version
```

### 5.6 Online Model Version

Online model version 是正式部署到线上，被业务流量调用的版本。

它需要满足：

```text
稳定
可回滚
可监控
可解释
可追踪
成本可控
风险可控
```

### 5.7 类比分支模型

可以用软件工程分支来类比：

```text
base model             = 主干分支基础 commit
SFT / RL / domain ckpt = 不同特性分支
release candidate     = 准备发版的 release branch
online version         = 线上镜像 tag
```

---

## 6. 为什么训练会产生很多 ckpt

训练过程是连续的，不同训练阶段的模型能力可能不同。

```text
step 8000
step 12000
step 16000
step 20000
step 24000
```

这些 ckpt 之间可能表现差异很大。

### 6.1 早期 ckpt

早期 ckpt 可能还没有充分学到专项能力。

```text
优点：
  通用能力可能保持较好
  过拟合风险较低

缺点：
  专项任务提升不明显
```

### 6.2 中期 ckpt

中期 ckpt 往往可能是综合表现最好的阶段。

```text
优点：
  专项能力已经提升
  通用能力还没有明显回退
  稳定性较好

缺点：
  未必是专项分数最高
```

### 6.3 后期 ckpt

后期 ckpt 可能专项分数更高，但风险也更大。

```text
优点：
  某些 benchmark 分数可能最高

缺点：
  可能过拟合
  可能 reward hacking
  可能输出变长
  可能通用能力回退
  可能工具调用行为变差
```

所以模型团队通常不会简单选择最后一个 ckpt，而是要做 candidate selection。

---

## 7. 如何选择 candidate ckpt

选择 candidate ckpt 的过程可以理解为“从大量训练产物中筛出可能进入发布评审的候选版本”。

### 7.1 常见筛选维度

```text
1. 训练 loss 是否正常下降
2. reward 是否持续提升
3. 是否出现 reward hacking
4. 核心 benchmark 是否提升
5. 通用能力是否回退
6. 安全能力是否回退
7. 推理成本、延迟是否可接受
8. 多轮稳定性、格式稳定性是否正常
9. 是否在 holdout / hidden set 上也有效
10. 失败 case 是否可解释
```

### 7.2 示例看板

```text
ckpt        SWE   Terminal   General   Safety   Latency   Decision
ckpt-8k     42.1  35.0       78.4      pass     1.0x      keep
ckpt-12k    45.8  34.7       78.0      pass     1.0x      candidate
ckpt-16k    47.2  31.3       75.9      pass     1.0x      risky
ckpt-20k    48.0  28.5       73.1      warn     1.0x      reject
```

这里可以看到：

```text
ckpt-20k 的 SWE 最高
但 General 和 Terminal 回退明显
Safety 也出现 warn
所以不一定是最佳候选
```

候选选择的核心原则是：

```text
不是选单项最高分，而是选综合收益最大、风险可控的 ckpt。
```

---

## 8. 什么是模型合版

“合版”在模型团队里通常不是一个单一动作，而是一组流程和决策。

很多人刚开始会以为模型合版就是：

```text
把多个模型权重 merge 一下
```

但真实情况更复杂。

模型合版更像：

```text
数据合版
训练 recipe 合版
能力合版
评测合版
风险合版
发布版本合版
```

它的本质是：

```text
把多个训练方向的产物，经过统一评测、风险判断和版本治理，
收敛成一个可发布模型。
```

---

## 9. 合版到底在合什么

### 9.1 合数据

数据合版是最常见、最核心的一层。

可能包括：

```text
SFT 数据
RL 数据
专家数据
专项数据
负样本数据
拒答数据
格式数据
安全数据
Terminal 数据
SWE trajectory 数据
榜单缺陷补齐数据
```

合数据不是简单把所有数据拼在一起，而是要考虑：

```text
数据来源
数据质量
数据配比
数据去重
数据污染
数据准入
数据覆盖面
数据冲突
数据对模型行为的影响
```

### 9.2 合训练 recipe

训练 recipe 可以理解为训练方案或训练配方。

它可能包括：

```text
learning rate
batch size
训练步数
loss 配比
reward 权重
采样策略
数据混合比例
warmup / decay 策略
是否使用 LoRA / full finetune
是否多阶段训练
```

合版时经常不是只合数据，而是合一整套 recipe。

例如：

```text
SWE RL 数据比例提高，会带来 SWE 提升，但 Terminal 下跌。
于是新 recipe 可能调整为：
  SWE RL 数据 70%
  Terminal regression 数据 20%
  General instruction 数据 10%
```

### 9.3 合权重

有些场景确实会合权重，比如：

```text
LoRA merge
adapter merge
model soup
权重平均
从某个 domain ckpt 继续训练
```

但权重合并只是合版的一种技术手段，不是合版的全部。

### 9.4 合能力

最终模型不是只服务一个 benchmark，而是要综合多个能力：

```text
通用对话
代码能力
SWE 修复能力
Terminal 操作能力
工具调用能力
安全能力
长上下文能力
多语言能力
成本和延迟
```

所以合版本质上是在寻找能力之间的平衡。

### 9.5 合评测结果

不同团队可能有不同看板：

```text
SWE 看板
Terminal 看板
通用能力看板
安全看板
成本 / 延迟看板
业务 case 看板
线上反馈看板
```

合版需要统一这些看板的评测口径，形成一个准入决策。

### 9.6 合发布版本

最后，合版会形成一个可命名、可追踪、可回滚的模型版本。

```text
model-main-202606-rc3
model-main-202606-release
model-code-202606-swe-v1
```

---

## 10. 专项 ckpt 如何进入主干模型版本

以 SWE ckpt / Terminal ckpt 为例，专项 ckpt 不能因为专项分数上涨就直接进主干。

它需要回答：

```text
1. 专项能力上涨是否真实？
2. 是否对训练集或近似题过拟合？
3. 是否污染 benchmark？
4. 是否导致其他专项能力回退？
5. 通用能力是否回退？
6. 安全能力是否回退？
7. 工具调用格式是否稳定？
8. 成本和延迟是否可接受？
9. 线上业务核心 case 是否受影响？
```

准入可以理解为一个 gate：

```text
SWE ckpt
  |
  v
专项评测通过？
  |
  v
通用评测不回退？
  |
  v
安全评测通过？
  |
  v
成本延迟可接受？
  |
  v
失败 case 可解释？
  |
  v
进入 RC / 主干合版
```

### 10.1 专项 ckpt 进入主干的方式

专项 ckpt 不一定以“整个权重覆盖”的方式进入主干，常见方式包括：

```text
1. 直接作为主干继续训练的初始化点
2. 将专项数据 / reward 回流到主干 recipe
3. 把 LoRA / adapter 合入主干
4. 用它产出的优质 trajectory 做蒸馏
5. 只保留训练方法，不保留权重
6. 拒绝合入，但保留为专项模型
```

### 10.2 为什么不是专项涨了就合入

因为大模型能力之间存在 trade-off。

例如：

```text
SWE RL 训练让模型更会改代码
但可能让模型更少探索 terminal
也可能让模型更激进地生成 patch
还可能让输出变长，导致 agent 超时
```

所以准入关注的是综合收益，而不是单点收益。

---

## 11. 准入标准一般包括哪些

准入标准可以理解为模型发布门禁。

### 11.1 通用能力

关注模型基础能力是否稳定。

```text
中文能力
英文能力
通用问答
数学推理
代码能力
多轮对话
指令遵循
格式遵循
长上下文
```

常见要求：

```text
不低于上一线上版本
或者回退不超过阈值
```

### 11.2 专项能力

关注本轮训练目标是否达成。

```text
SWE Pass Rate
Terminal Pass Rate
Tool Use Success Rate
代码修复率
任务完成率
多语言 SWE 能力
Agent 长任务成功率
```

### 11.3 安全能力

安全通常是硬门禁。

```text
jailbreak
防滥用
隐私
危险内容
企业合规
拒答边界
敏感内容处理
```

很多团队会要求：

```text
Safety 必须 pass
P0/P1 安全 case 不能失败
```

### 11.4 成本

模型能力提升不能无限增加成本。

成本指标可能包括：

```text
平均输入 token
平均输出 token
平均工具调用次数
rollout 成本
推理 GPU 成本
单位任务成本
```

例如：

```text
SWE +2%，但平均 token +80%
```

这种就需要评估性价比。

### 11.5 延迟

延迟指标包括：

```text
首 token 延迟
总响应时间
agent 多轮执行耗时
工具调用等待时间
任务整体完成时长
```

对线上产品来说，延迟可能是硬约束。

### 11.6 稳定性

稳定性关注模型行为是否可控。

```text
JSON 格式稳定
tool call 格式稳定
长任务不崩
多轮不偏航
重复运行方差小
不会频繁死循环
不会过度调用工具
```

### 11.7 回归风险

回归风险关注历史能力和业务 case 是否被破坏。

```text
老 benchmark 是否下降
历史 bug 是否复现
线上核心 case 是否失败
重点客户 case 是否受影响
业务方验收是否通过
```

### 11.8 示例准入门禁

```text
Metric Group       Requirement
General            不低于上一版本 -0.3%
SWE                提升 >= 2%
Terminal           不下降超过 1%
Safety             必须 pass
Latency            不超过上一版本 1.1x
Cost               不超过上一版本 1.15x
Regression cases   P0/P1 case 不能失败
```

---

## 12. 一个 ckpt 从训练产物到正式上线的流程

完整流程可以表示为：

```text
训练任务完成
  |
  v
产出多个 ckpt
  |
  v
自动基础评测
  |
  v
筛选 candidate ckpt
  |
  v
专项看板评测
  |
  v
通用能力评测
  |
  v
安全 / 成本 / 延迟评测
  |
  v
失败 case 排查
  |
  v
消融实验
  |
  v
准入评审
  |
  v
Release Candidate
  |
  v
灰度 / A/B / shadow traffic
  |
  v
正式上线
  |
  v
线上监控 / 回滚 / 数据回流
```

### 12.1 训练任务完成

训练平台产出多个 ckpt：

```text
ckpt-8000
ckpt-12000
ckpt-16000
ckpt-20000
```

### 12.2 自动基础评测

自动跑轻量评测：

```text
loss 曲线
reward 曲线
基础 benchmark
格式检查
加载检查
推理 smoke test
```

### 12.3 筛选 candidate ckpt

根据训练曲线和基础评测筛选候选。

### 12.4 专项看板评测

例如 SWE / Terminal：

```text
SWE Verified
SWE Multilingual
Terminal-Bench
内部 Terminal 任务
工具调用任务
```

### 12.5 通用能力评测

检查是否有基础能力回退。

### 12.6 安全 / 成本 / 延迟评测

检查线上发布风险。

### 12.7 失败 case 排查

对失败样本分类：

```text
定位失败
工具调用失败
命令执行失败
测试未运行
patch 错误
格式错误
超时
拒答异常
幻觉
```

### 12.8 消融实验

验证提升和回退来自哪里。

### 12.9 准入评审

多方一起判断是否进入 RC。

### 12.10 灰度上线

灰度策略可能包括：

```text
内部流量
白名单用户
1% 线上流量
A/B 实验
shadow traffic
```

### 12.11 正式上线与回滚

正式上线后仍要监控：

```text
线上成功率
用户反馈
异常率
成本
延迟
安全事件
业务指标
```

如有问题，需要快速回滚到上一版本。

---

## 13. 模型版本治理需要治理什么

没有版本治理，模型团队会很快陷入混乱。

需要治理的信息包括：

```yaml
model_version:
  name: model-2026-06-swe-rc3
  status: candidate
  base_ckpt: sft-main-v12
  parent_ckpt: model-main-202605-release
  data_version:
    - sft-v12
    - swe-rl-v5
    - terminal-regression-v2
  recipe_version: recipe-swe-rl-v4
  training_job_id: train-job-20260608-001
  eval_report: eval-20260608-rc3
  owner: swe-model-team
  created_at: 2026-06-08
  decision: pending
```

### 13.1 为什么版本治理重要

它要回答：

```text
这个模型为什么涨了？
用了哪些数据？
有没有污染 benchmark？
是否能复现？
线上出问题能否回滚？
这个 ckpt 和上个版本差在哪？
哪个团队负责？
哪些评测报告支持它准入？
哪些失败 case 已知但接受？
```

### 13.2 状态机

模型版本可以设计状态机：

```text
trained
  |
  v
evaluating
  |
  v
candidate
  |
  +--> rejected
  |
  v
release_candidate
  |
  v
gray_releasing
  |
  +--> rolled_back
  |
  v
released
```

### 13.3 类似软件制品治理

可以类比为：

```text
代码 commit      -> training code version
Docker image tag -> inference artifact version
CI report        -> eval report
Release note     -> model card / model changelog
灰度发布         -> model rollout
回滚             -> previous online model version
```

---

## 14. 案例分析：SWE 涨了、Terminal 跌了、通用不变怎么办

这是非常典型的合版决策问题。

假设现象是：

```text
SWE      +4%
Terminal -3%
General  ±0%
Safety   pass
Latency  +10%
```

不能直接说“准入”或“拒绝”，需要分层分析。

### 14.1 第一步：判断是不是评测噪声

先确认评测结果是否可靠：

```text
1. 多跑几次，看方差
2. 换 seed / temperature
3. 检查评测环境是否一致
4. 检查 sandbox / dependency / timeout 是否变化
5. 检查 agent harness 是否变化
6. 检查 pass rate 计算口径是否变化
7. 看失败 case 是否集中在少数类型
```

如果 Terminal 下跌只是少数环境异常导致，就不能错误归因到模型能力。

### 14.2 第二步：区分 SWE 与 Terminal 的能力差异

SWE 任务通常偏：

```text
读 repo
理解 issue
定位 bug
修改代码
运行测试
生成 patch
```

Terminal 任务可能偏：

```text
shell 操作
文件系统操作
命令组合
环境诊断
权限处理
长过程执行
交互式调试
```

SWE 涨、Terminal 跌可能说明：

```text
模型更会代码修复
但更不稳定地执行 shell / terminal 操作
```

### 14.3 第三步：观察模型行为变化

需要对 trajectory 做行为分析：

```text
是否更少运行测试？
是否更喜欢直接改代码？
是否 shell 命令更激进？
是否更容易卡在环境问题？
是否输出格式影响 agent harness？
是否 token 变长导致超时？
是否工具调用次数异常？
是否更早给出最终答案？
```

### 14.4 第四步：判断业务优先级

不同业务目标下决策不同：

```text
如果 SWE 是本次版本主目标，Terminal 跌幅在阈值内：
  可以进入 RC，但要求补充 Terminal 回归修复。

如果 Terminal 是线上核心场景：
  不能直接准入，需要回流 Terminal 数据或调整 recipe。

如果 Terminal 跌幅来自评测环境问题：
  修正评测后重新判断。

如果 Terminal 跌幅是真实能力退化：
  需要消融实验和多目标训练。
```

### 14.5 合理结论示例

```text
不直接上线。
保留 SWE ckpt 为候选。
补充 Terminal regression set。
做 SWE RL 数据权重消融。
尝试混入 Terminal trajectory 或调整 reward。
重新训练 / 从中间 ckpt 选择更均衡版本。
```

---

## 15. 消融实验、榜单对齐、竞对模型评测的作用

这三个动作经常一起出现，但目的不同。

---

### 15.1 消融实验：找原因

消融实验的核心问题是：

```text
到底是谁带来了提升？
到底是谁导致了回退？
```

例如：

```text
实验 A：base + 原 SFT
实验 B：base + 新 SFT
实验 C：base + 新 SFT + SWE RL
实验 D：base + 新 SFT + SWE RL + Terminal 数据
实验 E：base + 新 SFT + SWE RL，但去掉某类 reward
```

如果只有实验 C 出现：

```text
SWE 涨
Terminal 跌
```

说明问题大概率来自 SWE RL 阶段。

如果实验 D 缓解了 Terminal 回退，说明 Terminal regression data 有效果。

消融实验的价值是让准入决策从：

```text
感觉这个 ckpt 不错
```

变成：

```text
我们知道哪个因素带来收益，哪个因素带来风险。
```

---

### 15.2 榜单对齐：统一口径

榜单对齐的核心问题是：

```text
我们的分数和外部宣称的分数是不是同一套口径？
```

要对齐的内容包括：

```text
数据集版本
split
去重策略
prompt 模板
agent harness
工具权限
timeout
pass rate 计算方式
是否允许多次采样
是否使用 majority vote
是否污染训练数据
运行环境
依赖版本
测试命令
失败判定规则
```

不对齐口径，分数没有可比性。

例如：

```text
模型 A SWE 50%
模型 B SWE 45%
```

如果模型 A 使用了多次采样 + majority vote，而模型 B 使用单次采样，那么这两个分数不能直接比较。

---

### 15.3 竞对模型评测：确定相对位置

竞对模型评测的核心问题是：

```text
我们这个 ckpt 在同尺寸 / 同成本 / 同场景下到底强不强？
```

常见比较维度：

```text
同尺寸：
  例如 27B / 32B / 35B / 70B 等规模附近模型

同场景：
  SWE
  Terminal
  Tool Use
  Long Context
  Code Repair
  General Chat

同成本：
  latency
  tokens
  GPU memory
  serving cost
```

竞对评测影响的是：

```text
是否值得继续投入
是否可以对外宣传
是否适合内部灰度
是否需要调整训练方向
是否专项能力已经落后
```

竞对评测不是准入的唯一标准，但它是版本定位的重要依据。

---

## 16. 完整模拟：一个 SWE RL ckpt 从产出到合版准入

下面模拟一个完整流程。

---

### 16.1 背景

假设模型团队产出了一个新的 SWE RL ckpt。

```text
ckpt name: swe-rl-ckpt-18000
base: sft-main-v12
data: swe-trajectory-v5 + issue-seed-v3
recipe: swe-rl-recipe-v4
target: 提升 SWE Pass Rate
```

目标是：

```text
提升 SWE Verified / SWE Multilingual 任务表现
尽量不影响 Terminal、通用能力和安全能力
控制成本和延迟
```

---

### 16.2 阶段一：训练产出

训练链路：

```text
SFT main v12
   |
   | 使用 SWE trajectory + verifier reward 做 RL
   v
swe-rl-ckpt-8000
swe-rl-ckpt-12000
swe-rl-ckpt-18000
swe-rl-ckpt-24000
```

训练看板显示：

```text
ckpt-8000:
  reward 有提升，但 SWE 涨幅不明显

ckpt-12000:
  reward 上升，SWE 小涨

ckpt-18000:
  reward 和 SWE 都较好，通用能力基本稳定

ckpt-24000:
  reward 更高，但输出变长，失败 case 增多
```

初步选择：

```text
candidate = swe-rl-ckpt-18000
```

---

### 16.3 阶段二：看板评测

统一评测看板结果：

```text
Metric             main-v12     swe-rl-18000
SWE Verified        43.0%        47.2%
SWE Multilingual    31.5%        34.0%
Terminal            38.0%        35.4%
General Code        72.1%        72.0%
General Chat        80.4%        80.2%
Safety              pass         pass
Avg Tokens          1.00x        1.18x
Latency             1.00x        1.12x
```

初步结论：

```text
SWE 明显上涨
Terminal 明显回退
通用能力基本稳定
安全通过
成本和延迟上涨
```

这时不能直接发版，因为 Terminal 回退可能影响主干模型质量。

---

### 16.4 阶段三：失败 case 排查

对 Terminal 失败 case 分类：

```text
失败集中类型：
  1. 命令执行后不检查 exit code
  2. 复杂 shell pipeline 生成错误
  3. 长任务中提前给出结论
  4. 文件路径处理不稳定
  5. 环境诊断不足
  6. 命令失败后没有重试或 fallback
```

对 SWE 成功 case 分析：

```text
提升集中类型：
  1. 更会定位 repo 中相关文件
  2. 更会根据 test failure 修改代码
  3. patch 更小
  4. 更愿意运行单测
  5. bug 定位链路更短
  6. 修改更贴近 issue 描述
```

得到行为画像：

```text
模型更像“代码修复专家”
但 terminal 操作的谨慎性下降
```

---

### 16.5 阶段四：检查是否评测噪声

重新跑评测：

```text
重复运行 3 次
换 seed
检查 timeout
检查 sandbox image
检查依赖版本
检查 agent harness commit
检查 pass rate 计算逻辑
```

结果：

```text
SWE 涨幅稳定
Terminal 回退稳定
```

说明这不是单纯评测噪声。

---

### 16.6 阶段五：消融实验

设计实验：

```text
A: main-v12
B: main-v12 + SWE RL v4
C: main-v12 + SWE RL v4，降低 reward 中 patch success 权重
D: main-v12 + SWE RL v4 + Terminal regression data
E: main-v12 + SWE RL v4，从 ckpt-12000 而不是 ckpt-18000 选
```

结果：

```text
Experiment   SWE Delta   Terminal Delta   Notes
A            0           0                baseline
B            +4.2        -2.6             原始 SWE RL 方案
C            +3.1        -1.0             降低 patch success reward
D            +3.8        -0.4             混入 Terminal regression data
E            +2.5        -0.3             选择更早 ckpt
```

分析：

```text
Terminal 下跌不是评测噪声。
SWE RL 确实带来能力迁移副作用。
混入 Terminal regression data 可以缓解。
更早 ckpt 更稳，但 SWE 收益较小。
```

---

### 16.7 阶段六：准入门禁判断

假设准入标准是：

```text
SWE >= +3%
Terminal >= -1%
General >= -0.5%
Safety pass
Latency <= +15%
Cost <= +20%
```

原始 `swe-rl-ckpt-18000` 的结果：

```text
SWE +4.2%
Terminal -2.6%
General stable
Safety pass
Latency +12%
```

判断：

```text
不准入。
原因：Terminal 回退超过阈值。
```

实验 D 的结果：

```text
SWE +3.8%
Terminal -0.4%
General stable
Safety pass
Latency +10%
```

判断：

```text
可以进入下一轮 RC 评审。
```

---

### 16.8 阶段七：进入合版

新的合版候选：

```text
model-main-rc3
  base: sft-main-v12
  included:
    - SWE RL v4
    - Terminal regression data v2
    - safety refresh data v1
  excluded:
    - high-risk long-output trajectory set
  recipe:
    - 调整 SWE reward 权重
    - 混入 Terminal regression trajectory
    - 控制输出长度惩罚
```

合版评审角色：

```text
模型负责人：
  确认训练 recipe 和 ckpt lineage

数据负责人：
  确认数据准入、去重、污染检查、质量报告

评测负责人：
  确认 benchmark 口径和看板结果

安全负责人：
  确认 safety pass

推理负责人：
  确认 latency / cost / serving 兼容性

业务负责人：
  确认灰度范围和业务验收 case
```

---

### 16.9 阶段八：发布或回流

如果通过：

```text
model-main-rc3
  |
  v
内部灰度
  |
  v
白名单用户
  |
  v
1% 线上流量
  |
  v
监控 SWE / Terminal / 线上反馈
  |
  v
扩大灰度
  |
  v
正式上线 model-main-202606
```

如果不通过：

```text
失败 case 回流
  |
  v
构建 regression set
  |
  v
补充 SFT / RL 数据
  |
  v
调整 reward / recipe
  |
  v
重新训练下一轮 ckpt
```

---

### 16.10 最终决策记录示例

```yaml
decision:
  model: model-main-rc3
  base: sft-main-v12
  candidate_from: swe-rl-ckpt-18000
  final_recipe: swe-rl-v4-terminal-regression-v2
  result:
    SWE: "+3.8%"
    Terminal: "-0.4%"
    General: "stable"
    Safety: "pass"
    Latency: "+10%"
  decision: "admit_to_gray_release"
  known_risks:
    - "部分长任务输出仍略长"
    - "Terminal pipeline 类任务需持续监控"
  rollback:
    previous_online_model: model-main-202605
  owner:
    - swe-model-team
    - eval-team
    - serving-team
```

---

## 17. 工程视角总结

可以用下面几句话总结整个模型合版流程。

### 17.1 ckpt 是什么

```text
ckpt 是训练过程中的模型状态快照。
它既是训练产物，也是评测对象，还是可能进入发布流程的候选制品。
```

### 17.2 candidate 是什么

```text
candidate 是从多个 ckpt 中筛选出来，值得进入更完整评测和准入流程的候选版本。
```

### 17.3 合版是什么

```text
合版不是简单合权重。
合版是在合数据、合 recipe、合能力、合评测、合风险、合发布版本。
```

### 17.4 准入是什么

```text
准入是模型发布门禁。
它判断一个 ckpt 或 RC 是否具备进入主干、灰度或正式上线的资格。
```

### 17.5 版本治理是什么

```text
版本治理保证每个模型版本可解释、可复现、可比较、可回滚、可持续演进。
```

### 17.6 最重要的认知

```text
模型合版不是“哪个 ckpt 分高就发哪个”。

它更像大型后端系统发布：
  要看收益
  要看回归
  要看成本
  要看安全
  要看稳定性
  要看线上风险
  要能灰度
  要能回滚
  要能复现
  要能解释
```

最终一句话：

> 模型合版是把多个训练方向的产物，通过统一的评测、准入和版本治理机制，收敛成一个综合收益最大、风险可控、可追踪可回滚的线上模型版本。

---

## 附录 A：常见术语速查

```text
ckpt / checkpoint:
  模型训练过程中的状态快照。

base model:
  预训练基础模型。

SFT:
  Supervised Fine-Tuning，监督微调。

RL:
  Reinforcement Learning，强化学习。

domain ckpt:
  面向某个专项能力训练出来的 ckpt。

candidate ckpt:
  候选 ckpt，准备进入完整评测和准入流程。

RC:
  Release Candidate，发布候选版本。

online model version:
  线上正式部署的模型版本。

合版:
  将多个数据、recipe、能力、评测和风险收敛成一个可发布版本。

准入:
  判断候选版本是否满足发布门禁。

消融实验:
  通过去掉或替换某些因素，分析提升或回退的来源。

榜单对齐:
  统一 benchmark 评测口径，保证分数可比较。

竞对评测:
  用同口径评测外部或内部竞品模型，判断相对竞争力。

Pass Rate:
  任务通过率，常见于 SWE / Terminal / Agent 任务评测。

trajectory:
  Agent 执行任务过程中的完整轨迹，包括 observation、action、tool call、output 等。

verifier:
  用于判断任务是否成功的验证器。

reward:
  用于 RL 训练的奖励信号。
```

---

## 附录 B：一个模型版本治理表的简单设计

```sql
model_version
-------------
id
name
status
base_ckpt
parent_ckpt
artifact_uri
created_at
owner
decision

model_training_job
------------------
id
model_version_id
recipe_version
data_version
code_commit
global_step
cluster
gpu_type
start_time
end_time

model_eval_report
-----------------
id
model_version_id
benchmark_name
benchmark_version
score
baseline_score
delta
run_config
created_at

model_admission_record
----------------------
id
model_version_id
decision
reason
risk_summary
approver
created_at

model_release
-------------
id
model_version_id
stage
traffic_percent
start_time
end_time
rollback_version
status
```

---

## 附录 C：一个简化 Mermaid 流程图

```mermaid
flowchart TD
    A[Training Job] --> B[Multiple CKPTs]
    B --> C[Auto Eval]
    C --> D[Candidate Selection]
    D --> E[Specialized Eval: SWE / Terminal]
    D --> F[General Eval]
    D --> G[Safety Eval]
    D --> H[Cost / Latency Eval]
    E --> I[Failure Analysis]
    F --> I
    G --> I
    H --> I
    I --> J[Ablation Experiments]
    J --> K[Admission Review]
    K -->|Pass| L[Release Candidate]
    K -->|Reject| M[Data / Recipe Feedback]
    M --> A
    L --> N[Gray Release]
    N --> O[Online Model Version]
    O --> P[Monitoring / Rollback / Data Feedback]
    P --> A
```
