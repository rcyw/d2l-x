# Harbor、Terminal-Bench 与 Agentic RL：整理笔记

> 本文档整理自本次对话，主题包括：Harbor 是什么、Terminal-Bench 是什么、它们和 Agentic RL 的关系，以及有哪些类似的开源框架值得研究。

---

## 文档索引

### 系列文档导航

- [专题总索引](../README.md)
- [Open Source Coding Agents Anatomy：面向 Agentic RL Infra 的工程拆解](open-source-coding-agents-anatomy.md)
- [OPD / MOPD 与 Agentic RL 后训练](../opd-mopd/README.md)

### 本文章节导航

- [1. 一句话结论](#1-一句话结论)
- [2. Harbor Running Terminal-Bench 页面在讲什么](#2-harbor-running-terminal-bench-页面在讲什么)
- [3. Harbor 是什么](#3-harbor-是什么)
- [4. Terminal-Bench 是什么](#4-terminal-bench-是什么)
- [5. Harbor 的核心概念](#5-harbor-的核心概念)
- [6. 它和 Agentic RL 的关系](#6-它和-agentic-rl-的关系)
- [7. 和当前 Agentic RL Infra 项目的关系](#7-和当前-agentic-rl-infra-项目的关系)
- [8. 为什么值得重点看](#8-为什么值得重点看)
- [9. 类似的开源框架](#9-类似的开源框架)
- [10. 推荐学习顺序](#10-推荐学习顺序)
- [11. 从项目视角的生态对标](#11-从项目视角的生态对标)
- [12. 最终建议](#12-最终建议)
- [13. 参考链接](#13-参考链接)
- [附：最小心智模型](#附最小心智模型)

---

## 1. 一句话结论

`https://www.harborframework.com/docs/tutorials/running-terminal-bench` 这个页面讲的是：

> 如何用 **Harbor** 运行 **Terminal-Bench 2.0**。

更具体地说：

- **Terminal-Bench** 是一个评测 AI Agent 能否在真实终端环境中完成任务的 benchmark。
- **Harbor** 是用于运行这些任务的 harness / runtime / 调度框架。
- 它和 **Agentic RL** 非常相关，因为它本质上提供了：

```text
容器化任务环境
Agent 执行入口
轨迹 / rollout 采集
测试 / verifier
reward / score 生成
batch evaluation
```

因此可以把 Harbor 理解成：

> 面向 terminal / coding / system agent 的 eval + rollout harness。

而 Terminal-Bench 则是它可以运行的一类高质量任务集。

---

## 2. Harbor Running Terminal-Bench 页面在讲什么

该页面标题是 **Running Terminal-Bench**。

页面核心信息是：

> Terminal-Bench 是用于评估 agents 在 terminal-based tasks 上表现的 benchmark。Harbor 是运行 Terminal-Bench 2.0 的官方 harness。

它给出的最小运行命令是：

```bash
harbor run -d terminal-bench/terminal-bench-2 -a oracle
```

含义是：

```text
harbor run
  -d terminal-bench/terminal-bench-2   # 使用 Terminal-Bench 2.0 数据集
  -a oracle                           # 使用 oracle agent，也就是官方参考解法
```

这个命令主要用于验证：

- Harbor 是否安装正确；
- Docker 是否正常运行；
- Terminal-Bench 任务环境是否能被正确拉起；
- benchmark 的测试流程是否能跑通。

这里的 `oracle` 不是一个真实 LLM Agent，而是官方参考答案 / 解法，用于确认任务环境本身没有问题。

页面还给了一个真实 Agent 运行示例：

```bash
export DAYTONA_API_KEY="<your-daytona-api-key>"
export ANTHROPIC_API_KEY="<your-anthropic-api-key>"

harbor run \
  -d terminal-bench/terminal-bench-2 \
  -m anthropic/claude-haiku-4-5 \
  -a claude-code \
  --env daytona \
  -n 32
```

可以理解为：

```text
用 Harbor 跑 Terminal-Bench 2.0
Agent 选择 claude-code
模型选择 anthropic/claude-haiku-4-5
环境后端选择 Daytona
并发 / 任务数量设置为 32
```

所以这个页面不是 Terminal-Bench 的理论论文，而是一个 **运行教程**。

---

## 3. Harbor 是什么

Harbor 的定位可以概括为：

> Harbor 是一个用于在容器环境中评测和优化 Agent / 模型的框架。

它要解决的问题非常接近 Agentic RL Infra 中的 rollout / environment harness：

```text
Task 定义
  ↓
创建容器 / sandbox 环境
  ↓
把 Agent 放进去执行
  ↓
记录执行过程 / trajectory
  ↓
运行 test / verifier
  ↓
得到 reward / score
  ↓
用于 eval / SFT / RL / prompt optimization
```

Harbor 不是单纯的 benchmark，也不是单纯的 Agent 框架。它更像是一个把以下几件事标准化的系统：

- 任务定义；
- 数据集管理；
- Agent 接入；
- 容器环境创建；
- trial / rollout 执行；
- 测试验证；
- 结果记录；
- 批量评测。

---

## 4. Terminal-Bench 是什么

Terminal-Bench 可以理解为：

> 面向“终端 Agent”的 SWE-Bench-like benchmark，但它不只限于改代码。

它关注的是 Agent 在真实 terminal environment 中完成复杂任务的能力，例如：

- 编译代码；
- 调试程序；
- 训练模型；
- 搭建服务；
- 修改系统配置；
- 执行 shell workflow；
- 运行测试并修复问题。

可以把它和 SWE-Bench 做一个对比：

```text
SWE-Bench:
  更偏 GitHub issue / repo patch / software engineering bugfix

Terminal-Bench:
  更偏 terminal workflow / shell / tools / system / ML / security / setup / debugging

共同点:
  都可以用于 Agent 能力评测
  都可以作为 Agentic RL 的任务来源和 reward 环境
```

Terminal-Bench 的关键价值在于：

- 每个任务有独立环境；
- 每个任务有清晰 instruction；
- 每个任务有 verifier / test；
- Agent 可以通过终端交互完成任务；
- 最终可以得到可验证的 pass / fail 或 score。

这非常适合作为 Agentic RL 中的 episode / rollout 任务。

---

## 5. Harbor 的核心概念

Harbor 的核心抽象包括：

| Harbor 概念 | 可以理解成 | 和 Agentic RL 的关系 |
|---|---|---|
| Task | 单个任务 | 一个 episode / rollout target |
| Dataset | 一组任务 | benchmark / training task set |
| Agent | 执行任务的程序 | policy / scaffold / coding agent |
| Container Environment | 容器环境 | sandbox / environment |
| Trial | Agent 对一个任务的一次尝试 | rollout / trajectory |
| Job | 一批 trial 的集合 | batch eval / batch rollout |
| Reward / Score | 测试或 verifier 的结果 | RL reward / eval metric |

其中最关键的是 **Trial**。

可以把 Trial 理解为：

```text
Trial = Agent 在某个任务环境里的一次完整尝试
      = 一条 rollout
      = 一段 trajectory
      = 最终产生 reward / score
```

从 Agentic RL 角度看，这个抽象非常自然。

---

## 6. 它和 Agentic RL 的关系

Harbor / Terminal-Bench 和 Agentic RL 强相关，但它们不是完整的 RL training framework。

更准确地说：

```text
Harbor / Terminal-Bench
  负责：environment + rollout + reward harness

RL training framework
  负责：policy optimization / learner / gradient update / model serving
```

也就是说，Harbor 更像是 RL 系统中的环境和数据采集层：

```text
LLM / Agent Policy
        ↓
Harbor 调用 Agent
        ↓
Sandbox / Container
        ↓
Terminal-Bench Task
        ↓
Agent 执行命令、改文件、运行测试
        ↓
Harbor 收集 trajectory
        ↓
Verifier / Test Script 产生 reward
        ↓
数据可用于 Eval / SFT / RL
```

它覆盖了 Agentic RL 中非常关键的一段链路：

```text
任务生成 / 任务加载
环境初始化
Agent 交互
工具调用
状态变化
轨迹记录
测试验证
reward 生成
```

但它通常不负责：

- PPO / GRPO / DAPO / RLOO 等 RL 算法；
- learner 训练循环；
- 参数更新；
- 大规模模型 serving；
- replay buffer / advantage estimation 等训练细节。

因此，Harbor 可以被看作 Agentic RL 的 **rollout infrastructure**，而不是完整的 RL trainer。

---

## 7. 和当前 Agentic RL Infra 项目的关系

结合当前项目背景：

> 你有一个面向 Agent 的底层 Infra，可以快速创建 Sandbox，可以通过 Tunnel 代理 LLM 轨迹，适合 RL 场景的轨迹采集。

那么 Harbor 对你的意义不是“完全陌生的东西”，而是一个非常值得参考的上层框架。

可以这样对应：

```text
你的 Infra:
  - 创建 sandbox
  - 控制 sandbox
  - tunnel LLM / Agent 轨迹
  - 支持 Claude Code / Codex / Gemini CLI 等 Agent 运行
  - 支持 SWE 任务执行
  - 支持轨迹采集

Harbor:
  - 定义 task format
  - 定义 dataset format
  - 定义 agent interface
  - 定义 environment interface
  - 定义 trial / job
  - 对接 Terminal-Bench / SWE-Bench / agent benchmark
  - 支持云 sandbox provider
```

进一步映射：

| 你的系统能力 | Harbor 中的近似概念 |
|---|---|
| Sandbox Infra | Environment Backend / Cloud Sandbox Provider |
| Tunnel 轨迹代理 | Agent execution logging / trajectory collection |
| Agent 框架镜像 | Installed Agent / External Agent |
| SWE / RL 任务集合 | Dataset / Task |
| verifier / test result | Reward / Score |
| 多任务并发运行 | Job / Batch Evaluation |
| 单次 Agent 执行 | Trial / Rollout |

所以，你可以把 Harbor 当作一个上层参考设计：

> Harbor 抽象了“如何标准化运行 Agent 任务”；你的平台则可以提供更底层、更可控、更适合私有化和大规模 RL 的 sandbox + tunnel + rollout infra。

---

## 8. 为什么值得重点看

Harbor / Terminal-Bench 值得重点看，主要因为它们站在几个关键交叉点上。

### 8.1 Agent Benchmark

Terminal-Bench 是终端 Agent 评测的重要 benchmark。它关注真实终端环境下的复杂任务，而不仅仅是代码 patch。

适合评测：

- shell 能力；
- 文件系统操作；
- 编译和测试；
- package 安装；
- 服务启动；
- 多步骤调试；
- 系统级任务完成能力。

### 8.2 Agent Sandbox

Harbor 的任务运行在 container environment 中，也支持不同环境后端。

这和 Agentic RL Infra 里的 sandbox 层高度重合：

```text
隔离执行
环境复现
资源控制
文件系统状态
网络控制
任务初始化
测试执行
```

### 8.3 Agent 接入

Harbor 可以接入不同类型的 Agent，例如：

- Claude Code；
- Codex CLI；
- Gemini CLI；
- OpenHands；
- Mini-SWE-Agent；
- 其他自定义 agent。

这对于评测不同 Agent scaffold、不同模型、不同 prompting 策略非常有价值。

### 8.4 RL / SFT 数据生成

Harbor 的 trial / rollout / reward 结构非常适合生成：

- eval traces；
- SFT traces；
- preference data；
- RL rollout data；
- prompt optimization data；
- failure analysis logs。

也就是说，它不只是排行榜工具，还可以成为训练数据生产管线的一部分。

---

## 9. 类似的开源框架

“类似 Harbor”的项目不是一个单一类别。Harbor 同时涉及：

```text
Benchmark / Dataset
Agent Harness
Sandbox Environment
Trajectory / Trial / Reward
Batch Evaluation
面向 RL 的 rollout 数据生成
```

因此可以分成四类来看。

---

### 9.1 Benchmark / Eval Harness

这一类最接近 Harbor 的 benchmark / harness 属性。

| 项目 | 适合看什么 | 和 Harbor 的关系 |
|---|---|---|
| SWE-bench | 真实 GitHub issue 修复评测、Docker 可复现环境、unit test verifier | 更偏软件工程 issue 修复 benchmark |
| Terminal-Bench | 终端任务评测、shell / tool / system workflow | Harbor 是 Terminal-Bench 2.0 的官方 harness 之一 |
| OpenHands Benchmarks | OpenHands Agent 的评测流水线 | 更偏 OpenHands 生态内部 eval harness |
| HAL Harness | 多 benchmark、多 agent 的统一评测 harness | 和 Harbor 很像，目标也是标准化 agent eval |

#### SWE-bench

SWE-bench 关注真实 GitHub issue 修复。

典型流程是：

```text
给定 repo + issue
Agent 修改代码
生成 patch
运行测试
判断 issue 是否被修复
```

它适合作为 coding agent 的核心 benchmark。

#### Terminal-Bench

Terminal-Bench 更偏 terminal workflow，不局限于 GitHub issue。

典型任务可能涉及：

```text
查看文件
执行 shell 命令
安装依赖
调试失败
修改配置
运行服务
通过测试
```

#### HAL Harness

HAL Harness 的目标是统一多个 benchmark 和多个 agent 的可复现评测。

它适合参考：

- benchmark abstraction；
- agent abstraction；
- CLI design；
- evaluation reproducibility。

---

### 9.2 Coding Agent / SWE Agent 框架

这一类不是 Harbor 的直接替代品，而是 Harbor 可以调用的 **Agent Scaffold**。

| 项目 | 适合看什么 | 价值 |
|---|---|---|
| mini-SWE-agent | 极简 coding agent scaffold | 很适合学习“最小 Agent 如何跑 SWE 任务” |
| SWE-agent | 更完整的 GitHub issue 修复 agent | 适合学习工具接口、prompt、repo 操作、patch 生成 |
| OpenHands | 更完整的软件工程 agent 平台 | 适合学习 agent runtime、workspace、工具调用、任务执行 |
| Terminus 2 | Terminal-Bench 里的 neutral terminal scaffold | 适合理解“纯 terminal tool agent” |

可以这样理解：

```text
Harbor / SWE-bench / Terminal-Bench
  负责：任务、环境、运行、评分

mini-SWE-agent / SWE-agent / OpenHands
  负责：Agent 如何思考、调用命令、修改代码、提交答案
```

#### mini-SWE-agent

适合学习最小 coding agent 的组成：

- prompt；
- shell 工具；
- 文件编辑；
- patch 生成；
- 测试反馈循环；
- SWE-bench 适配。

#### SWE-agent

比 mini-SWE-agent 更完整，适合研究：

- agent loop；
- issue 注入；
- repo checkout；
- command action space；
- patch submission；
- failure recovery。

#### OpenHands

OpenHands 更像产品级软件工程 Agent 平台，适合参考：

- workspace 管理；
- 终端交互；
- 文件编辑；
- browser / shell / repo 等多工具集成；
- agent session 管理；
- 前端 + 后端 runtime 架构。

---

### 9.3 Sandbox / Agent Runtime Infra

这一类和你的底层 infra 最接近。

重点问题是：

```text
如何安全、快速、可编程地创建 sandbox？
如何让 Agent 在里面运行代码？
如何隔离 filesystem / network / credentials？
如何支持长会话、多租户、状态保存？
如何采集轨迹并回放？
```

| 项目 | 适合看什么 | 和你项目的关系 |
|---|---|---|
| Daytona | AI code execution sandbox、workspace runtime | Harbor 教程里也用 Daytona 作为环境后端 |
| E2B | AI agent sandbox / code interpreter / runtime | 常见的 agent sandbox provider |
| Kubernetes Agent Sandbox | Kubernetes 上的 Agent runtime CRD | 很适合 K8s / infra 背景 |
| OpenSandbox | 通用 AI sandbox API，支持 Docker / Kubernetes runtime | 和 sandbox infra 很接近 |
| Sandbox0 | isolated / resumable sandbox | 适合参考 session / resumable design |
| AgentScope Runtime | agent app runtime、secure tool sandbox、A2A / MCP / observability | 更偏生产化 Agent Runtime |

#### Daytona

适合参考：

- hosted sandbox；
- workspace runtime；
- resource isolation；
- 开发者友好的 API；
- Agent 代码执行环境。

#### E2B

适合参考：

- AI code interpreter；
- sandbox lifecycle；
- session API；
- 文件上传下载；
- command execution；
- agent runtime integration。

#### Kubernetes Agent Sandbox

适合 K8s-native infra 方向。

可以重点看：

- Sandbox CRD；
- controller reconciliation；
- stateful singleton workload；
- runtime abstraction；
- Kubernetes 原生资源管理。

#### OpenSandbox

适合参考统一 sandbox API 的设计：

- Docker backend；
- Kubernetes backend；
- 多语言 SDK；
- Coding Agents；
- GUI Agents；
- Agent Evaluation；
- RL Training。

#### Sandbox0

适合参考：

- isolated sandbox；
- resumable session；
- agent workspace persistence；
- long-running execution。

#### AgentScope Runtime

更偏生产级 Agent Runtime，可以关注：

- secure tool sandboxing；
- Agent-as-a-Service；
- MCP / A2A；
- observability；
- deployment abstraction。

---

### 9.4 Agentic RL / Rollout / Training 框架

这一类更接近 Agentic RL。

| 项目 | 适合看什么 | 重点 |
|---|---|---|
| Eval Protocol | existing agents 的 RL fine-tuning / evaluation protocol | 强调跨语言、跨容器、跨框架 |
| Agent Lightning | agent RL / optimization framework | 强调低侵入式地让现有 agent 学习 |
| ARES | coding agent online RL infra | 强调在线 RL、coding agents |
| ProRL Agent | rollout-as-a-service | 强调把 rollout lifecycle 从 trainer 解耦 |
| OpenClaw-RL | 大规模 environment parallelization / async RL | 更泛化的 agent RL 框架 |

这一层和 Harbor 的关系是：

```text
Harbor:
  更偏 eval / rollout / reward harness

Agent Lightning / Eval Protocol / ARES / ProRL:
  更偏 RL training loop / rollout service / agent optimization
```

#### Eval Protocol

适合研究：

- 如何对 existing agents 做 RL fine-tuning；
- 如何标准化 evaluation protocol；
- 如何跨语言、跨容器、跨框架；
- 如何把 reward 和 rollout 连接到训练。

#### Agent Lightning

适合研究：

- 如何低侵入式改造现有 Agent；
- 如何从 Agent experience 中学习；
- 如何把已有 agent framework 接入 RL；
- 如何做 credit assignment / trajectory optimization。

#### ARES

适合研究 coding agent online RL：

- online rollout；
- coding task environment；
- agent 失败反馈；
- reward-driven improvement；
- infra 和 learner 的连接。

#### ProRL Agent

核心思想是 **rollout-as-a-service**。

值得参考的是：

```text
把 rollout lifecycle 从 trainer 里解耦
通过统一 HTTP interface 暴露 rollout 服务
支持不同 agent / environment / trainer 组合
```

#### OpenClaw-RL

适合参考：

- fully asynchronous RL；
- 大规模环境并行；
- 多环境 worker；
- agentic task rollout；
- trainer 和 environment 的解耦。

---

## 10. 推荐学习顺序

建议按以下顺序学习。

### 10.1 先跑通 Harbor + Terminal-Bench

```bash
harbor run -d terminal-bench/terminal-bench-2 -a oracle
```

目标：

- 理解 Harbor 如何启动任务；
- 理解 Terminal-Bench 的任务结构；
- 理解 oracle solution 如何验证环境；
- 理解 test / verifier 如何产生结果。

---

### 10.2 再跑一个真实 Agent

例如：

```bash
harbor run \
  -d terminal-bench/terminal-bench-2 \
  -m anthropic/claude-haiku-4-5 \
  -a claude-code \
  --env daytona \
  -n 32
```

目标：

- 理解 Agent 如何接入；
- 理解模型 API key 如何配置；
- 理解 environment backend 如何选择；
- 理解 batch job 如何运行。

---

### 10.3 看 Harbor Core Concepts

重点看：

```text
Task
Dataset
Agent
Environment
Trial
Job
Reward
```

目标是建立 Harbor 的核心抽象模型。

---

### 10.4 看 Agent 接入方式

重点区分：

```text
External Agent
Installed Agent
```

并理解：

- Agent 是如何被启动的；
- Agent 如何拿到任务 instruction；
- Agent 如何访问 sandbox；
- Agent 的输出如何被记录；
- Agent 的轨迹如何保存。

---

### 10.5 看 Terminal-Bench Task Format

重点看一个 task 目录中通常包含什么：

```text
instruction
Dockerfile / environment definition
test script
metadata
oracle solution
```

目标是理解：

- 如何定义一个可复现任务；
- 如何初始化任务环境；
- 如何验证任务完成；
- 如何把任务转成 RL episode。

---

### 10.6 对照自己的平台设计

重点对照：

```text
你的 sandbox 如何对应 Harbor environment？
你的 tunnel 轨迹如何对应 Harbor trial logs？
你的 verifier 如何对应 reward？
你的任务格式如何对应 Task / Dataset？
你的并发执行如何对应 Job？
```

---

## 11. 从项目视角的生态对标

可以把整个生态拆成几层。

```text
Benchmark 层:
  Terminal-Bench / SWE-bench / OpenHands Index / HAL

Agent 层:
  Claude Code / Codex CLI / Gemini CLI / mini-SWE-agent / SWE-agent / OpenHands

Harness 层:
  Harbor / SWE-bench harness / HAL Harness / OpenHands Benchmarks

Sandbox 层:
  Daytona / E2B / OpenSandbox / Kubernetes Agent Sandbox / Sandbox0

RL 层:
  Eval Protocol / Agent Lightning / ARES / ProRL Agent

Observability 层:
  Langfuse / Weave / MLflow / Phoenix / OpenTelemetry
```

你的平台可以定位成：

```text
底层 Agent Sandbox + Tunnel + Trajectory Infra
```

向上可以接：

```text
Harbor
Terminal-Bench
SWE-bench
mini-SWE-agent
Claude Code
Codex CLI
Eval Protocol
Agent Lightning
```

---

## 12. 最终建议

如果目标是做 **Agentic RL Infra**，建议优先研究以下项目：

```text
Harbor
Terminal-Bench
SWE-bench + mini-SWE-agent
OpenHands
OpenSandbox
Kubernetes Agent Sandbox
Eval Protocol
Agent Lightning
ARES / ProRL Agent
```

推荐主线是：

```text
SWE-bench / Terminal-Bench
        ↓
Harbor / HAL Harness
        ↓
mini-SWE-agent / OpenHands
        ↓
OpenSandbox / Kubernetes Agent Sandbox
        ↓
Eval Protocol / Agent Lightning / ProRL
```

这条线基本覆盖：

```text
任务定义 → Sandbox 创建 → Agent 执行 → 轨迹采集 → Reward → RL / Eval
```

### 12.1 对 Harbor 的定位

Harbor 最值得参考的不是某个命令，而是它的抽象：

```text
Task
Dataset
Agent
Environment
Trial
Job
Reward
Trajectory
```

### 12.2 对你自己平台的定位

你的平台可以往这个方向定位：

> 更底层、更可控、更适合私有化和大规模 RL 轨迹采集的 sandbox + tunnel + rollout infra。

也就是说：

```text
Harbor 更像上层 eval / rollout harness
你的系统更像底层 sandbox / trajectory / runtime infra
```

如果未来继续扩展，可以考虑：

- 对接 Harbor environment backend；
- 支持 Terminal-Bench / SWE-bench task format；
- 提供统一 rollout API；
- 标准化 trajectory schema；
- 提供 verifier / reward 插件机制；
- 支持多 Agent scaffold；
- 支持 RL trainer 通过 HTTP / RPC 获取 rollout；
- 支持 sandbox snapshot / restore；
- 支持大规模并发 trial。

---

## 13. 参考链接

> 以下链接来自本次对话中提到的项目和页面，便于后续继续阅读。

### Harbor / Terminal-Bench

- Harbor Running Terminal-Bench Tutorial: <https://www.harborframework.com/docs/tutorials/running-terminal-bench>
- Harbor Docs: <https://www.harborframework.com/docs>
- Harbor Core Concepts: <https://www.harborframework.com/docs/core-concepts>
- Harbor Agents: <https://www.harborframework.com/docs/agents>
- Terminal-Bench GitHub: <https://github.com/harbor-framework/terminal-bench>
- Terminal-Bench 2.0 Paper: <https://arxiv.org/abs/2601.11868>

### Benchmark / Eval Harness

- SWE-bench: <https://github.com/swe-bench/SWE-bench>
- OpenHands Benchmarks: <https://github.com/OpenHands/benchmarks>
- HAL Harness: <https://github.com/princeton-pli/hal-harness>

### Coding Agent / SWE Agent

- mini-SWE-agent: <https://github.com/SWE-agent/mini-swe-agent>
- SWE-agent: <https://github.com/swe-agent/swe-agent>
- OpenHands: <https://github.com/OpenHands/OpenHands>

### Sandbox / Runtime Infra

- Daytona: <https://github.com/daytonaio/daytona>
- E2B: <https://github.com/e2b-dev/E2B>
- Kubernetes Agent Sandbox: <https://github.com/kubernetes-sigs/agent-sandbox>
- OpenSandbox: <https://github.com/alibaba/OpenSandbox>
- Sandbox0: <https://github.com/sandbox0-ai/sandbox0>
- AgentScope Runtime: <https://github.com/agentscope-ai/agentscope-runtime>

### Agentic RL / Rollout / Training

- Eval Protocol: <https://github.com/eval-protocol>
- Agent Lightning: <https://github.com/microsoft/agent-lightning>
- ARES: <https://withmartian.com/post/ares-open-source-infrastructure-for-online-rl-on-coding-agents>
- ProRL Agent Paper: <https://arxiv.org/html/2603.18815v1>
- OpenClaw-RL: <https://github.com/Gen-Verse/OpenClaw-RL>

---

## 附：最小心智模型

最后可以用一个最小心智模型总结：

```text
Benchmark / Dataset
  定义任务是什么

Sandbox / Environment
  定义任务在哪里运行

Agent / Policy
  定义谁来完成任务

Harness / Runtime
  定义如何调度和记录执行

Verifier / Test
  定义如何判断成功

Reward / Score
  定义如何反馈给评测或训练

Trajectory / Rollout
  定义如何把过程保存下来用于分析、SFT 或 RL
```

Harbor / Terminal-Bench 正好覆盖其中很大一部分，因此它们和 Agentic RL 的关系非常紧密。
