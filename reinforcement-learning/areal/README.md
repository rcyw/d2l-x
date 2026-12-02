# AReaL

本目录用于沉淀 AReaL 的设计、架构原理、源码锚点和实验记录。

这组文档不只是在阅读 AReaL 源码，也是在借 AReaL 学习一个 Agentic RL 框架应该如何设计：如何把 agent harness、rollout、trajectory 采集、reward、logprob、advantage、policy update、分布式训练、权重同步和资源调度组织成一个可运行的系统。

## 推荐阅读路径

1. [SGLang 与 AReaL 入门笔记](sglang-and-areal-intro-notes.md)：先串起推理服务、RL 后训练、SWE Agent 与 rollout 的关系。
2. [AReaL 设计与架构原理总览](architecture-overview.md)：建立完整系统地图。
3. [Agent Workflow 与 Interaction 采集设计解析](agent-workflow-and-interaction.md) + [Trajectory 数据模型与 Batch 字段设计解析](trajectory-data-model.md)：理解交互闭环与数据契约。
4. [PPOTrainer 训练编排设计解析](ppo-trainer.md) + [Rollout Engine 轨迹生产架构解析](rollout-engine.md) + [Actor Engine 策略训练引擎设计解析](actor-engine.md)：理解训练主链路。
5. [Reward、KL 与 Advantage 训练信号设计解析](reward-and-advantage.md) + [Logprob 训练信号设计解析](logprobs-rl-training.md)：理解优化目标与信号细节。
6. [Scheduler 控制面与资源调度设计解析](scheduler.md)：补齐控制面与资源管理。
7. [SGLang + AReaL 训练吞吐低与 Router Replay / R3 配置问题详解](router-replay-r3-sglang-areal.md) + [SGLang 与 AReaL：跟踪一条 MoE 策略训练轨迹](sglang-areal-moe-agent-rl-config-analysis.md)：落到生产性能与配置排障。

## 外部源码

本地源码位于 `external/areal`，该目录被 `.gitignore` 忽略，不会提交到 d2l-x。

## 文档分组

### 入门与全局架构

- [SGLang 与 AReaL 入门笔记](sglang-and-areal-intro-notes.md)：面向新手串联推理服务、RL 后训练、SWE Agent 与 rollout 的关系。
- [AReaL 设计与架构原理总览](architecture-overview.md)。

### Agent 交互与轨迹数据

- [Agent Workflow 与 Interaction 采集设计解析](agent-workflow-and-interaction.md)。
- [Trajectory 数据模型与 Batch 字段设计解析](trajectory-data-model.md)。

### 训练编排与核心引擎

- [PPOTrainer 训练编排设计解析](ppo-trainer.md)
- [Rollout Engine 轨迹生产架构解析](rollout-engine.md)
- [Actor Engine 策略训练引擎设计解析](actor-engine.md)
- [Scheduler 控制面与资源调度设计解析](scheduler.md)

### 训练信号与优化目标

- [Reward、KL 与 Advantage 训练信号设计解析](reward-and-advantage.md)
- [Logprob 训练信号设计解析](logprobs-rl-training.md)

### 生产配置与性能排障

- [SGLang + AReaL 训练吞吐低与 Router Replay / R3 配置问题详解](router-replay-r3-sglang-areal.md)：从 MoE router replay 机制出发，定位吞吐瓶颈与优化路径。
- [SGLang 与 AReaL：跟踪一条 MoE 策略训练轨迹](sglang-areal-moe-agent-rl-config-analysis.md)：从教学轨迹理解采样、专家路由与阶段计时。

> AReaL 的可执行脚本与 d2l-gpu smoke 运行手册统一维护在 [dev/areal](../../dev/areal/README.md)，本目录聚焦概念与原理文档。
