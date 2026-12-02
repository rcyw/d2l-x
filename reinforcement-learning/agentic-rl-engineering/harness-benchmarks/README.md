# Agent Harness 与 Benchmark 生态

本专题聚焦 Agentic RL 的运行与评测基础设施，包括 coding agent 架构拆解、benchmark harness 与终端任务评测生态。

## 阅读路径

### 基础概念与任务抽象

1. [Agent Benchmark / Agentic RL Infra 基础概念学习笔记](agent-benchmark-agentic-rl-infra-notes.md): 建立 benchmark、task、trajectory、verifier、reward 等核心术语和系统心智模型。
2. [Agent Benchmark / Agentic RL Infra 学习笔记：Benchmark Task Anatomy + Eval Harness 实现](benchmark-task-anatomy-eval-harness.md): 下钻 task 文件结构、eval harness 职责边界和最小可行 runner 设计。
3. [SWE-bench 数据集与 Agent Harness / Eval Harness 学习笔记](swe-bench-dataset-agent-harness-notes.md): 聚焦 SWE-bench 家族、字段语义、执行链路和多语言 harness 抽象。

### Harness 设计与工程实现

1. [Agent Harness、Sandbox 与 Agentic RL 训练闭环学习笔记](agent-harness-to-agentic-rl-training-notes.md): 从 Agent Harness 出发串起 sandbox rollout、trajectory、reward 与 RL 训练闭环。
2. [Agent Harness 架构模式：从 Agent Loop 到可验证评测闭环](agent-harness-architecture-patterns.md): 聚焦逻辑架构、二阶段闭环与数据契约设计。
3. [Agent Harness 基础设施模式：沙箱编排、模型路由与 Agent 适配](agent-harness-infrastructure-patterns.md): 聚焦远程沙箱编排、Agent 适配、模型代理和服务化接口。
4. [本地搭建 Agentic RL Infra 开发环境：Mac 本地跑全链路与 GPU 租用策略](local-agentic-rl-dev-environment.md): 明确本地可验证边界、云 GPU 使用时机与演进路线。

### SWE 训练数据与评测闭环

1. [SWE User-defined 数据准出规范](swe-user-defined-data-qualification-standard.md): 定义 SWE user-defined 样本进入 RL 训练前的数据准出和消费质检口径。
2. [SWE User-defined 种子与 Harness 最佳实践](swe-user-defined-seed-and-harness-practice.md): 对应 seed 镜像、patch 导出/应用、eval_script 闭环的工程实践。
3. [Rubric 在 SWE RL 中的作用：从概念到源码与数据流分析](swe-rl-rubric-reward-analysis.md): 解释 rubric 与 verifier/reward/数据准入的关系及落地方式。
4. [Agent Harness 工程中的 SWE-bench 评测对齐与 Sandbox 等价性验证](swe-bench-parity-sandbox-equivalence.md): 给出 harness parity、sandbox 等价性和校准方法。

### 生态调研与榜单对齐

1. [SWE-bench 数据集、评测分数与 Leaderboard 查询指南](swe-bench-leaderboard-guide.md): 梳理 SWE-bench 家族、分数口径与官方榜单查询路径。
2. [Agent RL 默认能力与前沿模型 Release Benchmark 调研](agent-rl-benchmark-release-research.md): 汇总主流模型 release benchmark，并映射为可落地的 agent benchmark registry。
3. [Open Source Coding Agents Anatomy：面向 Agentic RL Infra 的工程拆解](open-source-coding-agents-anatomy.md): 对比 OpenHands、SWE-agent、Claude Code、Codex CLI 等系统形态。
4. [Harbor、Terminal-Bench 与 Agentic RL：整理笔记](harbor-terminal-bench-agentic-rl-notes.md): 聚焦 Harbor / Terminal-Bench 的运行方式、角色边界与对标价值。
