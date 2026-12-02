# Agentic RL 训练工程与治理

本目录聚焦 Agentic RL 从数据、训练到发布的工程化闭环，覆盖学习路线、数据准入、ckpt 合版治理、OPD/MOPD 蒸馏方法和训练指标解读。

## 专题导航

- [OPD / MOPD 与 Agentic RL 后训练](opd-mopd/README.md): 聚焦 On-Policy Distillation、多教师蒸馏、teacher logprob 和多教师评分示例。
- [Agent Harness 与 Benchmark 生态](harness-benchmarks/README.md): 覆盖 benchmark 基础概念、harness 架构实现、SWE 数据与 rubric、榜单对齐和生态调研。

## 数据与版本治理阅读顺序

1. [模型合版与 Agentic RL 相关概念学习路线](model-merge-agentic-rl-learning-roadmap.md): 先建立从数据到评测再到合版准入的全局认知。
2. [模型训练与合版流程中的数据合版与数据准入](model-data-merge-admission-agentic-rl.md): 细化 SFT/RL 数据治理、准入规则和回流机制。
3. [模型训练与合版流程：ckpt / 合版 / 准入 / 模型版本治理](model-ckpt-merge-admission-version-governance.md): 细化模型版本线、候选准入和发布治理流程。
4. [GRPO / Agentic RL 训练指标解读：Reward、Rollout Logprob Diff 与 Grad Norm](grpo-rl-training-metrics-guide.md): 结合训练看板理解关键指标走势与排障思路。
