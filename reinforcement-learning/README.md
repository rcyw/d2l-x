# 强化学习

本目录用于沉淀 RL、RLHF、RLAIF、GRPO、RLOO 以及大模型训练系统相关学习笔记。

## 专题

- [Policy Optimization](policy-optimization/ppo-math.md): PPO/GRPO 等策略优化方法的数学基础。
  - [PPO 算法详解](policy-optimization/ppo.md): 近端策略优化从基础到 Clip 机制的完整讲解。
  - [Actor-Critic 算法详解](policy-optimization/a2c.md): A2C 框架、双重架构设计与训练流程。
  - [Actor-Critic 数学基础](policy-optimization/a2c-math.md): A2C 的策略梯度推导与优势函数估计。
- [AReaL](areal/README.md): 面向大模型强化学习训练的系统与算法实现。
- [Agentic RL 训练工程与治理](agentic-rl-engineering/README.md): 覆盖数据合版与准入、ckpt 治理、OPD/MOPD 蒸馏、PPO/GRPO 指标，以及 Harness/Benchmark 生态。
- [verl](verl/README.md): RLHF/RL 训练框架与分布式 rollout/training 工作流。
