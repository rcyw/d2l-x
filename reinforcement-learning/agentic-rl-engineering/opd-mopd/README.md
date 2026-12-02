# OPD / MOPD 与 Agentic RL 后训练

本专题聚焦 On-Policy Distillation（OPD）及其多教师扩展（MOPD），并串联 PPO/GRPO 在 SWE / Agentic RL 训练链路中的关系。

## 阅读顺序

1. [PPO / GRPO 在 SWE RL 与 Agentic RL 中的使用：从算法到工程链路](ppo-grpo-swe-agentic-rl.md): 先建立 RL 优化算法在 Agentic RL 训练闭环中的定位。
2. [OPD（On-Policy Distillation）概念入门：从直觉到 Agentic RL 使用场景](opd-conceptual-intro.md): 用无公式视角理解 OPD 的核心直觉与适用边界。
3. [OPD（On-Policy Distillation）系统化学习文档](opd-on-policy-distillation-agentic-rl.md): 从理论到工程实现系统展开 OPD 设计。
4. [MOPD、OPD 与 Teacher Logprob：循序渐进理解](mopd-opd-teacher-logprob-explained.md): 重点解释多教师路由与 teacher logprob 信号的训练含义。
5. [多教师在线蒸馏：沿一条学生回答检查评分](mopd-real-config-deep-dive.md): 用算术与翻译任务理解教师选择、概率对齐和损失归约。
