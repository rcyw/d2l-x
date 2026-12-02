# SGLang

本目录用于沉淀 SGLang 的源码阅读、架构理解和实验记录。

## 外部源码

本地源码位于 `external/sglang`，该目录被 `.gitignore` 忽略，不会提交到 d2l-x。

远端 GPU 学习基线固定为 `v0.5.10.post1`，使用 `external/sglang/.venv` editable 运行。`main` 只用于上游对照和独立升级实验；详细版本策略见 [GPU Runbook](../../dev/sglang/d2l-gpu-smoke-runbook.md)。

## 学习笔记

- [SGLang 架构深度剖析：运行时、调度与缓存机制](architecture-deep-dive.md)
- [SGLang 单卡 GPU Serving 实验与源码学习笔记](d2l-gpu-serving-study.md)
- [SGLang 与 AReaL 协同入门：从 rollout 到 RL 后训练闭环](../../reinforcement-learning/areal/sglang-and-areal-intro-notes.md)

## 运行手册

- [在 macOS 上初始化并验证 SGLang MLX 服务](../../dev/sglang/macos-mlx-runbook.md)
- [在 d2l-gpu 上初始化源码环境并完成单卡 GPU 验证](../../dev/sglang/d2l-gpu-smoke-runbook.md)
