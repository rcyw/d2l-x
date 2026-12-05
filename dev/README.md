# Dev Context

本目录用于沉淀 d2l-x 学习与实验过程中需要复用的开发环境、运行手册和自动化入口。

## 共享环境

- [在 Dev Container 中运行 Python 和 PyTorch](devcontainers/README.md)，包含 D2L-x 容器入口、可复用镜像和示例。
- [连接和维护远程 GPU 实验机](remote-gpu.md)：记录 Windows + WSL2 机器的 SSH、GPU、CUDA、代理和资源边界。

## 项目运行流程

- [初始化并验证 SGLang 开发环境](sglang/README.md)：包含 macOS MLX 本地流程，以及 d2l-gpu 单卡 serving、源码环境和排障入口。
- [在 d2l-gpu 上执行 AReaL 学习实验](areal/README.md)：包含可执行脚本和单卡 smoke Runbook。
