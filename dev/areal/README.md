# AReaL Dev Cases

本目录用于沉淀 **AReaL 的可执行开发案例**：可复用脚本、远程执行流程、面向实际运行的排障手册。

## 内容

- [d2l-gpu 上的 AReaL Smoke Runbook](d2l-gpu-smoke-runbook.md): 单卡 8GB 的可复现 smoke 运行手册。
- `scripts/areal-d2l-gpu-smoke.sh`: 在远程机器执行 AReaL 全流程（环境准备、依赖、训练 smoke）。
- `scripts/areal-d2l-gpu-copy-run.sh`: 本地通过 `scp + ssh` 临时分发并触发远程执行。

## 与概念文档的关系

本目录偏工程落地与复现实践。  
概念、架构、算法理解文档继续放在 `reinforcement-learning/areal/`。
