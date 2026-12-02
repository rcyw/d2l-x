# SGLang 开发与验证

本目录记录 SGLang 在不同运行环境中的初始化、可复现实验和排障流程。

## 运行手册

- [在 macOS 上初始化并验证 SGLang MLX 服务](macos-mlx-runbook.md)
- [在 d2l-gpu 上初始化源码环境并完成单卡 GPU 验证](d2l-gpu-smoke-runbook.md)

## d2l-gpu 自动化

- [初始化固定 release 的源码 editable 环境](scripts/sglang-source-env-setup.sh)
- [完成远端预检、启动、API 请求和服务清理](scripts/sglang-d2l-gpu-smoke.sh)
- [验证 Radix Cache 和小规模并发行为](scripts/sglang-d2l-gpu-study.py)
- [比较静态显存比例并选择安全配置](scripts/sglang-d2l-gpu-memory-matrix.py)
- [测量 streaming 延迟、吞吐和尾延迟](scripts/sglang-d2l-gpu-benchmark.py)

源码架构和实验分析见 [large-language-models/sglang](../../large-language-models/sglang/README.md)。
