# Scripts

本目录保存仓库级维护脚本，以及不依赖特定远端机器的本地开发脚本。特定实验环境的脚本放在对应的 `dev/<project>/scripts/` 下。

## 外部源码管理

- [同步外部源码仓库](source-sync.sh)：按照 `references/sources.yaml` clone 缺失仓库并更新已有仓库，支持 `--dry-run`；当前 checkout 与配置分支不一致时安全跳过。
- [检查外部源码仓库状态](source-status.sh)：汇总 `external/` 下各仓库的分支、commit 和工作区状态。

## SGLang 本地开发

- [初始化 macOS MLX 运行环境](sglang-mac-setup.sh)：为 `external/sglang` 准备本地依赖和运行环境。
- [启动并验证 macOS SGLang 服务](sglang-mac-run.sh)：使用 MLX 后端启动本地服务，支持 `--smoke-test`。

完整流程和适用边界见 [在 macOS 上运行 SGLang MLX](../dev/sglang/macos-mlx-runbook.md)。

## 远端 GPU 实验入口

远端脚本与具体机器环境绑定，因此维护在 `dev/`：

- [初始化 SGLang 源码环境并完成单卡 GPU 验证](../dev/sglang/scripts/README.md)，配套文档见 [在 d2l-gpu 上运行 SGLang](../dev/sglang/d2l-gpu-smoke-runbook.md)。
- [在单卡 GPU 上执行 AReaL smoke 验证](../dev/areal/scripts/README.md)，配套文档见 [在 d2l-gpu 上运行 AReaL](../dev/areal/d2l-gpu-smoke-runbook.md)。
