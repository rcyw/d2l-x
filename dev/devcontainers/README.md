# Dev Container 开发环境

仓库根目录的 [`.devcontainer/`](../../.devcontainer/devcontainer.json) 是 D2L-x 的 VS Code 入口。本目录维护[共享 Dockerfile](Dockerfile)、[容器脚本](scripts/devcontainer-images.sh)和可独立打开的示例。共享 Dockerfile 提供 `python` 和 `pytorch` 两个构建目标。

## 在容器里打开 D2L-x

1. 启动 Docker，用装有 Dev Containers 扩展的 VS Code 打开仓库根目录。
2. 运行 **Dev Containers: Reopen in Container**，等待首次初始化完成。
3. 在终端运行 `uv run --locked python -c "import torch; print(torch.__version__)"`，或在 Notebook 中选择 `/home/vscode/.venv-d2l-x/bin/python`。

根入口在容器内按仓库的 `uv.lock` 安装依赖，并为 Notebook 安装 `ipykernel`。项目依赖沿用仓库锁文件登记的索引，单独安装 `ipykernel` 时使用阿里云 PyPI 镜像。虚拟环境位于容器用户的主目录，可以同时在宿主机保留自己的 `.venv`。当前锁文件里的 Linux PyTorch 会下载 CUDA 运行库，即使只在 CPU 上运行。

## 构建和验证镜像

在仓库根目录运行以下命令。脚本也可以从其他目录通过绝对路径调用。

```bash
dev/devcontainers/scripts/devcontainer-images.sh build python
dev/devcontainers/scripts/devcontainer-images.sh smoke pytorch
dev/devcontainers/scripts/devcontainer-images.sh shell python
```

三个命令均接受 `python` 或 `pytorch`，支持通过 `--tag` 指定镜像标签，通过 `--variant` 指定基础 Python 镜像版本。`smoke` 会构建镜像，在一次性容器中安装示例依赖并运行检查。`shell` 会启动一个临时 Bash 会话。首次构建和安装依赖需要联网。

- [Python 示例](examples/python/README.md)使用 Python 和 uv。
- [PyTorch 示例](examples/pytorch/README.md)使用预装的 CPU 版 PyTorch、TorchVision 和 TorchAudio。

共享镜像保留阿里云 Debian 和 PyPI 镜像配置。Python 示例默认在 `.venv` 中用 uv 安装依赖。PyTorch 示例默认通过系统 Python 和 pip 安装补充依赖，复用镜像中预装的 CPU 版 PyTorch。可在示例的 `devcontainer.json` 中通过 `containerEnv` 覆盖 `USE_VENV` 和 `USE_UV`。

也可以用 [Dev Container CLI](https://github.com/devcontainers/cli) 验证仓库根入口：

```bash
devcontainer up --workspace-folder .
devcontainer exec --workspace-folder . python -c 'import ipykernel, torch; print(torch.ones(2))'
```
