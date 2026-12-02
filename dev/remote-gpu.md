# 远程 GPU 实验机

目标：记录 d2l-x 中可复用的远程 CUDA 实验环境，方便后续做 SGLang 推理、LoRA/QLoRA 微调和 AReaL 组件验证。

## 1. 机器定位

示例使用 Windows 与 WSL2 Ubuntu 提供 Linux 开发环境。仓库和对话中优先使用语义化别名：

```shell
ssh d2l-gpu
```

后续文档、脚本和对话都统一使用 `d2l-gpu` 作为这台远程 GPU 实验机的入口。

实际 HostName、端口和凭据保存在用户本机 `~/.ssh/config`，不写入仓库文档。

## 2. 已验证环境

```text
OS: Windows + WSL2 Ubuntu
Python: 3.10.12
GPU: NVIDIA GeForce RTX 4060 Ti
VRAM: 8188 MiB
NVIDIA driver: 591.86
CUDA Toolkit: 12.9.86 (`/usr/local/cuda`)
Ninja: 1.10.1
```

CUDA 可见性检查：

```shell
ssh d2l-gpu 'nvidia-smi'
```

CUDA 编译工具检查：

```shell
ssh d2l-gpu '/usr/local/cuda/bin/nvcc --version && ninja --version'
```

### 系统工具链安装与 shell 配置

本机采用 WSL Toolkit-only 安装，不在 WSL 内安装 Linux NVIDIA driver，也不安装 `cuda`、`cuda-12-x` 或 `cuda-drivers` 元包。参考 [NVIDIA CUDA on WSL User Guide](https://docs.nvidia.com/cuda/archive/12.9.1/wsl-user-guide/index.html) 和 [CUDA Installation Guide for Linux](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-installation-guide-linux/index.html)。

机器初始化时使用的安装命令：

```shell
ssh d2l-gpu

curl -fsSL \
  https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb \
  -o /tmp/cuda-keyring_1.1-1_all.deb

sudo dpkg -i /tmp/cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-9
/usr/local/cuda-12.9/bin/nvcc --version

sudo apt-get install -y ninja-build
ninja --version
```

没有修改 sudoers，也没有取消 sudo 密码验证。

远端 `~/.zshenv` 已配置 `CUDA_HOME=/usr/local/cuda`，并以幂等方式把 `/usr/local/cuda/bin` 加入 `PATH`，用于交互和非交互 zsh。修改前备份为 `~/.zshenv.before-cuda-path`，回滚命令：

```shell
ssh d2l-gpu 'cp ~/.zshenv.before-cuda-path ~/.zshenv'
```

全局环境没有添加 CUDA `lib64`；需要动态库路径的实验应只为自己的进程设置 `LD_LIBRARY_PATH`。

如果远程 shell 找不到 `nvidia-smi`，优先检查 WSL NVIDIA 工具路径：

```shell
ssh d2l-gpu '/usr/lib/wsl/lib/nvidia-smi'
```

当前远程用户的 `~/.zshenv` 已配置 `/usr/lib/wsl/lib` 到 `PATH`，用于 SSH 非交互命令和交互 zsh。

## 3. 代理使用

这台 WSL 环境中 7890 代理端口已验证可用：

```text
127.0.0.1:7890
localhost:7890
```

默认不把代理写入全局环境变量。需要下载模型、访问 Hugging Face、GitHub 或安装依赖时，显式使用：

```shell
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
```

单次命令也可以直接指定：

```shell
curl --proxy http://127.0.0.1:7890 https://huggingface.co
```

代理验证命令：

```shell
ssh d2l-gpu 'curl -I --max-time 10 --proxy http://127.0.0.1:7890 https://huggingface.co | head'
```

## 4. 适合的实验范围

这台机器适合：

- 小模型 CUDA 验证和 PyTorch 训练练习。
- SGLang 小模型推理服务。
- LoRA / QLoRA 学习实验。
- AReaL 组件级 smoke 和低显存集成排障。

因为显存约 8GB，不适合从零训练大模型、大规模 RL 后训练，或让训练 actor、optimizer state 和 rollout engine 等组件同卡常驻的完整闭环。

## 5. 后续使用约定

当 d2l-x 中的任务需要 GPU、CUDA、SGLang、LoRA/QLoRA 或 AReaL 实验时：

1. 优先阅读本文确认远程环境约定。
2. 使用 `ssh d2l-gpu` 连接。
3. 先运行 `nvidia-smi` 确认 GPU 可见。
4. 需要外网下载时，显式启用 7890 代理。
5. 不把大模型权重、训练日志、缓存或实验输出提交到仓库。
