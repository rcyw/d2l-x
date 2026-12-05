# CPU PyTorch Dev Container 示例

用 VS Code 打开本目录，执行 **Dev Containers: Reopen in Container**。示例使用镜像的系统 Python 和预装的 CPU 版 PyTorch。首次启动会用 pip 安装 [requirements.txt](requirements.txt) 中的分析和绘图依赖。

```bash
python torch_example.py
python visualization_example.py
python sklearn_torch_example.py
python data_analysis_example.py
```

也可以从仓库根目录执行 `dev/devcontainers/scripts/devcontainer-images.sh smoke pytorch`，验证 CPU 版 PyTorch、分析依赖和基础训练示例。

[返回 Dev Container 指南](../../README.md)
