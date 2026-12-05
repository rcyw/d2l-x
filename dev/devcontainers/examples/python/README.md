# Python Dev Container 示例

用 VS Code 打开本目录，执行 **Dev Containers: Reopen in Container**。首次启动会创建 `.venv` 并安装 [requirements.txt](requirements.txt) 中的依赖。

```bash
.venv/bin/python app.py
```

示例会请求 GitHub API。也可以从仓库根目录执行 `dev/devcontainers/scripts/devcontainer-images.sh smoke python`，验证容器安装和 requests 导入。

[返回 Dev Container 指南](../../README.md)
