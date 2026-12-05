# 仓库指南

## 项目结构

本仓库保存深度学习笔记、可复用 PyTorch helper 和小型实验。章节目录（例如 `linear-networks/`、`optimization/`、`attention-mechanisms/` 和 `computer-vision/`）包含 Markdown 笔记与 notebook；可复用代码放在 `x/`，按主题划分子包，例如 `x/optimization/` 和 `x/recurrent_neural_networks/`。

静态图片放在 `img/`，幻灯片放在 `marp/`，独立示例放在 `examples/`，通用脚本放在 `scripts/`，可独立运行的工具应用放在 `tools/`。LLM 与强化学习笔记分别放在 `large-language-models/` 和 `reinforcement-learning/`。

`external/` 保存被忽略的外部上游仓库，不得提交；其用途和固定来源记录在 `references/sources.yaml`。除非用户明确要求，不要编辑或提交 `external/` 中的文件。

## 构建、验证与开发命令

- 课程站在根目录使用 pnpm workspace。运行 `pnpm dev` 启动预览，`pnpm check` 验证类型、构建和链接。
- `make setup`：运行 `uv sync`，根据 `pyproject.toml` 和 `uv.lock` 创建 `.venv` 并安装依赖。
- `make clean-venv`：删除 `.venv`。
- `make sources-sync`：按登记信息 clone 或更新 `external/` 中的外部源码。
- `make sources-status`：显示外部源码仓库的分支、commit 和工作树状态。
- `make math-viz`：启动 Math Visualizer Streamlit 应用。
- `make interactive`：在浏览器中打开交互式示例索引。

运行 notebook 或脚本前，可以执行 `source .venv/bin/activate` 激活环境，也可以直接使用 `uv run <command>`。

SGLang 的 macOS 与远程 GPU 入口以 `make help` 为准。任务涉及 GPU、CUDA、SGLang、LoRA/QLoRA 或 AReaL 时，必须先读 `dev/remote-gpu.md`，再执行对应的 preflight、smoke、start、tunnel 或 stop 目标。

## 编码与命名规范

项目要求 Python 3.11 或更高版本，主要使用 PyTorch。优先在 `x/` 中编写清晰、带类型标注的可复用 helper；只服务于某个 notebook 的探索代码留在对应章节目录。

章节目录与 Markdown 文件使用 kebab-case，例如 `linear-regression-scratch.md`；Python 模块和包使用 snake_case，例如 `recurrent_neural_networks.py`。

每个 Markdown 文件只保留一个 `#` 一级标题，并维持合理的标题层级。链接优先使用相对路径；新增目录或重要笔记时同步更新就近的 `README.md`。

## 验证规则

当前没有统一的全仓测试套件。修改 Python 后，运行受影响的脚本、示例或 notebook 片段；修改文档后，检查相对链接，并验证受影响的入口，例如 `make help` 或 `make sources-status`。

不要提交生成的数据、模型权重、日志、实验输出、checkpoint、Weights & Biases 运行目录或 notebook 临时输出。保留用户在 notebook 中的已有工作，避免无关的大范围重写。

## Commit 与 Pull Request

提交信息使用简洁的 Conventional Commits 风格，例如 `docs: add directory indexes` 和 `chore: add environment setup helpers`。常用 type 包括 `docs:`、`feat:`、`fix:`、`refactor:` 和 `chore:`。

PR 说明应写明涉及的学习主题、已完成的验证，以及文件移动或外部源码假设。

PR 统一使用 GitHub 的 **Squash and merge** 合并。使用 GitHub CLI 时执行 `gh pr merge --squash`。合并后的单个提交使用 Conventional Commits 标题。
