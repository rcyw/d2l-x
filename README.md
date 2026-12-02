# Dive Into Deep Learning X

D2L-x 是独立维护的深度学习学习笔记、实验与交互演示。基础课程参考Aston Zhang、Zachary C. Lipton、李沐、Alexander J. Smola 及中英文社区贡献者的《动手学深度学习》。这里按学习过程重新组织章节，补充推导、实现与示例。[中文原书](https://zh.d2l.ai/) · [来源与第三方许可](ATTRIBUTION.md)

## 许可

Wayne 的原创代码采用 [MIT](LICENSE)，原创文章、插图和 Notebook 中的原创说明文字采用 [CC BY-SA 4.0](licenses/CC-BY-SA-4.0.txt)。改编内容保留教材来源和上游许可，第三方代码、素材、数据集与字体按各自许可使用。详见[来源与署名](ATTRIBUTION.md)。

## 目录

- [目录索引](index.md)

## 课程站

课程站直接读取各章 Markdown。首页和章节顺序取自 [目录索引](index.md) 的「阅读主线」和「扩展专题」，篇间导航优先采用各章 README 的顺序。配图来自原稿，Notebook、代码和环境说明链接到仓库。维护笔记时编辑原文件即可。

桌面默认打开 Courses。可从桌面图标或 Go 菜单进入 Demos，宽屏支持并排阅读和操作演示，手机采用单页导航。演示直接使用 `interactive/` 的 HTML；[演示清单](interactive/README.md) 中已关联笔记的示例，也会出现在对应文章末尾。部分原始演示从公共 CDN 加载 Three.js、MathJax 或 Tailwind，需要网络连接。

课程站是根 pnpm workspace 中的 `site/` 包，桌面交互使用 TypeScript。使用 Node.js 24 和仓库指定版本的 pnpm，在根目录运行：

```sh
pnpm install --frozen-lockfile
pnpm dev
```

在浏览器打开 <http://127.0.0.1:4321/>。`pnpm dev` 先构建再启动预览。编辑文件后可在另一终端运行 `pnpm build` 并刷新浏览器；已有构建可用 `pnpm preview` 启动。`pnpm check` 检查 TypeScript、重新构建并验证站内链接。Python、Notebook 和实验仍使用 uv。

Pages 工作流只上传 `site/dist/`，部署目标为 `https://rcyw.github.io/d2l-x/`。首次发布需在仓库 Settings → Pages 中选择 GitHub Actions。

## Environment

- Python 3.11.11
- Package manager: [uv](https://docs.astral.sh/uv/)

## Setup

```shell
make setup
source .venv/bin/activate
```

`make setup` runs `uv sync`, which reads `pyproject.toml` + `uv.lock` to create `.venv` and install pinned dependencies. Fast and reproducible.

## External Sources

Source repos under `external/` are tracked in `references/sources.yaml`.

```shell
make sources-sync
make sources-status
```

- `make sources-sync`: clone missing repos and pull existing repos.
- `make sources-status`: show branch/commit/working tree state for tracked repos.

## Tools

### Math Visualizer

Interactive Streamlit app for mathematical visualization (2D/3D plotting, calculator, calculus).

```shell
make math-viz
```

Open http://localhost:8501 in your browser. See [tools/README.md](tools/README.md) for details.

## Dev Context

- [远程 GPU 实验机](dev/remote-gpu.md): CUDA、SGLang、LoRA/QLoRA 和 AReaL 学习实验环境记录。
