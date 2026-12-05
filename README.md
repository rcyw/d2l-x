# D2L-x · 深度学习笔记与交互演示

**[打开在线课程](https://rcyw.github.io/d2l-x/)** · [浏览仓库目录](index.md) · [打开交互演示](https://rcyw.github.io/d2l-x/interactive/index.html)

D2L-x 是独立维护的中文深度学习项目。基础篇沿着《动手学深度学习》的顺序，用笔记、公式推导和 PyTorch Notebook 讲解模型；扩展篇收录机器学习数学、大语言模型和强化学习的专题笔记与实验。[中文原书](https://zh.d2l.ai/) · [教材章节对照与署名](ATTRIBUTION.md)

## 从哪里开始

- **第一次学深度学习**：从[预备知识](preliminaries/README.md)熟悉张量操作，再进入[线性神经网络](linear-networks/README.md)，跟着 Notebook 实现第一个模型。
- **想先试一个演示**：打开[梯度下降笔记](https://rcyw.github.io/d2l-x/optimization/gradient-descent.html)，从文末的配套演示调节学习率，观察参数更新的轨迹。宽屏可并排对照，关闭演示即可返回刚才的阅读位置。部分演示需要联网加载脚本。
- **按主题查阅**：直接进入[机器学习数学](math/README.md)、[大语言模型](large-language-models/README.md)或[强化学习](reinforcement-learning/README.md)。完整阅读顺序和配套资源见[目录索引](index.md)。

## 本地运行课程站

准备 Node.js 24.16 或更高版本、Python 3，以及 [package.json](package.json) 指定版本的 pnpm。在仓库根目录运行：

```sh
pnpm install --frozen-lockfile
pnpm dev
```

打开 <http://127.0.0.1:4321/>。站点直接读取各章 Markdown。修改原稿后，在另一终端运行 `pnpm build`，刷新页面即可查看结果。

发布前运行 `pnpm check`，检查 TypeScript、构建页面并验证内部链接、图片和标题锚点。构建产物位于 `site/dist/`，可直接交给家庭服务器上的静态 HTTP 服务。仓库的 [Pages 工作流](.github/workflows/pages.yml)将同一份产物部署到 GitHub Pages。

## 运行 Notebook 与实验

Python 环境由 [uv](https://docs.astral.sh/uv/) 管理。在根目录运行 `make setup` 安装锁定的依赖。运行 Notebook 时，先用 `uv pip install --python .venv ipykernel` 为项目环境安装内核，再在编辑器中选择该环境。运行 Python 脚本可以直接使用 `uv run`。

- 使用 VS Code 和 Docker 时，可以按 [Dev Container 指南](dev/devcontainers/README.md)启动仓库的 Python 环境。
- [独立示例](examples/README.md)与[复现实验](experiments/README.md)包含运行入口；多个章节共用的模型组件与训练函数位于 [x/](x/README.md)。
- [Math Visualizer](tools/README.md) 提供交互式数学绘图。运行 `make math-viz` 后打开 <http://localhost:8501/>。
- 阅读外部项目源码时，`make sources-sync` 获取[已登记的参考仓库](references/sources.yaml)，`make sources-status` 查看检出状态。远程 CUDA 实验另见 [GPU 环境说明](dev/remote-gpu.md)。

## 来源与许可

基础课程参考 Aston Zhang、Zachary C. Lipton、李沐、Alexander J. Smola 及社区贡献者的《动手学深度学习》。相关笔记标有对应的教材章节，方便对照原文。

Wayne 的原创代码采用 [MIT](LICENSE)；原创文章、插图和 Notebook 中的原创说明文字采用 [CC BY-SA 4.0](licenses/CC-BY-SA-4.0.txt)。教材改编内容保留上游署名与许可，第三方素材、数据集、桌面组件和字体分别遵循其来源许可。详见[来源与署名](ATTRIBUTION.md)。
