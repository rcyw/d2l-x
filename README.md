# D2L-x · 深度学习笔记与交互演示

D2L-x 是独立维护的中文深度学习笔记，从《动手学深度学习》的基础章节延伸到大语言模型与强化学习。你可以对照公式运行 PyTorch Notebook，也可以在浏览器里调整参数、观察更新轨迹。

**[进入在线课程](https://rcyw.github.io/d2l-x/)** · [按章节阅读](index.md) · [浏览全部交互演示](https://rcyw.github.io/d2l-x/interactive/index.html)

[![梯度下降从 (3, 3) 出发，初始损失为 18。走三步后，学习率 0.20 对应的损失降至 0.840，学习率 1.05 对应的损失升至 31.888。](img/gradient-descent-learning-rates.svg)](https://rcyw.github.io/d2l-x/interactive/gradient-descent-explained.html)

**试一遍图中的梯度下降。** 在演示的 `Playground` 保留起点 `(3, 3)`，用学习率 `0.20` 连点三次 `Step`，损失会降到 `0.840`。换成 `1.05` 再走三步，观察小球怎样越过碗底，损失升到 `31.888`。宽屏上可以从笔记末尾打开演示，并排对照公式和轨迹。[运行演示](https://rcyw.github.io/d2l-x/interactive/gradient-descent-explained.html) · [对照公式推导](https://rcyw.github.io/d2l-x/optimization/gradient-descent.html)

## 从哪里开始

| 学习目标 | 阅读入口 |
| --- | --- |
| 训练第一个模型 | [张量操作](preliminaries/torch-quick-reference.ipynb) → [线性回归](linear-networks/linear-regression.md) → [从零实现（Notebook）](linear-networks/linear-regression-scratch.ipynb) |
| 比较网络结构 | [卷积神经网络](convolutional-neural-networks/README.md) · [循环神经网络](recurrent-neural-networks/README.md) · [注意力机制](attention-mechanisms/README.md) |
| 拆解 Transformer 和 DeepSeek 的计算过程 | [Attention Atlas 3D 演示](https://rcyw.github.io/d2l-x/interactive/threejs/attention-atlas.html) · [Three.js 案例开发指南](site/threejs/README.md) |
| 读懂公式与导数 | [机器学习数学](math/README.md) · [激活函数及其导数](math/activation-functions/README.md) |
| 理解大语言模型 | [大语言模型专题](large-language-models/README.md) · [Transformer 与 MoE](large-language-models/transformer-vs-moe.md) |
| 理解策略优化 | [强化学习专题](reinforcement-learning/README.md) · [PPO 的裁剪机制](reinforcement-learning/policy-optimization/ppo.md) |

## 在本地运行

### 运行 PyTorch Notebook

项目使用 Python 3.11 或更高版本。在仓库根目录用 [uv](https://docs.astral.sh/uv/) 安装依赖和 Notebook 内核。

```sh
make setup
uv pip install --python .venv ipykernel
```

在编辑器中打开 Notebook，选择仓库的 `.venv` 作为内核。线性回归示例会生成训练数据，逐轮打印损失，训练结束后打印权重的估计误差。[线性回归 Notebook](linear-networks/linear-regression-scratch.ipynb) · [可复用的 PyTorch 组件](x/README.md) · [独立训练示例](examples/README.md)

### 预览课程站

准备 Node.js 24.16 或更高版本、Python 3 和仓库指定版本的 pnpm，然后在仓库根目录运行以下命令。[版本配置](package.json)

```sh
pnpm install --frozen-lockfile
pnpm dev
```

打开 <http://127.0.0.1:4321/>。编辑章节 Markdown、演示或站点源码后，等待终端提示构建完成，再刷新页面。发布前运行 `pnpm check` 检查代码规则、格式和类型，并运行回归测试、构建及链接检查。详见[课程站开发说明](site/README.md)。静态站点输出到 `site/dist/`。部分交互演示需要联网加载脚本。[GitHub Pages 部署流程](.github/workflows/pages.yml)

<details>
<summary>数学绘图、实验环境与外部源码</summary>

- `make math-viz` 启动 Math Visualizer，可在 <http://localhost:8501/> 绘制函数图像。[工具说明](tools/README.md)
- 使用容器运行 Notebook 或连接远程 GPU 时，可查阅对应的环境说明。[Dev Container](dev/devcontainers/README.md) · [远程 GPU](dev/remote-gpu.md)
- `make sources-sync` 获取已登记的参考仓库，`make sources-status` 查看检出的分支和提交。[外部源码清单](references/sources.yaml)

</details>

## 来源与许可

基础课程参考 Aston Zhang、Zachary C. Lipton、李沐、Alexander J. Smola 及社区贡献者的《动手学深度学习》。[中文原书](https://zh.d2l.ai/) · [教材源码](https://github.com/d2l-ai/d2l-zh) · [章节对照与署名](ATTRIBUTION.md)

Wayne 的原创代码采用 [MIT](LICENSE)，原创文章、插图和 Notebook 中的原创说明文字采用 [CC BY-SA 4.0](licenses/CC-BY-SA-4.0.txt)。教材改编内容保留上游署名与许可，第三方素材、数据集、桌面组件和字体遵循各自的来源许可。
