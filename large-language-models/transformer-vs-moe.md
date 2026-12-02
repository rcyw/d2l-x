# Transformer 与混合专家模型(MoE)在大语言模型中的对比

Transformer 与混合专家模型(Mixture of Experts, MoE)是当前大语言模型领域的两种重要架构，本文将通过清晰的图解对它们进行详细对比。

混合专家模型是一种创新的架构设计，它通过引入多个"专家"神经网络来增强传统 Transformer 模型的性能。这种设计不仅提高了模型的表达能力，还能在保持性能的同时提升推理速度。

下图直观展示了这两种架构的核心区别：

[原文插图：Transformer与MoE对比](https://blog.dailydoseofds.com/p/transformer-vs-mixture-of-experts)

## 架构差异

Transformer 和 MoE 最关键的区别在于解码器块的设计：

- **Transformer**：每个解码器块包含一个统一的前馈神经网络(FFN)，所有输入都通过同一网络处理。
- **MoE**：解码器块中包含多个"专家"网络，每个专家本质上也是前馈网络，但规模通常比标准 Transformer 中的前馈网络更小。在处理过程中，模型会动态选择最适合当前输入的专家子集。

在推理阶段，MoE 架构只激活选定的专家，而非全部参数，这使得尽管总参数量更大，实际计算量却可能更小，从而实现更快的推理速度。

[原文插图：解码器结构对比](https://blog.dailydoseofds.com/p/transformer-vs-mixture-of-experts)

## 多层解码器中的专家选择机制

大语言模型通常包含多层解码器，在 MoE 架构中：

- 文本在穿过不同层时会被路由到不同的专家组合
- 同一层内，不同的 token（词元）也会被分配给不同的专家处理

这种动态选择机制使模型能够更灵活地处理各种语言任务。但关键问题来了：模型如何决定哪些专家最适合处理特定的输入？

这就引出了 MoE 架构中的核心组件——路由器(Router)。

[原文插图：多层专家选择](https://blog.dailydoseofds.com/p/transformer-vs-mixture-of-experts)

## 路由器机制详解

路由器本质上是一个多类分类器，它接收输入并计算该输入应该被分配给哪些专家。具体来说：

1. 路由器对每个输入 token 生成一组分数，表示将该 token 分配给各个专家的适合程度
2. 通过 softmax 函数将这些分数转换为概率分布
3. 选择得分最高的 K 个专家来处理该输入（常见的 K 值为 1 或 2）

路由器与整个网络一起训练，逐渐学习如何为不同类型的输入选择最合适的专家组合。

[原文插图：路由器工作机制](https://blog.dailydoseofds.com/p/transformer-vs-mixture-of-experts)

## 训练挑战与解决方案

### 挑战 1：专家偏好问题

MoE 模型在训练初期容易出现"马太效应"：

- 模型初始随机选择了"专家 2"处理某类输入
- 该专家通过处理这类输入而变得更擅长
- 因表现更好，它在后续更可能再次被选中处理同类输入
- 专家继续学习并变得更加专业
- 形成正反馈循环

这种情况会导致少数专家垄断大部分训练机会，而其他专家因缺乏训练而能力受限，无法充分发挥 MoE 架构的潜力。

[原文插图：专家偏好问题](https://blog.dailydoseofds.com/p/transformer-vs-mixture-of-experts)

### 解决方案 1：噪声与截断策略

为解决专家偏好问题，研究人员采用了两步策略：

- **添加噪声**：在路由器的输出 logits 中加入随机噪声，这样即使非最优专家也有机会获得较高分数，增加被选中的可能性。
- **Top-K 截断**：仅保留分数最高的 K 个专家的 logits 值，将其余专家的 logits 设为负无穷大。经过 softmax 后，这些被截断的专家得分变为零，确保只有选定的 K 个专家参与计算。

通过这种方式，所有专家都有机会得到训练，避免了专家能力发展的不平衡。

[原文插图：噪声与截断解决方案](https://blog.dailydoseofds.com/p/transformer-vs-mixture-of-experts)

### 挑战 2：专家负载不平衡

即使采用了噪声和截断策略，某些专家仍可能处理过多的 token，而其他专家则训练不足。

为解决这个问题，MoE 模型引入了**容量限制**机制：

- 为每个专家设定一个处理 token 的最大数量（容量上限）
- 当某专家达到此限制时，后续本应分配给它的 token 会被重定向到得分次高的专家
- 这确保了训练负载在专家之间的相对均衡分布

## MoE 的优势与实际应用

MoE 模型虽然总参数量更大，但由于每次只激活其中的一小部分参数（选定的专家），实际计算复杂度反而可能低于同等性能的密集型 Transformer 模型。

这一特性带来了几个显著优势：

- **更快的推理速度**：仅激活部分参数意味着更少的计算量
- **更高的参数效率**：同等计算资源下可以拥有更大的参数规模
- **专业化处理能力**：不同专家可以发展出处理特定类型任务的专长

MoE 架构已经在实际大语言模型中得到应用，如由 Mistral AI 开发的 Mixtral 8x7B 模型就采用了 MoE 架构，在性能和效率上取得了良好平衡。

下图再次展示了 Transformer 与 MoE 的核心区别：

[原文插图：Transformer与MoE对比](https://blog.dailydoseofds.com/p/transformer-vs-mixture-of-experts)

## 参考资料

- [Transformer vs. Mixture of Experts in LLMs](https://blog.dailydoseofds.com/p/transformer-vs-mixture-of-experts)
