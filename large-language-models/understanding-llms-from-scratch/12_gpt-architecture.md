# GPT 架构

让我们深入探讨 GPT 架构。这是大多数 GPT 模型采用的基础架构（不同版本间有所变化）。如果你已经跟随本文学习到这里，理解这部分内容应该相当直观。通过前面介绍的方框表示法，GPT 的高层架构图如下：

![GPT Architecture Diagram](https://towardsdatascience.com/wp-content/uploads/2024/10/0U9mQKCWiyakNVwxU.png)

GPT 架构图示。

在这张图中，除了"GPT Transformer 块"之外，所有其他模块我们都已经详细讨论过了。这里的"+"符号表示两个向量的简单相加操作（这意味着两个嵌入向量必须具有相同的维度大小）。现在让我们来看看这个核心的 GPT Transformer 块的内部结构：

![GPT Transformer Block Diagram](https://towardsdatascience.com/wp-content/uploads/2024/10/1Mq4hBZcKPL9GALPSSQG9Xg.png)

如图所示，这就是 GPT Transformer 块的全部内容。它之所以被称为"transformer"，是因为它源自并且是 Transformer 架构的一种变体——我们将在下一节中详细介绍完整的 Transformer 架构。不过这不会影响我们对 GPT 的理解，因为我们已经在前面的章节中逐一讲解了图中展示的所有构建模块。

让我们回顾一下我们到目前为止所学习的内容，这些知识共同构建了 GPT 架构的理论基础：

- 我们了解了神经网络如何接收数字作为输入并输出其他数字，以及如何通过调整权重参数来训练网络
- 我们探讨了如何为这些输入/输出数字赋予解释，从而使神经网络能够处理现实世界的问题
- 我们学习了如何将多个神经网络链接起来创建更复杂的网络，并将每个部分视为"模块"，用方框表示以简化图表。每个模块本质上仍然执行相同的功能：接收一组数字并输出另一组数字
- 我们研究了多种不同类型的功能模块，它们各自服务于特定的目的
- GPT 本质上就是如上图所示的这些模块的特殊排列组合，我们在第一部分中已经讨论了其工作原理和解释方式

随着时间的推移，各大科技公司在构建现代大型语言模型（LLM）的过程中对这一架构进行了多次改进和优化，但其基本原理和核心结构保持不变。

值得一提的是，GPT Transformer 实际上对应的是原始 Transformer 论文中所定义的"解码器"（decoder）部分。完整的 Transformer 架构包含编码器和解码器两部分，我们将在下一节中详细探讨这一架构。

## 总结

本章节介绍了 GPT（Generative Pre-trained Transformer，生成式预训练 Transformer）的基本架构：

1. 架构概览：

   - GPT 是一种特殊排列的神经网络模块的组合
   - 它基于 Transformer 架构，特别是 Transformer 的解码器部分
   - 主要包含词嵌入（Token Embeddings）、位置嵌入（Positional Embeddings）和多个 GPT Transformer 块

2. GPT Transformer 块的组成：

   - 多头自注意力机制（Multi-head Self-attention）
   - 残差连接（Residual Connections）
   - 层归一化（Layer Normalization）
   - 前馈神经网络（Feed Forward Network）

3. 工作原理：

   - 输入序列首先转换为词嵌入和位置嵌入，并将它们相加形成输入表示
   - 然后这些表示依次通过多个 GPT Transformer 块进行处理
   - 每个块通过自注意力机制捕捉序列中的依赖关系和语义信息
   - 最终输出被用于预测下一个词的概率分布，实现文本生成

4. 发展历程：

   - 尽管随着时间推移有许多技术改进，但基本架构原理保持稳定
   - 现代大型语言模型（LLM）如 GPT-3、GPT-4 等仍然基于这一基础架构
   - GPT 架构本质上是完整 Transformer 架构中的"解码器"部分

GPT 架构的突出优势在于它能有效地捕捉序列中的长距离依赖关系，处理复杂的语言模式，并且可以扩展到包含数十亿参数的超大规模模型，这使其成为现代语言模型的核心基础。通过理解 GPT 的基本架构，我们可以更好地理解当前 AI 语言技术的工作原理。
