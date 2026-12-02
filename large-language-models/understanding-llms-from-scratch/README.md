# 从零开始用中学数学理解大型语言模型

在本文中，我们将从头开始讲解大型语言模型(LLMs)的工作原理——仅假设你知道如何进行两个数字的加法和乘法。本文旨在完全自成体系。我们从在纸上构建一个简单的生成式 AI 开始，然后逐步讲解所有我们需要了解的内容，以便深入理解现代 LLMs 和 Transformer 架构。本文将剔除机器学习中所有华丽的语言和术语，简单地将一切表示为它们的本质：数字。当然，我们仍会指出这些概念的专业术语，以便你在阅读充满术语的内容时能够联系起来。

从简单的加法/乘法到如今最先进的 AI 模型，不假设其他知识或引用其他资源，意味着我们需要涵盖大量内容。这不是一个玩具级的 LLM 解释——理论上，一个有决心的人可以通过这里的所有信息重新创建一个现代 LLM。我已经删除了所有不必要的字词/行，因此本文并不适合浏览阅读。

## 我们将涵盖什么内容？

1. [简单的神经网络](01_a-simple-neural-network.md)
2. [这些模型如何训练？](03_how-are-these-models-trained.md)
3. [这一切如何生成语言？](02_how-does-all-this-generate-language.md)
4. [是什么让 LLMs 如此高效？](04_what-makes-llms-work-so-well.md)
5. [子词分词器（Sub-word tokenizers）](05_sub-word-tokenizers.md)
6. [自注意力（Self-attention）](06_self-attention.md)
7. [Softmax](07_softmax.md)
8. [残差连接（Residual connections） 与 层归一化（Layer Normalization）](08_residual-connections-layer-normalization.md)
9. [Dropout](09_dropout.md)
10. [多头注意力（Multi-head attention）](10_multi-head-attention.md)
11. [位置编码与嵌入（Positional encoding and embeddings）](11_positional-encoding-and-embedding.md)
12. [GPT 架构](12_gpt-architecture.md)
13. [Transformer 架构](13_transformer-architecture.md)

让我们开始吧。

首先要注意的是，神经网络只能接收数字作为输入，并且只能输出数字。没有例外。关键在于弄清楚如何将输入作为数字提供，以及如何解释输出数字以实现你的目标。最后，构建神经网络，使其能够接收你提供的输入并给出你想要的输出（基于你为这些输出选择的解释方式）。让我们看看如何从简单的数字加法和乘法发展到像[Llama 3.1](https://ai.meta.com/blog/meta-llama-3-1/)这样的复杂模型。

## 参考文章

- [Understanding LLMs from Scratch Using Middle School Math](https://towardsdatascience.com/understanding-llms-from-scratch-using-middle-school-math-e602d27ec876/)
