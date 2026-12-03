# 大模型预训练：原理、数据、训练框架与 Sandbox 边界

> 本文将前面的预训练讲解与 Sandbox 讨论合并整理，按照“概念 → 数据 → 一次训练 → 工程实现 → 分布式 → 产物与评测 → Sandbox 边界”的顺序展开。
>
> 讨论范围：以 GPT、Llama 一类自回归语言模型的文本／代码预训练为主。其他模型可以使用不同的预训练目标，不能把本文的 next-token 训练方式当成所有模型预训练的唯一定义。
>
> 整理日期：2026-11-30。真实项目的数字以文中引用的公开报告为准；教学计算、假设数据和真实项目配置分别标明。附录包含前面提供的 `tiny_pretrain.py` 完整代码。

## 目录

1. [预训练到底在做什么](#1-预训练到底在做什么)
2. [训练数据长什么样，标准答案从哪里来](#2-训练数据长什么样标准答案从哪里来)
3. [一次训练怎样改变模型参数](#3-一次训练怎样改变模型参数)
4. [为什么训练可以并行计算多个位置](#4-为什么训练可以并行计算多个位置)
5. [为什么预测下一个 token 能学到能力](#5-为什么预测下一个-token-能学到能力)
6. [真实语料与数据生产流程](#6-真实语料与数据生产流程)
7. [文档怎样变成训练 batch](#7-文档怎样变成训练-batch)
8. [训练框架分别负责什么](#8-训练框架分别负责什么)
9. [真实案例：SmolLM3 的训练配方](#9-真实案例smollm3-的训练配方)
10. [最小实验：从零训练一个小型 GPT](#10-最小实验从零训练一个小型-gpt)
11. [工业数据路径：Megatron 的预处理与读取](#11-工业数据路径megatron-的预处理与读取)
12. [多机多卡、显存与训练量计算](#12-多机多卡显存与训练量计算)
13. [训练产物、checkpoint 与效果评估](#13-训练产物checkpoint-与效果评估)
14. [Pretrain、CPT、SFT 和 RL 的关系](#14-pretraincptsft-和-rl-的关系)
15. [预训练是否需要 Sandbox](#15-预训练是否需要-sandbox)
16. [从基础设施视角理解整套系统](#16-从基础设施视角理解整套系统)
17. [关键概念与常见误解](#17-关键概念与常见误解)
18. [附录：完整教学脚本](#附录完整教学脚本)
19. [参考资料](#参考资料)

---

## 1. 预训练到底在做什么

**对于本文讨论的因果语言模型，预训练就是让模型反复根据前文预测后续 token，再根据预测误差调整参数，从大量语料中学习语言、知识、代码等方面的规律。** 典型任务称为 Next-token Prediction，即预测下一个 token。[1][r1]

先区分三个对象：

| 对象 | 含义 | 例子 |
| --- | --- | --- |
| 模型结构 | 规定怎样进行计算 | Transformer 层数、隐藏维度、Attention 结构 |
| 模型参数 | 计算中需要学习的数值 | Embedding、Attention 投影矩阵、MLP 权重 |
| 训练配方 | 规定怎样使用数据更新参数 | 数据配比、学习率、batch size、优化器、训练 token 预算 |

### 1.1 创建模型结构，不等于得到训练好的模型

从零预训练时，主要权重从随机初始化开始；偏置、归一化参数等可能采用各自的特定初始化方式。模型已经能完成数学计算，但还没有通过目标语料学到有用的统计规律。

例如，以下两个操作含义不同：[2][r2]

```python
# 根据配置创建模型，使用新初始化的参数。
model = GPT2LMHeadModel(config)

# 加载已有模型的参数。
model = GPT2LMHeadModel.from_pretrained("gpt2")
```

“创建了一个 3B 模型”只说明模型大约有 30 亿个参数，不代表这些参数已经训练好。

训练过程可以用参数变化表示：

$$
\theta_0 \longrightarrow \theta_1 \longrightarrow \theta_2
\longrightarrow \cdots \longrightarrow \theta_n
$$

其中，$\theta$ 表示整套可训练参数。每次参数更新，都让模型在当前训练目标上的表现向期望方向调整。

### 1.2 预训练最终产出什么

主要产出是一套训练后的模型参数，配合模型配置和 Tokenizer，形成可以加载使用的 Base Model。

参数不是按文档地址组织的检索数据库。模型通过参数表达从数据中学习到的规律，也可能记忆某些训练片段；不能因此假定它绝不会复现语料。

从已有权重继续做大规模语言建模，通常称为 **Continued Pretraining，继续预训练，简称 CPT**。因此，“随机初始化”是从零预训练的起点，不是所有预训练任务的必要条件。

## 2. 训练数据长什么样，标准答案从哪里来

### 2.1 普通文章和代码就可以成为训练数据

下面是人为构造的 JSONL 示例，不是从公开数据集中摘录的真实样本：

```jsonl
{"text": "Kubernetes 使用控制器管理资源。控制器会不断检查资源状态，并尝试协调到期望状态。"}
{"text": "A triangle has three sides. Different types of triangles have different geometric properties."}
{"text": "def add(a, b):\n    return a + b\n"}
```

这里没有单独的 `question`、`answer` 或 `reward` 字段。对因果语言建模而言，训练目标可以直接从文本自身构造。[1][r1]

### 2.2 下一个 token 就是这条样本的目标

假设原文是：

```text
我喜欢学习大模型。
```

为了便于说明，假设分词得到：

```text
[我] [喜欢] [学习] [大模型] [。]
```

真实 Tokenizer 不一定这样切分；token 也不一定等于一个汉字、一个词或一个英语单词。

这段文本可以提供以下训练目标：

| 已知上下文 | 目标 token |
| --- | --- |
| 我 | 喜欢 |
| 我 喜欢 | 学习 |
| 我 喜欢 学习 | 大模型 |
| 我 喜欢 学习 大模型 | 。 |

**目标本来就在原文里。训练时，只需保证预测位置不能提前访问它。**

这就是自监督学习：有监督信号，但监督信号来自数据自身，不需要人工为每个 token 重新标注答案。

这里的“正确 token”指当前样本里实际出现的后续内容，不是说这个上下文在现实中只能有唯一合理的续写。例如，“我喜欢”后面也可以接“运动”；不同语料会共同影响模型学到的概率分布。

### 2.3 文本还需要转换成整数 ID

Tokenizer 将文本映射到 token ID。沿用上面的假设：

```text
token：    [我] [喜欢] [学习] [大模型] [。]
token ID：[17, 82, 305, 901, 4]
```

这些 ID 也是教学示意。它们是词表索引，不是词语含义的数值大小。

概念上，预测与目标按下面的方式对齐：

| 预测位置 | 已经输入的当前 token | 对应目标 |
| --- | --- | --- |
| 1 | 17 | 82 |
| 2 | 82 | 305 |
| 3 | 305 | 901 |
| 4 | 901 | 4 |

因此，next-token 预测的关键是**错开一个位置**。

## 3. 一次训练怎样改变模型参数

训练的核心是一个不断重复的闭环：

```mermaid
flowchart TD
    A[读取一批 token 序列] --> B[前向计算 logits]
    B --> C[用真实后续 token 计算 loss]
    C --> D[反向传播计算梯度]
    D --> E[优化器更新参数]
    E --> F{是否达到训练预算}
    F -->|否| A
    F -->|是| G[保存模型与训练状态]
```

### 3.1 前向计算：输出整个词表的分数

模型先用 Embedding 将 token ID 映射为向量，再经过多层 Transformer，最后为各个预测位置输出词表分数，即 logits。[2][r2]

假设输入上下文是“我 喜欢”，模型可能给出以下概率，数值仅为教学示意：

| 候选 token | 概率 |
| --- | ---: |
| 吃饭 | 0.35 |
| 运动 | 0.25 |
| 睡觉 | 0.20 |
| 学习 | 0.05 |
| 其他 token 合计 | 0.15 |

这条训练样本的目标是“学习”。训练要提高模型对这类真实后续内容的建模质量。

从张量角度看，常见的形状是：

| 张量 | 形状 | 含义 |
| --- | --- | --- |
| `input_ids` | `[B, L]` | B 条序列，每条 L 个 token |
| 隐藏状态 | `[B, L, H]` | 每个位置对应一个 H 维表示 |
| `logits` | `[B, L, V]` | 每个位置对应 V 个词表分数 |

这里的 $B$ 是 batch 中的序列数，$L$ 是序列长度，$H$ 是隐藏维度，$V$ 是词表大小。模型不必先采样出一个词，才知道应该怎样训练。

### 3.2 标签移位：为什么代码里可以写 `labels=input_ids`

对 `GPT2LMHeadModel` 这类内部完成移位的实现，可以这样调用：[2][r2]

```python
outputs = model(input_ids=x, labels=x)
loss = outputs.loss
```

其损失对齐可以概念化为：

```python
prediction_logits = logits[:, :-1, :]
target_token_ids = labels[:, 1:]
```

也就是位置 $t$ 的输出预测位置 $t+1$ 的 token。不能在外部先移位一次，再交给内部会移位的模型重复处理。

这不是所有训练框架统一的调用约定。使用其他模型或自定义 loss 时，需要确认谁负责移位。

### 3.3 计算 loss：真实目标的概率越低，惩罚越大

对于一个位置，最基本的负对数似然为：

$$
\ell_t=-\ln p_\theta(x_{t+1}\mid x_{\leq t})
$$

如果真实 token 的概率从 0.05 提升到 0.80，则按此公式：

$$
-\ln(0.05)\approx 2.996
$$

$$
-\ln(0.80)\approx 0.223
$$

损失降低，意味着模型对该样本的真实后续内容给出了更高概率。

对一个包含多条序列的 batch，若只统计有效目标位置，可以写为：

$$
\mathcal{L}(\theta)
=-\frac{1}{N_{\mathrm{valid}}}
\sum_{b=1}^{B}\sum_{t=1}^{L-1}
m_{b,t}\ln p_\theta(x_{b,t+1}\mid x_{b,\leq t})
$$

$$
N_{\mathrm{valid}}=\sum_{b=1}^{B}\sum_{t=1}^{L-1}m_{b,t}
$$

其中，$m_{b,t}=1$ 表示该目标位置参与损失，$m_{b,t}=0$ 表示忽略。padding 或指定排除的目标不应被当成正常训练内容。

实际实现通常从 logits 直接稳定地计算交叉熵。它与“先经过 softmax 得到概率，再取真实类别的负对数”在这里表达的是同一个目标。PyTorch 的 `CrossEntropyLoss` 支持通过 `ignore_index` 忽略指定标签。[3][r3]

如果熟悉 RL 中的 `logp`，这里可以理解为：**将真实后续 token 的 log probability 取负值，再按有效位置汇总。**

### 3.4 反向传播：计算梯度

调用：

```python
loss.backward()
```

PyTorch 会根据计算图计算 loss 对各个可训练参数的梯度，并累积到参数的 `.grad` 中。[4][r4]

梯度表达的是参数变化对当前 loss 的局部影响，不是模型显式指出“某个参数保存了某一条知识”。

**`backward()` 负责计算梯度，不会自动完成优化器更新。**

### 3.5 优化器：利用梯度更新参数

调用：

```python
optimizer.step()
```

优化器才会根据梯度修改参数。用最简单的梯度下降示意：

$$
\theta_{k+1}=\theta_k-\eta\nabla_\theta\mathcal{L}(\theta_k)
$$

这里 $\eta$ 是学习率。该公式用于说明更新方向，不是 AdamW 的完整公式。AdamW 还维护梯度的历史统计，并处理权重衰减等因素，因此训练中还存在优化器状态。[5][r5]

### 3.6 最小训练循环

下面是流程片段，假设 `model`、`optimizer` 和 `dataloader` 已经准备好，不包含梯度累积：

```python
for batch in dataloader:
    # 清理旧梯度，不是清空模型参数。
    optimizer.zero_grad(set_to_none=True)

    # 模型内部完成 next-token 标签移位与 loss 计算。
    outputs = model(
        input_ids=batch["input_ids"],
        labels=batch["input_ids"],
    )

    # 反向计算梯度。
    outputs.loss.backward()

    # 更新模型参数。
    optimizer.step()
```

真实训练系统会增加梯度累积、混合精度、分布式通信、学习率调度、checkpoint 和恢复机制，但仍然围绕这一闭环组织。

## 4. 为什么训练可以并行计算多个位置

### 4.1 推理时，后面的内容尚未产生

普通自回归生成中，模型生成一个 token 后，把它加入上下文，再预测下一个 token。后一个位置依赖前一个位置实际生成了什么。

### 4.2 训练时，整段原文已经存在

训练序列已经给出“我 喜欢 学习 大模型”。因此，可以在同一次前向中计算多个位置的预测，不必先生成“喜欢”，才能为下一位置构造输入。

训练使用真实前缀作为上下文，这通常称为 teacher forcing。因果 Attention 通过 mask 防止各位置访问未来 token。Transformer 的因果掩码设计支持对已知序列进行这样的并行计算。[6][r6]

| 预测位置使用的当前输入 | 我 | 喜欢 | 学习 | 大模型 |
| --- | --- | --- | --- | --- |
| 我 | 可见 | 不可见 | 不可见 | 不可见 |
| 喜欢 | 可见 | 可见 | 不可见 | 不可见 |
| 学习 | 可见 | 可见 | 可见 | 不可见 |
| 大模型 | 可见 | 可见 | 可见 | 可见 |

例如，“喜欢”这一位置的隐藏状态能看到“我 喜欢”，用于预测“学习”，不能看到输入张量中后面的“学习”。

**完整序列存在于张量里，不等于每个预测位置都可以访问完整序列。**

### 4.3 训练并行不代表没有依赖

多个序列位置可以在一次前向中批量计算，但 Transformer 层之间仍然存在计算依赖，优化器更新之间也有先后关系。

标准预训练不需要先调用 `model.generate()` 生成一篇文章，再评价整篇文章。它直接计算真实后续 token 的概率并构造 loss。

| 比较项 | 标准因果语言模型训练 | 普通自回归生成 |
| --- | --- | --- |
| 后续文本是否已知 | 已知，来自训练样本 | 未知，需要产生 |
| 上下文来自哪里 | 当前样本的真实前缀 | 提示词及已生成 token |
| 是否计算梯度 | 通常需要 | 通常不需要 |
| 是否更新参数 | 通过优化器更新 | 不更新 |
| 核心输出 | loss、梯度、更新后的参数 | 生成的 token |

## 5. 为什么预测下一个 token 能学到能力

考虑下面的代码：

```python
def add(a, b):
    return a + b
```

为了在大量不同上下文中提高后续代码的预测质量，模型有机会学到函数定义、缩进、变量引用、运算符和程序结构之间的规律。

同样的思路可以用于理解其他内容：

| 内容 | 可以提供的学习信号 |
| --- | --- |
| 自然语言文章 | 语法、措辞、语义和上下文联系 |
| 知识性材料 | 概念、事实陈述和解释之间的关联 |
| 代码与技术文档 | 程序结构、接口用法和常见实现模式 |
| 数学材料 | 符号、推导步骤和解题模式 |
| 多语言文本 | 各语言的表达及跨语言关联 |

这是理解能力来源的直觉解释，不是说某种语料一定会带来某种能力提升。模型实际学到什么，还取决于模型规模、数据质量、配比、训练量和优化过程。

需要保留一个重要边界：**预测原文的训练目标，本身不保证事实正确、推导可靠或代码能运行。** 错误内容如果进入语料，也可能成为训练目标。因此需要数据质量控制和独立能力评测。

## 6. 真实语料与数据生产流程

### 6.1 三个公开数据集例子

| 数据集 | 主要内容 | 在本文中的作用 |
| --- | --- | --- |
| FineWeb-Edu | 从网页中筛选的教育性文本；官方介绍包含约 1.3T token 的版本，并提供 `sample-10BT` 子集 | 展示普通文本怎样作为预训练语料；用于教学脚本 |
| FineWeb2 | 多语言网页预训练数据，官方介绍覆盖超过 1,000 种语言 | 展示多语言数据来源 |
| FineMath | 筛选出的数学网页内容，包括解释和解题材料 | 展示数学领域数据来源 |

数据描述来源于各自官方数据卡。[7][r7] [8][r8] [9][r9]

FineWeb-Edu 的 `sample-10BT` 约 10B tokens，官方按 GPT-2 tokenizer 的口径统计。换一个 Tokenizer，同一批文本的 token 数可能改变。完整数据集还会增加快照，引用规模时应说明版本或统计口径。[7][r7]

预训练语料既可以来自已有文本，也可以包含模型生成的内容；是否为人工写作，不决定它能否进入语言建模训练。

### 6.2 数据处理是一条独立的工程流水线

典型处理环节包括：

1. **采集与来源记录**：保存来源、时间、许可和使用条件等元信息。
2. **正文提取**：从网页或文件中提取需要学习的正文。
3. **清洗与筛选**：处理乱码、导航噪声、低质量内容和异常格式。
4. **语言识别与内容分类**：识别语言、代码、数学等内容类型。
5. **去重**：处理精确重复和近似重复，避免某些文本被过度重复训练。
6. **敏感信息与污染检查**：根据项目要求处理不适合训练的内容，并检查与评测数据的重叠。
7. **划分数据集**：在文档层面、必要时在近重复簇层面划分训练、验证和测试数据。
8. **分词、切块与混合**：转换为训练样本，设置不同数据来源的采样比例。
9. **存储与版本管理**：保存分片、数据清单和配方，供训练任务读取。

这些环节不要求所有项目使用完全相同的顺序。关键是明确每一步解决什么问题。

DataTrove 提供大规模文本读取、过滤、转换、去重和输出等流水线组件，适合承担这一类数据处理工作。[10][r10]

### 6.3 为什么要先划分，再切块

如果将同一篇长文切成多个块，再随机把它们放入训练集和验证集，两个集合就可能包含高度相似或连续的内容，导致验证结果过于乐观。

更稳妥的思路是先隔离文档或近重复簇，再在各自集合中进行分词和切块。

精确去重并不等于近重复去重，也不等于完整的评测污染检查。教学脚本只展示前者。

## 7. 文档怎样变成训练 batch

### 7.1 为什么要拼接和切块

假设序列长度为 2048 tokens，而原始文档分别有 300、900 和 5000 tokens。直接将每篇短文补齐到 2048，会浪费大量计算。

常见方法是在文档之间插入 EOS／EOD 标记，拼接后再切成指定长度的块。较长文档则可以产生多个训练块。[1][r1]

例如：

```text
文档 A 的 token + EOS + 文档 B 的 token + EOS + 文档 C 的 token + EOS
```

随后，DataLoader 将若干训练块组合成一个 batch，交给模型。

### 7.2 EOS 与 mask 是不同的机制

插入 EOS 只是告诉模型“这里有一个边界标记”，不意味着框架自动阻断跨文档 Attention，也不意味着 Position ID 自动归零。

| 机制 | 主要作用 | 是否由 EOS 自动保证 |
| --- | --- | --- |
| Causal Mask | 防止访问未来位置 | 不是，依赖模型的因果 Attention 实现 |
| Padding Mask | 排除补齐位置对计算的影响 | 不是，需要根据 batch 构造 |
| 文档边界 Attention Mask | 控制不同文档之间是否互相可见 | 不是，需要单独配置 |
| Loss Mask | 控制哪些目标参与损失 | 不是，需要单独定义 |
| Position ID 重置 | 控制位置编号是否在文档边界重新开始 | 不是，需要单独配置 |

Megatron 的数据配置就包含 `reset_attention_mask`、`reset_position_ids`、`eod_mask_loss` 等字段。[11][r11]

**Attention Mask 控制“能看见什么”，Loss Mask 控制“在哪些目标上接受训练监督”。** 例如某段提示词可以不参与 loss，却仍然作为后续回答的上下文。

### 7.3 小实验中的具体选择

附录脚本采用固定长度、无 padding 的块；文档之间插入 EOS，但不额外隔离跨文档 Attention。

它将 `pad_token` 指向 EOS，只是设置配置；实际 batch 没有 padding，而且自定义 collator 不会按 EOS ID 屏蔽标签。因此真实 EOS 作为有效预测目标时仍然参与训练。

这个细节能避免一种常见错误：当 PAD 与 EOS 使用同一个 ID 时，如果不分位置而直接屏蔽所有该 ID，真实文档结束标记也可能被错误地排除。

## 8. 训练框架分别负责什么

不要将数据处理库、模型库、训练系统和并行策略混为同一类东西。

| 层次 | 组件 | 主要职责 |
| --- | --- | --- |
| 数据处理 | DataTrove | 读取、过滤、去重、转换和输出文本数据 |
| 数据访问 | Hugging Face Datasets | 加载、流式读取、映射和划分数据集 |
| 模型与训练接口 | Transformers | Tokenizer、模型定义、Trainer 等接口 |
| 张量计算与求导 | PyTorch | 前向计算、自动微分、优化器和分布式基础能力 |
| 大规模训练 | Nanotron | 组织语言模型分布式训练，支持多种并行方式 |
| 大规模训练核心 | Megatron Core | 模型并行、训练组件和相关计算能力 |
| 训练工作流 | Megatron Bridge | 组织模型、训练配置、数据、转换和 checkpoint 等 |
| 数据并行与状态分片 | FSDP | 将参数、梯度和优化器状态分片，降低显存压力 |
| 评测 | LightEval 等 | 在评测任务上检查模型能力 |

以上职责可以在不同项目中重叠或组合，并不是要求把所有工具同时安装。[10][r10] [12][r12] [13][r13] [14][r14] [15][r15]

### 8.1 入门组合

`PyTorch + Transformers + Datasets` 适合直接观察文本怎样变成训练样本，以及一次更新怎样发生。Trainer 可以替你管理训练循环、日志、验证和保存等工作。[16][r16]

### 8.2 大规模训练组合

当模型和训练任务扩大，需要进一步处理参数与状态切分、多卡通信、吞吐优化和容错。这时可以使用 Megatron、Nanotron，或基于 PyTorch 分布式组件组织系统。

FSDP 是一种具有数据并行语义的分片训练方式，不是一种模型，也不是与 DP 完全互斥的任务分类。

### 8.3 对“训练框架＋语料”的完整表达

如果模型和运行环境已经确定，可以概括为“训练框架按配方消费语料、更新参数”。完整工程要素还包括：

| 要素 | 需要确定的内容 |
| --- | --- |
| 模型与初始化 | 结构规模、随机初始化或加载已有参数 |
| Tokenizer | 词表、切分规则、特殊 token |
| 数据与配方 | 清洗后的数据、切分、采样权重、训练预算 |
| 训练配置 | 优化器、学习率、精度、batch、并行策略 |
| 算力与存储 | GPU／TPU、通信网络、数据读取、checkpoint 存储 |
| 评测与恢复 | 独立验证、任务评测、异常检测、状态保存与续训 |

## 9. 真实案例：SmolLM3 的训练配方

Hugging Face 的 SmolLM3 公开报告提供了一套具体实例。下表描述该项目的公开配方，不是通用推荐配置。[17][r17]

| 项目 | 报告内容 |
| --- | --- |
| 模型规模 | 约 3B 参数 |
| 训练量概述 | 约 11.2T tokens |
| 数据处理 | DataTrove |
| 训练框架 | Nanotron |
| 评测 | LightEval |
| 主要预训练阶段的序列长度 | 4096 |
| 优化器 | AdamW |

其网页／代码／数学配比随阶段调整：

| 主要阶段 | 网页 | 代码 | 数学 |
| --- | ---: | ---: | ---: |
| 较早阶段 | 85% | 12% | 3% |
| 中间阶段 | 75% | 15% | 10% |
| 后期阶段 | 63% | 24% | 13% |

来源包括 FineWeb-Edu、FineWeb2、The Stack v2、FineMath 等。报告的主阶段区间列至约 11.1T，另列约 100B tokens 的长上下文扩展；引用 11.2T 时，应保留“整体概述”的统计口径，避免将不同阶段混算。[17][r17]

这个案例展示了：**训练配方会规定不同阶段读什么数据、按什么比例采样，而不是始终按一个固定比例训练。**

同时，`3B parameters` 和 `11.2T training tokens` 分别表示模型规模和累计训练量。累计处理的 token 可以包含重复采样，不等于不重复语料的总量。

## 10. 最小实验：从零训练一个小型 GPT

这一节对应附录中的完整 `tiny_pretrain.py`。实验的目标是观察数据处理、参数初始化、loss、更新和模型保存，不是用很少的训练量获得实用通用模型。

### 10.1 实验配置

| 配置项 | 默认值 |
| --- | --- |
| 数据集 | `HuggingFaceFW/fineweb-edu` |
| 子集 | `sample-10BT` |
| 文档数 | 目标抽取至多 512 篇有效、非完全重复文档 |
| 取样方式 | 流式读取中的前若干有效文档；不是全局随机抽样 |
| 验证划分 | 文档级划分，约 5% 用于验证 |
| 每篇文档保留上限 | 4096 tokens，超出部分截断 |
| Tokenizer | 复用 GPT-2 Tokenizer |
| 模型初始化 | 随机初始化，不加载 GPT-2 模型权重 |
| Transformer 层数 | 4 |
| 隐藏维度 | 256 |
| Attention Heads | 4 |
| 参数量 | 约 16.1M，以实际脚本输出为准 |
| 序列长度 | 256 tokens |
| 每设备 micro-batch | 2 条序列 |
| 梯度累积 | 4 次 |
| 优化器 | AdamW |
| 训练预算 | 100 个 optimizer steps |
| 精度 | FP32 |

复用 Tokenizer 只是在复用文本编码规则和词表，不会自动加载模型的 Embedding、Attention 或 MLP 权重。

### 10.2 第一步：读取少量真实文本

```python
from datasets import load_dataset

stream = load_dataset(
    "HuggingFaceFW/fineweb-edu",
    name="sample-10BT",
    split="train",
    streaming=True,
)
```

流式模式允许按需读取数据，不需要先完整下载整个子集。实际网络读取还受数据分片与缓冲机制影响，不能认为只会传输最终选中的那几篇文本。[18][r18]

脚本会跳过空文档，按全文 SHA-256 去除完全重复文档，最多扫描目标文档数的十倍。若最终不足 512 篇但至少有 40 篇，仍会继续实验。

### 10.3 第二步：先划分文档，再分别打包

```python
splits = documents.train_test_split(test_size=0.05, seed=args.seed)
```

这里返回的 `test` 字段在本实验中被用作验证集，不是额外保留的最终测试集。如果抽取到 512 篇，通常得到 486 篇训练文档和 26 篇验证文档。

两边分别进行 Tokenization、追加 EOS、拼接和切块，避免同一篇完整文档直接出现在两边。

但脚本没有做近重复簇隔离，也不能防止两篇不同长文截断后拥有相同前缀；它只是展示基本流程。

### 10.4 第三步：从配置创建模型

```python
from transformers import GPT2Config, GPT2LMHeadModel

config = GPT2Config(
    vocab_size=len(tokenizer),
    n_positions=256,
    n_embd=256,
    n_layer=4,
    n_head=4,
    use_cache=False,
)

model = GPT2LMHeadModel(config)
```

完整脚本还设置了特殊 token ID 等字段。重点是构造函数使用配置初始化参数，而不是调用模型的 `from_pretrained("gpt2")`。

### 10.5 第四步：构造 batch 并交给 Trainer

脚本的 collator 核心如下：

```python
def collate(rows):
    x = torch.tensor(
        [row["input_ids"] for row in rows],
        dtype=torch.long,
    )
    return {"input_ids": x, "labels": x.clone()}
```

所有块等长，没有 padding，模型内部仍会使用 causal mask，并完成标签移位。

Trainer 负责按配置完成训练、验证和保存，其底层仍然是前向、loss、反向和优化器更新。[16][r16]

### 10.6 第五步：运行实验

将附录代码保存为 `tiny_pretrain.py`。安装与设备匹配的 PyTorch，并安装其余依赖：

```bash
python -m pip install torch transformers datasets accelerate

python tiny_pretrain.py --documents 512 --steps 100
```

强制使用 CPU：

```bash
python tiny_pretrain.py --cpu --documents 512 --steps 100
```

更改输出目录：

```bash
python tiny_pretrain.py --documents 512 --steps 100 --output tiny-pretrain-run2
```

第一次运行需要能够访问 Hugging Face 的数据和 Tokenizer。PyTorch 的 CUDA 或其他设备安装方式应与本机环境一致；这里没有固定一套跨设备通用的安装版本。

### 10.7 100 个 step 到底处理多少数据

**按单 GPU、满 micro-batch 计算**，每次优化器更新汇总：

$$
2\times4=8\text{ 条序列}
$$

输入 token 数为：

$$
8\times256=2048
$$

100 次更新约处理：

$$
100\times2048=204800\text{ 个输入 token}
$$

本脚本使用同长 labels 并由模型内部移位，每条 256-token 序列通常有 255 个有效预测目标。因此，在相同假设下：

$$
100\times2\times4\times255=204000\text{ 个 loss 位置}
$$

验证前向不计入这里的训练量。最后一个 batch、梯度累积边界、多设备运行等情况会影响实际计数。

**100 个 step 指 100 次优化器更新，不是 100 篇文档，也不是 100 个 token。** 在满批情况下通常对应约 400 个训练 micro-batch。训练预算按 step 控制时，数据还可能被多次遍历。

### 10.8 运行后可以观察什么

脚本会输出设备、参数量、训练与验证块数，以及训练前后的验证结果；训练期间也会记录 loss。

默认输出目录中的主要内容：

| 路径 | 内容 |
| --- | --- |
| `tiny-pretrain/checkpoint-*` | Trainer 保存的训练 checkpoint |
| `tiny-pretrain/final/` | 模型与 Tokenizer 导出 |
| `tiny-pretrain/experiment.json` | 参数、数据来源、部分依赖版本和实验元信息 |

默认在约第 50、100 步保存 checkpoint，并最多保留两个。

脚本没有提供自动续训的命令行入口，而且会拒绝向非空输出目录重新启动。框架保存了 checkpoint，不代表再次执行原命令就会自动恢复；续训需要增加 `resume_from_checkpoint` 等相应入口。[16][r16]

### 10.9 验证范围与教学局限

本次整理对原始脚本完成了 Python 静态语法检查，没有实际下载 FineWeb-Edu 或执行训练，因此没有实测 loss、耗时和硬件性能结果。

脚本保留了这些简化：

- 每篇文档只保留前 4096 tokens；每个集合末尾不足一个块的 token 被丢弃。
- 不在相邻训练块之间额外保留一个重叠 token，跨块边界的预测转移因此未被完整覆盖。
- 只做精确去重，没有完整质量筛选、近重复去重和污染检查。
- EOS 分隔文档，但不隔离跨文档 Attention。
- 未固定依赖、数据集和 Tokenizer 的 revision；正式实验应固定并记录这些版本。

小实验用于理解机制，不能据此判断大规模预训练的最终模型质量或性能。

## 11. 工业数据路径：Megatron 的预处理与读取

### 11.1 为什么要离线分词

小规模实验可以启动时读取文本并分词；大规模训练通常希望将昂贵或重复的数据加工提前完成，让训练节点高效读取 token 序列。

Megatron 的常见路径是：JSONL 文本经过离线 Tokenization，形成二进制 token 数据与索引，再由训练 DataLoader 读取。[19][r19]

| 文件 | 作用 |
| --- | --- |
| `.bin` | 保存 token 化后的序列数据 |
| `.idx` | 保存索引信息，支持定位与读取 |

**这里的 `.bin` 是训练数据，不是模型权重。** 后缀本身不能说明文件在整个系统中的角色。

### 11.2 预处理命令示意

以下示例假设已经安装对应版本的 Megatron，并在包含 `tools/preprocess_data.py` 的项目目录中操作：

```bash
python tools/preprocess_data.py \
  --input corpus.jsonl \
  --json-keys text \
  --output-prefix /data/edu \
  --tokenizer-type HuggingFaceTokenizer \
  --tokenizer-model /data/tokenizer \
  --workers 8 \
  --append-eod
```

命令中的文件和 Tokenizer 路径需要替换成实际路径。具体选项以所用版本为准；正文示意依据官方预处理文档。[19][r19]

常见输出文件可能带有字段和切分级别后缀，例如：

```text
edu_text_document.bin
edu_text_document.idx
```

应根据实际输出引用前缀，不应只凭示意文件名硬编码。

### 11.3 Megatron Bridge 的数据配置示意

```python
from megatron.bridge.training.config import GPTDatasetConfig

dataset = GPTDatasetConfig(
    seq_length=2048,
    data_path="/data/edu_text_document",
    split="998,1,1",
    random_seed=42,
    reset_attention_mask=False,
    reset_position_ids=False,
    eod_mask_loss=False,
)
```

`data_path` 使用不带 `.bin` 或 `.idx` 的前缀，`split` 表示训练／验证／测试划分比例。示例不是完整训练启动脚本，只是整个配置中的数据部分。[11][r11]

框架的划分参数也不能替代前置的近重复隔离和数据污染检查。

### 11.4 这一层与存储系统有什么关系

训练节点是否能及时拿到下一批数据，与分片组织、缓存、顺序／随机读取、索引构建和共享存储吞吐有关。

因此，预训练基础设施的重要工作包括数据供给和 checkpoint I/O。它们与 Agent Sandbox 的命令执行接口属于不同职责。

## 12. 多机多卡、显存与训练量计算

### 12.1 为什么模型权重放得下，仍然可能训不动

训练时通常还需要保存梯度、优化器状态、反向传播使用的激活，以及通信缓冲区等。具体占用取决于精度、优化器、分片方式和激活重计算策略。[15][r15]

例如，仅估算一个 3B 模型的 BF16 参数原始存储：

$$
3\times10^9\times2\text{ bytes}=6\text{ GB}
$$

这里采用十进制 GB，约等于 5.59 GiB。它只计算参数，不表示 6 GB 显存足够训练这个模型。

### 12.2 DP、TP、PP 与 FSDP

| 方式 | 分工方式 | 对数据的含义 |
| --- | --- | --- |
| DP：数据并行 | 多个训练副本处理不同数据并同步训练信息 | 增加同时处理的不同样本数 |
| TP：张量并行 | 将同一层中的部分张量计算分到不同设备 | 多张卡共同处理模型副本中的样本 |
| PP：流水线并行 | 将模型的不同层分到不同设备 | 样本在不同层所在设备之间流动 |
| FSDP | 在数据并行组中分片参数、梯度和优化器状态 | 保留数据并行语义，同时降低每卡状态占用 |

Megatron 支持多种并行方式组合；FSDP 的核心是训练状态分片。更复杂的模型还可能使用上下文并行、专家并行等，这里先不展开。[20][r20] [15][r15]

### 12.3 global batch 不能直接乘总 GPU 数

以下是只考虑 DP、TP、PP 的教学配置，不是某个模型的硬件推荐：

| 配置 | 数值 |
| --- | ---: |
| GPU 总数 | 32 |
| TP | 2 |
| PP | 2 |
| DP | 8 |

满足：

$$
32=2\times2\times8
$$

再设每个数据并行副本的 micro-batch 为 2 条序列，梯度累积 16 次：

$$
B_{\mathrm{global}}
=B_{\mathrm{micro}}\times N_{\mathrm{accum}}\times N_{\mathrm{DP}}
$$

$$
B_{\mathrm{global}}=2\times16\times8=256
$$

每次参数更新汇总 256 条序列。TP 和 PP 的设备是在共同承担模型计算，不应再乘入不同样本数。

### 12.4 每步 token 数和总步数

如果每条序列长 2048，按输入 token 口径计算：

$$
T_{\mathrm{step}}=256\times2048=524288
$$

若训练预算是 100B tokens，忽略未满 batch、padding 等差异：

$$
N_{\mathrm{steps}}
\approx\frac{100\times10^9}{524288}
\approx190735
$$

这些是教学计算，不是实际集群性能测量。有效 loss 位置还会受到标签移位和 mask 影响。

| 术语 | 描述的维度 |
| --- | --- |
| Parameters | 模型有多少参数 |
| Micro-batch | 一次局部前向／反向处理多少条序列 |
| Gradient accumulation | 汇总多少次局部梯度后更新参数 |
| Global batch | 一次参数更新合计处理多少条序列 |
| Sequence length | 每条输入序列的长度 |
| Optimizer step | 参数更新次数 |
| Consumed tokens | 累计处理的 token 数，须说明统计口径 |
| Epoch | 对定义的数据集遍历一轮；不一定是大规模预训练的主要预算单位 |

## 13. 训练产物、checkpoint 与效果评估

### 13.1 模型导出与训练 checkpoint

| 产物 | 主要内容 | 典型用途 |
| --- | --- | --- |
| 模型导出 | 模型结构配置、权重、Tokenizer | 推理、转换格式、作为下一个训练阶段的初始化 |
| 训练 checkpoint | 权重及优化器、调度器、随机状态、训练步数等 | 恢复中断的训练 |
| 数据与实验记录 | 数据版本、配方、代码版本、环境、采样进度等 | 分析和复现实验 |

可恢复训练还需要正确处理数据读取或采样进度。具体保存哪些状态、怎样恢复，由训练框架和数据加载器决定。Megatron Bridge 明确区分只用权重初始化与完整训练状态恢复。[21][r21]

只保存权重后重新创建优化器，当然可以继续训练，但这与恢复原来的训练过程不是同一回事。

即使保存了较完整的状态，跨硬件或改变并行布局，也不必然逐 bit 复现完全相同的数值结果。

### 13.2 训练 checkpoint 与 Sandbox checkpoint

两者都叫 checkpoint，但保存对象不同：

| 类型 | 主要保存或恢复的对象 |
| --- | --- |
| 模型训练 checkpoint | 参数、优化器、训练进度、随机状态等 |
| Sandbox／进程／虚拟机 checkpoint | 环境、进程、内存、文件系统或设备相关状态，取决于实现 |

模型恢复训练通常不需要通过恢复整个 Agent Sandbox 来实现。反过来，恢复一个任务执行环境，也不代表模型训练参数被恢复到同一时刻。

### 13.3 怎样判断训练有没有改善模型

应该同时观察不同层面的指标：

| 维度 | 观察对象 | 可以帮助回答的问题 |
| --- | --- | --- |
| 训练拟合 | 训练 loss | 模型是否在拟合当前训练数据 |
| 泛化 | 独立验证 loss | 对未用于参数更新的数据是否更好 |
| 任务能力 | 语言、知识、数学、代码等评测 | 能否完成实际目标任务 |
| 系统性能 | 吞吐、显存、通信、数据等待时间 | 计算资源是否被有效使用 |
| 稳定性 | loss 异常、梯度异常、任务中断、恢复情况 | 训练是否稳定可靠 |

如果交叉熵按自然对数计算，可以用困惑度表达同一类语言建模结果：

$$
\mathrm{PPL}=\exp(\mathcal{L})
$$

比较 loss 或 PPL 时，需要保持 Tokenizer、数据、mask 和评测口径一致。训练 loss 降低，不自动代表代码测试通过率或 Agent 任务成功率提高。

LightEval 这类工具可以组织独立任务评测。[14][r14] 如果评测要求执行模型生成的代码，则会进入执行环境的职责范围；这一点将在 Sandbox 章节说明。

## 14. Pretrain、CPT、SFT 和 RL 的关系

### 14.1 先按训练目标和数据理解

| 阶段 | 常见起点 | 主要数据或反馈 | 常见目标 |
| --- | --- | --- | --- |
| 从零 Pretrain | 新初始化参数 | 大规模文本、代码等 | 建立广泛的基础能力 |
| CPT：继续预训练 | 已有模型权重 | 新领域、新语言或新配方语料 | 继续适应数据分布和补充能力 |
| SFT：监督微调 | 通常是已有模型 | 指令、回答、对话、工具使用示范 | 学习期望的任务行为和输出方式 |
| RL：强化学习 | 通常是已有模型 | 采样结果、动作轨迹及对应反馈 | 根据奖励信号优化行为或任务表现 |

这是理解常见工程路线的概括，实际项目可能混合数据或划分更多阶段。

### 14.2 Pretrain 和 SFT 都可以使用 next-token loss

区别不能只看是不是交叉熵，而应结合初始化、数据分布、训练目的和哪些位置参与 loss。

例如，SFT 可以只对 assistant 回答计算损失，让用户消息作为上下文。TRL 的 `SFTTrainer` 提供 assistant-only 和 completion-only 等配置。[22][r22]

但“只训练 assistant token”是常见配置，不是所有 SFT 必须遵守的唯一定义。

### 14.3 `from_pretrained()` 不能决定训练阶段

这个 API 表示加载已有参数。随后可以：

- 用普通文本做继续预训练。
- 用指令或对话示范做 SFT。
- 进入 RL 训练流程。
- 仅进行推理，不更新任何参数。

因此，应该看加载之后的数据和训练目标，而不是只看初始化 API。

### 14.4 常见阶段关系

一个项目可以先完成从零预训练，再选择继续预训练、SFT、偏好优化或 RL 等后续阶段。不是所有项目都必须经历相同顺序，也不必然包含每个阶段。

预训练获得的 Base Model 与完整 Agent 系统也有区别：Agent 还需要任务编排、工具、状态管理和环境交互。

## 15. 预训练是否需要 Sandbox

### 15.1 核心结论

**标准文本／代码预训练的参数更新闭环，不需要接入 Agent Sandbox。**

这里的 Sandbox 指供模型或 Agent 执行命令、代码、文件操作等动作的隔离环境。标准语言建模的监督信号已经存在于文本中，可以直接计算 loss，不需要先执行动作获得反馈。[1][r1]

因此，在模型、Tokenizer 和算力环境已确定的前提下，可以将核心工作概括为：

> 用训练框架按照指定数据配方持续读取语料，计算预测误差，并更新模型参数。

### 15.2 代码预训练不等于执行代码

对于下面的训练文本：

```python
def add(a, b):
    return a + b
```

训练过程不要求运行 `add(1, 2)`，也不要求调用 `pytest`。它可以把代码直接视作 token 序列，学习后续内容的概率分布。

如果语料中的代码存在错误，next-token 训练仍可能学习到这段文本。是否在入库之前执行验证，是数据生产环节的选择。

### 15.3 Sandbox 可以用于数据合成与验证

下面是一种可以设计的数据生产流程，不是所有预训练项目的固定步骤：

```mermaid
flowchart TD
    A[种子任务] --> B[模型或 Agent 产生代码与轨迹]
    B --> C[Sandbox 执行并收集结果]
    C --> D{是否满足数据准入条件}
    D -->|通过| E[保存文本或轨迹样本]
    D -->|未通过| F[记录失败原因并调整]
    F --> B
    E --> G[离线训练任务]
```

Sandbox 负责执行和反馈，数据流水线负责筛选与保存。后续训练读取已经存好的样本时，不必再次执行这些代码。

同一批执行记录也不必原样进入所有训练阶段：用于继续预训练时可能整理为文本，用于 SFT 时可能保留对话和工具调用结构，用于 RL 时则还需要符合算法要求的轨迹与反馈信息。

### 15.4 Sandbox 可以用于代码能力评测

评测模型生成的函数能否通过测试，需要执行候选代码。此时隔离执行环境承担与训练本身不同的职责。

HumanEval 的官方历史实现就通过执行测试评估代码，并明确说明运行模型生成的代码应使用可靠的安全沙箱。这里用它说明执行评测的性质，不将该仓库视为当前维护中的部署推荐。[23][r23]

**只执行测试并汇报成绩，属于评测；把相应结果进一步组织成训练信号并更新参数，才进入相应训练闭环。**

### 15.5 离线 Agent SFT 通常也不需要重跑 Sandbox

假设轨迹已经保存了以下内容：

| 角色 | 示例内容 |
| --- | --- |
| User | 修复某个函数的行为 |
| Assistant | 发起查看文件的工具调用 |
| Tool | 返回文件内容 |
| Assistant | 发起修改或测试命令 |
| Tool | 返回执行结果 |
| Assistant | 总结修改 |

离线 SFT 可以直接读取这条已有轨迹，将相应消息序列化并计算指定位置的 loss。工具返回内容可以是已经记录下来的文本，不需要重新创建当时的执行环境。[22][r22]

也就是说，**训练数据来自 Sandbox，不代表消费这些数据的每一次参数更新都需要 Sandbox。**

### 15.6 Agentic RL 中的交互角色

对于需要修改仓库、执行测试或操作终端的 Agentic RL，模型要在当前策略下采取动作，并接收环境反馈。此时执行环境进入轨迹采集过程。

```mermaid
flowchart TD
    T[任务与初始状态] --> H[Agent Harness]
    H -->|上下文| I[SGLang 等推理服务]
    I -->|动作或回答| H
    H -->|执行工具动作| S[Sandbox 与工具]
    S -->|输出与环境反馈| H
    H -->|轨迹和任务结果| R[Verifier 或 Reward]
    R -->|轨迹与奖励信号| U[AReaL 等训练系统]
    U -->|同步更新后的权重| I
```

这是职责示意，不限定同步还是异步训练，也不要求每次权重更新都重启推理服务。SGLang 主要承担推理服务，AReaL 组织相关 RL 训练流程。[24][r24] [25][r25]

Sandbox 负责动作执行和环境状态；Verifier／Reward 负责依据任务规则评价结果。二者可以部署在一起，但职责不应混淆。

### 15.7 RL 也不是一律需要 Sandbox

如果奖励来自答案字符串校验、偏好模型评分，且无需执行代码或操作外部环境，RL 不一定需要 Agent Sandbox。

判断方法是看**这个环节是否需要执行模型动作、维护环境状态并获取相应反馈**，而不是只看它被称为 Pretrain、SFT 还是 RL。

### 15.8 训练容器与 Agent Sandbox 的区别

| 比较项 | 训练任务运行容器 | Agent Sandbox |
| --- | --- | --- |
| 主要承载对象 | PyTorch、Megatron 等训练程序 | 模型或 Agent 发起的动作与任务环境 |
| 主要目的 | 环境封装、资源调度与运行隔离 | 执行工具、隔离动作、管理任务状态 |
| 是否提供训练监督 | 容器本身不提供 | 环境结果可以被用于评测、筛选或奖励 |
| 典型生命周期 | 跟随训练作业或工作进程 | 跟随任务、轨迹或分支，取决于平台设计 |

两者底层都可能使用容器或虚拟化技术，但在系统中的角色不同。

### 15.9 Sandbox 需求对照表

| 环节 | 是否必须接入 Agent Sandbox | 原因 |
| --- | --- | --- |
| 标准文本／代码预训练更新 | 不需要 | 标签来自语料自身 |
| 普通领域继续预训练 | 不需要 | 仍可直接进行语言建模 |
| 离线 SFT 参数更新 | 通常不需要 | 已有示范或轨迹可以直接读取 |
| 纯文本合成 | 不一定 | 只生成文本时未必需要动作执行 |
| 执行式代码合成与验证 | 通常需要隔离执行环境 | 要运行候选代码或测试 |
| 代码执行评测 | 需要适当隔离的执行环境 | 评分依赖实际运行结果 |
| 终端／仓库任务的 Agentic RL 采样 | 通常需要任务环境 | 必须执行动作并获得反馈 |
| 无环境动作的回答级 RL | 不一定 | 奖励可以直接从回答计算 |

“需要隔离执行环境”不一定意味着必须调用某一个独立 Sandbox 平台服务，也可以由评测器或训练系统内部提供。

## 16. 从基础设施视角理解整套系统

可以把整个系统理解为几类协作服务，而不是把 Sandbox 当作一切训练的统一入口：

| 系统 | 主要输入 | 主要输出 | 核心工程关注点 |
| --- | --- | --- | --- |
| 数据系统 | 原始文本、代码、采样轨迹 | 有版本的训练语料与配方 | 清洗、去重、质量、分片、供给吞吐 |
| 训练系统 | 模型配置、权重、语料或轨迹 | 更新后的参数与训练状态 | 计算、通信、显存、稳定性、恢复 |
| 推理系统 | 权重与输入上下文 | token、动作或回答 | 延迟、吞吐、缓存、权重同步 |
| Agent Harness | 任务、模型输出与工具反馈 | 交互轨迹和任务结果 | 执行循环、上下文、重试、预算、终止条件 |
| Sandbox／环境系统 | 动作与初始任务状态 | 执行输出和环境变化 | 隔离、并发、状态、生命周期、可复现性 |
| 评测／奖励系统 | 候选答案、轨迹与任务结果 | 指标、判定或奖励 | 评判规则、可靠性、口径和数据隔离 |

这一表格是基于前述机制的工程分工归纳，不意味着每家公司都应拆成同样数量的服务。

对预训练基础设施，工作重点通常更接近数据读取、加速器利用率、分布式通信、训练稳定性和 checkpoint；对需要工具执行的 Agent 数据合成、评测与 RL，Sandbox 和 Harness 才直接承接任务执行与反馈采集。

## 17. 关键概念与常见误解

### 17.1 关键概念速查

| 概念 | 简明解释 |
| --- | --- |
| Pretrain | 通过较广泛数据学习基础表示与能力；本文聚焦因果语言建模 |
| Base Model | 基础训练阶段产出的模型，可用于后续训练或直接续写 |
| Tokenizer | 将文本与 token ID 相互转换的规则和工具 |
| Token | 模型处理的离散单位，不必等于字或词 |
| Logits | 模型给各个候选 token 的未归一化分数 |
| Loss | 衡量当前预测与训练目标偏差的数值 |
| Gradient | loss 对参数的局部变化率 |
| Optimizer | 根据梯度和自身状态更新参数的算法 |
| Causal Mask | 阻止当前位置访问未来输入 |
| Loss Mask | 指定哪些目标位置参与损失计算 |
| Checkpoint | 某一时刻保存的模型或训练状态，需要说明保存范围 |
| CPT | 从已有模型出发继续预训练 |
| SFT | 根据示范数据进行监督微调 |
| Rollout | 使用策略完成采样或交互并记录过程 |
| Sandbox | 承载任务动作的隔离执行环境 |
| Harness | 组织模型调用、工具执行、上下文和任务生命周期的程序 |

### 17.2 常见误解纠正

| 误解 | 更准确的理解 |
| --- | --- |
| 有模型结构就有模型能力 | 参数还需要通过训练学习 |
| 自监督就是没有标签 | 标签由数据自身构造 |
| Tokenizer 来自已有模型就不算从零训练 | Tokenizer 与神经网络参数是不同对象 |
| 预训练必须先生成答案再打分 | 标准 next-token 训练直接计算真实目标概率 |
| 输入整个序列会泄露答案 | 因果 mask 限制每个预测位置的可见范围 |
| `labels=input_ids` 是让模型抄输入 | 内部移位后，预测与目标错开一位 |
| 调用 `backward()` 就更新了参数 | 还需要优化器执行更新 |
| 代码预训练必须运行所有代码 | 通常可以直接把代码当作文本序列 |
| EOS 自动隔离两篇文档 | 是否隔离取决于 Attention 等配置 |
| 训练 token 数等于不重复语料量 | 重复采样也计入累计训练量 |
| 全局 batch 总是乘全部 GPU | 模型并行设备不额外增加不同样本数 |
| 权重文件能完全恢复训练 | 完整恢复通常还需要其他训练状态 |
| SFT 一定要先让模型做错，再逐条纠正 | 离线 SFT 可以直接学习已有示范 |
| 训练数据从 Sandbox 来，训练时就必须调用 Sandbox | 数据生产与数据消费是不同环节 |
| 所有 RL 都必须接入 Sandbox | 是否需要取决于是否涉及环境动作与执行反馈 |
| 训练跑在容器中就是 Agent Sandbox | 两者承载对象和系统职责不同 |

**掌握这些边界之后，就可以把“模型怎样学习”和“Agent 怎样与环境互动”分别理解，再判断它们在数据合成、评测和 RL 中如何连接。**

---

## 附录：完整教学脚本

以下为前面提供的 `tiny_pretrain.py` 原始代码，完整收录以便单独保存。代码已通过静态语法检查；本次整理未执行真实训练。运行方式、输出与局限见第 10 节。

```python
#!/usr/bin/env python3
"""用 FineWeb-Edu 的少量文本，从随机权重开始训练一个约 16M 参数的 GPT。

安装依赖（PyTorch 应根据自己的 CPU / CUDA / macOS 环境安装）：
    python -m pip install torch transformers datasets accelerate

运行：
    python tiny_pretrain.py --documents 512 --steps 100

教学边界：
- 只复用 GPT-2 tokenizer，不下载或加载 GPT-2 模型权重。
- 默认使用 FP32，设备由 Transformers Trainer 自动选择。
- 只抽取少量文档；每篇最多保留 4096 tokens，剩余部分被截断。
- 先去除完全重复文档、划分训练/验证集，再在各自集合内拼接和切块。
- EOS 分隔文档，但不会强制阻断跨文档 attention。
- 这不是完整的数据清洗、近似去重、污染检查或工业级可复现方案。
- 正式实验应固定依赖版本，以及数据集和 tokenizer 的 revision。

参考：
https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
https://huggingface.co/learn/llm-course/en/chapter7/6
https://huggingface.co/docs/transformers/main_classes/trainer
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

try:
    import torch
    import transformers
    import datasets
    from datasets import Dataset, load_dataset
    from transformers import (
        AutoTokenizer,
        GPT2Config,
        GPT2LMHeadModel,
        Trainer,
        TrainingArguments,
        set_seed,
    )
except ImportError as exc:
    raise SystemExit(
        "缺少依赖。请先在独立 Python 环境安装适合设备的 PyTorch，"
        "再安装 transformers datasets accelerate。\n"
        f"原始错误：{exc}"
    ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=int, default=512)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seq-length", type=int, default=256)
    parser.add_argument("--doc-max-tokens", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("tiny-pretrain"))
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    args = parser.parse_args()
    if args.documents < 40:
        parser.error("--documents 至少为 40，以便保留独立验证文档。")
    for name in ("steps", "seq_length", "doc_max_tokens", "batch_size", "grad_accum"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} 必须大于 0。")
    if args.seq_length < 2:
        parser.error("--seq-length 至少为 2，才能计算 next-token loss。")
    return args


def collect_documents(count: int) -> Dataset:
    stream = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )
    rows: list[dict[str, str]] = []
    seen: set[bytes] = set()
    # 有限扫描，避免因空文档或重复文档无限制读取整个数据源。
    for record in itertools.islice(stream, count * 10):
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        text = text.strip()
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        if digest in seen:
            continue
        seen.add(digest)
        rows.append({"text": text})
        if len(rows) == count:
            break
    if len(rows) < 40:
        raise RuntimeError("没有读到足够的有效文档，请检查网络或数据源。")
    return Dataset.from_list(rows)


def pack_documents(
    split: Dataset, tokenizer: Any, seq_length: int, doc_max_tokens: int
) -> Dataset:
    token_ids: list[int] = []
    for text in split["text"]:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,  # 只为限制教学实验规模，正式预训练应设计完整切块流程。
            max_length=doc_max_tokens,
        )
        token_ids.extend(encoded["input_ids"])
        token_ids.append(tokenizer.eos_token_id)
    usable = len(token_ids) // seq_length * seq_length
    if usable == 0:
        raise RuntimeError("token 数量不足一个训练块；请增加文档数或缩短 seq-length。")
    return Dataset.from_dict(
        {"input_ids": [token_ids[i:i + seq_length] for i in range(0, usable, seq_length)]}
    )


def collate(rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    # 所有块等长，不使用 padding，因此这里无需 padding attention_mask。
    x = torch.tensor([row["input_ids"] for row in rows], dtype=torch.long)
    # GPT2LMHeadModel 内部进行标签移位；不要在这里再手动移位。
    # 不按 eos_token_id 屏蔽标签，真实 EOS 仍然参与训练。
    return {"input_ids": x, "labels": x.clone()}


def main() -> None:
    args = parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("输出目录非空。请使用新的 --output，避免覆盖已有实验。")
    args.output.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    if tokenizer.eos_token_id is None:
        raise RuntimeError("这个实验需要 tokenizer 提供 eos_token_id。")
    tokenizer.pad_token = tokenizer.eos_token

    documents = collect_documents(args.documents)
    splits = documents.train_test_split(test_size=0.05, seed=args.seed)
    train_data = pack_documents(splits["train"], tokenizer, args.seq_length, args.doc_max_tokens)
    eval_data = pack_documents(splits["test"], tokenizer, args.seq_length, args.doc_max_tokens)

    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=args.seq_length,
        n_ctx=args.seq_length,
        n_embd=256,
        n_layer=4,
        n_head=4,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=False,
    )
    # 关键：构造随机初始化模型，而不是 GPT2LMHeadModel.from_pretrained("gpt2")。
    model = GPT2LMHeadModel(config)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    interval = max(1, args.steps // 2)
    training_args = TrainingArguments(
        output_dir=str(args.output),
        max_steps=args.steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=3e-4,
        warmup_steps=min(10, args.steps // 10),
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        weight_decay=0.1,
        max_grad_norm=1.0,
        logging_steps=min(10, args.steps),
        eval_strategy="steps",
        eval_steps=interval,
        save_strategy="steps",
        save_steps=interval,
        save_total_limit=2,
        prediction_loss_only=True,
        report_to="none",
        push_to_hub=False,
        fp16=False,
        bf16=False,
        use_cpu=args.cpu,
        dataloader_pin_memory=False,
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        data_collator=collate,
    )
    print(f"Device: {training_args.device}")
    print(f"Parameters: {parameter_count:,}")
    print(f"Train blocks: {len(train_data):,}; validation blocks: {len(eval_data):,}")
    print("Before training:", trainer.evaluate())
    trainer.train()
    print("After training:", trainer.evaluate())
    export_dir = args.output / "final"
    trainer.save_model(str(export_dir))
    tokenizer.save_pretrained(str(export_dir))
    metadata = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "parameter_count": parameter_count,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "datasets_version": datasets.__version__,
        "dataset": "HuggingFaceFW/fineweb-edu",
        "dataset_config": "sample-10BT",
        "tokenizer": "gpt2",
        "model_initialization": "random weights; no pretrained model weights loaded",
        "train_blocks": len(train_data),
        "validation_blocks": len(eval_data),
    }
    (args.output / "experiment.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Model/tokenizer export: {export_dir}")
    print("完整训练状态在 checkpoint-* 中；final 目录是模型/分词器导出，不含优化器状态。")


if __name__ == "__main__":
    main()
```

## 参考资料

正文中的编号对应下列原始资料。链接主要来自框架官方文档、数据卡、论文与官方仓库。软件 API 会随版本变化，执行实验时应记录版本；这里保留原始脚本，不声称已验证当前所有依赖组合。

### 基础原理与训练 API

1. [Hugging Face：Training a causal language model from scratch][r1]。
2. [Transformers：GPT-2 模型文档，包含初始化与 labels 移位说明][r2]。
3. [PyTorch：CrossEntropyLoss][r3]。
4. [PyTorch：A Gentle Introduction to torch.autograd][r4]。
5. [PyTorch：AdamW][r5]。
6. [Vaswani 等：Attention Is All You Need][r6]。

### 数据与训练配方

7. [FineWeb-Edu 官方数据卡][r7]。
8. [FineWeb2 官方数据卡][r8]。
9. [FineMath 官方数据卡][r9]。
10. [DataTrove 官方仓库][r10]。
11. [Megatron Bridge：Data Preparation][r11]。
12. [Nanotron 官方仓库][r12]。
13. [Megatron Bridge 官方文档][r13]。
14. [LightEval 官方仓库][r14]。
15. [PyTorch：Fully Sharded Data Parallel 教程][r15]。
16. [Transformers：Trainer][r16]。
17. [Hugging Face：SmolLM3 公开训练报告][r17]。
18. [Hugging Face Datasets：Streaming][r18]。
19. [Megatron Core 0.16.0：Data Preparation][r19]。
20. [Megatron Bridge：Parallelisms Guide][r20]。
21. [Megatron Bridge：Checkpointing][r21]。

### SFT、推理、RL 与执行评测

22. [TRL：SFT Trainer][r22]。
23. [OpenAI HumanEval：官方历史评测实现与执行隔离说明][r23]。
24. [SGLang 官方文档][r24]。
25. [AReaL 官方仓库][r25]。

[r1]: https://huggingface.co/learn/llm-course/en/chapter7/6
[r2]: https://huggingface.co/docs/transformers/en/model_doc/gpt2
[r3]: https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
[r4]: https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html
[r5]: https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html
[r6]: https://arxiv.org/abs/1706.03762
[r7]: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
[r8]: https://huggingface.co/datasets/HuggingFaceFW/fineweb-2
[r9]: https://huggingface.co/datasets/HuggingFaceTB/finemath
[r10]: https://github.com/huggingface/datatrove
[r11]: https://docs.nvidia.com/nemo/megatron-bridge/latest/training/data-preparation.html
[r12]: https://github.com/huggingface/nanotron
[r13]: https://docs.nvidia.com/nemo/megatron-bridge/latest/
[r14]: https://github.com/huggingface/lighteval
[r15]: https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html
[r16]: https://huggingface.co/docs/transformers/main_classes/trainer
[r17]: https://huggingface.co/blog/smollm3
[r18]: https://huggingface.co/docs/datasets/stream
[r19]: https://docs.nvidia.com/megatron-core/developer-guide/0.16.0/user-guide/data-preparation.html
[r20]: https://docs.nvidia.com/nemo/megatron-bridge/latest/parallelisms.html
[r21]: https://docs.nvidia.com/nemo/megatron-bridge/latest/training/checkpointing.html
[r22]: https://huggingface.co/docs/trl/en/sft_trainer
[r23]: https://github.com/openai/human-eval
[r24]: https://docs.sglang.io/
[r25]: https://github.com/areal-project/AReaL

