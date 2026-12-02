# 从开源大模型到 RLHF：理解 Tokenizer、Embedding 与后训练链路

前面的章节分别讲过子词分词器、嵌入、GPT 架构和 Transformer 架构。现在我们把这些知识连起来，看一个更接近真实工程的问题：

如果我们拿到一个开源大模型，想继续做后训练，尤其是 RLHF，那么到底需要理解哪些组件？Tokenizer 和 embedding 在其中扮演什么角色？所谓“开源模型”到底开源了什么？

这篇笔记会从最朴素的文本输入开始，一步步走到现代大模型训练和 RLHF。

## 一句话总览

现代文本大模型并不直接“看见”文字。它看到的是一串数字 ID，而这些数字 ID 会被转换成向量，再进入 Transformer 这样的神经网络。

完整链路可以写成：

```text
文本
  -> tokenizer
  -> token ids
  -> embedding layer
  -> Transformer
  -> logits
  -> 预测下一个 token
```

训练时也是这个顺序。RLHF 时也是这个顺序。推理时仍然是这个顺序。

差别只在于：训练目标、数据格式、奖励信号和参数更新方式不同。

## 为什么必须先 Tokenize

神经网络只能处理数字，不能直接处理“你好”“write a function”“fix this bug”这样的原始文本。

所以第一步必须把文本转换成 token：

```text
"I love deep learning"
  -> ["I", " love", " deep", " learning"]
  -> [40, 3021, 5655, 6975]
```

这里的 `40`、`3021`、`5655`、`6975` 只是例子。真实 ID 取决于具体模型的 tokenizer。

关键点是：token ID 本身没有天然含义，它只是词表里的索引。模型真正学到的是“这个 ID 对应的 embedding 向量应该是什么样子”。

## Tokenizer 做了两件事

Tokenizer 主要负责两件事：

1. 把文本切成 token。
2. 把每个 token 映射成 token ID。

比如同一句话：

```text
large language models
```

不同模型可能切成：

```text
["large", " language", " models"]
```

也可能切成：

```text
["large", " lang", "uage", " models"]
```

还可能在中文、代码、数字、emoji、空格、换行上有完全不同的处理。

这就是为什么 tokenizer 不是一个无关紧要的预处理工具。它决定了模型接收世界的基本颗粒度。

## Embedding 什么时候发生

Tokenizer 之后，模型拿到的是 token ID：

```text
[40, 3021, 5655, 6975]
```

但是 Transformer 不能直接对这些整数做语义计算。它需要向量。

于是 embedding layer 会把每个 token ID 查表成一个向量：

```text
40   -> [0.12, -0.08, 0.31, ...]
3021 -> [0.04,  0.19, -0.22, ...]
5655 -> [-0.15, 0.07, 0.44, ...]
6975 -> [0.28, -0.10, 0.03, ...]
```

这个表就是 embedding matrix。它的形状通常是：

```text
vocab_size x hidden_size
```

如果一个模型的词表大小是 `32000`，隐藏维度是 `4096`，那么 token embedding 矩阵大约是：

```text
32000 x 4096
```

每一行对应一个 token ID 的向量。

## Tokenizer 和 Embedding 为什么必须对齐

这是理解开源模型后训练的核心。

假设原模型中：

```text
token id 100 = "cat"
```

那么 embedding matrix 的第 `100` 行，就是模型训练过程中学到的 `"cat"` 的向量。

如果你换了一个 tokenizer，导致：

```text
token id 100 = "def"
```

那么模型仍然会查 embedding matrix 的第 `100` 行，但它以为自己拿到的是 `"cat"` 的语义向量。输入语义就错位了。

这就是为什么后训练时不能随便换 tokenizer。

更准确地说：

```text
tokenizer 的 token -> id 映射
必须和
embedding matrix 的行号 -> 向量语义
严格匹配
```

否则模型不是“稍微不准”，而是输入层就乱了。

## 现代大模型训练的基本流程

预训练阶段通常是让模型做下一个 token 预测。

比如训练文本是：

```text
The capital of France is Paris.
```

Tokenizer 后得到：

```text
[The, capital, of, France, is, Paris, .]
```

训练目标大致是：

```text
看到 [The]                  -> 预测 capital
看到 [The, capital]         -> 预测 of
看到 [The, capital, of]     -> 预测 France
看到 [The, capital, of, France] -> 预测 is
```

模型输出的是每个位置上“下一个 token 是谁”的概率分布。这个分布的大小等于词表大小。

如果词表有 `32000` 个 token，那么模型每一步都会输出一个长度为 `32000` 的 logits 向量。

```text
Transformer hidden state
  -> lm_head
  -> logits over vocab
  -> softmax
  -> next-token probabilities
```

这也是 tokenizer 和词表大小会影响模型计算方式的原因。

## 拿到开源大模型时，开源的到底是什么

一个真正可用的开源大模型，通常不只是一份权重文件。至少需要这些东西一起出现。

1. 模型权重。

常见文件包括：

```text
model.safetensors
model-00001-of-00004.safetensors
pytorch_model.bin
```

权重里包含 Transformer 层、embedding、输出头等参数。

2. 模型配置。

常见文件是：

```text
config.json
```

里面会描述模型架构，例如：

```text
hidden_size
num_hidden_layers
num_attention_heads
intermediate_size
max_position_embeddings
rope_theta
vocab_size
```

没有这些配置，框架不知道应该用什么结构去加载权重。

3. Tokenizer 文件。

常见文件包括：

```text
tokenizer.json
tokenizer.model
vocab.json
merges.txt
special_tokens_map.json
tokenizer_config.json
```

这些文件定义文本如何变成 token ID。

4. 生成配置。

常见文件是：

```text
generation_config.json
```

它会记录推理时常用的参数，例如：

```text
temperature
top_p
top_k
eos_token_id
pad_token_id
```

5. 使用说明与许可证。

常见是模型卡、README 和 license。它们会说明模型能否商用、如何引用、适用场景、限制和风险。

所以，开源大模型更像是一套“可复现加载和使用的模型包”，而不只是一份 checkpoint。

## Base Model、SFT Model 和 RLHF Model 的区别

开源模型经常会有不同版本。理解这些版本，对后训练很重要。

`Base Model` 是主要通过大规模文本预训练得到的模型。它很会续写文本，但不一定会稳定地遵循指令。

`SFT Model` 是经过监督微调的模型。训练数据通常是 instruction-response 格式，例如用户问问题，assistant 给答案。它更会“像聊天助手一样回答”。

`RLHF Model` 是在 SFT 的基础上进一步用人类偏好或奖励模型优化过的模型。它通常更符合人类偏好，比如更有帮助、更安全、更少胡说。

一个常见训练路线是：

```text
大量无标注文本
  -> 预训练
  -> base model
  -> 监督微调 SFT
  -> instruction model
  -> 偏好优化 RLHF / DPO / PPO
  -> aligned model
```

## RLHF 时输入也要 Tokenize 吗

要。

比如一个 SWE 任务的 prompt 可能由这些部分组成：

```text
system prompt
user prompt
repository context
issue description
test failure
previous messages
```

这些文本会先按模型的 chat template 组装，再交给 tokenizer。

例如逻辑上可能是：

```text
<system>
You are a coding assistant.
</system>
<user>
Fix the failing test in this repository.
</user>
<assistant>
```

然后变成 token ID：

```text
[1, 894, 29901, 14816, ...]
```

再进入 embedding layer 和 Transformer。

注意：chat template 不是装饰。它决定 system、user、assistant 的边界如何呈现给模型。后训练和推理时的 chat template 如果不一致，模型行为可能明显变差。

## RLHF 的核心组件

经典 RLHF 通常包含这些角色。

工程里常见的部署/训练结构是“多个模型实例并行配合”：

```text
policy model（被更新） + reference model（冻结） + reward model（冻结或单独训练） + [可选 value model]
```

推理服务时通常只部署 policy model；reference model 和 reward model 主要用于对齐训练和评估阶段。

1. Policy model。

也叫 actor。它就是正在被优化的语言模型。它接收 prompt，然后生成回答。

2. Reference model。

通常是冻结的 SFT 模型。它用于约束 policy model 不要偏离原模型太远。

训练时，它通常不负责生成新回答，而是计算 policy 已经生成的 response 在 reference model 下的 log probability。这就是 KL penalty 的来源。

3. Reward model。

奖励模型会给 `prompt + response` 打分，表示这个回答有多符合偏好。

它通常不生成 response，而是像一个评分器一样输出一个标量 reward。

它通常用偏好数据训练，例如：

```text
prompt
chosen response
rejected response
```

4. Value model。

也叫 critic。它估计当前状态或 token 序列未来能得到多少奖励，帮助 PPO 更稳定地更新。

policy model 与 reward model 大多数情况下不是同一个模型实例。它们可能共享相同的 tokenizer、词表和 embedding 约定，但权重和训练目标不同：policy 学的是 token 概率分布，reward 学的是偏好分数。

## RLHF 的简化流程

一个简化版 PPO-style RLHF 可以这样理解：

```text
prompt
  -> tokenizer
  -> policy model generates response
  -> reward model scores prompt + response
  -> reference model computes logprobs for the same response
  -> compare policy logprobs with reference logprobs using KL
  -> compute advantage / value loss / policy loss
  -> update policy model
```

在这个过程中，prompt 和 response 都是 token 序列。

更准确地说，三类模型的职责并不一样：

```text
policy model:    根据 prompt 生成 response tokens
reward model:    读取 prompt + response，输出 reward score
reference model: 读取 prompt + response，输出 response token 的 logprobs
```

Reference model 本质上也是语言模型，当然也有生成能力；但在 RLHF 训练循环里，它通常被当作冻结基线，用来计算 policy response 相对原模型偏离了多少。

所以 tokenizer 是整条 RLHF 链路中的共同语言。

## RLHF 中哪些 Token 参与损失

这点很容易混淆。

在聊天模型训练中，输入通常包含 system prompt、user prompt 和 assistant response。

但训练损失一般不是对所有 token 一视同仁。

例如 SFT 时，常见做法是：

```text
system + user token: 作为上下文，不计算 loss
assistant token:     作为学习目标，计算 loss
```

RLHF 时也类似：

```text
prompt token:   作为条件
response token: 作为 policy action
```

也就是说，system 和 user 内容当然会被 tokenize，也会进入模型参与注意力计算；但策略更新通常主要发生在 assistant 生成的 token 上。

## Embedding 在 RLHF 中会不会更新

这取决于训练方式。

如果做全参数 RLHF，embedding layer 也是模型参数的一部分，理论上会被更新。

如果做 LoRA 或其他参数高效微调，常见做法是只训练插入的 adapter 参数，原始 embedding 可能保持冻结。

可以粗略分成：

```text
Full fine-tuning: embedding 可能更新
LoRA / QLoRA:     embedding 通常不更新，除非显式指定
Frozen backbone:  embedding 不更新
```

但无论 embedding 是否更新，tokenizer 都仍然必须匹配原模型。

## 不同厂商的 Tokenizer 和 Embedding 会有差异吗

会，而且差异很现实。

差异可能来自：

1. 子词算法不同，例如 BPE、WordPiece、SentencePiece、Unigram、byte-level BPE。
2. 词表大小不同，例如 `32k`、`50k`、`100k`、`128k`。
3. 训练语料不同，例如英文多、中文多、代码多、多语种多。
4. 特殊 token 不同，例如 system/user/assistant/eos/pad 的定义不同。
5. 空格、换行、大小写、Unicode 归一化规则不同。
6. 上下文长度和位置编码策略不同，例如 RoPE scaling。

结果是，同一段文本在不同模型上会变成不同数量、不同含义的 token。

这会影响：

```text
训练成本
推理成本
上下文窗口可用长度
中文和多语种表现
代码和数字表现
微调兼容性
```

## 为什么不能只看模型架构

做后训练时，只知道“这是一个 Transformer”远远不够。

至少要对齐这些东西：

1. 模型架构。

包括层数、hidden size、attention heads、MLP size、归一化方式、激活函数、位置编码方式。

2. Tokenizer。

包括词表、merge 规则、normalization、special tokens、chat template。

3. Embedding。

包括 vocab size、embedding 维度、是否和输出层 `lm_head` 共享权重。

4. 上下文长度。

包括最大序列长度、RoPE 参数、训练时截断策略。

5. 训练格式。

包括 prompt 拼接方式、assistant token 的 loss mask、eos token 如何添加。

6. 后训练目标。

SFT、DPO、PPO、reward modeling 的数据格式和 loss 完全不同。

## RLHF 前的最小检查清单

如果拿到一个开源模型，准备做 RLHF，可以先检查这几类文件和信息。

模型文件：

```text
config.json
model.safetensors
tokenizer.json / tokenizer.model
tokenizer_config.json
special_tokens_map.json
generation_config.json
README / model card
LICENSE
```

模型配置：

```text
vocab_size
hidden_size
num_hidden_layers
num_attention_heads
max_position_embeddings
rope_theta / rope_scaling
tie_word_embeddings
bos_token_id
eos_token_id
pad_token_id
```

训练链路：

```text
chat template 是否确定
prompt 和 response 如何拼接
哪些 token 计算 loss
最大 prompt 长度是多少
最大 response 长度是多少
截断时保留哪一端
是否使用 reference model
reward model 是否使用同一 tokenizer
```

RLHF 参数：

```text
KL beta
learning rate
batch size
generation temperature
top_p / top_k
max_new_tokens
clip range
value loss coefficient
gradient clipping
bf16 / fp16
LoRA rank
```

评估：

```text
SFT baseline
reward score
KL divergence
人工偏好评估
任务成功率
安全性回归
重复率和长度分布
幻觉率
```

## 一个具体心智模型

可以把开源模型想象成一台已经造好的机器。

Tokenizer 是入口的“编码规则”。它决定原材料怎么被切块、编号。

Embedding 是入口处的“零件查表”。它把编号换成机器能处理的连续向量。

Transformer 是机器主体。它对这些向量做大量注意力和非线性变换。

`lm_head` 是出口。它把最终向量重新映射回词表上的概率。

RLHF 不是换一台机器，而是在保留这台机器大部分结构的基础上，用奖励信号调整它的行为。

所以最危险的事情是：机器主体没变，但入口编码规则变了。那后面的所有参数都会接收到错位的信息。

## 常见误区

误区一：Tokenizer 只是预处理，随便换也可以。

不可以。Tokenizer 和 embedding matrix 是绑定的。换 tokenizer 通常意味着要重训或至少做非常谨慎的 embedding resize 和继续训练。

误区二：Embedding 是提前算好的静态语义库。

不是。Embedding layer 是模型参数的一部分。它在训练中学习，在前向传播中按 token ID 查表。

误区三：RLHF 只需要 reward model，不需要关心 tokenizer。

不对。Policy、reference、reward、value 模型都要处理文本。Tokenizer 和 chat template 不一致会让训练信号变得混乱。

误区四：开源 checkpoint 就等于完整开源模型。

不够。没有 config、tokenizer、special tokens 和 license，checkpoint 很难正确、安全地使用。

误区五：只要 reward 越高，模型就越好。

不一定。模型可能学会迎合 reward model，而不是变得真正有用。RLHF 必须同时看 KL、人工评估、任务指标和安全回归。

## 最后总结

现代大模型训练可以从一个简单链路理解：

```text
text -> tokenizer -> token ids -> embedding -> Transformer -> logits -> loss
```

拿到开源模型后，后训练的第一件事不是急着跑训练脚本，而是确认这条链路是否完整、匹配、可复现。

对 RLHF 来说，尤其要记住：

1. System prompt、user prompt、assistant response 都会被 tokenize。
2. Embedding 在 tokenizer 之后、Transformer 之前发生。
3. Tokenizer、embedding、lm_head 和 vocab size 必须对齐。
4. RLHF 通常主要更新 assistant 生成 token 对应的策略行为。
5. 开源模型至少要同时看权重、配置、tokenizer、chat template、许可证和模型卡。

如果把这些概念串起来，后训练就不再像一堆神秘脚本，而是一条清晰的数字处理流水线：文本被编码成 token，token 被映射成向量，向量进入大模型，模型输出概率，训练目标再决定这些概率该如何被调整。
