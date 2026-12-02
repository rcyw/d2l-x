# Transformer 与大模型推理过程：新手循序渐进学习笔记

> 适合对象：刚开始系统学习大模型，希望快速理解 Transformer、token、embedding、attention、logits、next token prediction、KV cache、上下文长度、temperature、top-k、top-p，以及这些概念和 SGLang / AReaL / RL rollout 的关系。

---

## 0. 先给一个整体直觉

大模型可以先粗略理解成一个系统：

```text
输入一段文字
  ↓
把文字切成 token
  ↓
把 token 变成向量
  ↓
Transformer 处理这些向量
  ↓
输出“下一个 token 的概率分布”
  ↓
选出一个 token
  ↓
把这个 token 接到原文后面
  ↓
重复以上过程，直到生成完整回答
```

所以，大模型最核心的能力可以先理解为：

```text
根据前文，预测下一个 token。
```

聊天、写代码、总结文章、做数学题、调用工具，本质上都是这个“预测下一个 token”能力在不同场景里的表现。

---

## 1. 本文要讲清楚什么？

这一份笔记主要讲两部分：

```text
第 2 部分：Transformer 基础
  - token 是什么
  - embedding 是什么
  - attention 是什么
  - logits 是什么
  - next token prediction 是什么

第 3 部分：推理 Inference 过程
  - 模型如何一个 token 一个 token 生成答案
  - temperature / top-k / top-p 是什么
  - KV cache 为什么重要
  - 上下文长度是什么意思
  - batching、prefill、decode 是什么
  - 这些概念和 SGLang / AReaL / RL rollout 有什么关系
```

---

# Part 1：先理解“大模型到底在做什么”

## 2. 大模型不是一次性写完整答案

很多新手会以为：

```text
用户问一个问题
  ↓
模型想一想
  ↓
一次性输出完整答案
```

但真实过程更像这样：

```text
用户输入：什么是 SGLang？
  ↓
模型预测第 1 个 token：S
  ↓
模型预测第 2 个 token：GL
  ↓
模型预测第 3 个 token：ang
  ↓
模型预测第 4 个 token：是
  ↓
模型预测第 5 个 token：一个
  ↓
……
```

模型每次只做一件事：

```text
看着当前已有的全部 token，预测下一个 token。
```

这个过程不断重复，就变成了一段完整回答。

---

## 3. 一个简单类比：自动补全

你可以把大模型先理解成一个超级强大的“输入法自动补全”。

比如输入：

```text
今天的天气很
```

模型可能认为下一个词有这些概率：

```text
好      40%
热      25%
冷      15%
不错    10%
糟糕     5%
其他     5%
```

如果选了“好”，句子变成：

```text
今天的天气很好
```

然后模型继续预测下一个 token。

大模型之所以看起来会聊天、写代码、推理，是因为它在海量文本和代码中学到了复杂的模式。

---

# Part 2：Transformer 基础

## 4. 什么是 token？

模型不能直接处理人类看到的文字。它需要先把文字切成一小段一小段，这些小段就叫 **token**。

例如一句话：

```text
我喜欢学习大模型
```

可能被切成：

```text
[我, 喜欢, 学习, 大, 模型]
```

英文例子：

```text
I love machine learning
```

可能被切成：

```text
[I, love, machine, learning]
```

但真实 tokenizer 会更复杂。一个中文词、英文单词、代码符号，可能被拆成不同粒度。

比如：

```text
SGLang
```

可能被拆成：

```text
[S, GL, ang]
```

也可能是：

```text
[SGL, ang]
```

具体怎么拆，取决于模型使用的 tokenizer。

---

## 5. token 为什么重要？

因为大模型实际处理的不是“字”或“词”，而是 token 序列。

例如：

```text
用户输入：什么是 SGLang？
```

模型看到的可能是：

```text
[什么, 是, S, GL, ang, ？]
```

所以当我们说：

```text
上下文长度是 128K token
```

意思不是 128K 个汉字，也不是 128K 个英文单词，而是 128K 个 token。

token 数量会影响：

```text
1. 能放进 prompt 的内容有多长
2. 推理需要多少显存
3. 生成速度有多快
4. API 调用成本是多少
5. RAG 能塞多少文档
6. Agent 能保留多少历史步骤
```

---

## 6. 什么是 tokenizer？

**Tokenizer** 是把文字和 token ID 互相转换的工具。

过程大概是：

```text
人类文字
  ↓ tokenizer
一串 token
  ↓ 转成数字 ID
模型能处理的输入
```

例如：

```text
文字：我喜欢学习
Token：[我, 喜欢, 学习]
Token ID：[1234, 5678, 9012]
```

模型本身不认识“我喜欢学习”这些字符，它只看到数字 ID。

---

## 7. 什么是 embedding？

token ID 只是一个编号，例如：

```text
我 = 1234
喜欢 = 5678
学习 = 9012
```

但编号本身没有语义。

所以模型会把每个 token ID 转成一个向量，这个向量叫 **embedding**。

你可以把 embedding 理解成：

```text
一个 token 在语义空间里的坐标。
```

例如：

```text
“猫” 的向量可能和 “狗” 比较接近
“北京” 的向量可能和 “上海” 比较接近
“Python” 的向量可能和 “JavaScript” 比较接近
```

这不是因为人手动告诉模型的，而是模型在训练中学出来的。

---

## 8. embedding 的简单类比

假设我们用几个维度描述一个词：

```text
动物性
城市性
编程性
情绪性
抽象性
```

那么：

```text
猫       ≈ [高动物性, 低城市性, 低编程性]
狗       ≈ [高动物性, 低城市性, 低编程性]
北京     ≈ [低动物性, 高城市性, 低编程性]
Python   ≈ [低动物性, 低城市性, 高编程性]
```

真实 embedding 不是 5 维，而可能是几千维。每一维也不是人类容易命名的概念，但整体上能表达语义关系。

---

## 9. 什么是 Transformer？

**Transformer 是一种神经网络结构**。

现在主流大语言模型大多基于 Transformer 或 Transformer 的变体。

它最重要的能力是：

```text
让每个 token 看见上下文里的其他 token，判断哪些 token 对当前预测更重要。
```

这件事主要通过 **attention 注意力机制** 完成。

---

## 10. Transformer 的基本流程

一个简化版 Transformer 流程如下：

```text
输入文字
  ↓
Tokenizer：文字变 token ID
  ↓
Embedding：token ID 变向量
  ↓
多层 Transformer Block
  ↓
输出每个位置的隐藏向量
  ↓
转换成 logits
  ↓
得到下一个 token 的概率
```

可以画成：

```text
[什么] [是] [SGLang] [?]
   ↓     ↓      ↓       ↓
 embedding vectors
   ↓
 Transformer layers
   ↓
 logits for next token
   ↓
 预测：SGLang / 是 / 一个 / ...
```

---

## 11. 什么是 attention？

**Attention** 可以理解成：

```text
当前 token 在理解自己时，应该重点关注上下文里的哪些 token？
```

例如句子：

```text
小明把书放进书包，因为它太重了。
```

这里的“它”指的可能是“书”，不是“书包”。

模型需要判断：

```text
“它” 应该关注 “书” 多一点，还是关注 “书包” 多一点？
```

Attention 就是在做这种“关注关系”的计算。

---

## 12. attention 的直观例子

输入：

```text
苹果公司发布了新的芯片。
```

当模型处理“苹果公司”时，它应该知道这里的“苹果”不是水果，而是公司。

它可能重点关注：

```text
公司
发布
芯片
```

而不是把“苹果”理解成水果。

所以 attention 能帮助模型根据上下文理解含义。

---

## 13. self-attention 是什么？

**Self-attention** 的意思是：

```text
同一个句子里的 token 互相看。
```

例如：

```text
[苹果] [公司] [发布] [新] [芯片]
```

每个 token 都可以根据上下文更新自己的表示：

```text
“苹果” 看见 “公司”“芯片” 后，更像科技公司
“芯片” 看见 “发布”“公司” 后，更像电子芯片
```

这就是 Transformer 很强的原因之一：它不是孤立地看每个词，而是让 token 之间互相关联。

---

## 14. causal attention 是什么？

大语言模型生成文本时，不能偷看未来。

比如训练时看到一句话：

```text
我 今天 很 开心
```

当模型预测“很”的时候，它只能看：

```text
我 今天
```

不能提前看见：

```text
开心
```

这种“只能看左边，不能看右边”的 attention，叫 **causal attention**，也可以理解成因果注意力或自回归注意力。

它保证模型学习的是：

```text
根据前文预测后文。
```

---

## 15. 什么是 multi-head attention？

一个 attention 头可以理解为一种“观察角度”。

多个 attention 头，就是让模型从多个角度看上下文。

例如处理一句话：

```text
小明把书放进书包，因为它太重了。
```

不同 attention head 可能关注不同关系：

```text
Head 1：关注代词指代关系，“它”指谁
Head 2：关注动作关系，“放进”连接什么
Head 3：关注属性关系，“太重”描述什么
Head 4：关注语法结构
```

真实模型里，我们不能简单说每个 head 都有明确人类语义，但这个类比有助于理解。

---

## 16. Transformer Block 里有什么？

一个 Transformer Block 通常可以简化理解为：

```text
输入向量
  ↓
Attention：从上下文中提取相关信息
  ↓
MLP / Feed Forward：对信息做非线性加工
  ↓
输出新的向量
```

很多层 Transformer Block 叠起来，就形成了大模型。

例如：

```text
第 1 层：理解局部词义
第 5 层：理解短语关系
第 20 层：理解句子结构
第 40 层：理解任务意图和复杂推理
```

上面只是直觉化解释，不代表每一层真的固定负责某个功能。

---

## 17. 什么是 residual connection？

Residual connection 可以理解为“保留原信息，再叠加新信息”。

如果没有 residual，信息经过很多层后可能丢失或训练困难。

有了 residual，模型每层都可以做：

```text
新的表示 = 原来的表示 + 加工后的信息
```

类比一下：

```text
你读一篇文章时，不会每读一句就忘掉前面所有理解。
你是在原有理解基础上不断补充新理解。
```

---

## 18. 什么是 layer norm？

Layer norm 可以理解成“让数值保持稳定”的机制。

神经网络很多层叠加时，内部数值可能变得太大或太小，训练和推理都会不稳定。

Layer norm 的作用类似：

```text
把每一层的中间结果整理到比较稳定的范围里。
```

新手阶段不需要深入数学细节，只需要知道它是 Transformer 稳定运行的重要组件。

---

## 19. 什么是 logits？

模型经过 Transformer 后，会输出一组数字，这组数字叫 **logits**。

logits 可以理解为：

```text
模型对每个候选 token 的原始打分。
```

假设词表里只有 5 个 token：

```text
[好, 坏, 热, 冷, 其他]
```

模型可能输出 logits：

```text
好：3.2
坏：0.1
热：2.1
冷：1.0
其他：-0.5
```

这些还不是概率，只是原始分数。

---

## 20. 从 logits 到概率：softmax

为了选择下一个 token，需要把 logits 转成概率。

这个转换通常通过 **softmax** 完成。

例如 logits：

```text
好：3.2
坏：0.1
热：2.1
冷：1.0
其他：-0.5
```

转成概率后可能类似：

```text
好：58%
热：22%
冷：8%
坏：7%
其他：5%
```

然后模型根据解码策略选出一个 token。

---

## 21. 什么是 next token prediction？

**Next token prediction** 就是：

```text
给定前面的 token，预测下一个 token。
```

例如：

```text
输入：巴黎是法国的
目标：首都
```

或者：

```text
输入：def add(a, b): return
目标：a
```

训练时，模型不断练习这种任务。

大模型学到的很多能力，本质上都来自这个简单目标的大规模训练。

---

## 22. 为什么“预测下一个 token”能产生智能？

刚开始听起来很奇怪：

```text
只是预测下一个 token，为什么能做数学、写代码、聊天？
```

原因是：如果要在海量文本中准确预测下一个 token，模型必须学到很多东西：

```text
语法
词义
常识
事实知识
代码结构
数学模式
推理步骤
对话风格
工具调用格式
```

例如要预测下面句子的下一个 token：

```text
2 + 3 =
```

模型最好知道答案是：

```text
5
```

要预测代码：

```python
def add(a, b):
    return
```

模型最好知道后面可能是：

```python
a + b
```

所以“预测下一个 token”看似简单，但在大规模数据和大模型参数下，会逼迫模型学习很多复杂模式。

---

## 23. 训练时和推理时有什么不同？

### 训练 Training

训练时，模型会看到大量文本，并学习预测其中每个位置的下一个 token。

```text
文本：我 喜欢 学习 大 模型

训练样本可以是：
输入：我              目标：喜欢
输入：我 喜欢          目标：学习
输入：我 喜欢 学习      目标：大
输入：我 喜欢 学习 大    目标：模型
```

模型预测错了，就根据误差调整参数。

---

### 推理 Inference

推理时，模型参数已经固定，不再学习。

它只做：

```text
根据用户输入，生成答案。
```

例如：

```text
输入：什么是 Transformer？
输出：Transformer 是一种神经网络结构……
```

推理时不会更新模型权重。

---

## 24. 训练、SFT、RL、推理的区别

可以用一张表理解：

| 阶段 | 目的 | 模型权重会变吗？ | 例子 |
|---|---|---:|---|
| 预训练 | 学语言、知识、代码、模式 | 会 | 预测海量文本的下一个 token |
| SFT | 学会听指令、按格式回答 | 会 | 用户问，助手答的示范数据 |
| RL / 偏好优化 | 根据奖励让模型行为更好 | 会 | 答对数学题奖励高，答错奖励低 |
| 推理 Inference | 生成答案给用户 | 不会 | 聊天、写代码、总结文章 |

SGLang 主要服务于“推理”。

AReaL 主要服务于“RL 后训练”。

---

# Part 3：大模型推理过程 Inference

## 25. 什么是推理 Inference？

推理就是：

```text
模型已经训练好了，现在拿来使用。
```

比如：

```text
你问：什么是 SGLang？
模型答：SGLang 是一个大模型推理与服务框架……
```

这个“回答”的过程就是推理。

---

## 26. 推理的完整流程

一个简化版推理流程：

```text
1. 用户输入 prompt
2. tokenizer 把 prompt 转成 token ID
3. embedding 把 token ID 转成向量
4. Transformer 处理上下文
5. 输出下一个 token 的 logits
6. logits 转成概率
7. 按采样策略选出一个 token
8. 把新 token 拼回上下文
9. 重复 4-8
10. 遇到停止条件，输出完整文本
```

图示：

```text
Prompt
  ↓
Tokens
  ↓
Transformer
  ↓
Next-token probabilities
  ↓
Sample / Choose token
  ↓
Append token
  ↓
Repeat
```

---

## 27. 什么是 prompt？

Prompt 是用户给模型的输入。

可以很简单：

```text
解释一下 Transformer。
```

也可以很复杂：

```text
你是一个资深机器学习老师。
请用新手能懂的方式解释 Transformer。
要求：
1. 用类比
2. 用流程图
3. 不要使用太多数学公式
```

对于聊天模型，prompt 通常还包含：

```text
system message
user message
assistant 历史回答
工具调用结果
RAG 检索到的文档
```

---

## 28. 什么是 system prompt？

System prompt 是给模型的高优先级指令。

例如：

```text
你是一个耐心的 AI 老师，回答时使用中文，尽量用类比解释。
```

模型在生成回答时，会把 system prompt 也当作上下文的一部分。

所以它也会消耗 token，也会占用上下文长度。

---

## 29. 什么是上下文 context？

上下文就是模型当前能看到的全部 token。

例如一次聊天：

```text
System: 你是一个 AI 老师
User: 什么是 SGLang？
Assistant: SGLang 是……
User: 那 AReaL 呢？
```

当模型回答“那 AReaL 呢？”时，它能看到前面的 system、user、assistant 历史内容。

这些就是上下文。

---

## 30. 什么是上下文长度 context length？

上下文长度是模型一次最多能处理多少 token。

例如：

```text
8K context
32K context
128K context
1M context
```

意思是模型最多能看到这么多 token。

如果输入超过上限，就需要处理：

```text
截断旧内容
压缩历史
只保留关键内容
使用 RAG 检索相关片段
分块处理长文档
```

---

## 31. 上下文长度为什么重要？

上下文越长，模型理论上能看到的信息越多。

这对很多任务很重要：

```text
长文档总结
代码仓库理解
法律合同分析
多轮 Agent 任务
RAG 问答
SWE Agent 修 bug
```

但上下文越长，代价也越高：

```text
显存占用更多
推理速度更慢
请求成本更高
KV cache 更大
attention 计算更重
```

所以长上下文不是免费午餐。

---

## 32. 推理分成两个阶段：prefill 和 decode

大模型推理通常可以分成两个阶段：

```text
Prefill 阶段：处理已有 prompt
Decode 阶段：一个 token 一个 token 生成新内容
```

---

### 32.1 Prefill 阶段

Prefill 是模型先读完整个输入 prompt。

例如输入：

```text
请解释什么是 Transformer，并举例说明。
```

模型需要先处理这些已有 token，理解上下文，然后准备生成第一个新 token。

特点：

```text
输入 token 多
一次性处理 prompt
计算量和 prompt 长度关系大
```

---

### 32.2 Decode 阶段

Decode 是生成答案阶段。

例如：

```text
Transformer
是
一种
神经
网络
结构
……
```

模型每次生成一个或少量 token，然后继续。

特点：

```text
每步生成新 token
需要反复调用模型
生成越长，耗时越多
```

---

## 33. 为什么生成答案会慢？

因为模型不是一次性生成完整答案，而是循环：

```text
生成第 1 个 token
生成第 2 个 token
生成第 3 个 token
……
生成第 1000 个 token
```

如果每个 token 都要重新计算整个上下文，会非常浪费。

这就引出一个关键优化：

```text
KV cache
```

---

## 34. 什么是 KV cache？

KV cache 是大模型推理中非常重要的缓存。

在 Transformer attention 里，每个 token 会产生一些中间结果，通常叫：

```text
Key
Value
```

生成下一个 token 时，旧 token 的 Key / Value 还会被用到。

所以与其每次都重新计算旧 token，不如把它们缓存起来。

这就是 KV cache。

---

## 35. KV cache 的直觉类比

假设你在读一本书并做笔记。

没有缓存：

```text
每回答一个问题，你都从第一页重新读到当前位置。
```

有缓存：

```text
你保留之前读书的笔记。
下次回答时，直接查笔记，只处理新增内容。
```

KV cache 就像模型对已有上下文做的“中间笔记”。

---

## 36. KV cache 为什么能加速推理？

生成第 100 个 token 时，模型需要参考前 99 个 token。

如果没有 KV cache：

```text
每一步都重新计算前 99 个 token 的 attention 中间结果
```

如果有 KV cache：

```text
前 99 个 token 的 Key / Value 已经缓存
只需要计算新 token 的部分
```

这会显著减少重复计算。

---

## 37. KV cache 的代价是什么？

KV cache 会占用显存。

上下文越长，KV cache 越大。

并发请求越多，KV cache 越大。

生成越长，KV cache 越大。

所以服务大模型时，经常要在这些因素之间权衡：

```text
上下文长度
并发数量
生成长度
显存容量
速度
成本
```

这也是为什么 SGLang / vLLM 这类 serving 框架很重要。

---

## 38. 什么是 decoding strategy？

Decoding strategy 是从概率分布中选择下一个 token 的方法。

模型给出的不是一个固定答案，而是概率：

```text
好：50%
不错：20%
一般：10%
糟糕：5%
其他：15%
```

怎么选？有很多策略。

常见参数包括：

```text
temperature
top-k
top-p
max tokens
stop sequences
```

---

## 39. greedy decoding 是什么？

Greedy decoding 就是每次都选概率最高的 token。

例如：

```text
好：50%
不错：20%
一般：10%
糟糕：5%
其他：15%
```

直接选：

```text
好
```

优点：

```text
稳定
可重复
适合确定性任务
```

缺点：

```text
可能死板
可能陷入局部最优
创造性较低
```

---

## 40. temperature 是什么？

Temperature 控制生成的随机性。

可以粗略理解为：

```text
temperature 越低：模型越保守，越倾向高概率 token

temperature 越高：模型越随机，越可能选低概率 token
```

常见直觉：

```text
temperature = 0      接近确定性输出
0.2 - 0.5            更稳定，适合代码、事实、严肃问答
0.7 - 1.0            更有变化，适合创意写作、头脑风暴
> 1.0                更随机，可能更发散，也更容易胡说
```

---

## 41. temperature 的例子

用户问：

```text
给我一个产品名字。
```

低 temperature 可能输出：

```text
智云助手
```

多次问也可能差不多。

高 temperature 可能输出：

```text
星河织梦者
蓝鲸引擎
NebulaFlow
灵犀工坊
```

变化更多，但也更不可控。

---

## 42. top-k 是什么？

Top-k 的意思是：

```text
只从概率最高的 k 个 token 里选择。
```

例如模型给出：

```text
A：40%
B：25%
C：15%
D：8%
E：5%
F：3%
其他：4%
```

如果：

```text
top-k = 3
```

那只会从：

```text
A、B、C
```

里面选，其他 token 直接排除。

---

## 43. top-p 是什么？

Top-p 也叫 nucleus sampling。

它的意思是：

```text
从累计概率达到 p 的最小 token 集合里选择。
```

例如：

```text
A：40%
B：25%
C：15%
D：8%
E：5%
F：3%
其他：4%
```

如果：

```text
top-p = 0.8
```

累计：

```text
A = 40%
A + B = 65%
A + B + C = 80%
```

那么只从 A、B、C 中采样。

---

## 44. top-k 和 top-p 的区别

| 参数 | 含义 | 特点 |
|---|---|---|
| top-k | 固定保留概率最高的 k 个 token | 候选数量固定 |
| top-p | 保留累计概率达到 p 的 token | 候选数量动态变化 |

简单理解：

```text
top-k：最多看前几个候选

top-p：看一批“总体上足够可能”的候选
```

---

## 45. max tokens 是什么？

Max tokens 控制模型最多生成多少 token。

例如：

```text
max_tokens = 100
```

表示模型最多生成 100 个 token。

这不是 100 个汉字，也不是 100 个英文单词，而是 100 个 token。

如果 max tokens 太小，回答可能被截断。

如果太大，可能浪费时间和成本。

---

## 46. stop sequence 是什么？

Stop sequence 是告诉模型：

```text
生成到某个字符串时就停止。
```

例如：

```text
stop = ["\nUser:", "</answer>"]
```

当模型生成这些内容时，服务端会停止继续生成。

这在多轮对话、结构化输出、agent 工具调用中很常见。

---

## 47. 为什么同一个问题，每次回答可能不一样？

因为模型输出的是概率分布，不是唯一答案。

如果使用采样策略，比如 temperature > 0，那么每次可能从概率分布里抽到不同 token。

因此同一个 prompt 可能生成不同回答。

如果想更稳定，可以：

```text
降低 temperature
使用 greedy decoding
设置随机种子 seed
限制输出格式
使用更明确的 prompt
```

---

## 48. 什么是 seed？

Seed 是随机数种子。

如果系统支持 seed，并且其他条件完全一样，那么设置相同 seed 可以让采样结果更可复现。

但在实际分布式推理中，完全复现有时会受很多因素影响，比如：

```text
并发调度
硬件差异
底层算子
浮点误差
服务框架实现
```

所以 seed 可以提高可复现性，但不一定保证所有场景完全相同。

---

## 49. 什么是 streaming？

Streaming 是流式输出。

不是等模型生成完整答案后一次性返回，而是：

```text
生成一点，返回一点
生成一点，返回一点
```

用户看到的效果就是文字逐渐出现。

优点：

```text
用户等待感更低
适合聊天产品
适合长回答
```

---

## 50. 什么是 batching？

Batching 是把多个请求合在一起送进 GPU 处理。

例如：

```text
请求 A：解释 Transformer
请求 B：写一段 Python 代码
请求 C：总结一篇文章
```

如果一个个处理，GPU 可能利用率不高。

Batching 会把它们组合起来：

```text
[A, B, C] 一起处理
```

这样可以提高吞吐。

---

## 51. 什么是 continuous batching？

普通 batching 像一班车：

```text
一批人上车
车开走
等这批人全部到站
再接下一批
```

但大模型请求长度不同，有的很快结束，有的生成很久。

Continuous batching 更像地铁：

```text
有人下车，马上有人上车
系统持续动态调度请求
```

这样可以减少 GPU 空闲时间。

SGLang / vLLM 这类推理框架都会非常重视这类调度优化。

---

## 52. 延迟 latency 和吞吐 throughput

推理服务通常关注两个指标：

```text
Latency：单个请求多久返回
Throughput：单位时间能处理多少 token 或请求
```

例如：

```text
用户体验关心 latency
服务成本关心 throughput
```

两者有时会冲突：

```text
为了提高吞吐，系统可能把请求合批
合批可能让某个用户稍等一下
```

好的 serving 框架要在二者之间平衡。

---

## 53. Prefill 和 decode 对性能的影响

### 长 prompt 的场景

如果 prompt 很长，例如塞入 100 页文档：

```text
Prefill 成本很高
```

因为模型要先读完大量输入。

### 长生成的场景

如果 prompt 不长，但要生成很长答案：

```text
Decode 成本很高
```

因为模型要一个 token 一个 token 生成很多步。

---

## 54. 为什么 RAG 会增加推理成本？

RAG 会把检索到的文档塞进 prompt。

例如：

```text
用户问题
+ 检索到的 10 段文档
+ 系统指令
+ 输出格式要求
```

这会增加输入 token 数量。

输入 token 越多：

```text
prefill 成本越高
KV cache 越大
上下文越容易接近上限
```

所以 RAG 不只是“检索一下”这么简单，它也会影响推理性能。

---

## 55. 为什么 Agent 会增加推理成本？

Agent 往往不是调用一次模型，而是多次调用。

例如：

```text
模型思考
  ↓
调用搜索工具
  ↓
模型阅读结果
  ↓
调用代码工具
  ↓
模型分析报错
  ↓
继续修改
  ↓
最终回答
```

每一步都可能调用模型。

所以 Agent 的成本来自：

```text
多轮模型调用
工具结果加入上下文
历史轨迹变长
可能并行尝试多个方案
```

这也是为什么 Agent 系统很依赖高效推理框架。

---

## 56. 什么是 hallucination？

Hallucination 通常翻译成“幻觉”。

意思是模型生成了看起来合理、但实际上不正确的内容。

从 next token prediction 的角度看，幻觉可以理解为：

```text
模型生成了语言上很像答案的 token 序列，
但这些 token 没有可靠事实依据。
```

减少幻觉的方法包括：

```text
使用 RAG 提供可靠资料
要求引用来源
限制输出格式
使用工具验证
使用测试检查代码
降低 temperature
加入评测和奖励机制
```

---

## 57. 什么是 structured output？

Structured output 是让模型输出固定结构，比如 JSON。

例如：

```json
{
  "name": "Alice",
  "age": 23,
  "risk_level": "low"
}
```

这比自由文本更适合业务系统处理。

在推理时，可以通过：

```text
prompt 约束
JSON schema
regex 约束
constrained decoding
```

来提高输出格式稳定性。

SGLang 就很重视结构化生成能力。

---

## 58. 什么是 constrained decoding？

Constrained decoding 是在生成 token 时限制模型只能生成符合规则的内容。

例如你要求输出 JSON：

```json
{"answer": "...", "score": 0}
```

系统可以限制模型：

```text
必须先生成 {
字段名必须是 answer 或 score
score 必须是数字
括号必须闭合
```

这样可以减少格式错误。

---

## 59. 什么是 beam search？

Beam search 是一种保留多个候选生成路径的方法。

不是每一步只选一个 token，而是保留若干条可能路径。

例如 beam size = 3：

```text
路径 A
路径 B
路径 C
```

每一步扩展这些路径，再保留得分最高的几个。

它在一些传统 NLP 任务里常见，但在现代聊天大模型中，不一定总是默认选择，因为它可能让输出变得保守，也会增加计算成本。

---

## 60. 什么是 speculative decoding？

Speculative decoding 可以理解成“先让一个小模型猜，大模型再检查”。

大致流程：

```text
小模型快速生成几个候选 token
  ↓
大模型验证这些 token 是否可以接受
  ↓
接受的部分直接用
  ↓
不接受的地方重新生成
```

目标是加速生成。

它不会从根本上改变模型能力，而是推理加速技术。

---

# Part 4：这些概念和 SGLang 的关系

## 61. SGLang 在推理流程中的位置

SGLang 不是模型本身。

它的位置是：

```text
用户 / 应用
  ↓
SGLang server
  ↓
模型权重，例如 Qwen / Llama / DeepSeek
  ↓
GPU 推理
  ↓
返回答案
```

SGLang 主要解决：

```text
如何高效加载模型
如何处理大量并发请求
如何管理 KV cache
如何做 batching
如何支持流式输出
如何支持结构化输出
如何提供 OpenAI-compatible API
```

---

## 62. 为什么理解 KV cache 后，才能理解 SGLang 的价值？

因为大模型 serving 的核心难题之一就是：

```text
很多请求同时来，每个请求都有自己的上下文和 KV cache。
```

SGLang 要解决：

```text
哪些请求可以合批
哪些缓存可以复用
显存如何分配
请求如何调度
长上下文如何处理
如何减少重复计算
```

所以 SGLang 的很多性能优化都和推理过程密切相关。

---

## 63. prefix caching 是什么？

Prefix caching 是缓存共同前缀。

例如很多请求都有同一个 system prompt：

```text
你是一个严谨的 AI 助手，请用中文回答……
```

如果每次请求都重新计算这段，就浪费。

Prefix caching 会尝试复用这段前缀对应的计算结果。

这对以下场景很有用：

```text
固定 system prompt
RAG 模板重复
Agent 多轮共享历史
批量评测
RL rollout 中相似 prompt
```

---

## 64. SGLang 的结构化生成为什么重要？

业务系统常常不想要自由文本，而是想要机器可读格式。

例如：

```json
{
  "action": "search",
  "query": "SGLang RL rollout"
}
```

如果模型格式出错，后续程序可能无法解析。

SGLang 这类框架提供的 constrained decoding / JSON schema 能帮助模型更稳定地输出结构化内容。

---

# Part 5：这些概念和 AReaL / RL rollout 的关系

## 65. RL rollout 是什么？

在大模型 RL 里，rollout 指的是：

```text
让当前模型针对一批 prompt 生成答案或行动轨迹。
```

例如数学 RL：

```text
题目：2 + 3 = ?
模型生成：答案是 5
奖励函数：正确，奖励高
```

例如代码 RL：

```text
问题：修复这个 bug
模型生成 patch
运行测试
测试通过，奖励高
```

这些生成过程就是 rollout。

---

## 66. 为什么 RL 需要高效推理？

RL 训练可能需要生成大量样本。

例如：

```text
每个 prompt 生成多个答案
每轮训练生成成千上万条轨迹
不断重复生成、打分、更新
```

这意味着推理速度直接影响 RL 训练速度。

所以 AReaL 这类 RL 框架需要推理后端，比如：

```text
SGLang
vLLM
```

来高效完成 rollout。

---

## 67. AReaL 和推理框架如何配合？

可以这样理解：

```text
AReaL：负责 RL 训练流程
SGLang：负责模型生成 rollout
奖励函数：负责判断答案好坏
训练后端：负责更新模型权重
```

流程：

```text
Prompts
  ↓
SGLang 生成答案 / 轨迹
  ↓
Reward 打分
  ↓
AReaL 用 RL 算法更新模型
  ↓
同步新权重给 SGLang
  ↓
继续下一轮 rollout
```

---

## 68. 为什么 RL rollout 不只是普通聊天？

普通聊天：

```text
用户问一次
模型答一次
```

RL rollout 可能是：

```text
同一个问题生成 8 个答案
每个答案都要打分
保留高分行为
更新模型
不断重复
```

对于 Agent，还可能是完整轨迹：

```text
模型思考
调用工具
观察结果
继续思考
再调用工具
最终回答
```

所以 RL rollout 更像“批量实验”，不是普通单次问答。

---

## 69. temperature 在 RL rollout 中有什么用？

RL 训练需要探索。

如果模型每次都输出同一个答案，就很难发现更好的策略。

适当的 temperature 可以让模型生成多样答案：

```text
答案 A
答案 B
答案 C
答案 D
```

然后奖励函数判断哪些更好。

但 temperature 太高，也可能生成大量低质量样本。

所以 RL 中也需要平衡：

```text
探索 diversity
稳定 quality
训练效率 cost
```

---

## 70. 上下文长度在 Agent RL 中为什么重要？

Agent 的轨迹可能很长：

```text
用户目标
模型计划
工具调用 1
工具结果 1
工具调用 2
工具结果 2
中间推理
最终答案
```

这些都要放进上下文。

如果上下文长度不够，模型可能看不到早期信息。

这会影响：

```text
工具调用质量
长任务完成率
SWE 修 bug 能力
多轮客服任务稳定性
```

---

# Part 6：这些概念和 SWE Agent 的关系

## 71. SWE Agent 是什么？

SWE Agent 可以理解成做软件工程任务的 AI Agent。

它可能需要：

```text
阅读 GitHub issue
理解代码仓库
定位 bug
修改文件
运行测试
分析报错
再次修改
生成最终 patch
```

它背后通常会多次调用大模型。

---

## 72. Transformer 推理过程如何影响 SWE Agent？

SWE Agent 需要把很多信息放进上下文：

```text
issue 描述
相关文件内容
目录结构
测试日志
已有修改
工具调用历史
```

这些都会变成 token。

如果 token 太多：

```text
上下文可能放不下
prefill 成本很高
KV cache 很大
推理变慢
```

所以 SWE Agent 不只是“模型会不会写代码”，还涉及推理工程。

---

## 73. SWE Agent 为什么需要工具？

模型本身只是生成 token。

它不能天然知道你的文件系统、测试结果、当前代码状态。

所以 SWE Agent 需要工具：

```text
读取文件
搜索代码
编辑文件
运行测试
查看错误日志
执行 shell 命令
```

模型负责决定：

```text
下一步该调用什么工具？
用什么参数？
看到结果后怎么继续？
```

---

## 74. SWE RL 的奖励可以是什么？

软件工程任务很适合 RL，因为有些结果可以自动验证。

例如：

```text
单元测试是否通过
隐藏测试是否通过
patch 是否能应用
代码是否编译
是否引入新错误
是否修改了正确文件
```

一个简单奖励设计：

```text
测试全部通过：+1
部分测试通过：+0.3
代码无法运行：-1
patch 无法应用：-1
```

AReaL 可以用这类奖励来训练模型或 agent。

---

# Part 7：常见误区

## 75. 误区 1：模型会一次性生成完整答案

真实情况：

```text
模型是一个 token 一个 token 生成。
```

理解这一点后，才能理解：

```text
为什么长回答慢
为什么 streaming 有意义
为什么 KV cache 重要
为什么 max tokens 会截断回答
```

---

## 76. 误区 2：上下文长度越长越好

长上下文有用，但也有代价：

```text
更慢
更贵
显存更多
注意力更复杂
可能加入无关信息干扰模型
```

所以真实系统常用：

```text
RAG 检索相关片段
摘要压缩历史
只保留关键上下文
分阶段处理任务
```

---

## 77. 误区 3：RAG 等于训练模型

RAG 不会改变模型权重。

RAG 是：

```text
先检索资料，再把资料放进 prompt，让模型参考资料回答。
```

训练 / SFT / RL 才会改变模型权重。

---

## 78. 误区 4：SGLang 可以让模型变聪明

SGLang 主要让模型：

```text
跑得更快
服务更稳定
结构化输出更可靠
并发处理更高效
```

它通常不直接改变模型能力。

模型是否聪明，主要取决于：

```text
模型架构
参数规模
训练数据
训练方法
后训练质量
推理策略
工具系统
```

---

## 79. 误区 5：AReaL 是推理服务框架

AReaL 主要是 RL 后训练框架。

它可以调用 SGLang / vLLM 做 rollout，但它自己的核心价值是：

```text
组织 RL 训练
生成样本
计算奖励
更新模型
同步权重
支持异步训练
```

---

# Part 8：一张总流程图

## 80. 从用户输入到模型回答

```text
用户输入 prompt
  ↓
Tokenizer
  ↓
Token IDs
  ↓
Embedding
  ↓
Transformer Layers
  ↓
Logits
  ↓
Softmax 概率
  ↓
Decoding strategy
  ↓
下一个 token
  ↓
拼回上下文
  ↓
重复生成
  ↓
完整回答
```

---

## 81. 从训练到部署

```text
预训练
  ↓
SFT
  ↓
RL / DPO / GRPO / PPO
  ↓
评测
  ↓
SGLang / vLLM 部署
  ↓
用户使用
```

---

## 82. 从 RL 到 AReaL

```text
Prompt 数据
  ↓
Rollout backend：SGLang / vLLM
  ↓
模型生成答案或轨迹
  ↓
Reward function / Reward model 打分
  ↓
AReaL 组织训练
  ↓
更新模型权重
  ↓
同步新权重
  ↓
继续 rollout
```

---

# Part 9：核心术语速查表

| 术语 | 新手解释 | 作用 |
|---|---|---|
| Token | 模型处理的最小文字片段 | 输入和输出的基本单位 |
| Tokenizer | 文字和 token ID 的转换器 | 把人类文字变成模型可处理的数字 |
| Embedding | token 的向量表示 | 表达 token 的语义和位置关系 |
| Transformer | 主流大模型架构 | 处理上下文、生成预测 |
| Attention | 判断上下文中哪些 token 更重要 | 建立 token 间关系 |
| Self-attention | 同一序列内部 token 互相关注 | 理解上下文 |
| Causal attention | 只能看前文，不能看未来 | 支持自回归生成 |
| Logits | 每个候选 token 的原始分数 | 转成概率前的模型输出 |
| Softmax | 把 logits 转成概率 | 用于选择下一个 token |
| Next token prediction | 根据前文预测下一个 token | 大模型训练和生成的核心 |
| Inference | 使用训练好的模型生成答案 | 用户真正调用模型 |
| Prefill | 处理输入 prompt | 生成第一个 token 前的阶段 |
| Decode | 一个 token 一个 token 生成 | 主要生成阶段 |
| KV cache | 缓存 attention 中间结果 | 减少重复计算，加速推理 |
| Context length | 模型最多能看的 token 数 | 决定可处理信息长度 |
| Temperature | 控制随机性 | 影响回答稳定性和创造性 |
| Top-k | 只从前 k 个候选中选 | 控制采样范围 |
| Top-p | 从累计概率达到 p 的候选中选 | 动态控制采样范围 |
| Max tokens | 最多生成多少 token | 控制回答长度和成本 |
| Streaming | 边生成边返回 | 改善用户体验 |
| Batching | 多请求合并处理 | 提高 GPU 利用率 |
| SGLang | 推理与 serving 框架 | 高效运行模型 |
| AReaL | RL 后训练框架 | 用奖励训练模型 |
| Rollout | 模型生成训练样本或轨迹 | RL 训练中的关键步骤 |
| SWE Agent | 软件工程任务 Agent | 读代码、改代码、跑测试 |

---

# Part 10：推荐学习顺序

## 83. 你可以按这个顺序继续学

```text
1. Transformer 与推理过程
2. SGLang / vLLM 推理服务框架
3. RAG：检索增强生成
4. Agent：工具调用和多步任务
5. SFT / LoRA：监督微调
6. DPO / RLHF / PPO / GRPO：后训练算法
7. AReaL / verl：RL 训练系统
8. SWE Agent / SWE-bench：软件工程任务
9. GPU / 显存 / 并行 / 分布式训练
10. 评测体系与模型选择
```

你现在正在学习第 1 步。

---

# Part 11：用一句话总结

## 84. Transformer 是什么？

```text
Transformer 是一种让 token 通过 attention 理解上下文，并预测下一个 token 的神经网络结构。
```

## 85. 推理是什么？

```text
推理就是使用训练好的模型，根据 prompt 一个 token 一个 token 生成答案。
```

## 86. KV cache 是什么？

```text
KV cache 是缓存已有上下文的 attention 中间结果，避免每生成一个 token 都重新计算全部历史。
```

## 87. SGLang 的价值是什么？

```text
SGLang 让大模型推理更快、更省显存、更适合并发服务和结构化输出。
```

## 88. AReaL 的价值是什么？

```text
AReaL 组织大模型 RL 后训练，让模型通过 rollout、reward 和训练更新持续变好。
```

---

# Part 12：自测问题

读完后，可以用这些问题检查自己是否理解：

```text
1. 大模型为什么不是一次性生成完整回答？
2. token 和字、词有什么区别？
3. embedding 为什么比 token ID 更有意义？
4. attention 在解决什么问题？
5. logits 和概率有什么区别？
6. next token prediction 为什么能学到复杂能力？
7. prefill 和 decode 有什么区别？
8. KV cache 为什么能加速推理？
9. temperature、top-k、top-p 分别控制什么？
10. 为什么上下文越长，推理成本越高？
11. SGLang 和模型本身有什么区别？
12. AReaL 为什么需要 SGLang / vLLM 这类推理后端？
13. SWE Agent 为什么会消耗大量上下文？
14. RL rollout 和普通聊天有什么区别？
```

---

# Part 13：最小记忆版

如果只记住最核心的内容，可以记这一段：

```text
大模型先把文字切成 token，再把 token 变成 embedding。
Transformer 通过 attention 理解上下文，输出每个候选 token 的 logits。
logits 转成概率后，模型根据 temperature、top-k、top-p 等策略选出下一个 token。
选出的 token 会接回上下文，模型继续预测下一个 token，直到生成完整回答。
KV cache 用来缓存历史 token 的中间结果，避免重复计算。
SGLang 负责把这个推理过程高效地服务化。
AReaL 在 RL 训练中调用 SGLang / vLLM 做 rollout，再根据 reward 更新模型。
```

---

# Part 14：下一步建议

建议下一份笔记学习：

```text
SGLang / vLLM 推理服务框架详解
```

重点可以讲：

```text
1. 为什么需要 serving 框架
2. OpenAI-compatible API 是什么
3. batching / continuous batching
4. KV cache 管理
5. prefix caching
6. PagedAttention / RadixAttention 的直觉
7. 多 GPU 推理
8. 量化推理
9. 结构化输出
10. SGLang 在 RL rollout 中的作用
```
