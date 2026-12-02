# 常用数学公式展开与例子

本目录把机器学习、深度学习、强化学习文章里常见的公式按主题拆开说明。每篇都尽量先给学习直觉，再说明符号含义、展开过程、数值例子，以及在 LLM/RL/SFT 场景里的工程实践。

## 推荐阅读顺序

学习时建议先建立公式阅读方法，再依次理解概率、logprob、loss、KL 和 PPO 更新：

```text
公式阅读方法
-> 概率分布与期望
-> 条件概率与链式法则
-> Log 与 Exp
-> Softmax 与 Logits
-> LogSumExp 与 LogSoftmax
-> 梯度、链式法则与优化方向
-> 熵与交叉熵
-> 负对数似然
-> Mask 与序列 Loss 平均
-> KL 散度与 KL 惩罚
-> Advantage 与 Returns
-> Monte Carlo 与 Importance Sampling
-> Policy Gradient
-> PPO Ratio 与 Clip
```

这个顺序背后的逻辑是：先学会怎么读公式，再补齐概率分布、期望和条件概率的基础，然后理解 token 概率如何产生，接着理解梯度和训练 loss，最后进入 RLHF/PPO 里的采样估计、reward、advantage、策略约束和更新幅度控制。

## 阅读入口

| 主题 | 说明 | 演示 |
|---|---|---|
| [公式阅读方法](reading-formulas.md) | 遇到新公式时如何从符号读到代码张量 | [notebook](reading-formulas.ipynb) |
| [概率分布与期望](probability-and-expectation.md) | 概率分布、随机抽样、期望展开成求和，以及普通平均和加权平均 | [notebook](probability-and-expectation.ipynb) |
| [条件概率与链式法则](conditional-probability-and-chain-rule.md) | 条件概率、联合概率、序列概率链式展开和 next-token prediction | [notebook](conditional-probability-and-chain-rule.ipynb) |
| [Log 与 Exp](log-and-exp.md) | 对数、指数、log-space 计算、概率连乘和概率比值 | [notebook](log-and-exp.ipynb) |
| [Softmax 与 Logits](softmax-and-logits.md) | logits 如何通过 softmax 变成 token 概率，以及如何取得目标 token logprob | [notebook](softmax-and-logits.ipynb) |
| [LogSumExp 与 LogSoftmax](logsumexp-and-log-softmax.md) | 稳定计算 logsumexp、log_softmax，以及从 logits 到 token logprob 的路径 | [notebook](logsumexp-and-log-softmax.ipynb) |
| [梯度、链式法则与优化方向](gradient-basics.md) | 导数、梯度、链式法则、梯度下降/上升，以及为什么最大化目标常写成负 loss | [notebook](gradient-basics.ipynb) |
| [熵与交叉熵](entropy-and-cross-entropy.md) | 熵、交叉熵、one-hot 标签下的 NLL，以及 SFT loss 的直觉 | [notebook](entropy-and-cross-entropy.ipynb) |
| [负对数似然](negative-log-likelihood.md) | 为什么 `-log p` 可以作为 loss，以及它和 cross entropy、SFT loss 的关系 | [notebook](negative-log-likelihood.ipynb) |
| [Mask 与序列 Loss 平均](masking-and-sequence-loss.md) | loss mask、response-only loss、padding 忽略和有效 token 平均 | [notebook](masking-and-sequence-loss.ipynb) |
| [KL 散度与 KL 惩罚](kl-divergence.md) | KL 如何衡量分布差异，以及 reference model、策略偏移和 KL reward 的直觉 | [notebook](kl-divergence.ipynb) |
| [Advantage 与 Returns](advantage-and-returns.md) | reward、return、baseline、advantage 以及它们如何指导策略更新 | [notebook](advantage-and-returns.ipynb) |
| [Monte Carlo 与 Importance Sampling](monte-carlo-and-importance-sampling.md) | 用采样估计期望、用 importance ratio 修正分布差异，以及 PPO ratio 的来源 | [notebook](monte-carlo-and-importance-sampling.ipynb) |
| [Policy Gradient](policy-gradient.md) | 为什么 `logprob * advantage` 可以更新策略，以及它和 PPO objective 的关系 | [notebook](policy-gradient.ipynb) |
| [PPO Ratio 与 Clip](ppo-ratio-and-clip.md) | PPO 里的概率比值、advantage、clip 和更新幅度限制 | [notebook](ppo-ratio-and-clip.ipynb) |

## 使用方式

每个主题都包含一个 Markdown 文档和一个同名 notebook。建议先读 Markdown 建立理解路径，再运行 notebook 做数值验证。

新增公式主题时，优先保持下面的节奏：

1. 大节开头先写学习直觉。
2. 解释第一次出现的符号。
3. 给展开推导和具体数值例子。
4. 最后连接到 LLM/RL/SFT 里的代码形态。
