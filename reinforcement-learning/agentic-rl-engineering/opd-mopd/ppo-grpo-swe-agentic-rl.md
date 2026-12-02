# PPO / GRPO 在 SWE RL 与 Agentic RL 中的使用：从算法到工程链路

> 适合背景：后端 / Kubernetes / Linux / Go / Agentic RL Infra / Agent Harness / Sandbox / SWE-bench / Terminal-Bench / SFT / RL / trajectory / verifier / reward 已有一定了解，希望继续深入理解 PPO、GRPO 在大模型后训练和 Agentic RL 中的位置。

---

## 目录

1. [先给结论：PPO / GRPO 到底是什么](#1-先给结论ppo--grpo-到底是什么)
2. [LLM RL 的基本训练闭环](#2-llm-rl-的基本训练闭环)
3. [为什么 Agentic RL 需要 PPO / GRPO](#3-为什么-agentic-rl-需要-ppo--grpo)
4. [PPO：Proximal Policy Optimization](#4-ppoproximal-policy-optimization)
5. [PPO 在 LLM 训练中的关键对象](#5-ppo-在-llm-训练中的关键对象)
6. [PPO 在 SWE RL 中如何消费 trajectory](#6-ppo-在-swe-rl-中如何消费-trajectory)
7. [GRPO：Group Relative Policy Optimization](#7-grpogroup-relative-policy-optimization)
8. [GRPO 为什么适合 SWE / Agentic RL](#8-grpo-为什么适合-swe--agentic-rl)
9. [PPO 与 GRPO 的核心差异](#9-ppo-与-grpo-的核心差异)
10. [SWE RL 中一条 trajectory 如何变成训练样本](#10-swe-rl-中一条-trajectory-如何变成训练样本)
11. [Reward / Verifier 设计对 PPO / GRPO 的影响](#11-reward--verifier-设计对-ppo--grpo-的影响)
12. [Credit Assignment：Agentic RL 的真正难点](#12-credit-assignmentagentic-rl-的真正难点)
13. [异步训练、off-policy 与 staleness](#13-异步训练off-policy-与-staleness)
14. [训练指标如何看：task_reward、logprob diff、grad_norm](#14-训练指标如何看task_rewardlogprob-diffgrad_norm)
15. [PPO / GRPO 与 SFT、RLVR、RLHF 的关系](#15-ppo--grpo-与-sftrlvrrlhf-的关系)
16. [在你的 Agentic RL Infra 中如何落位](#16-在你的-agentic-rl-infra-中如何落位)
17. [实践建议：SWE RL 起步更推荐怎么做](#17-实践建议swe-rl-起步更推荐怎么做)
18. [总结](#18-总结)
19. [References](#19-references)

---

## 1. 先给结论：PPO / GRPO 到底是什么

**PPO / GRPO 不是 Agent 框架，不是 Sandbox，不是 Verifier，也不是 SWE-bench 的 runner。**

它们是 **RL 训练端的 policy optimization algorithm**，也就是：

> Agent 在 sandbox 里跑 SWE / Terminal / Tool-use 任务，产出 trajectory 和 reward；PPO / GRPO 负责把这些 trajectory + reward 转换成梯度，更新模型权重。

可以粗略理解成：

```text
Agent Harness / Sandbox
    负责：跑任务、交互、采集轨迹、计算 reward

PPO / GRPO
    负责：看哪些输出更好，哪些输出更差，然后调整模型参数
```

在你的工程语境中：

```text
SWE Instance / Terminal Task
    ↓
Agent Harness：OpenHands / mini-SWE-agent / 自研 Agent
    ↓
Sandbox：Docker / K8s / gVisor / custom sandbox backend / VM
    ↓
Trajectory：messages + tool calls + token ids + old logprobs
    ↓
Verifier / Reward：resolved / tests pass / partial reward
    ↓
PPO / GRPO：计算 loss，更新 actor model
    ↓
New CKPT：新的模型权重
```

一句话总结：

> **Agent Harness 负责“跑”；Verifier 负责“判”；PPO / GRPO 负责“学”。**

---

## 2. LLM RL 的基本训练闭环

传统强化学习里有几个核心概念：

| 概念 | 传统 RL 中的含义 | LLM / Agentic RL 中的对应物 |
|---|---|---|
| Agent | 做决策的智能体 | LLM policy + agent scaffold |
| Environment | 环境 | repo / shell / browser / API / sandbox |
| State | 当前状态 | prompt、对话历史、工具输出、仓库状态 |
| Action | 动作 | assistant tokens、tool call、shell command、patch |
| Reward | 奖励 | test pass、resolved、人工偏好、格式分、成本惩罚 |
| Policy | 策略 | 当前 LLM 参数决定的生成分布 |
| Trajectory | 一整段交互轨迹 | 多轮 messages + tool calls + observations + logprobs |

在 LLM RL 里，一个最小闭环是：

```text
prompt / task
   ↓
policy model 生成 response / action
   ↓
environment / sandbox 执行 action
   ↓
verifier / reward function 打分
   ↓
PPO / GRPO 根据 reward 更新 policy model
```

对于 SWE RL，这里的 environment 不是抽象环境，而是真实的工程环境：

```text
Git repo + issue + base commit + tests + shell + package manager + sandbox runtime
```

例如一个 SWE-bench instance 通常包含：

```text
repo: django/django
instance_id: django__django-xxxxx
base_commit: 某个 Git commit
problem_statement: issue 描述
patch: 参考修复 patch
test_patch: 用于验证的测试 patch
```

Agent 要做的不是直接输出一个答案，而是在 sandbox 中：

```text
1. 阅读 issue
2. 搜索代码
3. 理解失败测试或复现路径
4. 修改源码
5. 运行测试
6. 修复错误
7. 最终提交 patch
```

Verifier 最后判断：

```text
resolved = true / false
reward = 1 / 0 / partial score
```

这就是 SWE RL 的核心数据来源。

---

## 3. 为什么 Agentic RL 需要 PPO / GRPO

SFT 可以教模型“应该怎么做”，但是 SFT 本质上是模仿学习：

```text
给模型一条专家轨迹：
  input -> expert output

训练模型提高 expert output 的概率。
```

SFT 的优点是稳定、简单、容易让模型学会格式和协议。比如：

```text
如何调用 shell
如何读文件
如何编辑文件
如何按 agent protocol 输出 tool call
如何总结 patch
```

但是 SFT 的限制是：

```text
1. 它只模仿已有数据，不直接优化最终任务成功率。
2. 专家轨迹不一定覆盖所有失败场景。
3. 模型可能学会“看起来像会做”，但不一定真的能通过 verifier。
4. 对 long-horizon agent 任务，成功策略可能需要大量试错。
```

RL 的目标是：

> 让模型在可验证环境里试错，然后强化真正带来成功的行为。

所以对于 SWE / Terminal / Tool-use 任务，RL 的价值很明显：

```text
SFT：教模型怎么像一个 SWE agent 一样行动
RL：让模型真正优化 resolved rate / pass rate / task reward
```

PPO / GRPO 就是这个“优化”的算法层。

---

## 4. PPO：Proximal Policy Optimization

PPO 全名是 **Proximal Policy Optimization**，由 Schulman 等人在 2017 年提出。

PPO 的直觉非常简单：

> 如果某些 trajectory reward 高，就提高模型生成这些 token / action 的概率；如果某些 trajectory reward 低，就降低它们的概率。但是每次更新不能太猛，否则模型会崩。

### 4.1 为什么不能更新太猛

LLM 已经是一个大规模预训练模型。RL 如果更新过猛，可能出现：

```text
原来能写代码 → RL 后开始乱输出
原来格式稳定 → RL 后为了骗 reward 输出奇怪格式
原来遵守工具协议 → RL 后开始绕过协议
原来通用能力强 → RL 后过拟合某个 verifier
```

所以 PPO 的核心不是“尽可能大地强化成功样本”，而是：

> 在保持新策略接近旧策略的前提下，小步、稳定地提升 reward。

这就是 **Proximal** 的含义：靠近旧策略。

### 4.2 PPO 的 ratio

PPO 会比较同一段 token 在新旧模型下的概率：

```text
ratio = 新策略生成该 token 的概率 / 旧策略生成该 token 的概率
```

用公式表示：

```text
r_t(θ) = π_θ(a_t | s_t) / π_old(a_t | s_t)
```

在 LLM 中通常用 logprob 计算：

```text
ratio = exp(new_logprob - old_logprob)
```

含义是：

```text
ratio > 1：新模型比旧模型更倾向于生成这个 token
ratio < 1：新模型比旧模型更不倾向于生成这个 token
```

### 4.3 Advantage

PPO 不只是看 reward，而是看 **advantage**：

```text
advantage = 实际结果比预期好多少
```

如果：

```text
advantage > 0
```

说明这条轨迹比预期好，应该提高概率。

如果：

```text
advantage < 0
```

说明这条轨迹比预期差，应该降低概率。

在经典 PPO 中，advantage 通常来自 value model / critic：

```text
Advantage = Return - V(s)
```

其中：

```text
V(s) = 从当前状态继续下去，平均能拿多少 reward
```

例如：

```text
某个 SWE issue 平均成功概率只有 0.2
某条 rollout 最终成功，reward = 1
那么它比预期好很多，advantage 为正
```

### 4.4 PPO 的 clip

PPO 的另一个核心是 clip。

如果不限制 ratio，成功 trajectory 可能被过度强化，失败 trajectory 可能被过度惩罚。PPO 会把 ratio 限制在一个范围内，例如：

```text
[1 - ε, 1 + ε]
```

如果 ε = 0.2，那么 ratio 大致限制在：

```text
[0.8, 1.2]
```

这表示：

```text
新策略可以比旧策略更喜欢某些 token，但不要一次喜欢太多。
新策略可以比旧策略更讨厌某些 token，但不要一次讨厌太多。
```

PPO 的核心 loss 可以直觉理解为：

```text
maximize min(
  ratio * advantage,
  clipped_ratio * advantage
)
```

实际训练里还会加上：

```text
KL penalty
entropy bonus
value loss
length penalty
mask
normalization
```

但最核心的仍然是：

```text
ratio + advantage + clip
```

---

## 5. PPO 在 LLM 训练中的关键对象

PPO 用在 LLM RL 时，通常会涉及这些对象：

| 对象 | 作用 |
|---|---|
| Actor / Policy Model | 当前要训练的模型 |
| Old Policy | 生成 rollout 时的模型快照 |
| Reference Model | 通常是 SFT/base model，用于 KL 约束 |
| Reward Model / Verifier | 给输出打分 |
| Value Model / Critic | 估计状态价值，提供 baseline |
| Old Logprobs | rollout 时旧模型对输出 token 的 log probability |
| New Logprobs | 当前 actor 重新 forward 算出的 log probability |
| Advantage | 判断某条轨迹应该被鼓励还是抑制 |
| Loss Mask | 决定哪些 token 参与训练 |

在 RLHF 场景中，经常是：

```text
SFT model
  ↓
Reward model：由人工偏好排序训练
  ↓
PPO：优化模型输出更符合人类偏好
```

在 RLVR / SWE RL 场景中，reward 不一定来自人工偏好模型，而可以来自 verifier：

```text
SWE task
  ↓
Agent rollout
  ↓
unit tests / hidden tests / evaluator
  ↓
reward = resolved / not resolved
  ↓
PPO / GRPO
```

所以，RLHF 和 SWE RL 的共同点是：

```text
都用 reward 优化模型行为
```

区别是：

```text
RLHF 的 reward 通常来自人类偏好模型
SWE RL 的 reward 通常来自自动 verifier / test pass
```

---

## 6. PPO 在 SWE RL 中如何消费 trajectory

假设 Agent Harness 运行一个 SWE task：

```text
repo: django/django
issue: 某个真实 bug
base_commit: xxx
test_patch: xxx
```

Agent 在 sandbox 中运行：

```text
1. checkout repo
2. 初始化依赖
3. 阅读 issue
4. 搜索相关文件
5. 修改代码
6. 运行测试
7. 根据错误继续修复
8. 输出最终 patch
```

最终会得到一条 trajectory：

```json
{
  "instance_id": "django__django-xxxxx",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "issue ..."},
    {"role": "assistant", "content": "... tool call ..."},
    {"role": "tool", "content": "command output ..."},
    {"role": "assistant", "content": "... patch ..."}
  ],
  "input_token_ids": [...],
  "output_token_ids": [...],
  "old_logprobs": [...],
  "loss_mask": [...],
  "reward": 1.0,
  "resolved": true
}
```

PPO 训练端会做：

```text
1. 读取 trajectory
2. 用当前 actor model 对 input + output 重新 forward
3. 得到 new_logprobs
4. 对比 old_logprobs 得到 ratio
5. 用 reward + value model 计算 advantage
6. 用 PPO clipped objective 计算 policy loss
7. 训练 value model / critic
8. 计算 KL penalty，防止偏离 reference model 过远
9. backward + optimizer step
10. 生成新的 actor ckpt
```

所以你之前理解的这条链路是正确的：

```text
trajectory.jsonl 提供：
  Input Tokens + Output Tokens + Old Logprobs + Mask + Metadata

result.json 提供：
  Reward / resolved / error / verifier result

RL 框架负责：
  重新 forward + 计算 loss + backward + 更新模型权重
```

PPO / GRPO 就是在“重新 forward + backward”这一段发挥作用。

---

## 7. GRPO：Group Relative Policy Optimization

GRPO 全名是 **Group Relative Policy Optimization**。

它来自 DeepSeekMath，是 PPO 的一个变体。它的核心动机是：

> 不再训练一个单独的 value model / critic，而是对同一个 prompt 采样多条 response，用组内 reward 的相对高低来估计 advantage。

### 7.1 PPO 的 baseline 来自 value model

PPO 通常需要：

```text
Advantage = Reward - ValueModel(state)
```

也就是说，需要一个 value model 估计：

```text
这个状态本来预期能拿多少 reward？
```

这会带来额外成本：

```text
1. 多一个 critic / value model
2. 多一份显存开销
3. 多一个 value loss
4. critic 本身也可能训练不稳
5. actor / critic / ref model / reward model 系统复杂度高
```

### 7.2 GRPO 的 baseline 来自 group mean

GRPO 的做法是：

```text
同一个 prompt / task，采样 K 条 rollout
比较这 K 条 rollout 的 reward
比组内平均值高的，advantage 为正
比组内平均值低的，advantage 为负
```

例如同一个 SWE issue 采样 8 条：

```text
rollout_1 reward = 1
rollout_2 reward = 0
rollout_3 reward = 0
rollout_4 reward = 1
rollout_5 reward = 0
rollout_6 reward = 0
rollout_7 reward = 0
rollout_8 reward = 0
```

组内均值：

```text
mean_reward = 0.25
```

组内标准差大约是：

```text
std_reward ≈ 0.433
```

每条轨迹的 advantage 可以近似为：

```text
A_i = (r_i - mean_reward) / std_reward
```

于是：

```text
成功轨迹: (1 - 0.25) / 0.433 ≈ +1.73
失败轨迹: (0 - 0.25) / 0.433 ≈ -0.58
```

含义非常直观：

```text
同一个 issue 下，成功 rollout 比失败 rollout 更好。
所以提高成功轨迹 token 的概率，降低失败轨迹 token 的概率。
```

这就是 GRPO 的 “Group Relative”。

---

## 8. GRPO 为什么适合 SWE / Agentic RL

SWE / Terminal / Tool-use 任务天然适合 **verifiable reward**。

例如：

```text
代码是否通过测试？
issue 是否 resolved？
命令行任务最终文件是否正确？
服务是否启动成功？
benchmark score 是否达标？
```

这类 reward 通常可以自动计算，不一定需要人工偏好模型。

### 8.1 SWE RL 的 reward 往往是 outcome-level

最简单的 SWE reward：

```text
resolved = true  -> reward = 1
resolved = false -> reward = 0
```

这非常适合 GRPO 的 group sampling：

```text
同一个 SWE issue 采样 8 条 trajectory
跑 verifier
得到 8 个 reward
用组内相对分数训练
```

例如：

```text
case A rewards = [1,0,0,0,0,0,0,0]
```

这是一个很好的 GRPO 训练样本，因为组内有差异。

### 8.2 GRPO 对 case 难度很敏感

GRPO 最喜欢的是中等难度样本：

```text
有些 rollout 成功
有些 rollout 失败
```

如果 case 太难：

```text
rewards = [0,0,0,0,0,0,0,0]
```

那么组内没有差异，advantage 退化。

如果 case 太简单：

```text
rewards = [1,1,1,1,1,1,1,1]
```

也没有差异，学习信号同样弱。

所以 SWE RL 中经常要做：

```text
Pass Rate 打标
难度分桶
失败 case 回流
n_samples 调整
temperature 调整
partial reward 设计
curriculum learning
```

### 8.3 为什么 n_samples 很关键

GRPO 依赖同题多采样。比如：

```text
n_samples = 8
```

含义不是 batch size 等于 8，而是：

```text
每个 task / prompt 生成 8 条候选 rollout
```

如果同一个 task 只有 1 条 rollout，就无法做“组内相对比较”。

所以在 SWE RL 配置中经常会看到：

```text
batch_size: 64
n_samples: 8
```

一种常见理解是：

```text
一个训练 batch 里有若干个 task group
每个 task group 下有 n_samples 条 trajectory
GRPO 在每个 group 内计算 relative advantage
```

---

## 9. PPO 与 GRPO 的核心差异

| 维度 | PPO | GRPO |
|---|---|---|
| 全称 | Proximal Policy Optimization | Group Relative Policy Optimization |
| baseline 来源 | value model / critic | 同一个 prompt 下多条 rollout 的 reward 均值 |
| 是否需要 critic | 通常需要 | 通常不需要 |
| 系统复杂度 | 更高 | 更低 |
| 显存开销 | actor + critic + ref 等，较高 | 少一个 critic，通常更省 |
| 采样要求 | 不强制同题多采样 | 强依赖 group sampling |
| 适合 reward | dense / process / terminal 都可 | outcome-level / verifiable reward 很适合 |
| 对 SWE RL 的适配 | 适合复杂过程奖励和 value estimation | 适合同一个 issue 多条 rollout + verifier reward |
| 主要风险 | critic 不稳、系统复杂 | 全 0 / 全 1 group 没信号 |
| 工程起步难度 | 较高 | 较低 |

一句话区分：

```text
PPO：用 value model 判断“这条轨迹比预期好多少”。
GRPO：用同题多条 rollout 判断“这条轨迹比同伴好多少”。
```

对于 SWE / Agentic RL 起步，我通常会优先考虑 GRPO，因为：

```text
1. verifier reward 明确
2. 同一个 issue 可以多采样
3. 不需要额外 critic
4. 更容易先跑通训练闭环
5. 和 pass rate / resolved rate 的目标更直接相关
```

但 PPO 仍然重要，尤其当你想引入：

```text
step reward
process reward
long-horizon state value estimation
更细粒度 credit assignment
复杂 agent workflow
```

---

## 10. SWE RL 中一条 trajectory 如何变成训练样本

可以把链路拆成 8 层。

### 10.1 Dataset Instance

输入是一个任务实例：

```text
repo
base_commit
problem_statement
test_patch
metadata
```

例如 SWE-bench / SWE-bench Verified / SWE-bench Multilingual / 内部 SWE 数据集。

### 10.2 Sandbox 初始化

Agent Harness 创建运行环境：

```text
checkout repo
安装依赖
应用必要测试 patch
设置环境变量
限制网络 / 文件系统权限
启动任务进程
```

### 10.3 Agent Rollout

Agent 开始执行：

```text
LLM call
  ↓
tool call / shell command / edit file
  ↓
observation
  ↓
LLM call
  ↓
...
```

每一轮都可能产生：

```text
input tokens
output tokens
old logprobs
tool call
tool output
timestamp
error / timeout
```

### 10.4 Trajectory 记录

Trajectory 不是普通日志，而是训练数据契约。

至少需要包含：

```text
input_token_ids
output_token_ids
old_logprobs
attention_mask
loss_mask
turn_id
sample_id
group_id
model_version
prompt_version
agent_version
sandbox metadata
```

### 10.5 Verifier 执行

Verifier 判断任务结果：

```text
patch 是否能 apply
测试是否通过
目标 issue 是否 resolved
是否修改了 forbidden files
是否作弊
是否超时
```

### 10.6 Reward 计算

Reward 可能是：

```text
binary reward:
  resolved ? 1 : 0

partial reward:
  compile pass
  visible tests pass
  hidden tests pass
  patch quality
  no test tampering
  token cost penalty
```

### 10.7 PPO / GRPO 训练样本

训练端拿到：

```text
trajectory.jsonl
result.json
```

然后构造：

```text
prompt_tokens
response_tokens
old_logprobs
advantages
returns
loss_mask
kl_mask
```

### 10.8 Actor 更新

训练框架重新 forward：

```text
new_logprobs = actor.forward(prompt_tokens, response_tokens)
ratio = exp(new_logprobs - old_logprobs)
loss = PPO/GRPO clipped objective + KL penalty + other losses
backward
optimizer.step()
```

最后产出新的 ckpt。

---

## 11. Reward / Verifier 设计对 PPO / GRPO 的影响

PPO / GRPO 本身只是优化算法。真正决定 SWE RL 是否有效的，往往是 reward 和 verifier。

### 11.1 最简单 reward

```text
resolved = true  -> 1
resolved = false -> 0
```

优点：

```text
清晰
稳定
和最终目标一致
不容易引入人为偏差
```

缺点：

```text
太稀疏
早期全 0 很多
GRPO group 没区分度
难以定位哪一步贡献成功
```

### 11.2 Mix Reward

更实用的设计是 mix reward：

```text
final_reward =
  1.0 * resolved
+ 0.2 * compile_pass
+ 0.2 * relevant_tests_pass
+ 0.1 * patch_applies
- 0.2 * timeout
- 0.3 * invalid_format
- 1.0 * test_tampering
- 0.001 * token_cost
```

这类 reward 可以缓解 sparse reward 问题。

但是 reward shaping 不能太重，否则模型可能学偏：

```text
只追求 compile pass，不真正解决 issue
只让 visible tests 过，不管 hidden tests
为了低 token cost 过早停止
为了 patch 小而不完整修复
```

所以 reward 层级通常应该是：

```text
最高优先级：真实 resolved / hidden tests
中间信号：compile / relevant tests / patch applies
负向约束：作弊 / 超时 / 无效格式 / 成本
```

### 11.3 Reward hacking 风险

SWE / Terminal verifier 如果设计不严谨，agent 可能学会：

```text
删除测试
修改测试
伪造命令输出
跳过校验
hardcode hidden case
利用环境漏洞
用网络访问答案
污染缓存
```

所以 verifier 需要检查：

```text
test integrity
forbidden file modification
patch diff scope
command audit
network isolation
sandbox reset
hidden tests
artifact validation
timeout behavior
```

RL 会放大 reward 的缺陷。如果 verifier 有漏洞，PPO / GRPO 可能会非常高效地把模型训练成“钻漏洞高手”。

---

## 12. Credit Assignment：Agentic RL 的真正难点

SWE / Agentic RL 最难的问题之一不是 PPO/GRPO 公式，而是 **credit assignment**。

问题是：

```text
Agent 跑了 80 轮
读了 20 个文件
执行了 30 条命令
修改了 5 个文件
最后测试通过 / 不通过

那么成功到底归功于哪一步？
失败到底是哪一步造成的？
```

如果只把最终 reward 广播到整条 trajectory：

```text
reward = 1
整条 trajectory 所有 assistant tokens 都给正 advantage
```

会有问题。

成功轨迹里也可能包含无效探索：

```text
前 30 步都在绕路
第 31 步才找到正确文件
最后修好了
```

如果整条轨迹都给正 reward，模型可能也会学到“绕路 30 步”。

失败轨迹中也可能包含有价值行为：

```text
成功定位 bug
写出接近正确的 patch
但最后一个边界 case 没处理好
```

如果整条轨迹都给负 reward，模型可能把好的定位能力也一起压掉。

所以 Agentic RL 中常见改进方向包括：

```text
step-level reward
process reward model
test progress reward
state graph reward propagation
tool call quality scoring
trajectory trimming
只训练关键 action token
失败原因分类
成功轨迹蒸馏
```

对于早期 SWE RL，先使用 outcome reward + GRPO 跑通闭环是合理的；但长期看，credit assignment 一定会成为核心瓶颈。

---

## 13. 异步训练、off-policy 与 staleness

在大规模 SWE / Agentic RL 中，rollout 和 training 通常是解耦的：

```text
SGLang / vLLM rollout workers:
  不断生成 trajectory

Megatron / FSDP trainer:
  不断消费 trajectory 更新 actor
```

这会带来一个问题：

```text
trajectory 是旧模型生成的
训练时 actor 已经更新了几步
```

这就是 **staleness / off-policy**。

PPO / GRPO 理论上更偏 on-policy，也就是：

```text
最好用当前模型刚生成的数据训练当前模型
```

但工程上为了吞吐，往往会异步：

```text
rollout 不等 training
training 不等 rollout
```

这样 GPU 利用率更高，但样本可能过旧。

### 13.1 old logprobs 为什么重要

因为 PPO / GRPO 要算：

```text
ratio = exp(new_logprob - old_logprob)
```

如果 old logprobs 是 rollout 时记录的，新 logprobs 是当前 actor 重新 forward 得到的，那么二者差异可以反映样本是否过旧。

常见指标：

```text
rollout_logp_abs_diff_mean
```

直觉：

```text
数值小：新旧策略差异小，样本还比较 on-policy
数值大：新旧策略差异大，样本 stale / off-policy 更严重
```

### 13.2 max_head_offpolicyness

如果系统里有类似：

```text
max_head_offpolicyness: 1
```

可以理解为限制 rollout 数据和当前训练 actor 之间的版本差距。

目的：

```text
不要让太旧的 trajectory 进入训练
避免 ratio 爆炸
避免 PPO/GRPO clip 失效
保持训练稳定
```

### 13.3 异步训练的取舍

同步训练：

```text
优点：on-policy，算法稳定
缺点：rollout 要等最长样本结束，吞吐差
```

异步训练：

```text
优点：rollout 和 training 解耦，GPU 利用率高
缺点：staleness，需要额外稳定机制
```

所以在 SGLang + AReaL / Megatron 这类系统里，吞吐瓶颈和训练稳定性经常纠缠在一起。

---

## 14. 训练指标如何看：task_reward、logprob diff、grad_norm

你之前看到的指标：

```text
grpo_actor/task_reward/avg
grpo_actor/train/rollout_logp_abs_diff_mean
grpo_actor/train/grad_norm
```

可以这样理解。

### 14.1 grpo_actor/task_reward/avg

这是任务 reward 均值。

理想变化：

```text
前期：缓慢上升
中期：明显改善
后期：进入平台期
```

异常情况：

```text
一直不涨：
  reward 太稀疏
  case 太难
  group 全 0 太多
  n_samples 不够
  verifier 太严格
  actor 基础能力不够
  loss mask / logprob 对齐有问题

突然暴涨：
  可能真的学会了
  也可能 reward hacking
  需要立刻看 eval pass rate 和样例 diff

训练 reward 涨，但 benchmark 不涨：
  reward 和真实目标不一致
  数据污染
  verifier 太弱
  overfit 内部任务
```

### 14.2 rollout_logp_abs_diff_mean

这个指标衡量 rollout 时旧模型和训练时当前 actor 的 logprob 差异。

理想情况：

```text
保持在较小且稳定范围
```

异常情况：

```text
持续变大：
  rollout 数据过旧
  actor 更新太快
  异步 staleness 严重
  learning rate 太大
  KL / clip 控制不足
  rollout/training 版本同步有问题
```

它和 off-policy 问题强相关。

### 14.3 grad_norm

grad_norm 反映梯度大小。

理想情况：

```text
有波动，但整体稳定
没有频繁尖峰
没有长期接近 0
```

异常情况：

```text
突然尖峰：
  reward 异常
  advantage 爆炸
  group std 太小
  ratio 爆炸
  极端长 trajectory
  loss mask 错误
  梯度裁剪前数值异常

长期接近 0：
  group reward 全一样
  没有有效学习信号
  loss mask 全 0
  learning rate 太低
  KL 约束过强
```

### 14.4 指标之间要联合看

不要单看一个指标。

例如：

```text
task_reward 上升 + eval pass rate 上升 + logp diff 稳定 + grad_norm 稳定
  -> 健康

train reward 上升 + eval 不涨 + reward hacking 样例增多
  -> reward 设计可能有问题

reward 不涨 + grad_norm 接近 0
  -> 数据没有区分度，group 全 0 / 全 1

reward 波动大 + grad_norm 尖峰 + logp diff 变大
  -> 训练不稳定，可能 off-policy / advantage / lr 问题
```

---

## 15. PPO / GRPO 与 SFT、RLVR、RLHF 的关系

### 15.1 SFT

SFT 是 supervised fine-tuning：

```text
给定 input 和 expert output
最大化 expert output 的 likelihood
```

在 Agentic RL 中，SFT 常用来教模型：

```text
agent 协议
工具调用格式
代码搜索方式
patch 输出格式
基本 debug 流程
```

### 15.2 RLHF

RLHF 是 Reinforcement Learning from Human Feedback。

典型链路：

```text
人工示范数据
  ↓
SFT
  ↓
收集模型输出 pairwise ranking
  ↓
训练 reward model
  ↓
PPO 等算法优化模型
```

InstructGPT 是经典代表。

### 15.3 RLVR

RLVR 是 Reinforcement Learning from Verifiable Rewards。

它不主要依赖人工偏好，而是依赖可自动验证的 reward：

```text
数学题答案是否正确
代码是否通过测试
SWE issue 是否 resolved
Terminal task 是否完成
```

SWE RL 更接近 RLVR：

```text
reward = verifier / tests / resolved
```

### 15.4 PPO / GRPO 的位置

```text
Base Model
  ↓
SFT：学格式、协议、基本能力
  ↓
RLHF / RLVR：通过 reward 优化行为
  ↓
PPO / GRPO：具体 policy optimization 算法
  ↓
Eval：SWE-bench / Terminal-Bench / 内部看板
  ↓
数据回流：失败 case、成功轨迹、hard negative
```

一句话：

```text
SFT 教模型怎么做。
PPO / GRPO 让模型在 reward 上做得更好。
```

---

## 16. 在你的 Agentic RL Infra 中如何落位

结合你的系统目标，可以这样分层：

```text
┌────────────────────────────────────────────┐
│ Dataset / Task Layer                        │
│ SWE-bench / Terminal-Bench / Internal Tasks │
└──────────────────────┬─────────────────────┘
                       │
                       ▼
┌────────────────────────────────────────────┐
│ Agent Harness Layer                         │
│ OpenHands / mini-SWE-agent / custom agent   │
└──────────────────────┬─────────────────────┘
                       │
                       ▼
┌────────────────────────────────────────────┐
│ Sandbox Runtime Layer                       │
│ Docker / K8s / gVisor / VM / custom sandbox │
└──────────────────────┬─────────────────────┘
                       │
                       ▼
┌────────────────────────────────────────────┐
│ Rollout / Inference Layer                   │
│ SGLang / vLLM / model serving               │
│ collect token ids + old logprobs            │
└──────────────────────┬─────────────────────┘
                       │
                       ▼
┌────────────────────────────────────────────┐
│ Verifier / Reward Layer                     │
│ tests / resolved / partial reward / penalty │
└──────────────────────┬─────────────────────┘
                       │
                       ▼
┌────────────────────────────────────────────┐
│ RL Training Layer                           │
│ PPO / GRPO / async PPO / decoupled PPO      │
│ Megatron / FSDP / DeepSpeed / AReaL         │
└──────────────────────┬─────────────────────┘
                       │
                       ▼
┌────────────────────────────────────────────┐
│ CKPT / Eval / Release Layer                 │
│ new actor ckpt / pass rate / regression     │
└────────────────────────────────────────────┘
```

在这个结构里：

```text
OpenHands / mini-SWE-agent：负责执行 agent 行为
Sandbox：负责隔离和可复现运行环境
SGLang / vLLM：负责 rollout 推理
trajectory.jsonl：负责训练数据契约
result.json：负责 reward / verifier 结果
PPO / GRPO：负责从 trajectory 学习
Megatron / AReaL：负责大规模训练系统
Eval 看板：负责判断 ckpt 是否真的变好
```

---

## 17. 实践建议：SWE RL 起步更推荐怎么做

如果你的目标是验证完整 Agentic RL 闭环，我建议分阶段。

### 17.1 第一阶段：先跑通 Eval

目标不是训练，而是证明 harness 可信。

```text
1. 选 SWE-bench Verified 的一小部分 case
2. 用开源 / 已知模型跑 OpenHands 或 mini-SWE-agent
3. 对齐官方或社区已知分数趋势
4. 确认 sandbox、verifier、patch apply、test runner 没问题
```

如果 eval harness 不可信，后面 RL reward 就不可信。

### 17.2 第二阶段：采集 trajectory

重点是数据契约。

需要确保：

```text
input tokens / output tokens 可复现
old logprobs 正确
loss mask 正确
trajectory 与 result 能按 sample_id / group_id 对齐
sandbox result 可追溯
error / timeout 有明确字段
```

### 17.3 第三阶段：GRPO 小规模闭环

先用 GRPO，因为不需要 critic。

建议：

```text
n_samples = 4 或 8
选择中等难度 case
reward 先用 resolved + 少量 partial reward
严格检查 reward hacking
观察 task_reward、eval pass rate、logp diff、grad_norm
```

### 17.4 第四阶段：扩大任务和并发

重点转向系统吞吐：

```text
rollout 并发
sandbox 创建速度
repo/cache 复用
依赖安装缓存
SGLang decode 吞吐
训练消费速度
异步 staleness
```

### 17.5 第五阶段：引入更细 reward / PPO 变体

当 outcome reward 遇到瓶颈时，再考虑：

```text
process reward
step reward
tool call reward
state graph reward propagation
critic / value model
PPO / decoupled PPO / async PPO
trajectory filtering
success trajectory distillation
```

---

## 18. 总结

PPO / GRPO 在 SWE RL 和 Agentic RL 中的本质是：

```text
用 agent 在 sandbox 里试错得到的 trajectory + reward，
反过来更新 LLM policy，
让模型以后更倾向于产生能解决任务的行为。
```

PPO 的核心是：

```text
actor + critic + advantage + clipped ratio + KL
```

GRPO 的核心是：

```text
同一个 task 多采样
组内 reward 相对比较
不用 critic
用 clipped ratio + KL 更新 actor
```

对于 SWE / Agentic RL：

```text
1. Agent Harness 负责跑任务。
2. Sandbox 负责可复现环境。
3. Verifier 负责给 reward。
4. Trajectory 负责保存 token-level 训练数据。
5. PPO / GRPO 负责把 reward 转成梯度。
6. Eval 看板负责判断 ckpt 是否真的变好。
```

如果你的系统已经有：

```text
trajectory.jsonl
result.json
old_logprobs
resolved / reward
n_samples
SGLang rollout
Megatron actor
```

那么 PPO / GRPO 就是训练端消费这些数据的核心算法层。

对于起步阶段，GRPO 通常更适合 SWE RL，因为它天然适合：

```text
同一个 SWE case 多条 rollout + verifier reward + 不训练 critic
```

而 PPO 更适合后续更复杂的场景：

```text
value model
process reward
step-level credit assignment
long-horizon agent workflow
```

最终可以把整个链路记成一句话：

> **SFT 教会模型“像一个 agent 一样行动”；GRPO / PPO 让模型“通过真实 verifier 学会更有效地完成任务”。**

---

## 19. References

### PPO / RLHF / Policy Optimization

1. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. **Proximal Policy Optimization Algorithms**. arXiv:1707.06347, 2017.  
   https://arxiv.org/abs/1707.06347

2. Ouyang, L. et al. **Training language models to follow instructions with human feedback**. arXiv:2203.02155, 2022.  
   https://arxiv.org/abs/2203.02155

### GRPO / Reasoning RL / RLVR

3. Shao, Z. et al. **DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models**. arXiv:2402.03300, 2024.  
   https://arxiv.org/abs/2402.03300

4. DeepSeek-AI. **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning**. arXiv:2501.12948, 2025.  
   https://arxiv.org/abs/2501.12948

### SWE / Terminal / Agent Benchmarks

5. Jimenez, C. E. et al. **SWE-bench: Can Language Models Resolve Real-World GitHub Issues?** arXiv:2310.06770, 2023.  
   https://arxiv.org/abs/2310.06770

6. Terminal-Bench project. **Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces**.  
   https://www.tbench.ai/  
   https://arxiv.org/abs/2601.11868

### Agentic RL Systems / Asynchronous RL

7. Fu, W. et al. **AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning**. arXiv:2505.24298, 2025.  
   https://arxiv.org/abs/2505.24298

8. AReaL Project. **Agentic RL Tutorial**.  
   https://github.com/areal-project/AReaL/blob/main/docs/en/tutorial/agentic_rl.md

9. AReaL Project Repository. **The RL Bridge for LLM-based Agent and Reasoning Training**.  
   https://github.com/areal-project/AReaL

### Credit Assignment / Agentic RL Discussion

10. Agent Lightning / related agentic RL literature. **Training agents by decomposing trajectories and addressing credit assignment**.  
    https://arxiv.org/abs/2508.03680

11. RewardFlow. **Propagating Reward in the State Graphs of Agentic Tasks**.  
    https://openreview.net/forum?id=5oGJbM5u86

---

## 附录：一个极简伪代码

下面是一个非常简化的 GRPO 训练逻辑，只表达概念，不代表真实工程实现：

```python
for batch in task_batches:
    groups = []

    for task in batch:
        # 同一个 task 采样多条 rollout
        trajectories = rollout(policy, task, n_samples=8)

        # verifier 给每条 trajectory 打分
        rewards = [verify(task, traj) for traj in trajectories]

        # 组内 reward 归一化
        mean_r = mean(rewards)
        std_r = std(rewards) + 1e-6
        advantages = [(r - mean_r) / std_r for r in rewards]

        groups.append((trajectories, advantages))

    # 训练 actor
    for trajectories, advantages in groups:
        for traj, adv in zip(trajectories, advantages):
            new_logprobs = actor.forward(traj.input_ids, traj.output_ids)
            old_logprobs = traj.old_logprobs

            ratio = exp(new_logprobs - old_logprobs)
            clipped_ratio = clip(ratio, 1 - eps, 1 + eps)

            policy_loss = -min(ratio * adv, clipped_ratio * adv)
            kl_loss = compute_kl(actor, reference_model, traj)

            loss = policy_loss + beta * kl_loss
            loss.backward()

    optimizer.step()
```

在真实 SWE RL 中，还会有：

```text
attention mask
loss mask
token-level logprob 对齐
turn-level reward propagation
sequence packing
long-context memory 优化
异步 rollout / training
checkpoint version 管理
sandbox error / timeout 处理
reward hacking 检查
```
