# OPD（On-Policy Distillation）概念入门：从直觉到 Agentic RL 使用场景

> 版本定位：这是一份**无数学公式版**的 OPD 入门文档。
>
> 目标读者：后端 / Kubernetes / Linux / Go / Agentic RL Infra 背景，已经知道 SFT、RL、trajectory、reward、sandbox、verifier、agent harness 等概念，但不想一上来陷入 KL、logprob、loss 推导。
>
> 阅读目标：先把 OPD 的核心直觉、为什么需要它、它在 SWE / Agentic RL 里的位置、怎么和 SFT / RL / GRPO 配合讲清楚。

---

## 1. OPD 是什么？

OPD 通常指 **On-Policy Distillation**，可以翻译成：

- 在线策略蒸馏
- 在策略蒸馏
- 基于学生当前策略生成数据的蒸馏

一句话理解：

> OPD 是让学生模型先用自己当前的能力去做题 / 生成回答 / 跑 Agent 轨迹，然后让更强的老师模型在学生自己走到的状态上给指导，最后学生根据这些指导更新自己。

它和普通“老师给标准答案，学生照抄”不太一样。

普通蒸馏更像：

```text
老师先写一份标准答案
学生拿着标准答案学习
```

OPD 更像：

```text
学生自己先做题
老师看学生具体做到了哪一步
老师在学生真实遇到的问题上纠错
学生根据这些纠错更新
更新后的学生再重新自己做题
```

所以 OPD 的核心不是“老师强”，而是：

> 学生在自己真实会犯错的地方接受老师指导。

---

## 2. 为什么需要 OPD？

要理解 OPD，先理解大模型训练里的一个常见问题：

> 训练时看到的是“正确轨迹”，推理时走的是“自己生成的轨迹”。

这两者可能差别很大。

### 2.1 SFT 的问题

SFT 通常使用专家数据、人工数据、标准答案数据。

比如一个 SWE 任务，专家轨迹可能是：

```text
1. 阅读 issue
2. 搜索关键函数
3. 打开正确文件
4. 修改正确函数
5. 运行 targeted test
6. 修复边界 case
7. 提交 patch
```

学生在 SFT 中学到的是：

```text
在专家已经走在正确路径上的情况下，下一步应该怎么做。
```

问题是，真实推理时学生可能会走偏：

```text
1. 阅读 issue
2. 搜索错关键词
3. 打开错误文件
4. 修改错误模块
5. 测试失败
6. 开始乱修
```

这时候，SFT 并没有很好地教学生：

```text
当你已经走错时，应该如何恢复？
```

这就是 OPD 想解决的问题。

---

### 2.2 纯 RL 的问题

纯 RL / GRPO / PPO 通常依赖 reward。

在 SWE 任务里，reward 可能来自 verifier：

```text
resolved = true  -> reward = 1
resolved = false -> reward = 0
```

这很直观，但也有问题：

```text
Agent 跑了 80 轮
最后 failed
reward = 0
```

模型只知道“这条轨迹不好”，但不一定知道：

- 是第 2 步搜索错了吗？
- 是第 7 步打开了错误文件吗？
- 是第 15 步 patch 太大了吗？
- 是第 30 步没有运行 targeted test 吗？
- 是第 60 步被错误日志误导了吗？

纯 RL 的 reward 很多时候是**结果级信号**，而不是**过程级信号**。

OPD 可以补充过程级指导。

---

## 3. OPD 的核心直觉

OPD 的核心直觉可以总结成一句话：

> SFT 教学生看标准答案，RL 告诉学生最后对不对，OPD 则是在学生自己做题过程中指出哪里可以更好。

可以用一个表格理解：

| 方法 | 数据来自哪里 | 信号来自哪里 | 主要作用 |
|---|---|---|---|
| SFT | 专家 / 人工 / 静态数据 | 标准答案 | 学基础格式和行为 |
| 普通 KD | Teacher 预生成数据 | Teacher 答案 | 把强模型能力迁移给弱模型 |
| RL / GRPO | Student 自己 rollout | Reward / Verifier | 优化最终任务结果 |
| OPD | Student 自己 rollout | Teacher 对学生轨迹的指导 | 在学生真实状态上纠偏 |
| OPD + RL | Student 自己 rollout | Teacher + Verifier | Teacher 管过程，Verifier 管结果 |

一句更工程化的话：

```text
SFT：学专家怎么走
KD：学老师怎么答
RL：看最后有没有成功
OPD：学生自己走，老师沿途纠偏
```

---

## 4. 什么叫 On-Policy？

OPD 里的 On-Policy 是最关键的词。

Policy 可以简单理解成：

```text
模型在当前状态下选择下一个 token / action 的策略。
```

对普通 LLM 来说，policy 决定下一个 token：

```text
当前上下文：请修复这个 bug，首先我会...
模型选择：搜索 / 打开文件 / 分析 / 修改代码
```

对 Agent 来说，policy 决定下一步行为：

```text
当前状态：已经读了 issue，看到了测试失败日志
下一步行为：grep 某个函数 / 打开某个文件 / 运行某个测试 / 修改代码
```

On-Policy 的意思是：

> 训练数据来自学生模型当前自己生成的结果，而不是固定数据集，也不是老师预先写好的答案。

也就是说，OPD 不是让学生一直看老师的正确轨迹，而是让学生先自己跑：

```text
Student 当前模型
      ↓
自己生成回答 / trajectory
      ↓
Teacher 在这个 trajectory 上给反馈
      ↓
Student 学习
```

这就让训练更接近真实推理。

---

## 5. Distillation 又是什么意思？

Distillation 是蒸馏。

它的基本思想是：

```text
Teacher 模型大、强、贵
Student 模型小、弱、便宜
目标：把 Teacher 的能力迁移到 Student
```

在 OPD 中，蒸馏不是简单让学生模仿老师完整答案，而是：

```text
学生自己生成一个状态
老师在这个状态上告诉学生：
  - 当前 token 合不合理
  - 当前 action 合不合理
  - 下一步应该更倾向于什么
  - 当前 reasoning 有没有问题
  - 当前 patch 是否风险过大
```

所以 OPD 中的 teacher 可以提供多种信号：

| Teacher 信号类型 | 含义 | 适合场景 |
|---|---|---|
| Token-level 信号 | 每个 token 是否像老师 | 文本生成、代码生成、命令生成 |
| Step-level 信号 | 当前步骤是否合理 | Agent debug、工具调用、多轮推理 |
| Action-level 信号 | 当前 action 是否合理 | SWE Agent、Terminal Agent、工具使用 |
| Critique 信号 | 老师给自然语言点评 | 黑盒模型、API teacher |
| Preference 信号 | 老师比较多个候选哪个更好 | 多采样、rerank、GRPO 辅助 |
| Reward-like 信号 | 老师给分 | process reward / dense reward |

---

## 6. OPD 的基本流程

一个最简单的 OPD 训练流程如下：

```text
┌──────────────────────┐
│ 1. 采样任务 / Prompt │
└──────────┬───────────┘
           ↓
┌──────────────────────┐
│ 2. Student 自己生成   │
│    answer / trajectory│
└──────────┬───────────┘
           ↓
┌──────────────────────┐
│ 3. Teacher 观察学生   │
│    生成过程 / 状态    │
└──────────┬───────────┘
           ↓
┌──────────────────────┐
│ 4. Teacher 给指导     │
│    token/step/action  │
└──────────┬───────────┘
           ↓
┌──────────────────────┐
│ 5. Student 更新参数   │
└──────────┬───────────┘
           ↓
     回到第 1 步
```

如果放到 Agentic RL 中，流程会更像：

```text
┌──────────────────────────┐
│ 1. SWE / Terminal Task   │
└─────────────┬────────────┘
              ↓
┌──────────────────────────┐
│ 2. Student Agent Rollout │
│    读代码、运行命令、修复 │
└─────────────┬────────────┘
              ↓
┌──────────────────────────┐
│ 3. Sandbox 执行命令       │
│    返回 observation       │
└─────────────┬────────────┘
              ↓
┌──────────────────────────┐
│ 4. Teacher 评价过程       │
│    哪些步骤好 / 坏        │
└─────────────┬────────────┘
              ↓
┌──────────────────────────┐
│ 5. Verifier 判断结果      │
│    resolved / unresolved │
└─────────────┬────────────┘
              ↓
┌──────────────────────────┐
│ 6. Trainer 更新模型       │
│    OPD 信号 + RL reward   │
└──────────────────────────┘
```

---

## 7. OPD 和 SFT / KD / RL / GRPO 的区别

### 7.1 SFT：先学基本行为

SFT 适合用来让模型学会：

- 输出格式
- 工具调用协议
- 如何写 patch
- 如何描述 reasoning
- 如何结束任务
- 如何和 sandbox 交互

SFT 的优点是稳定、简单。

但缺点是：

```text
学生只看专家正确轨迹，不太会处理自己犯错后的状态。
```

---

### 7.2 普通 KD：学老师的答案

普通 KD 通常是：

```text
Teacher 先生成答案
Student 学 Teacher 的答案
```

比如 teacher 生成一批高质量 SWE 解题轨迹，然后 student 学这些轨迹。

优点：

- 可以快速迁移强模型能力
- 数据质量通常比普通 SFT 更高
- 适合冷启动

缺点：

```text
数据仍然是 teacher 生成的静态分布，不是 student 自己真实会走到的分布。
```

---

### 7.3 RL / GRPO：看最终结果

RL / GRPO 的重点是：

```text
模型自己生成多条结果
根据 reward 判断哪些好
提高好结果概率
降低坏结果概率
```

在 SWE 中，reward 通常来自：

- 测试是否通过
- patch 是否解决 issue
- verifier 是否判断 resolved
- 是否超时
- 是否报错

优点：

- 直接优化最终目标
- 有机会超过 teacher
- 和 benchmark / pass rate 对齐

缺点：

- reward 稀疏
- 训练不稳定
- 很难知道中间哪一步错了
- rollout 成本很高

---

### 7.4 OPD：学生自己做，老师过程指导

OPD 位于 SFT/KD 和 RL 之间。

它的特点是：

- 数据来自 student 自己 rollout
- 指导来自 teacher
- 目标是让 student 在自己的状态分布上变好
- 信号比最终 reward 更密集
- 比纯 SFT 更贴近推理时真实场景

可以这样理解：

```text
SFT / KD：让学生看别人怎么做
RL：让学生自己做，看最后分数
OPD：让学生自己做，老师在旁边指导
```

---

## 8. OPD 在 SWE Agent 中的典型价值

SWE Agent 的任务不是简单生成一段代码，而是一个长链路过程：

```text
1. 理解 issue
2. 搜索代码
3. 阅读相关文件
4. 复现 bug
5. 定位原因
6. 修改代码
7. 运行测试
8. 根据失败继续修
9. 生成最终 patch
```

这个过程中任何一步走错，后面都可能偏掉。

### 8.1 纯 SFT 的问题

专家轨迹可能是正确的：

```text
读 issue -> grep 正确关键词 -> 打开正确文件 -> 修改正确函数
```

但学生真实 rollout 可能是：

```text
读 issue -> grep 错关键词 -> 打开错误文件 -> 修改错误函数
```

SFT 只告诉学生正确路径是什么，但没有在学生错误路径上给它纠偏。

---

### 8.2 纯 RL 的问题

如果学生最后失败，reward 是 0。

但这并不告诉学生：

```text
到底是 grep 错了？
还是文件读错了？
还是 patch 写错了？
还是测试没跑对？
```

---

### 8.3 OPD 的价值

OPD 可以让 teacher 在中间过程上给信号。

比如学生做了这个动作：

```text
grep -R "timeout" .
```

teacher 可能判断：

```text
这个搜索范围太大，应该先在 src/module_x 下搜索错误日志中的类名。
```

或者学生修改了一个文件：

```text
edit file B
```

teacher 可能判断：

```text
当前 stack trace 指向 file A，修改 file B 的收益较低。
```

这样 student 能在自己犯错的状态上学习。

---

## 9. OPD 在 Agentic RL 中可以落到哪些层级？

### 9.1 Token-level OPD

Token-level OPD 是最接近传统语言模型训练的方式。

它关注：

```text
学生生成的每个 token，teacher 是否认可？
```

适合：

- 代码 token
- 命令 token
- tool call 参数
- patch 内容
- final answer
- reasoning 文本

优点：

- 信号细
- 可以直接进入语言模型训练
- 适合 teacher 和 student 同 tokenizer 的场景

缺点：

- 数据量大
- 成本高
- 长轨迹中很重
- 对 Agent 决策能力不一定最直接

---

### 9.2 Step-level OPD

Step-level OPD 关注：

```text
当前这一步做得好不好？
```

例如：

```text
当前状态：已经看到 pytest 失败日志
学生动作：继续打开 unrelated 文件
teacher 判断：这个动作不合理，应该先阅读 stack trace 指向的函数
```

适合：

- 多轮 Agent
- SWE debug
- terminal task
- 工具调用决策

优点：

- 更贴近 Agent 行为
- 成本比 token-level 低
- 可以使用黑盒 teacher

缺点：

- 不一定能直接变成标准 LM loss
- 需要设计 step score / critique / preference 的数据格式

---

### 9.3 Action-level OPD

Action-level OPD 关注：

```text
当前 action 是否合理？
```

例如 action 类型：

- `grep`
- `open_file`
- `run_test`
- `edit`
- `apply_patch`
- `submit`

teacher 可以判断：

```text
当前应该 run targeted test，而不是全量 test。
当前应该 inspect 失败文件，而不是直接 patch。
当前 patch 范围太大，应该更小心。
```

这对 SWE Agent 很重要，因为很多失败不是“某个 token 写错”，而是“下一步动作选错”。

---

## 10. OPD + RL：Teacher 管过程，Verifier 管结果

对 Agentic RL 来说，最推荐理解成：

> Teacher 管过程，Verifier 管结果。

### 10.1 Verifier 的作用

Verifier 负责判断最终任务有没有完成：

```text
patch 是否通过测试？
issue 是否 resolved？
是否引入 regression？
是否超时？
```

它提供的是 outcome-level 信号。

### 10.2 Teacher 的作用

Teacher 负责提供中间过程指导：

```text
这个搜索方向是否合理？
这个文件是否值得看？
这个 patch 是否过大？
这个测试是否应该先跑？
这个错误日志应该怎么理解？
```

它提供的是 process-level 信号。

### 10.3 两者如何配合

可以这样理解：

```text
Verifier：最后有没有做成
Teacher：过程中有没有走对
```

所以在 SWE / Agentic RL 里，OPD + RL 的价值很大：

```text
纯 RL：结果对齐强，但信号稀疏
OPD：过程信号密，但可能模仿 teacher 风格
OPD + RL：过程有指导，结果有约束
```

---

## 11. OPD 在训练链路中的位置

一个比较合理的后训练路线是：

```text
Base Model
   ↓
SFT
   ↓
Off-policy KD
   ↓
OPD
   ↓
OPD + GRPO / PPO
   ↓
RL-heavy
   ↓
评测 / 准入 / 发布
```

### 11.1 阶段一：SFT

目标：

- 学基础格式
- 学工具协议
- 学 patch 格式
- 学基本 debug 流程

适合数据：

- 专家轨迹
- 人工标注数据
- 高质量 solved trajectories

---

### 11.2 阶段二：Off-policy KD

目标：

- 用强 teacher 生成高质量数据
- 让 student 快速获得基本能力
- 做 OPD 前的冷启动

为什么需要冷启动？

因为如果 student 太弱，一上来 OPD，它自己 rollout 出来的轨迹会非常混乱，teacher 在这些混乱状态上指导也会变得不稳定。

---

### 11.3 阶段三：OPD

目标：

- 让 student 自己跑任务
- teacher 在 student 自己状态上纠偏
- 减少训练和推理分布不一致

适合：

- student 已经具备基本能力
- 但经常在中间状态走偏
- 需要提升 long-horizon 任务能力

---

### 11.4 阶段四：OPD + GRPO / PPO

目标：

- 同时使用 teacher 的过程指导和 verifier 的最终 reward
- 逐渐让真实任务 reward 主导训练

适合：

- SWE-bench
- Terminal-Bench
- tool-use benchmark
- internal agent task

---

### 11.5 阶段五：RL-heavy

目标：

- 降低 teacher 权重
- 让 verifier / pass rate / resolved rate 主导
- 冲最终 benchmark 分数

原因：

```text
teacher 是过程指导，不是最终目标。
最终目标仍然是任务成功率。
```

---

## 12. OPD 和 trajectory.jsonl / result.json 的关系

你之前提到过：

```text
Agent Service 产出：
  - trajectory.jsonl
  - result.json
```

在纯 RL 中：

```text
trajectory.jsonl 记录模型生成过程
result.json 记录最终 reward / resolved / error
```

如果加入 OPD，可以额外引入 teacher 信号。

推荐拆成三类数据：

```text
trajectory.jsonl
  记录 student 真实 rollout

teacher_signal.jsonl
  记录 teacher 对 student rollout 的指导

result.json
  记录 verifier 最终结果
```

### 12.1 trajectory.jsonl

主要记录：

- task id
- turn id
- role
- input tokens
- output tokens
- old logprobs
- action
- observation
- tool call
- sandbox output

示例：

```json
{
  "instance_id": "django__django-12345",
  "turn_id": 5,
  "role": "assistant",
  "action": {
    "type": "run_command",
    "content": "pytest tests/test_x.py::test_bug"
  },
  "observation_ref": "obs_005"
}
```

---

### 12.2 teacher_signal.jsonl

主要记录：

- teacher 对 token 的认可程度
- teacher 对 step 的评分
- teacher 对 action 的评价
- teacher critique
- teacher preferred next action

示例：

```json
{
  "instance_id": "django__django-12345",
  "turn_id": 5,
  "step_level": {
    "score": 0.8,
    "critique": "targeted test choice is reasonable",
    "preferred_next_action": null
  }
}
```

---

### 12.3 result.json

主要记录：

- resolved
- reward
- error
- timeout
- fail_to_pass
- pass_to_pass

示例：

```json
{
  "instance_id": "django__django-12345",
  "resolved": true,
  "reward": 1.0,
  "error": null
}
```

---

## 13. OPD 在 SGLang + AReaL / Megatron Actor 中怎么映射？

可以从系统组件视角理解。

```text
SGLang Rollout Engine
  负责 student 当前模型生成回答 / trajectory

Agent Harness / OpenHands SDK
  负责多轮 agent 控制、工具调用、sandbox 交互

Sandbox / Akernel / Docker / K8s
  负责执行命令、跑测试、返回 observation

Teacher Scoring Service
  负责对 student trajectory 进行 token/step/action 评价

Verifier / Reward Service
  负责判断任务最终是否 resolved

AReaL / Megatron Actor Trainer
  负责消费 trajectory + reward + teacher signal，并更新模型
```

整体链路：

```text
Task Dataset
    ↓
Student Rollout via SGLang
    ↓
Agent Harness + Sandbox
    ↓
trajectory.jsonl
    ↓
Teacher Scoring
    ↓
teacher_signal.jsonl
    ↓
Verifier
    ↓
result.json
    ↓
Trainer
    ↓
Updated Actor
```

---

## 14. OPD 会带来哪些系统成本？

OPD 很有价值，但不是免费的。

它会额外引入：

- teacher inference 成本
- teacher scoring 延迟
- teacher signal 存储
- 网络传输成本
- trainer 端额外 loss 计算
- rollout / scoring / training 之间的队列复杂度

原来纯 RL 链路是：

```text
rollout -> verifier -> train
```

加入 OPD 后是：

```text
rollout -> teacher scoring -> verifier -> train
```

如果 teacher 很大，或者 trajectory 很长，teacher scoring 可能成为瓶颈。

---

## 15. OPD 的典型使用场景

### 15.1 小模型蒸馏

场景：

```text
Teacher：强模型、大模型、专家模型
Student：小模型、部署模型、低成本模型
```

目标：

```text
让小模型学会大模型的能力，并且在自己真实生成状态上纠错。
```

适合：

- 数学推理模型
- 代码模型
- Agent 模型
- 企业内部小模型

---

### 15.2 Reasoning 任务

Reasoning 任务有长链路：

```text
第一步错了，后面很容易全错。
```

OPD 可以帮助模型在自己推理到一半的时候接受 teacher 指导。

适合：

- 数学
- 逻辑推理
- 多步问答
- 长 CoT

---

### 15.3 Code / SWE 任务

Code / SWE 任务特别适合 OPD，因为它们依赖过程：

- 如何读 issue
- 如何搜代码
- 如何定位 bug
- 如何写 patch
- 如何跑测试
- 如何根据失败日志修正

OPD 可以在这些中间步骤上给信号。

---

### 15.4 Tool-use / Agent 任务

Agent 任务里的关键是 action 选择：

- 用哪个工具
- 查哪个文件
- 执行哪个命令
- 是否应该继续探索
- 是否应该提交结果

OPD 可以让 teacher 指导 action 选择。

---

### 15.5 RL 冷启动

很多 RL 任务一开始很难训练，因为模型太弱：

```text
rollout 质量低
reward 大量为 0
训练信号稀疏
```

OPD 可以在进入强 RL 前作为过渡阶段：

```text
SFT -> KD -> OPD -> RL
```

---

## 16. OPD 的优势

### 16.1 更贴近真实推理

因为数据来自 student 自己生成，所以训练状态更接近推理状态。

---

### 16.2 信号比 reward 更密集

Verifier 只告诉你最后成功还是失败。

Teacher 可以告诉你：

```text
中间哪一步可能错了。
```

---

### 16.3 比纯 RL 更稳定

纯 RL reward 稀疏，方差大。

OPD 给 dense guidance，通常可以让训练更平滑。

---

### 16.4 适合长链路任务

Agent、SWE、Terminal、Reasoning 都是 long-horizon 任务。

OPD 可以在中间状态上提供帮助。

---

## 17. OPD 的风险和坑

### 17.1 Teacher 可能看到了不该看的信息

SWE 里要特别注意数据泄漏。

Teacher 不能看到：

- gold patch
- test_patch
- hidden tests
- 官方参考答案
- verifier 内部实现

否则训练和评测会被污染。

---

### 17.2 Teacher 不一定总是对

Teacher 可能：

- 代码能力强，但不擅长 agent 流程
- 会直接给答案，但不会跑测试
- 喜欢长 reasoning，影响效率
- 对某些 repo / language 不熟

所以 teacher 不是绝对真理。

最终还是要看 verifier / pass rate。

---

### 17.3 Student 太弱时 OPD 不稳定

如果 student 一开始太弱，它生成的 trajectory 很差。

teacher 在这些混乱状态上给反馈，效果可能不好。

所以通常需要：

```text
先 SFT / KD 冷启动，再 OPD。
```

---

### 17.4 OPD 会降低吞吐

因为多了一步 teacher scoring。

在长 SWE trajectory 中尤其明显。

需要控制：

- teacher 大小
- scoring 粒度
- top-k 大小
- 是否只对 assistant/action token 做 OPD
- 是否异步 scoring

---

### 17.5 不要对 observation 做 loss

Agent trajectory 中有很多 observation：

- terminal output
- pytest output
- grep result
- cat file result
- stack trace

这些不是模型生成的内容。

训练时应主要对 assistant / action / patch tokens 做 loss，而不是让模型学习生成环境输出。

---

### 17.6 OPD 可能和 RL reward 冲突

有些时候：

```text
teacher 觉得某一步合理，但最后没解决问题。
```

或者：

```text
student 通过 RL 找到了比 teacher 更有效的策略。
```

所以后期训练中，teacher 权重通常应该下降，让真实任务 reward 主导。

---

## 18. OPD 训练指标怎么看？

### 18.1 最终任务指标

最重要的指标仍然是：

- resolved rate
- pass rate
- task reward avg
- error rate
- timeout rate

如果 OPD loss 下降，但 pass rate 不涨，说明模型只是更像 teacher，不一定更会做任务。

---

### 18.2 OPD 相关指标

可以关注：

- teacher-student gap 是否下降
- teacher 对 student token 的认可度是否上升
- student 和 teacher 的 top-k overlap 是否上升
- teacher step score 是否上升
- teacher critique 中严重错误是否减少

这些说明 student 越来越接近 teacher 的过程判断。

但要记住：

```text
更像 teacher 不等于任务一定更强。
```

---

### 18.3 RL 稳定性指标

仍然要看：

- grad_norm
- entropy
- approximate KL
- rollout logprob difference
- policy lag
- off-policy 程度

如果异步训练中 rollout 太旧，OPD 的 on-policy 性质会下降。

---

### 18.4 Agent 行为指标

SWE Agent 还应看：

- 平均轮数
- 平均 token 数
- 工具调用次数
- 测试运行次数
- patch 大小
- 修改文件数量
- sandbox error rate
- timeout rate

因为 OPD 可能让模型更啰嗦、更保守，导致成本上升。

---

## 19. 一个推荐的 SWE Agent OPD 实践路线

### 阶段 1：先跑通纯 SFT / KD

目标：

```text
让模型会基本工具协议和 patch 格式。
```

---

### 阶段 2：加入 student rollout

目标：

```text
让模型自己跑 SWE task，生成 trajectory。
```

---

### 阶段 3：加入 verifier reward

目标：

```text
知道每条 trajectory 最后是否 resolved。
```

---

### 阶段 4：加入 teacher step/action scoring

目标：

```text
给中间过程补充指导。
```

建议先从 step/action-level 开始，因为比 full token-level OPD 更直观、更省成本。

---

### 阶段 5：再考虑 token-level OPD

当基础链路稳定后，再做 token-level / top-k OPD。

适合对齐：

- 命令生成
- patch 生成
- reasoning 文本
- tool call 格式

---

### 阶段 6：OPD + GRPO 混合训练

目标：

```text
teacher 管过程，verifier 管结果。
```

训练后期逐渐降低 OPD 权重，避免过度模仿 teacher。

---

## 20. 如何判断是否需要 OPD？

可以问几个问题。

### 20.1 如果你的问题是格式不稳定

例如：

- tool call 格式错
- patch 格式错
- 不会结束任务

优先用 SFT。

---

### 20.2 如果你的问题是模型能力不够

例如：

- 不会写代码
- 不会基础推理
- 不理解常见 bug

优先用 KD / 高质量专家数据。

---

### 20.3 如果你的问题是 reward 太稀疏

例如：

- 大量 reward = 0
- 不知道中间哪一步错
- RL 训练不稳定

可以考虑 OPD。

---

### 20.4 如果你的问题是长链路经常走偏

例如：

- 搜索方向错
- 文件定位错
- 测试选择错
- patch 范围错
- debug 过程混乱

非常适合 OPD。

---

### 20.5 如果你的目标是最终 pass rate

OPD 可以辅助，但不能替代 verifier reward。

最终仍然应该看：

```text
SWE-bench / Terminal-Bench / internal benchmark 的真实通过率。
```

---

## 21. OPD 的一句话总结

OPD 可以这样总结：

> OPD 是一种介于 SFT 和 RL 之间的训练方法。它让学生模型在自己生成的轨迹上接受强 teacher 的过程指导，从而减少训练数据和真实推理状态之间的差距。对于 SWE / Agentic RL 这种长链路任务，OPD 的价值在于补充中间过程信号：Teacher 管过程，Verifier 管结果。

再压缩一点：

```text
SFT：学专家轨迹
KD：学老师答案
RL：学最终结果
OPD：学生自己做，老师沿途纠偏
OPD + RL：老师管过程，裁判管结果
```

---

## 22. 推荐下一步学习路径

如果你已经理解了这份概念版，下一步可以按这个顺序深入：

1. **OPD 在 trajectory 数据结构中怎么落地**
   - 哪些 token 参与 loss
   - 哪些 observation 要 mask
   - teacher_signal.jsonl 怎么设计

2. **OPD + GRPO 的训练闭环**
   - task reward 和 teacher signal 如何同时使用
   - 什么时候提高 / 降低 OPD 权重

3. **SWE Agent 的 step/action-level teacher 设计**
   - 如何评价 grep / open_file / run_test / edit
   - 如何避免 teacher 泄漏 gold patch

4. **工程吞吐优化**
   - teacher scoring 如何异步化
   - 如何控制 policy lag
   - 如何避免 teacher 成为瓶颈

5. **再回到数学版 OPD**
   - Forward KL / Reverse KL
   - top-k logprob
   - sampled-token estimator
   - OPD + RL loss

---

## 23. References

以下是进一步阅读材料。概念版文档不展开数学公式，但这些资料适合后续深入。

1. **On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes**
   - ICLR 2024 / GKD 相关工作
   - https://openreview.net/forum?id=3zKtaqxLhW

2. **verl OPD Documentation**
   - 工程实现视角，包含 OPD 在 RL pipeline 中的配置方式
   - https://verl.readthedocs.io/en/latest/algo/opd.html

3. **On-Policy Distillation for Large Language Models: Learning from Self-Generated Mistakes**
   - OPD Survey / 综述方向
   - https://arxiv.org/html/2604.00626v3

4. **Rethinking On-Policy Distillation for Large Language Models**
   - 讨论 OPD 在长 rollout、sampled-token、teacher feedback 等方面的问题
   - https://arxiv.org/abs/2603.25562

5. **Extrapolative On-Policy Distillation / G-OPD**
   - 讨论 OPD 与 reward、RL 结合后是否可能超过 teacher
   - https://arxiv.org/abs/2602.12125

6. **On-Policy Representation Distillation**
   - 从 representation 层面对齐 student 和 teacher，而不仅是输出概率
   - https://arxiv.org/abs/2606.06021

---

## 24. 和数学版文档的关系

这份文档是**概念版**，适合第一次建立 OPD 的直觉。

数学版文档更适合回答这些问题：

- Forward KL 和 Reverse KL 差别是什么？
- OPD loss 怎么写？
- OPD 如何和 GRPO / PPO loss 混合？
- top-k OPD 为什么能降低成本？
- teacher logprob / student logprob 如何进入训练？

建议阅读顺序：

```text
先读本概念版
  ↓
再读数学版 OPD 文档
  ↓
最后结合你自己的 Agent Service 数据契约设计落地方案
```
