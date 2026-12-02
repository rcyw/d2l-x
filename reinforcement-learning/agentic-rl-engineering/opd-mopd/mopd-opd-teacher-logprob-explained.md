# MOPD、OPD 与 Teacher Logprob：循序渐进理解

> 面向 Agentic RL / SWE RL / LLM Post-Training 语境整理。  
> 本文重点回答三个问题：
>
> 1. 什么是 OPD？
> 2. 什么是 MOPD？MOPD 和 OPD 的区别是什么？
> 3. “Teacher 对 Student 的轨迹打 logprob” 到底是什么意思，为什么需要它？

---

## 0. 一句话总览

在 LLM Post-Training 里，可以粗略把几种方法这样理解：

```text
SFT / 普通蒸馏：
  Student 模仿 Teacher 已经写好的答案。

RLVR / PPO / GRPO：
  Student 自己做题，Verifier / Reward Model 最后给奖励。

OPD：
  Student 自己生成轨迹，Teacher 沿着 Student 的轨迹逐 token 打分。

MOPD：
  Student 自己生成轨迹，不同领域交给不同 Teacher 逐 token 打分。
```

所以最核心的区别是：

```text
OPD  = On-Policy + Distillation
MOPD = On-Policy + Distillation + Multi-Teacher Routing
```

更直白地说：

```text
OPD：一个学生跟一个老师学。
MOPD：一个学生按不同科目跟多个专科老师学。
```

---

## 1. 背景：为什么需要 OPD / MOPD？

在 LLM 后训练中，常见目标是让模型增强某些能力，例如：

```text
数学推理能力
代码生成能力
SWE-bench 修 bug 能力
Terminal-Bench 命令行任务能力
Agent 工具调用能力
长上下文能力
指令遵循能力
```

传统方法大概有几类。

### 1.1 SFT / Off-Policy KD

SFT 或普通知识蒸馏通常是：

```text
Teacher 先生成答案 / 轨迹
Student 学 Teacher 的答案 / 轨迹
```

例如：

```text
Prompt: 修复这个 bug
Teacher Answer: 先看 failing test，再打开 src/parser.py，然后修改 parse_config...
Student 训练目标：模仿 Teacher 的完整答案
```

这种方式简单，但有一个问题：

```text
训练时 Student 看到的是 Teacher 走过的状态；
推理时 Student 走的是自己生成出来的状态。
```

如果 Student 一开始就走偏了，训练数据里未必覆盖这种“走偏后的状态”，所以 Student 不知道如何纠正自己。

这就是常说的：

```text
exposure bias / distribution mismatch / off-policy mismatch
```

---

### 1.2 RLVR / PPO / GRPO

RLVR、PPO、GRPO 这类方法通常让 Student 自己 rollout：

```text
Student 自己做题
Verifier / Reward Model 给 reward
根据 reward 更新 Student
```

在 SWE RL 里，reward 可能是：

```text
resolved = 1
resolved = 0
```

也就是最后 case 是否修复成功。

这种方式的优点是：

```text
训练时 Student 看到的是自己真实会访问的状态。
```

也就是 on-policy。

但缺点也明显：

```text
reward 很稀疏。
```

例如一个 SWE 任务中，Student 可能生成了几万 token，跑了几十轮工具调用，最后 verifier 只告诉它：

```text
成功：1
失败：0
```

如果失败了，模型并不知道：

```text
是最开始理解 issue 错了？
是打开了错误文件？
是 patch 写错了？
是测试命令错了？
是最终提交格式错了？
```

---

### 1.3 OPD 的动机

OPD 想同时获得两种好处：

```text
RL 的 on-policy 状态分布
+
KD / Distillation 的 dense token-level supervision
```

也就是说：

```text
Student 自己 rollout，保证训练状态来自 Student 自己。
Teacher 不重新生成答案，而是在 Student 的轨迹上逐 token 给监督。
```

所以 OPD 试图解决：

```text
普通 SFT / KD 的 off-policy 问题
+
普通 RLVR 的 reward 稀疏问题
```

---

## 2. 什么是 OPD？

OPD 全称通常是：

```text
On-Policy Distillation
```

可以翻译为：

```text
在线策略蒸馏 / on-policy 蒸馏
```

在 LLM 语境里，OPD 的核心流程是：

```text
1. 给 Student 一个 prompt / task
2. Student 根据当前策略自己生成 response / trajectory
3. Teacher 读取 Student 生成的轨迹
4. Teacher 对轨迹中的 token 给 logprob / logits / 分布监督
5. Student 更新，使自己在这些状态下更接近 Teacher
```

可以画成：

```text
prompt / task
    |
    v
Student rollout
    |
    v
Student-generated trajectory
    |
    v
Teacher scoring on Student states
    |
    v
teacher_logprob / teacher_logits
    |
    v
Distillation loss / KL loss
    |
    v
Update Student
```

---

## 3. OPD 和普通蒸馏的关键区别

普通蒸馏大概是：

```text
Teacher 自己生成答案
Student 模仿 Teacher 的答案
```

OPD 是：

```text
Student 自己生成答案
Teacher 批改 Student 的答案
Student 根据 Teacher 的批改学习
```

对比一下：

| 维度 | 普通 SFT / KD | OPD |
|---|---|---|
| 轨迹是谁生成的 | Teacher / 人类 / 离线数据 | Student 自己 |
| 是否 on-policy | 否 | 是 |
| Teacher 的作用 | 生成标准答案 | 在 Student 轨迹上打分 |
| 训练信号 | next-token imitation | token-level teacher feedback |
| 主要问题 | exposure bias | teacher scoring 成本高 |
| 适合场景 | 数据相对稳定、短输出 | 长链路推理、Agent、复杂任务 |

---

## 4. 什么是 MOPD？

MOPD 全称是：

```text
Multi-Teacher On-Policy Distillation
```

也就是：

```text
多教师 On-Policy 蒸馏
```

它不是推翻 OPD，而是 OPD 的多教师扩展。

OPD 通常是：

```text
Student rollout -> 一个 Teacher 打分 -> Student 学这个 Teacher
```

MOPD 是：

```text
Student rollout -> 根据任务领域路由到不同 Teacher -> Student 学多个 Teacher
```

例如：

```text
Math task     -> Math Teacher
Code task     -> Code Teacher
SWE task      -> SWE Teacher
Terminal task -> Terminal Teacher
IF task       -> Instruction Teacher
```

---

## 5. 为什么需要 MOPD？

因为现在模型后训练经常不是只提升一个能力，而是要合并多个专项能力。

例如你可能有多个专项 RL teacher：

```text
Math RL Teacher：擅长数学推理
Code RL Teacher：擅长代码生成
SWE RL Teacher：擅长修 GitHub issue
Terminal RL Teacher：擅长 Linux / shell 任务
IF Teacher：擅长指令遵循
Tool-use Teacher：擅长工具调用
```

如果直接做多任务混训，可能出现问题：

```text
数学能力提升，但代码能力下降。
代码能力提升，但指令遵循变差。
SWE RL 提升了 Agent 修复能力，但通用对话能力受损。
不同领域 reward / verifier / prompt 格式冲突。
不同领域训练互相干扰。
```

MOPD 的思路是把能力拆开训练，再统一合并：

```text
阶段 1：每个领域单独训练 domain teacher
  Base -> Math RL -> Math Teacher
  Base -> Code RL -> Code Teacher
  Base -> SWE RL -> SWE Teacher

阶段 2：统一 Student 做 MOPD
  Student 在混合任务上 rollout
  每条样本按领域选择对应 Teacher
  Teacher 在 Student 轨迹上逐 token 打分
  Student 学会多个 Teacher 的能力
```

因此 MOPD 更像是一种：

```text
能力合版 / Teacher 合版 / 多领域蒸馏合版机制
```

---

## 6. OPD 和 MOPD 的区别

| 维度 | OPD | MOPD |
|---|---|---|
| 全称 | On-Policy Distillation | Multi-Teacher On-Policy Distillation |
| Teacher 数量 | 通常一个 | 多个 |
| 核心目标 | 从一个 Teacher 学能力 | 把多个 domain Teacher 的能力合到一个 Student |
| 轨迹来源 | Student 自己 rollout | Student 自己 rollout |
| 监督来源 | 单一 Teacher | 根据 domain 路由到不同 Teacher |
| 数据要求 | 可以是单领域，也可以是混合数据 | 通常需要 data_source / domain / teacher_key |
| 工程复杂度 | Student rollout + Teacher scoring | Student rollout + 多 Teacher serving + teacher routing |
| 主要价值 | on-policy + dense supervision | 多领域能力集成 + on-policy + dense supervision |

核心总结：

```text
OPD 解决“如何更好地从一个 Teacher 学”的问题。
MOPD 解决“如何把多个专项 Teacher 的能力合进一个 Student”的问题。
```

---

## 7. MOPD 的工程流程

一个简单的 MOPD 数据样本可能长这样：

```json
{
  "prompt": "修复这个 repo 中的 bug...",
  "data_source": "swe"
}
```

训练系统里可能有多个 teacher：

```yaml
teacher_models:
  math_teacher:
    key: math
    model_path: xxx-math-rl

  code_teacher:
    key: code
    model_path: xxx-code-rl

  swe_teacher:
    key: swe
    model_path: xxx-swe-rl

teacher_key: data_source
```

训练时路由逻辑是：

```text
sample.data_source == "math" -> Math Teacher
sample.data_source == "code" -> Code Teacher
sample.data_source == "swe"  -> SWE Teacher
```

整体流程：

```text
mixed task batch
    |
    v
Student rollout
    |
    v
按 data_source / domain 切分样本
    |
    +--> Math samples -> Math Teacher scoring
    +--> Code samples -> Code Teacher scoring
    +--> SWE samples  -> SWE Teacher scoring
    |
    v
合并 teacher_logprob
    |
    v
Distillation / KL loss
    |
    v
Update unified Student
```

---

## 8. “Teacher 对 Student 的轨迹打 logprob”是什么意思？

这是理解 OPD / MOPD 的关键。

一句话：

```text
Student 先自己生成一条轨迹；
Teacher 不替 Student 重写答案，
而是沿着 Student 已经生成的每一步判断：
如果是我在这个上下文里，我会不会也生成这个 token？
```

如果 Teacher 觉得这个 token 合理，就给高 logprob。

如果 Teacher 觉得这个 token 很奇怪，就给低 logprob。

---

## 9. 先理解语言模型的 next-token probability

语言模型不是一次性生成整句话，而是一个 token 一个 token 地生成。

例如 prompt 是：

```text
请修复这个 Python bug：...
```

Student 生成：

```text
We need to inspect the failing test.
```

实际生成过程类似：

```text
We
need
to
inspect
the
failing
test
.
```

每一步模型都会根据前面的上下文预测下一个 token：

```text
P("We" | prompt)
P("need" | prompt + "We")
P("to" | prompt + "We need")
P("inspect" | prompt + "We need to")
...
```

把概率取 log，就是 logprob：

```text
logprob = log(模型认为某个 token 合理的概率)
```

例如：

```text
Teacher 认为 "inspect" 的概率是 0.40
logprob = log(0.40) ≈ -0.92

Teacher 认为 "banana" 的概率是 0.0001
logprob = log(0.0001) ≈ -9.21
```

所以：

```text
logprob 越高，越接近 0，代表 Teacher 越认可这个 token。
logprob 越低，越负，代表 Teacher 越不认可这个 token。
```

---

## 10. Teacher 如何给 Student 轨迹打 logprob？

假设 Student 在一个 SWE 任务中生成了这段轨迹：

```text
Thought: I need to inspect the failing test.
Action: open tests/test_parser.py
Observation: ...
Thought: The bug is in parse_config.
Action: open src/parser.py
...
```

Teacher 不重新生成一条新轨迹，而是拿着 Student 已经生成的 token，从头到尾逐个判断：

```text
在这个上下文下，Student 写 "Thought" 合理吗？
在这个上下文下，Student 写 "I" 合理吗？
在这个上下文下，Student 写 "need" 合理吗？
在这个上下文下，Student 写 "inspect" 合理吗？
...
```

于是 Teacher 会输出一串分数：

```text
Student token: Thought    Teacher logprob: -0.10
Student token: I          Teacher logprob: -0.25
Student token: need       Teacher logprob: -0.18
Student token: inspect    Teacher logprob: -0.35
Student token: failing    Teacher logprob: -0.40
Student token: test       Teacher logprob: -0.20
...
```

这就是：

```text
Teacher 对 Student 的轨迹打 logprob
```

更准确地说：

```text
Teacher 在 Student 已经访问到的 state / prefix 上，
计算 Student 实际生成的每个 token 在 Teacher 分布下的 log probability。
```

---

## 11. 为什么不直接让 Teacher 生成标准答案？

因为那又回到了 off-policy 蒸馏。

普通 Teacher 蒸馏是：

```text
Teacher 自己生成完整答案
Student 模仿 Teacher 的完整答案
```

问题是 Student 推理时可能不会走 Teacher 的路径。

例如 Teacher 的解法是：

```text
1. 先看 failing test
2. 再定位 src/parser.py
3. 修改 parse_config
4. 跑 pytest
```

但 Student 实际 rollout 可能是：

```text
1. 先 grep error message
2. 打开 README
3. 打开 src/config.py
4. 改错文件
```

如果训练数据永远是 Teacher 的理想路径，Student 就学不到：

```text
当我自己已经走到 src/config.py 这个状态时，下一步应该怎么纠正？
```

OPD / MOPD 的核心就是：

```text
让 Student 自己走。
Teacher 在 Student 真实走到的位置上给判断。
```

这就是 on-policy 的意义。

---

## 12. 为什么需要 Teacher logprob？

### 12.1 因为 RL reward 太稀疏

在 SWE RL 里，Verifier 可能只给：

```text
resolved = 1
resolved = 0
```

也就是最后成功或失败。

如果失败，模型不知道具体哪里错了。

Teacher logprob 则是 token-level dense signal：

```text
这个 token 是否合理？
这个 action 是否像强模型会做的？
这个 reasoning step 是否接近 teacher？
这个 patch token 是否符合 teacher 的判断？
```

它不是只在最后给反馈，而是每一步都给反馈。

---

### 12.2 因为它可以把强模型判断转成训练信号

对于 Student 生成的每个 token，Teacher 在回答：

```text
在当前上下文下，如果我是一个强模型，我会不会也生成这个 token？
```

如果会：

```text
高 logprob
说明 Student 这一步接近 Teacher
```

如果不会：

```text
低 logprob
说明 Student 这一步偏离 Teacher
```

训练时 Student 会被更新为：

```text
提高 Teacher 认可的 token 的概率
降低 Teacher 不认可的 token 的概率
```

---

### 12.3 因为它发生在 Student 自己的状态分布上

这点非常关键。

Teacher 不是在自己的理想轨迹上打分，而是在 Student 的真实轨迹上打分。

也就是：

```text
Student 真实会走到哪些 state，训练就覆盖哪些 state。
```

这可以减少普通 SFT / KD 的 exposure bias。

---

## 13. 老师批改作文类比

普通 RL reward 像这样：

```text
作文最终评分：60 分
```

你知道写得不好，但不知道哪里不好。

Teacher logprob 像这样：

```text
第一段开头不错。
第二句用词奇怪。
第三句逻辑跳跃。
第四段结论合理。
最后一句跑题。
```

也就是说，Teacher logprob 不是只给最终分，而是沿着 Student 的答案逐步批改。

---

## 14. 一个更工程化的 logprob 例子

假设当前 prefix 是：

```text
We need to inspect the failing
```

Student 下一个 token 生成：

```text
test
```

Teacher 看到同样 prefix 后，它的概率分布可能是：

```text
test:     0.55
file:     0.20
case:     0.10
banana:   0.00001
```

Student 生成的是 `test`，Teacher 觉得合理：

```text
teacher_logprob("test") = log(0.55) ≈ -0.60
```

但如果 Student 生成的是：

```text
banana
```

Teacher 觉得极不合理：

```text
teacher_logprob("banana") = log(0.00001) ≈ -11.51
```

训练时就会让 Student 在类似上下文下：

```text
少生成 banana
多生成 test / file / case 这类 Teacher 认可的 token
```

---

## 15. Teacher logprob、student_logprob、old_logprob 的区别

在 RL / OPD / MOPD 训练里，你可能会看到这些字段：

```text
old_logprob
student_logprob
teacher_logprob
```

它们不是一个东西。

| 字段 | 含义 | 常见用途 |
|---|---|---|
| old_logprob | Student 采样这条轨迹时，旧策略对 token 的 logprob | PPO / GRPO 中约束新旧策略变化 |
| student_logprob | 当前正在训练的 Student 重新 forward 后，对同一 token 的 logprob | 计算当前 loss / KL / policy update |
| teacher_logprob | Teacher 在同样 prefix 下，对 Student 生成 token 的 logprob | 蒸馏监督信号 |

可以这样理解：

```text
old_logprob：
  Student 当时为什么会采出这个 token？

student_logprob：
  Student 现在对这个 token 的概率是多少？

teacher_logprob：
  Teacher 认为这个 token 是否合理？
```

---

## 16. 在 SWE / Agentic RL 里的具体含义

一次 SWE 任务轨迹可能包含：

```text
issue / prompt
thought tokens
tool call tokens
observation tokens
patch tokens
test command tokens
final answer tokens
```

Teacher 对 Student 轨迹打 logprob，本质上是在判断：

```text
这个分析方向像不像强 SWE 模型？
这个文件选择是否合理？
这个 patch token 是否合理？
这个测试命令是否合理？
这个 final response 是否合理？
```

严格来说，工具执行返回的 observation 通常不是模型生成的，不一定作为 loss target；但模型生成的 thought / action / patch / final response tokens 都可以被 teacher scoring。

所以对 SWE RL 来说：

```text
Verifier reward：告诉你最后有没有修好。
Teacher logprob：告诉你过程中哪些生成行为更接近强模型。
```

这对长链路 Agent 任务尤其重要。

---

## 17. OPD / MOPD 和 RLVR 的关系

可以把它们放到一张对比表里：

| 方法 | 轨迹来源 | 监督信号 | 优点 | 问题 |
|---|---|---|---|---|
| SFT / Off-policy KD | Teacher / 人类 / 离线数据 | token-level label | 简单稳定 | off-policy / exposure bias |
| RLVR / PPO / GRPO | Student rollout | outcome reward | on-policy，能优化真实目标 | reward 稀疏，长链路难归因 |
| OPD | Student rollout | Teacher token-level logprob | on-policy + dense supervision | teacher scoring 成本高 |
| MOPD | Student rollout | 多 Teacher token-level logprob | 多领域能力合并 | 多 teacher serving / routing / 配比复杂 |

---

## 18. MOPD 在 Agentic RL Infra 中的意义

如果你的目标是做 Agentic RL Infra，例如：

```text
统一 Agent Harness
统一 Sandbox Runtime
采集 trajectory / rollout / trace
使用 verifier / reward 评估任务结果
支持 SWE-bench / Terminal-Bench / Tool-use / Browser-use
```

那么 MOPD 可以被理解成训练端的一种能力合并方法。

你可以有多个 teacher：

```text
SWE Teacher：来自 SWE-bench RL
Terminal Teacher：来自 Terminal-Bench RL
Tool-use Teacher：来自工具调用任务 RL
Math Teacher：来自数学 RL
Code Teacher：来自代码 RL
```

然后通过 MOPD 训练一个统一 Student：

```text
Student 在混合任务上 rollout
样本根据 data_source 路由到对应 Teacher
Teacher 给 token-level logprob
Student 聚合学习多个 teacher 的能力
```

这和你之前关注的“合版”概念很像：

```text
数据合版：把不同数据源按配比合并
ckpt 合版：把不同训练阶段产物纳入版本治理
MOPD：把不同 domain teacher 的能力合并到一个 student
```

---

## 19. MOPD 的工程难点

MOPD 不是免费午餐，工程上会变复杂。

### 19.1 Teacher serving 成本高

OPD 只有一个 teacher。

MOPD 有多个 teacher：

```text
Math Teacher
Code Teacher
SWE Teacher
Terminal Teacher
Instruction Teacher
```

每个 teacher 都需要推理打 logprob。

对于 SWE / Agent 长上下文任务，teacher scoring 成本可能非常高。

---

### 19.2 Teacher routing 必须准确

每条样本需要知道应该交给哪个 teacher。

例如：

```text
SWE 样本 -> SWE Teacher
Math 样本 -> Math Teacher
Code 样本 -> Code Teacher
```

如果路由错了：

```text
SWE 样本 -> Math Teacher
```

那么监督信号可能就会错。

---

### 19.3 数据配比很关键

如果某个领域数据太多，Student 可能偏向那个领域。

例如：

```text
Math 数据太多 -> 模型变得过度数学化
SWE 数据太少  -> Agent 修 bug 能力继承不足
IF 数据太少   -> 输出格式和指令遵循能力下降
```

---

### 19.4 Teacher 之间可能冲突

不同 teacher 可能有不同风格：

```text
Math Teacher 喜欢长 CoT
Code Teacher 喜欢直接给 patch
SWE Teacher 喜欢先探索 repo
IF Teacher 强调格式和安全边界
```

如果不控制 prompt 模板、loss 权重、领域配比和输出格式，Student 可能学到互相冲突的行为。

---

### 19.5 长轨迹 OPD 有稳定性问题

在长链路 Agent 任务里，Student 早期 rollout 可能很差。

这会导致：

```text
Teacher 在很奇怪的 Student prefix 上打分
后半段轨迹远离 Teacher 常见分布
token-level 信号质量下降
训练成本上升
```

因此实际系统里可能还需要：

```text
rollout 长度控制
prefix 截断
高质量样本筛选
teacher-student gap 筛选
reward / verifier 过滤
domain-wise batch ratio 控制
```

---

## 20. 结合 SWE RL 的完整链路示意

可以把 SWE RL + OPD / MOPD 简化成：

```text
SWE task / issue
    |
    v
Student Agent rollout in sandbox
    |
    v
trajectory:
  - thoughts
  - actions
  - tool calls
  - patches
  - tests
  - final answer
    |
    +------------------+
    |                  |
    v                  v
Verifier reward     Teacher scoring
resolved=0/1        token-level logprob
    |                  |
    +--------+---------+
             |
             v
     training objective
       - RL reward
       - OPD / MOPD distillation loss
       - KL / regularization
             |
             v
        update Student
```

在这个视角里：

```text
Verifier 负责判断最终结果有没有成功。
Teacher 负责给过程中的 dense token-level 指导。
```

---

## 21. 一个简化的伪代码

### 21.1 OPD 伪代码

```python
for batch in dataset:
    # 1. Student 自己生成轨迹
    trajectories = student.generate(batch.prompts)

    # 2. Teacher 在 Student 轨迹上打 logprob
    teacher_logprobs = teacher.score(
        prompts=batch.prompts,
        responses=trajectories.responses,
    )

    # 3. Student 重新 forward，得到当前 student_logprobs
    student_logprobs = student.forward_logprobs(
        prompts=batch.prompts,
        responses=trajectories.responses,
    )

    # 4. 计算蒸馏 loss
    loss = distillation_loss(
        student_logprobs=student_logprobs,
        teacher_logprobs=teacher_logprobs,
    )

    # 5. 更新 Student
    loss.backward()
    optimizer.step()
```

### 21.2 MOPD 伪代码

```python
teachers = {
    "math": math_teacher,
    "code": code_teacher,
    "swe": swe_teacher,
    "terminal": terminal_teacher,
}

for batch in mixed_dataset:
    # 1. Student 在混合任务上 rollout
    trajectories = student.generate(batch.prompts)

    all_teacher_logprobs = []

    # 2. 按 domain / data_source 路由到不同 teacher
    for domain in unique(batch.data_source):
        idx = batch.data_source == domain
        teacher = teachers[domain]

        teacher_logprobs = teacher.score(
            prompts=batch.prompts[idx],
            responses=trajectories.responses[idx],
        )
        all_teacher_logprobs.append((idx, teacher_logprobs))

    # 3. 合并 teacher logprobs
    teacher_logprobs = merge_by_index(all_teacher_logprobs)

    # 4. Student 当前策略重新打分
    student_logprobs = student.forward_logprobs(
        prompts=batch.prompts,
        responses=trajectories.responses,
    )

    # 5. 计算 loss 并更新
    loss = distillation_loss(student_logprobs, teacher_logprobs)
    loss.backward()
    optimizer.step()
```

---

## 22. 最终总结

可以按三层递进来记：

```text
第一层：SFT / 普通 KD
  学 Teacher 已经生成好的轨迹。
  简单，但 off-policy。

第二层：OPD
  Student 自己生成轨迹。
  Teacher 在 Student 真实访问的状态上提供 token-level 监督。
  解决 exposure bias，同时比 RLVR 有更 dense 的训练信号。

第三层：MOPD
  Student 自己生成轨迹。
  不同领域样本路由到不同 domain teacher。
  用多个 teacher 的 dense supervision 合并多种能力。
```

最核心的一句话：

```text
Teacher 对 Student 轨迹打 logprob，
就是强模型沿着 Student 自己生成出来的路径，
逐 token 判断“这一步像不像我会做的”。
```

为什么需要它？

```text
因为它可以把最终成功 / 失败这种稀疏 reward，
变成每个 token / 每个步骤都有的密集监督信号，
而且这个监督发生在 Student 自己真实访问到的状态上。
```

所以 OPD / MOPD 同时获得了：

```text
on-policy 的状态分布
+
teacher distillation 的 dense supervision
```

而 MOPD 又进一步把这个机制扩展到多领域、多 teacher 的能力集成场景。

---

## 23. 参考与延伸阅读

> 以下链接用于继续深入阅读 OPD / MOPD 的公开资料。

1. **verl 文档：On-Policy Distillation (OPD)**  
   <https://verl.readthedocs.io/en/latest/algo/opd.html>

2. **MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training**  
   <https://arxiv.org/abs/2606.30406>

3. **MiMo-V2-Flash Technical Report**  
   <https://arxiv.org/abs/2601.02780>

4. **Generalized On-Policy Distillation with Reward Extrapolation**  
   <https://arxiv.org/abs/2602.12125>

5. **Revisiting On-Policy Distillation: Empirical Failure Modes and Mitigations**  
   <https://arxiv.org/abs/2603.25562>

