# OPD（On-Policy Distillation）系统化学习文档

> 面向背景：后端 / Kubernetes / Linux / Go / Agentic RL Infra / SWE RL / Sandbox / Agent Harness / SGLang / AReaL / Megatron。
>
> 本文语境中的 **OPD** 指 **On-Policy Distillation**，即“在线 / 在策略蒸馏”。其他领域里 OPD 也可能有完全不同含义，例如医学中的 Outpatient Department，但在 LLM Post-training / RL / Agentic RL 语境下，OPD 通常指 On-Policy Distillation。

---

## 目录

1. [一句话理解 OPD](#1-一句话理解-opd)
2. [从 KD / SFT / RL 逐步引出 OPD](#2-从-kd--sft--rl-逐步引出-opd)
3. [OPD 解决的核心问题：分布错配与 exposure bias](#3-opd-解决的核心问题分布错配与-exposure-bias)
4. [OPD 的核心抽象：学生自己 rollout，老师在学生状态上纠偏](#4-opd-的核心抽象学生自己-rollout老师在学生状态上纠偏)
5. [OPD 的数学形式](#5-opd-的数学形式)
6. [Forward KL、Reverse KL、JSD、Top-K OPD](#6-forward-klreverse-kljsdtop-k-opd)
7. [OPD 和 PPO / GRPO / RLVR 的关系](#7-opd-和-ppo--grpo--rlvr-的关系)
8. [OPD 在 SWE / Agentic RL 中的落地粒度](#8-opd-在-swe--agentic-rl-中的落地粒度)
9. [一个 SWE OPD Pipeline 应该长什么样](#9-一个-swe-opd-pipeline-应该长什么样)
10. [trajectory.jsonl / result.json / teacher_signal.jsonl 数据契约设计](#10-trajectoryjsonl--resultjson--teacher_signaljsonl-数据契约设计)
11. [OPD 和 SGLang + AReaL / Megatron Actor 的系统映射](#11-opd-和-sglang--areal--megatron-actor-的系统映射)
12. [OPD 对吞吐、延迟、显存和存储的影响](#12-opd-对吞吐延迟显存和存储的影响)
13. [OPD 的关键配置项](#13-opd-的关键配置项)
14. [OPD 的训练阶段设计](#14-opd-的训练阶段设计)
15. [OPD 在 SWE / Agentic RL 中最容易踩的坑](#15-opd-在-swe--agentic-rl-中最容易踩的坑)
16. [训练看板中 OPD 指标应该怎么看](#16-训练看板中-opd-指标应该怎么看)
17. [OPD、GRPO、Reward、Verifier 的综合理解](#17-opdgrporewardverifier-的综合理解)
18. [OPD 能否超越 Teacher](#18-opd-能否超越-teacher)
19. [近期 OPD 方向的扩展：G-OPD、AOPD、TrOPD、OPRD](#19-近期-opd-方向的扩展g-opdaopdtropdoprd)
20. [工程设计 Checklist](#20-工程设计-checklist)
21. [总结](#21-总结)
22. [References](#22-references)

---

## 1. 一句话理解 OPD

**OPD = 让 Student 模型先用自己当前的 policy 生成答案 / 轨迹，然后让更强的 Teacher 模型在这些 Student 自己生成的状态上提供 token-level、step-level 或 action-level 的指导，最后用这些指导更新 Student。**

它不是简单地让学生模仿老师提前写好的标准答案，而是：

```text
Student 自己先做题 / 自己 rollout
        ↓
Teacher 查看 Student 实际走到的状态
        ↓
Teacher 在这些状态上给出下一 token / 下一步 action / 过程分数
        ↓
Student 根据 teacher feedback 更新
        ↓
更新后的 Student 再重新 rollout
        ↓
循环
```

这就是 **On-Policy** 的含义：

> 训练数据来自 Student 当前 policy 自己生成的分布，而不是完全来自固定专家数据、静态 teacher 数据或历史离线轨迹。

在 SWE / Agentic RL 中，可以更工程化地理解为：

```text
SFT / KD：看老师怎么做
RL / GRPO：自己做，裁判告诉你最后对不对
OPD：自己做，老师在你真实走到的位置上纠错
OPD + RL：老师管过程，verifier 管结果
```

---

## 2. 从 KD / SFT / RL 逐步引出 OPD

### 2.1 SFT：学习专家已经写好的答案

SFT（Supervised Fine-tuning）的数据通常来自：

```text
人工专家数据
高质量模型生成数据
历史 solved trajectory
标注后的 instruction-response 数据
```

训练目标是让模型在给定输入 $x$ 时，最大化参考答案 $y^*$ 的 likelihood：

$$
\mathcal{L}_{\text{SFT}}(\theta)
= - \mathbb{E}_{(x, y^*) \sim \mathcal{D}_{\text{SFT}}}
\left[ \sum_{t=1}^{T} \log \pi_\theta(y_t^* \mid x, y_{<t}^*) \right]
$$

其中：

- $\pi_\theta$：Student 模型；
- $x$：prompt / task；
- $y^*$：专家答案 / 参考轨迹；
- $y_{<t}^*$：参考答案前缀。

SFT 的优点是简单、稳定、便宜，适合冷启动。但问题是：模型训练时总是在“专家正确前缀”上学习，推理时却要面对“自己生成的前缀”。

---

### 2.2 普通知识蒸馏 KD：学习 Teacher 的输出

KD（Knowledge Distillation）的目标是把强 Teacher 的能力迁移给弱 Student：

```text
Teacher：能力强，但贵、慢、难部署
Student：便宜、快、易部署，但能力弱
```

常见 KD 目标是让 Student 的分布接近 Teacher 的分布：

$$
\mathcal{L}_{\text{KD}}(\theta)
= \mathbb{E}_{(x,y) \sim \mathcal{D}}
\left[ \sum_{t=1}^{T}
D\left(\nu(\cdot \mid x, y_{<t}) \;\Vert\; \pi_\theta(\cdot \mid x, y_{<t})\right)
\right]
$$

其中：

- $\nu$：Teacher policy；
- $\pi_\theta$：Student policy；
- $D(\cdot\Vert\cdot)$：某种分布距离，例如 KL divergence；
- $\mathcal{D}$：训练数据集。

传统 KD 的问题是，$\mathcal{D}$ 通常是静态数据，可能来自 Teacher 预生成样本、专家数据或历史轨迹。这仍然不是 Student 当前 policy 自己生成的分布。

---

### 2.3 RL / GRPO / PPO：自己做，最终 reward 决定好坏

RL 中，Student 自己生成 rollout，然后根据 reward 更新：

```text
Student rollout
    ↓
Environment / Verifier / Reward Model 打分
    ↓
计算 advantage
    ↓
PPO / GRPO / RLVR 更新 policy
```

一个抽象 policy gradient 目标可以写成：

$$
\mathcal{L}_{\text{RL}}(\theta)
= - \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)}
\left[
\sum_{t=1}^{T} A_t \log \pi_\theta(y_t \mid x, y_{<t})
\right]
$$

其中：

- $A_t$：advantage，表示这个 token / action 相对好坏；
- $\pi_{\theta_{\text{old}}}$：rollout 时的旧策略；
- $\pi_\theta$：训练时更新的当前策略。

RL 的优势是：它直接优化最终目标，比如 SWE case 是否 resolved、测试是否通过、任务 reward 是否高。

但 RL 的问题是：

```text
reward 往往很稀疏
方差大
训练不稳定
长链路任务里很难知道哪一步导致成功或失败
```

在 SWE 任务中，最终 reward 可能只是：

```json
{
  "resolved": true,
  "reward": 1.0
}
```

或者：

```json
{
  "resolved": false,
  "reward": 0.0
}
```

这只能告诉模型“最后成没成”，但不一定告诉模型“中间哪一步错了”。

---

### 2.4 OPD：介于 SFT/KD 和 RL 之间

OPD 的位置可以这样理解：

```text
SFT / KD：监督密集，但数据静态
RL / GRPO：数据 on-policy，但 reward 稀疏
OPD：数据 on-policy，同时 teacher feedback 可以很密集
```

所以 OPD 结合了两类优点：

1. 像 RL 一样，数据来自 Student 自己生成的状态分布；
2. 像 KD 一样，Teacher 可以给出 token-level 或 step-level 的密集信号。

---

## 3. OPD 解决的核心问题：分布错配与 exposure bias

自回归语言模型生成时，每个 token 都依赖前面的 token：

```text
prompt x
  ↓
y_1
  ↓
y_2 | x, y_1
  ↓
y_3 | x, y_1, y_2
  ↓
...
```

一个早期错误会影响后续所有状态。例如 SWE 任务：

```text
正确轨迹：
读 issue → 定位文件 A → 修改函数 foo → 运行 targeted test → 修复边界 case

错误轨迹：
读 issue → 定位文件 B → 修改函数 bar → 测试失败 → 后面越修越偏
```

传统 SFT / KD 训练的是：

```text
在专家 / teacher 正确前缀后，下一步应该怎么写
```

但 Student 推理时经常遇到：

```text
在 Student 自己错误前缀后，下一步应该怎么恢复
```

这就是 **train-inference distribution mismatch**，也常被称为 **exposure bias**。

ICLR 2024 的 GKD / OPD 论文指出，传统 KD 在自回归序列模型中会遭遇训练序列和学生推理序列之间的分布错配，因此提出让 Student 在自己生成的序列上接受 Teacher feedback 的 Generalized Knowledge Distillation（GKD）。

---

## 4. OPD 的核心抽象：学生自己 rollout，老师在学生状态上纠偏

OPD 的核心不是 loss，而是 **state distribution**。

对于普通 LLM，状态可以写成：

$$
s_t = (x, y_{<t})
$$

其中：

- $x$：prompt；
- $y_{<t}$：Student 已经生成的前缀。

对于 Agentic RL，状态更复杂：

$$
s_t = \{\text{task}, \text{conversation history}, \text{tool calls}, \text{observations}, \text{workspace state}, \text{current patch}\}
$$

也就是：

```text
s_t = task prompt
    + issue description
    + repo observation
    + previous assistant messages
    + previous tool calls
    + terminal outputs
    + current patch
```

传统 SFT / KD 中，$s_t$ 来自专家或 Teacher 的轨迹：

$$
s_t \sim d^{\text{expert}} \quad \text{or} \quad s_t \sim d^{\nu}
$$

OPD 中，$s_t$ 来自 Student 当前 policy：

$$
s_t \sim d^{\pi_\theta}
$$

这就是 OPD 的本质：

> **Student 训练时看到的是自己真实会访问的状态。**

---

## 5. OPD 的数学形式

给定 task / prompt：

$$
x \sim \mathcal{D}
$$

Student policy：

$$
\pi_\theta(y_t \mid x, y_{<t})
$$

Teacher policy：

$$
\nu(y_t \mid x, y_{<t})
$$

Student 先生成一条 trajectory：

$$
y \sim \pi_\theta(\cdot \mid x)
$$

每个 token 位置的状态是：

$$
s_t = (x, y_{<t})
$$

Teacher 在 Student 访问到的状态上输出下一个 token 分布：

$$
\nu(\cdot \mid s_t)
$$

Student 自己的分布是：

$$
\pi_\theta(\cdot \mid s_t)
$$

OPD 的抽象目标是：

$$
\mathcal{L}_{\text{OPD}}(\theta)
= \mathbb{E}_{x \sim \mathcal{D}}
\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}
\left[
\sum_{t=1}^{T}
D\left(
\nu(\cdot \mid s_t)
\;\Vert\;
\pi_\theta(\cdot \mid s_t)
\right)
\right]
$$

更一般地，如果用某个 divergence $D_f$：

$$
\mathcal{L}_{\text{OPD}}^{f}(\theta)
= \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta}
\left[
\sum_{t=1}^{T}
D_f\left(
\nu(\cdot \mid s_t), \pi_\theta(\cdot \mid s_t)
\right)
\right]
$$

关键点不是公式里的 divergence，而是外层采样：

$$
y \sim \pi_\theta(\cdot \mid x)
$$

也就是 Student 自己 rollout。

---

## 6. Forward KL、Reverse KL、JSD、Top-K OPD

### 6.1 Forward KL：Teacher 覆盖式指导 Student

Forward KL 通常写成：

$$
D_{\text{FKL}}(\nu \Vert \pi_\theta)
= \sum_{v \in \mathcal{V}}
\nu(v \mid s_t)
\log \frac{\nu(v \mid s_t)}{\pi_\theta(v \mid s_t)}
$$

直觉：

```text
Teacher 认为哪些 token 重要，Student 都要尽量覆盖到。
```

它更偏 **mode-covering**。

优点：

```text
Teacher 分布里的多个合理 token，Student 都有机会学到。
```

缺点：

```text
需要 Teacher 的完整分布，或者至少 top-k 分布。
Vocab 很大时，计算、传输、存储都很贵。
```

---

### 6.2 Reverse KL：Student 采样 token 后，看 Teacher 是否认可

Reverse KL 是：

$$
D_{\text{RKL}}(\pi_\theta \Vert \nu)
= \sum_{v \in \mathcal{V}}
\pi_\theta(v \mid s_t)
\log \frac{\pi_\theta(v \mid s_t)}{\nu(v \mid s_t)}
$$

如果用 Student 采样 token 的单样本估计：

$$
y_t \sim \pi_\theta(\cdot \mid s_t)
$$

则：

$$
\widehat{D}_{\text{RKL}}
= \log \pi_\theta(y_t \mid s_t) - \log \nu(y_t \mid s_t)
$$

也可以把它变成 dense reward：

$$
r_t^{\text{OPD}}
= \log \nu(y_t \mid s_t) - \log \pi_\theta(y_t \mid s_t)
$$

如果 Teacher 比 Student 更认可这个 token，则：

$$
\log \nu(y_t \mid s_t) > \log \pi_\theta(y_t \mid s_t)
$$

则 $r_t^{\text{OPD}}$ 为正，鼓励 Student 以后更可能生成它。

直觉：

```text
Student 自己采了一个 token。
如果 Teacher 也觉得这个 token 好，就奖励；
如果 Teacher 觉得这个 token 差，就惩罚。
```

它更偏 **mode-seeking**。

优点：

```text
便宜，只需要 Teacher 对 Student 实际采样 token 的 logprob。
```

缺点：

```text
每个位置只看一个 sampled token，信号窄，方差可能大。
```

---

### 6.3 JSD：更平滑的双向对齐

Jensen-Shannon Divergence 可以写成：

$$
D_{\text{JSD}}(\nu, \pi_\theta)
= \frac{1}{2}D_{\text{KL}}(\nu \Vert m)
+ \frac{1}{2}D_{\text{KL}}(\pi_\theta \Vert m)
$$

其中：

$$
m = \frac{1}{2}(\nu + \pi_\theta)
$$

JSD 更平滑，对两个分布差异过大时更稳定，但工程实现上仍然需要较完整的分布信息。

---

### 6.4 Top-K OPD：工程上更常见

完整 vocab 可能有十几万 token。对每个 token 位置存 full logits 成本极高。

所以实际系统里通常只保存：

```text
Teacher top-k token ids
Teacher top-k logprobs
Teacher logprob on sampled token
Student logprob on sampled token
```

例如：

```json
{
  "position": 1234,
  "sampled_token_id": 98765,
  "student_logprob": -2.31,
  "teacher_logprob_on_sampled_token": -0.73,
  "teacher_topk": [
    {"token_id": 112, "logprob": -0.30},
    {"token_id": 334, "logprob": -1.10},
    {"token_id": 98765, "logprob": -0.73}
  ]
}
```

Top-K Forward KL 可以近似为：

$$
D_{\text{TopK-FKL}}
= \sum_{v \in \text{TopK}_{\nu}(s_t)}
\tilde{\nu}(v \mid s_t)
\log \frac{\tilde{\nu}(v \mid s_t)}{\tilde{\pi}_\theta(v \mid s_t)}
$$

其中 $\tilde{\nu}$ 和 $\tilde{\pi}_\theta$ 是在 top-k support 上重新归一化后的分布。

工程直觉：

```text
Full logits：质量最好，但太贵
Top-K logits：质量与成本折中
Sampled-token logprob：最便宜，但噪声更大
```

---

## 7. OPD 和 PPO / GRPO / RLVR 的关系

### 7.1 纯 RL / GRPO

纯 GRPO / PPO 大概是：

```text
Student rollout
    ↓
Verifier / Reward Model 打分
    ↓
根据 reward 计算 advantage
    ↓
更新 policy
```

GRPO 常见思路是：对同一个 prompt 采样多条 response，在 group 内比较 reward，得到相对 advantage。

假设一个 prompt 采样 $G$ 条轨迹：

$$
\{y^{(1)}, y^{(2)}, \ldots, y^{(G)}\}
$$

每条轨迹得到 reward：

$$
\{R^{(1)}, R^{(2)}, \ldots, R^{(G)}\}
$$

一种 group-normalized advantage 可以写成：

$$
A^{(i)} = \frac{R^{(i)} - \mu_R}{\sigma_R + \epsilon}
$$

其中：

$$
\mu_R = \frac{1}{G}\sum_{i=1}^{G} R^{(i)}
$$

$$
\sigma_R = \sqrt{\frac{1}{G}\sum_{i=1}^{G}(R^{(i)} - \mu_R)^2}
$$

GRPO 关心的是：

```text
哪条轨迹最终 resolved / reward 更高
```

但它不直接告诉模型每个中间 step 为什么好或坏。

---

### 7.2 OPD 提供 dense process signal

OPD 关心的是：

```text
Student 轨迹里的每个状态，Teacher 会怎么做
```

所以 OPD 可以提供：

```text
Token-level dense signal
Step-level process signal
Action-level preference signal
```

对于 SWE / Agentic RL，可以理解为：

```text
GRPO / RL：outcome-level，管结果
OPD：process-level，管过程
```

---

### 7.3 OPD + RL 的总损失

一个常见混合目标可以写成：

$$
\mathcal{L}_{\text{total}}
= \mathcal{L}_{\text{RL}}
+ \beta \mathcal{L}_{\text{OPD}}
+ \gamma \mathcal{L}_{\text{KL-ref}}
$$

其中：

- $\mathcal{L}_{\text{RL}}$：来自 PPO / GRPO / RLVR 的任务 reward loss；
- $\mathcal{L}_{\text{OPD}}$：来自 Teacher 的 distillation loss；
- $\mathcal{L}_{\text{KL-ref}}$：防止当前 policy 偏离 reference model 过远；
- $\beta$：OPD loss 权重；
- $\gamma$：reference KL 权重。

Reference KL 常见形式：

$$
\mathcal{L}_{\text{KL-ref}}
= \mathbb{E}_{s_t, y_t}
\left[
\log \pi_\theta(y_t \mid s_t)
- \log \pi_{\text{ref}}(y_t \mid s_t)
\right]
$$

如果把 OPD 的 dense reward 加入 token advantage，可以写成：

$$
A_t^{\text{total}}
= A^{\text{task}}
+ \beta A_t^{\text{teacher}}
$$

其中：

$$
A_t^{\text{teacher}}
\approx \log \nu(y_t \mid s_t) - \log \pi_\theta(y_t \mid s_t)
$$

直觉：

```text
A_task：这条轨迹最终是否成功
A_teacher：这个 token / action 是否被 Teacher 认可
```

---

## 8. OPD 在 SWE / Agentic RL 中的落地粒度

OPD 在普通 LLM 中主要是 token-level，但在 SWE / Agentic RL 中需要拆成三层。

---

### 8.1 Token-level OPD

对 Student 生成的 assistant tokens 做 Teacher scoring：

```text
Student output tokens:
  "grep"
  " "
  "-R"
  " "
  "ClassName"
  ...
```

Teacher 提供：

```text
teacher_logprob_on_sampled_token
top-k token ids
top-k logprobs
```

适合训练：

```text
自然语言 reasoning
工具调用 JSON / XML / DSL
shell command
patch diff
final answer
```

缺点：

```text
Agent trajectory 很长，token-level OPD 成本很高。
```

---

### 8.2 Step-level OPD

Step-level OPD 让 Teacher 看一个完整 step：

```text
当前状态：
  issue description
  已经读过的文件
  已经运行过的命令
  当前错误日志
  当前 patch

Student 下一步：
  run pytest tests/test_x.py::test_bug

Teacher 判断：
  是否合理？
  是否应该先 grep？
  是否应该复现 bug？
  是否修改了错误文件？
```

可能输出：

```json
{
  "step": 7,
  "student_action": "edit file B",
  "teacher_score": 0.2,
  "teacher_preferred_action": "inspect file A and run targeted test",
  "teacher_rationale": "当前 stack trace 指向 file A，而不是 file B"
}
```

这种更像：

```text
process reward
teacher critique
rubric-based OPD
```

适合 Agentic RL，因为 agent 失败经常不是单个 token 错，而是某一步决策错。

---

### 8.3 Action-level OPD

Action-level OPD 更进一步，只监督 agent action：

```text
open_file
grep
run_test
edit_file
apply_patch
submit
```

例如：

```json
{
  "state_id": "turn_8_step_2",
  "student_action": {
    "type": "run_command",
    "content": "pytest"
  },
  "teacher_score": 0.45,
  "teacher_preferred_action": {
    "type": "run_command",
    "content": "pytest tests/test_parser.py::test_edge_case"
  }
}
```

对于 SWE agent，这一层非常重要，因为真实失败原因通常是：

```text
没有复现 bug
检索方向错
文件定位错
测试选择错
patch 范围过大
修改破坏兼容性
没有跑 targeted test
```

所以在 SWE 场景里，建议区分：

```text
Token-level OPD：学语言、代码、命令、patch 格式
Action-level OPD：学 agent 决策过程
Step-level OPD：学 debug 思路和过程判断
```

---

## 9. 一个 SWE OPD Pipeline 应该长什么样

一个面向 SWE Agent 的 OPD + RL pipeline 可以设计成：

```text
┌─────────────────────────────┐
│ 1. Prompt / Task Buffer      │
│    SWE instance / issue      │
└──────────────┬──────────────┘
               ↓
┌─────────────────────────────┐
│ 2. Student Agent Rollout     │
│    SGLang / vLLM / OpenHands │
└──────────────┬──────────────┘
               ↓
┌─────────────────────────────┐
│ 3. Sandbox Execution         │
│    repo / tests / tools      │
└──────────────┬──────────────┘
               ↓
┌─────────────────────────────┐
│ 4. Trajectory Collection     │
│    tokens/actions/obs/logp   │
└──────────────┬──────────────┘
               ↓
┌─────────────────────────────┐
│ 5. Teacher Scoring           │
│    token/step/action signal  │
└──────────────┬──────────────┘
               ↓
┌─────────────────────────────┐
│ 6. Verifier Scoring          │
│    resolved/error/reward     │
└──────────────┬──────────────┘
               ↓
┌─────────────────────────────┐
│ 7. Trainer                   │
│    RL loss + OPD loss        │
└──────────────┬──────────────┘
               ↓
┌─────────────────────────────┐
│ 8. Updated Student Actor     │
└─────────────────────────────┘
```

和纯 RL 相比，新增的是：

```text
Teacher Scoring
Teacher signal storage
Distillation loss
Teacher resource pool
```

---

## 10. trajectory.jsonl / result.json / teacher_signal.jsonl 数据契约设计

你之前提到 Agent Service 端会产出：

```text
trajectory.jsonl
result.json
```

如果加入 OPD，可以演进成三类文件。

---

### 10.1 trajectory.jsonl：基础 rollout 数据

示例：

```json
{
  "instance_id": "django__django-12345",
  "episode_id": "ep_0001",
  "turn_id": 5,
  "step_id": 2,
  "role": "assistant",

  "input_tokens": [101, 202, 303],
  "output_tokens": [404, 505, 606],
  "old_logprobs": [-0.2, -1.3, -0.7],

  "action": {
    "type": "run_command",
    "content": "pytest tests/test_x.py::test_bug"
  },

  "observation_ref": "obs_005",
  "loss_mask": [1, 1, 1]
}
```

这里的关键字段：

```text
input_tokens：当前 step 的输入上下文
output_tokens：Student 生成的 token
old_logprobs：rollout policy 下的 logprob
loss_mask：哪些 token 参与训练 loss
```

---

### 10.2 teacher_signal.jsonl：OPD 信号

示例：

```json
{
  "instance_id": "django__django-12345",
  "episode_id": "ep_0001",
  "turn_id": 5,
  "step_id": 2,

  "token_level": {
    "teacher_logprobs_on_sampled_tokens": [-0.1, -0.5, -0.4],
    "teacher_topk_token_ids": [[404, 777, 888], [505, 111, 222]],
    "teacher_topk_logprobs": [[-0.1, -1.2, -2.3], [-0.5, -0.7, -1.9]]
  },

  "step_level": {
    "score": 0.8,
    "critique": "targeted test choice is reasonable",
    "preferred_next_action": null
  },

  "action_level": {
    "action_score": 0.85,
    "preferred_action": null
  }
}
```

训练端可以用：

```text
teacher_logprobs_on_sampled_tokens → sampled-token OPD / reverse KL estimator
teacher_topk_*                     → top-k forward KL
step_level.score                   → process reward
action_level.action_score          → action-level advantage
```

---

### 10.3 result.json：最终 reward

示例：

```json
{
  "instance_id": "django__django-12345",
  "episode_id": "ep_0001",
  "resolved": true,
  "reward": 1.0,
  "error": null,
  "tests": {
    "fail_to_pass": 3,
    "pass_to_pass": 128,
    "regression": 0
  }
}
```

训练端消费关系：

```text
trajectory.jsonl      → tokens / old_logprobs / masks / actions
teacher_signal.jsonl  → OPD loss / process reward / action reward
result.json           → final reward / resolved / error
```

---

### 10.4 Mask 设计非常关键

Agent trajectory 里包含三类 token：

```text
1. User / system / developer prompt token
2. Assistant 生成 token
3. Tool observation / terminal output token
```

训练 loss 通常应该只作用在：

```text
Assistant generated tokens
Tool call tokens
Patch diff tokens
Final answer tokens
```

不应该作用在：

```text
Environment observation tokens
Terminal output tokens
File content observation tokens
Hidden test output tokens
Padding tokens
多数 special tokens
```

因为 observation 是环境返回的，不是模型生成的。如果对 observation token 做 loss，相当于让模型学习“生成环境输出”，这在 agent 训练中通常是错误的。

---

## 11. OPD 和 SGLang + AReaL / Megatron Actor 的系统映射

在你关注的训练 infra 里，可以这样映射：

```text
SGLang rollout engine
  负责 Student 当前 policy 生成
  产出 tokens / logprobs / trajectory

Agent Harness / OpenHands SDK
  负责多轮工具调用、repo 操作、sandbox interaction

Sandbox / Akernel / Docker / K8s
  负责执行 shell 命令、运行测试、收集 observation

Teacher Scoring Service
  负责对 Student rollout 的状态打分
  可以是 SGLang / vLLM / offline forward

Verifier / Reward Service
  负责最终 resolved / error / reward

AReaL / Megatron Actor Trainer
  负责用 RL loss + OPD loss 更新 actor
```

系统结构：

```text
                 ┌───────────────────────┐
                 │ SWE Task Dataset       │
                 └───────────┬───────────┘
                             ↓
                 ┌───────────────────────┐
                 │ Rollout Scheduler      │
                 └───────────┬───────────┘
                             ↓
       ┌──────────────────────────────────────┐
       │ Student Rollout Pool                 │
       │ SGLang / vLLM + Agent Harness        │
       └───────────┬──────────────────────────┘
                   ↓
       ┌──────────────────────────────────────┐
       │ Sandbox Runtime                      │
       │ repo / command / test / patch        │
       └───────────┬──────────────────────────┘
                   ↓
       ┌──────────────────────────────────────┐
       │ Trajectory Buffer                    │
       │ tokens + logprobs + actions + obs    │
       └───────┬──────────────────────┬───────┘
               ↓                      ↓
┌─────────────────────────┐  ┌─────────────────────────┐
│ Teacher Scoring Pool    │  │ Verifier / Reward Pool   │
│ top-k logits / score    │  │ resolved / reward        │
└────────────┬────────────┘  └────────────┬────────────┘
             ↓                            ↓
       ┌──────────────────────────────────────┐
       │ Trainer                              │
       │ GRPO/PPO loss + OPD loss + KL ref    │
       └───────────┬──────────────────────────┘
                   ↓
       ┌──────────────────────────────────────┐
       │ Updated Student Actor                │
       └──────────────────────────────────────┘
```

---

## 12. OPD 对吞吐、延迟、显存和存储的影响

OPD 通常会显著增加系统复杂度。

纯 RL pipeline：

```text
Student rollout
+ Verifier
+ Trainer
```

OPD + RL pipeline：

```text
Student rollout
+ Teacher scoring
+ Verifier
+ Trainer
```

主要成本来自四个地方。

---

### 12.1 Teacher scoring 成为瓶颈

Teacher 需要对 Student 已生成序列做 scoring：

```text
输入：prompt + student response
输出：每个 response token 的 logprob / top-k logprobs
```

这不是普通自由生成，而是长上下文 forward / logprob scoring。

在长 SWE trajectory 中，Teacher scoring 的上下文可能非常长：

```text
issue + history + file snippets + command outputs + patch + reasoning
```

如果 response 长度达到几十 K token，Teacher scoring 很容易成为瓶颈。

---

### 12.2 Top-K 越大，存储和网络传输越重

假设：

```text
batch_size = 64
response_length = 32768
top_k = 32
```

每个 token 位置存：

```text
32 个 token_id
32 个 logprob
```

那么总量大约是：

$$
64 \times 32768 \times 32
= 67,108,864
$$

也就是仅一个 batch 就有六千多万个 top-k 条目。还没算 JSON 序列化、metadata、压缩、网络传输。

所以实际系统里要避免：

```text
无脑 full logits
对所有 observation token 做 teacher logits
对超长 terminal output 做 OPD
```

应该优先：

```text
只对 assistant/action tokens 做 OPD
限制 top-k
按 step 截断
对重要 step 做 selective scoring
对超长 observation 做摘要或引用
```

---

### 12.3 Async pipeline 会导致 policy lag

为了吞吐，系统通常会异步化：

```text
Rollout worker 持续生成
Teacher worker 持续 scoring
Trainer 持续训练
```

但这会产生：

```text
rollout 是旧 policy 生成的
训练时 actor 已经更新了
```

这就是 policy lag / staleness。

OPD 的理论定义依赖：

$$
y \sim \pi_\theta(\cdot \mid x)
$$

如果 rollout policy 和 training policy 差太远，则 on-policy 性质变弱。

可以用：

$$
\Delta_{\log p}
= \mathbb{E}_{t}\left[
\left|\log \pi_\theta(y_t \mid s_t)
- \log \pi_{\text{old}}(y_t \mid s_t)\right|
\right]
$$

来度量 old policy 和 current policy 的差异。

如果 $\Delta_{\log p}$ 持续变大，说明：

```text
数据越来越 off-policy
policy 更新过快
rollout 队列太旧
async lag 太大
```

---

### 12.4 Teacher 和 Student tokenizer/vocab 要兼容

Token-level OPD 最好要求 Teacher 和 Student 共享 tokenizer / vocab。

否则：

```text
Student 的一个 token 可能对应 Teacher 的多个 token
Teacher 的 top-k token 对 Student 没有直接意义
KL 对齐会非常复杂
```

因此工程上通常选择同一模型族：

```text
Qwen3-32B Teacher → Qwen3-8B Student
同 tokenizer / vocab
同 chat template 或兼容模板
```

如果 tokenizer 不兼容，更适合做：

```text
Step-level critique
Action-level preference
Outcome-level reward
```

而不是 token-level KL。

---

## 13. OPD 的关键配置项

### 13.1 distillation.enabled

```yaml
distillation:
  enabled: true
```

含义：是否启用 OPD。

启用后，系统通常需要：

```text
分配 teacher resource pool
启动 teacher inference server
收集 teacher logprobs / top-k logits
切换 actor loss 为 distillation-aware loss
```

---

### 13.2 teacher model

```yaml
distillation:
  teacher_models:
    code_teacher:
      model_path: Qwen/Qwen3-32B
```

选择 teacher 时要考虑：

```text
Teacher 是否比 Student 强
Teacher 是否和 Student 同 tokenizer/vocab
Teacher 是否擅长当前 domain
Teacher scoring 成本是否可接受
Teacher 是否有数据泄漏风险
```

如果 Teacher 不强，OPD 会把 Student 往错误方向拉。

如果 Teacher 太强但思考模式完全不兼容，Student 也可能学不动。

---

### 13.3 loss_mode

可能的模式：

```yaml
distillation:
  distillation_loss:
    loss_mode: forward_kl_topk
```

常见理解：

```text
forward_kl_topk：
  更接近完整分布蒸馏，质量较好，成本较高。

sampled-token reverse KL estimator：
  只需要 sampled token logprob，成本低，方差较大。

JSD / low variance estimator：
  尝试在稳定性和成本之间折中。
```

---

### 13.4 top_k

```yaml
distillation:
  distillation_loss:
    topk: 32
```

含义：保存 Teacher top-k tokens 的数量。

```text
top_k 越大：
  分布信息越丰富
  但存储、网络、trainer 计算越重

top_k 越小：
  成本低
  但 Teacher 信号更窄
```

---

### 13.5 distillation_loss_coef

```yaml
distillation:
  distillation_loss_coef: 0.3
```

对应总损失中的 $\beta$：

$$
\mathcal{L}_{\text{total}}
= \mathcal{L}_{\text{RL}}
+ \beta \mathcal{L}_{\text{OPD}}
+ \gamma \mathcal{L}_{\text{KL-ref}}
$$

如果 $\beta$ 太大：

```text
Student 过度模仿 Teacher
可能牺牲 verifier reward
可能继承 Teacher 的坏习惯
```

如果 $\beta$ 太小：

```text
OPD 信号太弱
训练基本退化成纯 RL
```

---

### 13.6 use_task_rewards

```yaml
distillation:
  use_task_rewards: true
```

含义：是否同时使用 task reward。

```text
true：
  OPD + RL
  同时使用 Teacher dense signal 和 verifier reward

false：
  OPD-only
  只做蒸馏，不用最终任务 reward
```

对于 SWE RL，通常更推荐：

```text
前期：OPD-heavy / OPD-only
中期：OPD + GRPO
后期：RL-heavy，降低 OPD 权重
```

---

## 14. OPD 的训练阶段设计

一个比较稳的 SWE Agent 训练路线：

```text
Stage 0：Base Model
    ↓
Stage 1：SFT 冷启动
    ↓
Stage 2：Off-policy KD / Expert Trajectory Distillation
    ↓
Stage 3：OPD-heavy
    ↓
Stage 4：OPD + GRPO / PPO
    ↓
Stage 5：RL-heavy / Verifier-heavy
    ↓
Stage 6：Benchmark 准入 / 合版评测
```

---

### 14.1 Stage 1：SFT 冷启动

目标：

```text
学会工具调用格式
学会 patch 格式
学会基本 debug 流程
学会如何读 issue / 跑 test / 修改代码
```

数据：

```text
专家 trajectory
solved trajectory
teacher-generated high-quality trajectory
人工质检数据
```

---

### 14.2 Stage 2：Off-policy KD

目标：

```text
让 Student 先模仿强 Teacher 的高质量路径
```

这一步不是 on-policy，但能让 Student 达到基本可用水平。

原因是：如果 Student 太弱，一上来做 OPD，它自己生成的状态会非常乱：

```text
乱 grep
乱改文件
不跑测试
看不懂错误
无限重复
```

Teacher 在这些糟糕状态上给出的信号也会变噪。

---

### 14.3 Stage 3：OPD-heavy

目标：

```text
让 Student 在自己的错误状态上学习恢复能力
```

loss 可以是：

$$
\mathcal{L}_{\text{total}} = \beta \mathcal{L}_{\text{OPD}}
$$

或者：

$$
\mathcal{L}_{\text{total}}
= \beta \mathcal{L}_{\text{OPD}}
+ \epsilon \mathcal{L}_{\text{RL}}
$$

其中 $\epsilon$ 很小。

---

### 14.4 Stage 4：OPD + GRPO 平衡

目标：

```text
Teacher dense signal 继续提供过程指导，
Verifier reward 开始主导最终任务能力。
```

loss：

$$
\mathcal{L}_{\text{total}}
= \mathcal{L}_{\text{GRPO}}
+ \beta \mathcal{L}_{\text{OPD}}
+ \gamma \mathcal{L}_{\text{KL-ref}}
$$

其中 $\beta$ 可以逐步衰减：

```text
early:  β = 1.0
middle: β = 0.3
late:   β = 0.1
```

---

### 14.5 Stage 5：RL-heavy / Verifier-heavy

目标：

```text
冲真实 resolved rate / pass rate
减少对 Teacher 风格的过拟合
让 Verifier 成为最终优化方向
```

loss：

$$
\mathcal{L}_{\text{total}}
= \mathcal{L}_{\text{GRPO}}
+ \beta_{\text{small}} \mathcal{L}_{\text{OPD}}
+ \gamma \mathcal{L}_{\text{KL-ref}}
$$

其中：

$$
\beta_{\text{small}} \ll 1
$$

---

## 15. OPD 在 SWE / Agentic RL 中最容易踩的坑

### 15.1 Teacher 看到不该看的信息

SWE 数据里通常有：

```text
problem statement
repo
base commit
patch
test_patch
```

Agent 训练 / 评测时不能看到：

```text
gold patch
test_patch
hidden tests
reference solution
hidden verifier detail
```

如果 Teacher scoring 时看到了这些信息，就会造成数据泄漏。

正确做法是 Teacher 只能看到：

```text
issue 描述
repo 当前状态
Student 已经执行过的命令
Student 当前 patch
terminal output
公开测试结果
```

---

### 15.2 对 observation token 做 loss

Agent trajectory 里有很多环境返回内容：

```text
pytest output
stack trace
grep result
cat file content
ls output
```

这些不是模型生成的 token。

OPD / RL loss 应该主要作用在：

```text
assistant reasoning tokens
tool call tokens
edit / patch tokens
final answer tokens
```

不应该作用在 observation token。

---

### 15.3 Teacher 不擅长 Agent 行为

有些 Teacher 很会写代码，但不一定会做 Agent 任务。

它可能会：

```text
直接给 patch
不愿意先复现 bug
不跑 targeted test
不理解 sandbox 约束
不理解工具调用协议
```

所以 SWE OPD 最好区分：

```text
Code Teacher：擅长代码修改和 patch
Agent Teacher：擅长工具调用、测试选择、debug 策略
Review Teacher：擅长判断 patch 风险
```

---

### 15.4 Teacher / Student thinking pattern 不兼容

如果 Teacher 和 Student 的推理风格差异太大，Student 可能无法有效学习。

例如：

```text
Teacher 喜欢长 CoT，Student 上下文或能力不足
Teacher 使用不同工具协议
Teacher 的 chat template 和 Student 不兼容
Teacher 输出风格和训练系统 mask 不匹配
```

这会导致 OPD loss 下降不明显，或者 loss 下降但 task reward 不涨。

---

### 15.5 长 trajectory 中 Teacher feedback 变噪

SWE / Agentic RL 是长 horizon 任务。Student 如果早期走偏，后面的状态可能非常异常：

```text
错误文件
错误 patch
错误测试命令
错误假设
```

Teacher 在这些 out-of-distribution prefix 上给出的 token 分布也可能不可靠。

工程上可以考虑：

```text
只在可信状态上做 OPD
对低置信度 step 做 mask
使用 step-level critique 替代 token-level KL
引入 off-policy cold start
限制超长错误轨迹参与训练
```

---

## 16. 训练看板中 OPD 指标应该怎么看

### 16.1 任务效果指标

```text
task_reward/avg
resolved_rate
pass_rate
error_rate
timeout_rate
regression_rate
```

这些是最终目标。

如果 OPD loss 下降，但 pass rate 不涨，说明 Teacher imitation 没有转化成任务能力。

---

### 16.2 Distillation 指标

```text
opd/distill_loss
opd/teacher_student_kl
opd/teacher_logprob_on_sampled_token
opd/student_logprob_on_sampled_token
opd/topk_overlap
opd/teacher_entropy
opd/student_entropy
```

解释：

```text
opd/distill_loss 下降：
  Student 越来越接近 Teacher。

teacher_logprob_on_sampled_token 上升：
  Student 采出的 token 越来越被 Teacher 认可。

topk_overlap 上升：
  Student 和 Teacher 的候选 token 越来越一致。
```

但要注意：

```text
KL 越低不一定越好。
如果 Teacher 错了，KL 下降反而可能伤害 reward。
```

---

### 16.3 RL 稳定性指标

```text
train/approx_kl
train/clipfrac
train/entropy
train/grad_norm
train/lr
train/rollout_logp_abs_diff_mean
```

其中你之前提到的：

```text
grpo_actor/train/rollout_logp_abs_diff_mean
```

可以理解为：

$$
\mathbb{E}_{t}
\left[
\left|\log \pi_\theta(y_t \mid s_t)
- \log \pi_{\text{old}}(y_t \mid s_t)\right|
\right]
$$

它越大，说明：

```text
当前 actor 和 rollout actor 差异越大
数据越 stale
off-policy 程度越高
```

在 OPD 中这尤其重要，因为 OPD 强调 on-policy state distribution。

---

### 16.4 Agent 行为指标

SWE / Agentic RL 还需要看：

```text
rollout_length
num_turns
num_tool_calls
num_tests_run
edit_file_count
patch_size
timeout_rate
sandbox_error_rate
repeated_action_rate
empty_patch_rate
```

因为 OPD 可能导致模型：

```text
更啰嗦
更保守
更少探索
更喜欢 Teacher 的固定风格
```

如果 pass rate 没涨，但 rollout_length 暴涨，训练吞吐和评测吞吐都会变差。

---

## 17. OPD、GRPO、Reward、Verifier 的综合理解

对于 SWE / Agentic RL，最好的直觉是：

```text
Verifier / reward：判断最终有没有解出来
GRPO / PPO：根据最终结果更新 policy
OPD / Teacher：在过程中提供密集指导
```

可以用这个图理解：

```text
                   ┌────────────────────────┐
                   │ Student Agent Rollout   │
                   └───────────┬────────────┘
                               ↓
        ┌──────────────────────┴──────────────────────┐
        ↓                                             ↓
┌──────────────────┐                         ┌──────────────────┐
│ Teacher / OPD     │                         │ Verifier / Reward │
│ process guidance  │                         │ final outcome     │
└────────┬─────────┘                         └────────┬─────────┘
         ↓                                            ↓
┌──────────────────┐                         ┌──────────────────┐
│ Dense token/step  │                         │ Sparse reward     │
│ signal            │                         │ resolved / error  │
└────────┬─────────┘                         └────────┬─────────┘
         └──────────────────────┬─────────────────────┘
                                ↓
                    ┌──────────────────────┐
                    │ Trainer              │
                    │ OPD loss + RL loss   │
                    └──────────────────────┘
```

一句话：

> **Teacher 管过程，Verifier 管结果。**

这句话基本就是 OPD 在 Agentic RL 里的工程价值。

---

## 18. OPD 能否超越 Teacher

传统蒸馏听起来像：

```text
Student 最多学到 Teacher
```

但 OPD + reward 的方向开始讨论“超越 Teacher”。

原因是：

```text
标准 OPD：Student 模仿 Teacher
OPD + RL：Teacher 提供过程信号，Verifier reward 决定最终优化方向
OPD + reward extrapolation：引入 reward scaling / reference model，鼓励 Student 向更高 reward 区域移动
```

如果 Teacher 只是过程指导，而最终目标由 verifier reward 决定，那么 Student 有机会学到比 Teacher 更适合当前 verifier 的策略。

可以抽象为：

$$
\mathcal{L}_{\text{ExOPD}}
= \mathcal{L}_{\text{OPD}}
- \lambda \mathbb{E}_{y \sim \pi_\theta}[R(y)]
$$

或者从总目标看：

$$
\mathcal{J}(\theta)
= \mathbb{E}_{y \sim \pi_\theta}[R(y)]
- \beta D(\pi_\theta \Vert \nu)
- \gamma D(\pi_\theta \Vert \pi_{\text{ref}})
$$

其中：

- 第一项鼓励高 reward；
- 第二项让 Student 不要偏离 Teacher 太远；
- 第三项让 Student 不要偏离 reference model 太远。

当 reward 项占比更高时，Student 可能不只是模仿 Teacher，而是朝 verifier 更认可的方向优化。

---

## 19. 近期 OPD 方向的扩展：G-OPD、AOPD、TrOPD、OPRD

### 19.1 GKD / OPD

ICLR 2024 的 GKD / OPD 工作是 OPD 方向的重要基础。它强调：

```text
传统 KD 有 train-inference distribution mismatch
Student 应该在自己生成的序列上接收 Teacher feedback
可以结合 RLHF
```

---

### 19.2 G-OPD / ExOPD

G-OPD 把 OPD 推广到更一般的 reward-guided 形式，引入：

```text
reward scaling factor
flexible reference model
reward extrapolation
```

工程上可以理解为：

```text
标准 OPD：模仿 Teacher
G-OPD / ExOPD：在 Teacher guidance 基础上利用 reward 外推，尝试超过 Teacher
```

---

### 19.3 AOPD

AOPD 关注 token-level OPD 中的优势加权策略，试图解决：

```text
高方差更新
zero-advantage 区域梯度消失
探索瓶颈
```

它的直觉是：

```text
正向优势区域继续做强化学习式更新；
非正向优势区域用局部分布对齐替代低效惩罚。
```

---

### 19.4 TrOPD

Trust Region OPD 关注 Teacher / Student 分布差异过大时的训练不稳定。

核心思路是：

```text
只在 Teacher supervision 可靠的区域做 OPD
对 outlier region 做 clipping / masking / forward-KL estimation
用 teacher prefix 做 off-policy guidance，把 Student 引到更可靠区域
```

这对长 horizon Agent 任务很有启发，因为 SWE trajectory 中 Student 很容易走到 Teacher 也不熟悉的异常状态。

---

### 19.5 OPRD

OPRD（On-Policy Representation Distillation）把 OPD 从输出层概率对齐扩展到 hidden representation 对齐。

传统 OPD：

$$
\nu(\cdot \mid s_t) \approx \pi_\theta(\cdot \mid s_t)
$$

OPRD：

$$
h_{\text{student}}^{(l)}(s_t) \approx P_l\left(h_{\text{teacher}}^{(k)}(s_t)\right)
$$

其中：

- $h_{\text{student}}^{(l)}$：Student 第 $l$ 层 hidden state；
- $h_{\text{teacher}}^{(k)}$：Teacher 第 $k$ 层 hidden state；
- $P_l$：projection / adapter。

它的目标是减少 large-vocab 输出空间下 KL 估计的方差，并利用 Teacher 的中间表示。

不过工程成本也更高，因为需要拿到 Teacher hidden states。

---

## 20. 工程设计 Checklist

如果要判断一个 Agentic RL 系统里的 OPD 是否设计合理，可以问这些问题。

### 20.1 On-policy 性质

```text
1. rollout 是否真的来自当前 Student policy？
2. rollout policy 和 training policy 的 lag 是否受控？
3. old_logprobs 和 current_logprobs 差异是否过大？
```

### 20.2 Teacher 设计

```text
4. Teacher 是否比 Student 强？
5. Teacher 是否和 Student tokenizer/vocab 兼容？
6. Teacher 是否适合当前 domain？
7. 是否需要 multi-teacher routing？
```

### 20.3 数据安全与泄漏

```text
8. Teacher scoring 是否看到了 gold patch / test_patch / hidden tests？
9. Teacher 是否只基于 agent 当前可见信息评分？
```

### 20.4 Loss 和 Mask

```text
10. OPD loss 是否只作用在 assistant/action tokens 上？
11. observation tokens 是否被正确 mask？
12. special tokens / padding tokens 是否正确 mask？
13. token-level、step-level、action-level 信号是否区分清楚？
```

### 20.5 系统吞吐

```text
14. Teacher scoring 是否成为瓶颈？
15. top-k 是否过大？
16. teacher_signal 存储是否可承受？
17. async queue 是否导致严重 staleness？
```

### 20.6 效果验证

```text
18. OPD loss 下降是否带来 pass rate 提升？
19. resolved_rate 是否提升？
20. rollout_length 是否异常增长？
21. timeout_rate / sandbox_error_rate 是否上升？
22. 是否在 holdout benchmark 上验证，而不是只看训练集？
```

---

## 21. 总结

OPD 可以用一句话总结：

> **OPD 是一种介于 SFT/KD 和 RL 之间的 post-training 方法。它让 Student 在自己生成的 rollout / trajectory 上接受 Teacher 的密集指导，从而减少静态数据训练导致的 train-inference distribution mismatch，并为后续 PPO/GRPO/Verifier-based RL 提供更稳定的过程监督。**

对于 Agentic RL / SWE RL，最关键的理解是：

```text
SFT：学专家已经走好的路
KD：学 Teacher 已经生成好的路
OPD：Student 自己走，Teacher 在 Student 走到的位置上纠偏
RL / GRPO：Student 自己走，Verifier 根据最终结果奖励或惩罚
OPD + RL：Teacher 管过程，Verifier 管结果
```

工程上，OPD 不只是一个 loss，而是一整套系统能力：

```text
Student rollout
Teacher scoring
Trajectory / teacher signal 数据契约
OPD loss 计算
RL loss 混合
on-policy freshness 控制
mask 设计
teacher resource pool
```

在 SWE / Agentic RL 中，OPD 最适合用来补足纯 RL 的稀疏 reward 问题，但它不能替代 verifier。最终目标仍然应该是：

```text
真实 benchmark pass rate / resolved rate 提升
而不是单纯 OPD loss 降低
```

---

## 22. References

> 以下资料用于校验本文中的概念、公式方向和工程实现信息。链接检查时间：2026-06-22。

1. Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos Garea, Matthieu Geist, Olivier Bachem. **On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes**. ICLR 2024.  
   https://proceedings.iclr.cc/paper_files/paper/2024/hash/5be69a584901a26c521c2b51e40a4c20-Abstract-Conference.html

2. arXiv version: **On-Policy Distillation of Language Models**.  
   https://arxiv.org/abs/2306.13649

3. verl documentation. **On-Policy Distillation (OPD)**. Last updated 2026-05-26.  
   https://verl.readthedocs.io/en/latest/algo/opd.html

4. Mingyang Song, Mao Zheng. **A Survey of On-Policy Distillation for Large Language Models**. arXiv:2604.00626, 2026.  
   https://arxiv.org/abs/2604.00626

5. Yaxuan Li et al. **Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe**. arXiv:2604.13016, 2026.  
   https://arxiv.org/abs/2604.13016

6. RUCBM / G-OPD repository. **Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation**.  
   https://github.com/RUCBM/G-OPD

7. Wenkai Yang et al. **Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation**. arXiv:2602.12125, 2026.  
   https://arxiv.org/abs/2602.12125

8. Nan Jia et al. **Asymmetric On-Policy Distillation: Bridging Exploitation and Imitation at the Token Level**. arXiv:2605.06387, 2026.  
   https://arxiv.org/abs/2605.06387

9. Xingrun Xing et al. **Trust Region On-Policy Distillation**. arXiv:2606.01249, 2026.  
   https://arxiv.org/abs/2606.01249

10. Shenzhi Yang et al. **OPRD: On-Policy Representation Distillation**. arXiv:2606.06021, 2026.  
    https://arxiv.org/abs/2606.06021

11. verl project. **HybridFlow / verl: Flexible and Efficient RL Post-Training Framework for LLMs**.  
    https://github.com/verl-project/verl

---

## 附录 A：核心公式速查

### A.1 SFT loss

$$
\mathcal{L}_{\text{SFT}}(\theta)
= - \mathbb{E}_{(x, y^*) \sim \mathcal{D}_{\text{SFT}}}
\left[ \sum_{t=1}^{T} \log \pi_\theta(y_t^* \mid x, y_{<t}^*) \right]
$$

### A.2 OPD loss

$$
\mathcal{L}_{\text{OPD}}(\theta)
= \mathbb{E}_{x \sim \mathcal{D}}
\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}
\left[
\sum_{t=1}^{T}
D\left(
\nu(\cdot \mid s_t)
\;\Vert\;
\pi_\theta(\cdot \mid s_t)
\right)
\right]
$$

### A.3 Forward KL

$$
D_{\text{FKL}}(\nu \Vert \pi_\theta)
= \sum_{v \in \mathcal{V}}
\nu(v \mid s_t)
\log \frac{\nu(v \mid s_t)}{\pi_\theta(v \mid s_t)}
$$

### A.4 Reverse KL

$$
D_{\text{RKL}}(\pi_\theta \Vert \nu)
= \sum_{v \in \mathcal{V}}
\pi_\theta(v \mid s_t)
\log \frac{\pi_\theta(v \mid s_t)}{\nu(v \mid s_t)}
$$

### A.5 Sampled-token reverse KL estimator

$$
\widehat{D}_{\text{RKL}}
= \log \pi_\theta(y_t \mid s_t) - \log \nu(y_t \mid s_t),
\quad y_t \sim \pi_\theta(\cdot \mid s_t)
$$

### A.6 OPD dense reward

$$
r_t^{\text{OPD}}
= \log \nu(y_t \mid s_t) - \log \pi_\theta(y_t \mid s_t)
$$

### A.7 OPD + RL total loss

$$
\mathcal{L}_{\text{total}}
= \mathcal{L}_{\text{RL}}
+ \beta \mathcal{L}_{\text{OPD}}
+ \gamma \mathcal{L}_{\text{KL-ref}}
$$

### A.8 Group-normalized advantage

$$
A^{(i)} = \frac{R^{(i)} - \mu_R}{\sigma_R + \epsilon}
$$

$$
\mu_R = \frac{1}{G}\sum_{i=1}^{G} R^{(i)}
$$

$$
\sigma_R = \sqrt{\frac{1}{G}\sum_{i=1}^{G}(R^{(i)} - \mu_R)^2}
$$

### A.9 Logprob drift / rollout freshness

$$
\Delta_{\log p}
= \mathbb{E}_{t}\left[
\left|\log \pi_\theta(y_t \mid s_t)
- \log \pi_{\text{old}}(y_t \mid s_t)\right|
\right]
$$

---

## 附录 B：一句话记忆

```text
OPD = Student 自己 rollout + Teacher 在 Student 状态上给 dense feedback。

SFT 学专家路径；
KD 学 Teacher 路径；
RL 学最终 reward；
OPD 学 Teacher 对 Student 自己路径的纠偏；
OPD + RL = Teacher 管过程，Verifier 管结果。
```
