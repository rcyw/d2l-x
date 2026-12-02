# Agent Harness、Sandbox 与 Agentic RL 训练闭环学习笔记

> 面向背景：后端 / Kubernetes / Linux / Go / Sandbox / Agentic Infra 工程背景  
> 主题范围：从 Agent Harness 到 Sandbox Rollout，再到 Trajectory / Reward / RL Framework / SGLang / AReaL 的完整理解

---

## 目录

1. [Agent Harness 是什么](#1-agent-harness-是什么)
2. [Agent Harness、Sandbox、Eval Harness 的边界](#2-agent-harnesssandboxeval-harness-的边界)
3. [Agent Harness 的核心模块](#3-agent-harness-的核心模块)
4. [一次 Coding Agent 任务如何运行](#4-一次-coding-agent-任务如何运行)
5. [Trajectory / Rollout / Reward 如何产生](#5-trajectory--rollout--reward-如何产生)
6. [从 Benchmark 到 Agentic RL 的转变](#6-从-benchmark-到-agentic-rl-的转变)
7. [AReaL 和 SGLang 分别扮演什么角色](#7-areal-和-sglang-分别扮演什么角色)
8. [RL 训练框架到底在做什么](#8-rl-训练框架到底在做什么)
9. [模型权重如何通过 trajectory + reward 被更新](#9-模型权重如何通过-trajectory--reward-被更新)
10. [SGLang 如何服务训练中的模型](#10-sglang-如何服务训练中的模型)
11. [同步训练、异步训练与 policy staleness](#11-同步训练异步训练与-policy-staleness)
12. [Agentic RL 平台推荐架构](#12-agentic-rl-平台推荐架构)
13. [Go 后端平台抽象设计](#13-go-后端平台抽象设计)
14. [YAML 配置示例](#14-yaml-配置示例)
15. [MVP 到完整训练系统的演进路线](#15-mvp-到完整训练系统的演进路线)
16. [关键工程难点](#16-关键工程难点)
17. [最终总结](#17-最终总结)

---

# 1. Agent Harness 是什么

**Agent Harness** 可以先理解成：

> 负责“把 Agent 跑起来，并把 Agent 和任务环境连接起来的执行框架”。

它不是 Agent 本身，也不是 Sandbox 本身，而是夹在两者之间的 **运行编排层**。

用 Kubernetes 类比：

| Agentic RL / Benchmark | Kubernetes / CI 类比 |
|---|---|
| Agent | 容器里的业务程序 |
| Sandbox | Pod / 容器运行环境 |
| Task / Instance | Job 的输入参数 |
| Agent Harness | Job Controller + entrypoint + sidecar + 日志采集逻辑 |
| Eval Harness | 测试平台 / CI 判定逻辑 |
| Trajectory | 容器日志 + 事件 + 调用链 |
| Verifier / Reward | 测试结果 / CI pass or fail |

---

## 1.1 最简单的理解

假设有一个 SWE-bench 任务：

```text
给定一个 GitHub repo
给定一个 issue
要求 Agent 修改代码
最终运行测试判断是否修复成功
```

Agent Harness 要做的事情是：

```text
1. 准备任务输入
2. 启动 Agent
3. 把 repo / issue / 指令交给 Agent
4. 让 Agent 可以调用 shell、编辑文件、运行测试
5. 记录 Agent 每一步做了什么
6. 在 Agent 结束后收集 patch / diff / logs / trajectory
7. 把结果交给 Eval Harness / Verifier
```

所以 Agent Harness 的核心职责是：

> 把一个抽象的 Agent，变成一个可以在具体任务环境中稳定运行、可观测、可复现、可评估的执行单元。

---

# 2. Agent Harness、Sandbox、Eval Harness 的边界

这几个概念容易混在一起，需要清晰区分。

---

## 2.1 Agent Harness 不是 Agent

Agent 是“决策者”。

Agent 负责：

```text
看到 issue
思考下一步
决定打开文件
决定修改代码
决定运行测试
决定提交 patch
```

Agent 里面通常有：

```text
LLM
Prompt
Planner
Tool use logic
Action parser
Memory
```

Agent Harness 不负责“思考”，它负责“运行 Agent”。

类比：

```text
Agent = 业务容器里的程序
Agent Harness = 启动这个程序并管理它的运行框架
```

---

## 2.2 Agent Harness 不是 Sandbox

Sandbox 是“执行环境”。

例如：

```text
Docker container
Kubernetes Pod
VM
Firecracker microVM
Daytona workspace
OpenHands runtime
```

Sandbox 负责隔离：

```text
文件系统
进程
网络
依赖
权限
资源限制
```

Agent Harness 会使用 Sandbox，但它本身不是 Sandbox。

类比：

```text
Sandbox = Pod / Container Runtime
Agent Harness = 创建 Pod、注入命令、采集日志、等待完成的控制逻辑
```

---

## 2.3 Agent Harness 不是 Eval Harness

可以这样区分：

```text
Agent Harness: 负责让 Agent 做题
Eval Harness: 负责判断 Agent 做得对不对
```

例如：

```text
Agent Harness:
- 启动 mini-SWE-agent
- 给它 issue
- 让它修改代码
- 记录过程
- 输出 patch

Eval Harness:
- 应用 patch
- 跑 pytest
- 判断测试是否通过
- 计算 reward
```

当然在一些项目里，这两个可能写在一起，但概念上最好分开。

---

## 2.4 三者关系图

```mermaid
flowchart TD
    A[Benchmark Dataset] --> B[Task Instance]
    B --> C[Agent Harness]
    C --> D[Agent Adapter]
    D --> E[Agent Process / Agent Loop]

    C --> F[Sandbox Runtime]
    F --> G[Shell / FileSystem / Browser / Network]

    E --> H[Tool Calls]
    H --> F
    F --> I[Observations]
    I --> E

    C --> J[Trajectory Recorder]
    J --> K[Trajectory / Trace / Logs]

    C --> L[Patch / Artifacts]
    L --> M[Eval Harness]
    M --> N[Verifier]
    N --> O[Reward / Score]
```

---

# 3. Agent Harness 的核心模块

一个工程化的 Agent Harness 通常包括：

```text
AgentHarness
├── Task Loader
├── Sandbox Manager
├── Agent Adapter
├── Tool Bridge
├── Event Recorder
├── Artifact Collector
├── Timeout / Retry / Cancel
├── Resource Limiter
└── Result Reporter
```

---

## 3.1 Task Loader：加载任务

负责把 benchmark instance 转成 Agent 可以理解的输入。

例如 SWE-bench 的 instance 里可能有：

```json
{
  "repo": "django/django",
  "base_commit": "abc123",
  "problem_statement": "Fix issue with ...",
  "test_patch": "...",
  "instance_id": "django__django-12345"
}
```

Agent Harness 要整理成：

```text
你正在修复 django/django 的一个 bug。
当前代码已经 checkout 到 base commit。
问题描述如下：...
请修改代码并确保测试通过。
```

这一步类似 CI 里的：

```text
读取 pipeline 配置
读取测试用例
准备 job 参数
```

---

## 3.2 Sandbox Manager：准备执行环境

负责创建和管理隔离环境。

例如：

```text
docker run ...
kubectl create pod ...
创建 workspace volume
clone repo
安装依赖
设置环境变量
```

类比 CRI：

```text
Agent Harness 不一定自己实现容器隔离
它调用 Docker / Kubernetes / VM / Daytona / OpenHands runtime
```

它关心的是：

```text
这个任务在哪里跑？
文件系统在哪里？
命令怎么执行？
超时怎么处理？
怎么销毁环境？
```

---

## 3.3 Agent Adapter：适配不同 Agent

不同 Agent 的启动方式不同。

例如：

```text
mini-SWE-agent:
  mini-swe-agent run --repo /workspace/repo --issue ...

OpenHands:
  通过 OpenHands runtime / API 启动

Claude Code:
  claude code CLI 启动

Codex CLI:
  codex CLI 启动

Gemini CLI:
  gemini CLI 启动
```

Agent Harness 不应该写死某一个 Agent，而应该抽象成：

```go
type AgentAdapter interface {
    Prepare(ctx context.Context, task Task, sandbox Sandbox) error
    Start(ctx context.Context) error
    Wait(ctx context.Context) (*AgentResult, error)
    Stop(ctx context.Context) error
}
```

---

## 3.4 Tool Bridge：连接工具调用

Agent 需要使用工具：

```text
shell
file read/write
browser
git
test runner
search
```

如果 Agent 是 OpenHands 这类框架，它内部可能已经有 Tool Registry。

如果 Agent 是 Claude Code / Codex CLI 这种黑盒 CLI，它可能自己管理工具调用。

Agent Harness 至少要能观察：

```text
Agent 执行了什么命令？
修改了哪些文件？
命令输出是什么？
有没有失败？
```

白盒 Agent 中，可以采集结构化 ToolCall：

```json
{
  "type": "tool_call",
  "tool": "shell",
  "input": "pytest tests/test_x.py",
  "output": "...",
  "exit_code": 1
}
```

黑盒 CLI 中，可能只能从：

```text
stdout
stderr
terminal log
filesystem diff
LLM gateway trace
```

中还原轨迹。

---

## 3.5 Event Recorder：记录 trajectory

Trajectory 是 Agentic RL 里非常核心的数据。

Agent Harness 要记录：

```text
用户任务输入
Agent prompt
LLM response
Action
Tool call
Observation
文件修改
命令输出
错误信息
最终 patch
耗时
token
cost
```

可以理解成：

```text
Trajectory = Agent 的完整执行日志 + 决策过程 + 环境反馈
```

类比日志采集平台：

```text
stdout/stderr logs
structured events
OpenTelemetry spans
artifact files
metrics
```

---

## 3.6 Artifact Collector：收集产物

Agent 结束后，要收集：

```text
git diff
patch 文件
完整 workspace 快照
测试日志
trajectory.jsonl
stdout.log
stderr.log
metadata.json
```

例如：

```text
runs/
└── run-001/
    ├── task.json
    ├── stdout.log
    ├── stderr.log
    ├── trajectory.jsonl
    ├── patch.diff
    ├── final-state.tar.gz
    └── result.json
```

这些产物后续可以用于：

```text
debug
benchmark replay
reward model training
trajectory analysis
failure clustering
```

---

# 4. 一次 Coding Agent 任务如何运行

以 mini-SWE-agent 运行一个 SWE 任务为例。

任务：

```text
repo: django/django
issue: 修复某个 bug
base_commit: abc123
```

Agent Harness 的执行过程：

```text
1. 创建 run 记录
2. 创建 sandbox
3. 在 sandbox 中 clone repo
4. checkout base_commit
5. 写入 problem_statement.md
6. 启动 mini-SWE-agent
7. mini-SWE-agent 调用 LLM
8. LLM 输出 action
9. agent 执行 shell / edit
10. sandbox 返回 observation
11. 重复 7-10
12. agent 结束
13. harness 收集 git diff
14. harness 保存 trajectory
15. 交给 eval harness
```

---

## 4.1 执行时序图

```mermaid
sequenceDiagram
    participant H as Agent Harness
    participant S as Sandbox
    participant A as mini-SWE-agent
    participant M as Model / SGLang
    participant V as Verifier

    H->>S: create workspace
    H->>S: clone repo and checkout commit
    H->>A: start agent with task
    A->>M: send prompt
    M-->>A: action
    A->>S: run shell / edit file
    S-->>A: observation
    A->>M: next prompt with observation
    M-->>A: next action
    A->>S: modify code
    A-->>H: finished
    H->>S: collect git diff
    H->>V: run verifier
    V-->>H: reward / score
```

---

# 5. Trajectory / Rollout / Reward 如何产生

## 5.1 Rollout 是什么

Rollout 可以理解成：

> Agent 在一个具体任务环境中，从开始到结束的一次完整运行。

一次 rollout 包含：

```text
task input
agent prompt
model outputs
tool calls
observations
file changes
final patch
verifier result
reward
```

---

## 5.2 Episode 是什么

Episode 更偏 RL 术语，通常和 rollout 接近。

在 Coding Agent 中：

```text
一个 task instance 的一次完整解题过程 = 一个 episode / rollout
```

例如：

```text
Task:
  修复 django 某个 issue

Initial Observation:
  repo 已经 checkout 到 base_commit
  issue 描述已提供

Step 1:
  Model 输出：查看相关文件
  Action: cat django/xxx.py
  Observation: 文件内容

Step 2:
  Model 输出：grep 关键函数
  Action: grep -R "xxx" .
  Observation: 匹配结果

Step 3:
  Model 输出：修改代码
  Action: edit file
  Observation: diff 成功

Step 4:
  Model 输出：运行测试
  Action: pytest tests/xxx.py
  Observation: 测试失败

Step 5:
  Model 输出：继续修复
  Action: edit file
  Observation: diff 成功

Step 6:
  Model 输出：再次测试
  Action: pytest tests/xxx.py
  Observation: 测试通过

Done:
  产出 patch.diff

Verifier:
  在干净环境应用 patch
  运行 hidden tests

Reward:
  pass = 1.0
  fail = 0.0
```

---

## 5.3 Trajectory 是什么

Trajectory 是这次 episode 的完整事件序列。

例如：

```json
{"role":"user","content":"Fix this issue..."}
{"role":"assistant","content":"We need inspect files...","action":"shell: grep -R ..."}
{"role":"environment","observation":"grep output..."}
{"role":"assistant","action":"edit_file ..."}
{"role":"environment","observation":"file updated"}
{"role":"assistant","action":"shell: pytest ..."}
{"role":"environment","observation":"failed test output..."}
{"role":"assistant","action":"edit_file ..."}
{"role":"environment","observation":"file updated"}
{"role":"assistant","action":"finish"}
{"reward":1.0}
```

建议平台中使用 JSONL 事件流，而不是一个大 JSON：

```json
{"type":"run_started","run_id":"r1","task_id":"django__123"}
{"type":"model_request","step":1,"messages":[...]}
{"type":"model_response","step":1,"content":"Let's inspect...","tokens":128}
{"type":"action","step":1,"tool":"shell","input":"grep -R ..."}
{"type":"observation","step":1,"exit_code":0,"output":"..."}
{"type":"action","step":2,"tool":"edit","path":"django/x.py"}
{"type":"observation","step":2,"diff":"..."}
{"type":"verifier_started","command":"pytest ..."}
{"type":"verifier_result","passed":true,"reward":1.0}
{"type":"run_finished","status":"success"}
```

---

## 5.4 Reward 是什么

Reward 是 verifier 对本次结果的评分。

最简单：

```text
测试通过：1.0
测试失败：0.0
```

也可以有 partial reward：

```text
能成功 clone repo: +0.05
能定位相关文件: +0.10
能运行测试: +0.10
减少失败测试数: +0.30
最终 hidden test pass: +1.0
```

不过 partial reward 要谨慎，因为它可能诱导模型刷中间分，而不真正解决问题。

---

# 6. 从 Benchmark 到 Agentic RL 的转变

如果只是 benchmark，链路是：

```text
Benchmark Task
    ↓
Agent Harness
    ↓
Sandbox Runtime
    ↓
Agent 执行任务
    ↓
Trajectory + Patch + Logs
    ↓
Verifier
    ↓
Reward / Score
```

如果要训练开源模型，就要把 reward 用于更新模型：

```text
Benchmark Task
    ↓
Agent Rollout
    ↓
Trajectory
    ↓
Reward
    ↓
RL Algorithm
    ↓
Update Model Weights
    ↓
New Model Version
    ↓
再次 Rollout
```

也就是从：

```text
评测系统：跑 Agent，看它做得好不好
```

升级成：

```text
训练系统：跑 Agent，拿 reward，用 reward 反向优化模型
```

---

## 6.1 RL 视角下的 Coding Agent

| RL 概念 | Coding Agent 场景 |
|---|---|
| Policy | LLM / Agent |
| Environment | Repo + Shell + Sandbox |
| Action | shell command / edit file / browser action |
| Observation | command output / file content / test result |
| Episode | 一次 AgentRun |
| Reward | verifier score |
| Trajectory | 全部 action-observation 序列 |

用直观方式理解：

```text
policy 输出 action
environment 执行 action
environment 返回 observation
episode 结束后 verifier 返回 reward
RL framework 用 reward 更新 policy
```

---

# 7. AReaL 和 SGLang 分别扮演什么角色

## 7.1 SGLang：模型推理服务

SGLang 可以理解成：

> 高性能模型推理服务，给 rollout 阶段和训练阶段提供高吞吐 token generation / logprob 能力。

Agent 运行时：

```text
Agent Harness
  ↓
Agent Adapter
  ↓
Model Client
  ↓
SGLang Server
  ↓
Open-source model
```

SGLang 在系统里主要负责：

```text
部署当前模型 checkpoint
提供 OpenAI-compatible API
支持高并发 generation
支持 batch / KV cache / 多 GPU 推理
可选返回 logprobs
作为 RL rollout 的 inference backend
```

你的理解可以是：

```text
模型部署在 SGLang 上
Agent 解题时调用 SGLang 的 LLM API
当前模型版本决定 Agent 当前的行为能力
```

---

## 7.2 AReaL：RL 训练编排系统

AReaL 可以理解成：

> 面向 Agent / reasoning / tool-use 场景的 RL 训练编排系统。

它不是 Sandbox 平台的替代品，也不是 OpenHands / SWE-agent 的替代品。

它更像训练侧的分布式控制器：

```text
分发 rollout 任务
管理 actor / learner
收集 trajectory
计算 advantage / loss
更新模型参数
同步新模型
处理异步训练
扩展到多机多卡
```

你的平台和 AReaL 的边界可以是：

```text
你的 Go 平台负责：
- Task 管理
- Sandbox 生命周期
- Agent Harness
- Agent Adapter
- Verifier
- Artifact Store
- Trajectory Store
- Run / Trial 管理
- 资源调度
- API / UI

AReaL 负责：
- RL rollout 调度
- actor / learner 编排
- 训练算法
- 参数更新
- checkpoint
- model version sync
```

---

# 8. RL 训练框架到底在做什么

你已经能理解：

```text
Agent 在 Sandbox 中运行 SWE 任务
解题过程被记录成 trajectory
解题成功与否被 verifier 转成 reward
```

下一步要理解：

> RL 训练框架不是简单保存成功经验，而是把 reward 转成梯度信号，改变模型以后生成 action 的概率分布。

---

## 8.1 LLM 为什么能被训练

一个 LLM 本质上是一个函数：

```text
输入上下文 tokens
    ↓
模型参数 W
    ↓
输出下一个 token 的概率分布
```

例如 Agent 当前看到：

```text
问题：修复这个 repo 的 bug
历史：已经 grep 过 xxx
观察：测试失败，错误是 TypeError
```

模型会预测下一步 token / action 的概率：

```text
P("打开文件") = 0.20
P("修改函数") = 0.35
P("运行测试") = 0.15
P("胡乱解释") = 0.05
...
```

一次 Agent action 其实就是从这个概率分布里采样/生成出来的：

```text
assistant: 我需要修改 parser.py，然后运行相关测试
tool_call: edit_file parser.py ...
```

RL 训练要做的是：

```text
如果这类输出最终带来高 reward：
  提高它的概率

如果这类输出最终带来低 reward：
  降低它的概率
```

也就是说，RL 训练不是直接写规则：

```text
下次遇到 TypeError 就必须 edit parser.py
```

而是调整模型权重，让它以后在类似上下文下更倾向于生成“有用 action”。

---

## 8.2 RL 框架消费什么数据

原始 trajectory 可能长这样：

```json
{
  "task_id": "django__123",
  "steps": [
    {
      "prompt": "issue + history + observation",
      "response": "Let's inspect the parser...",
      "action": "shell: grep -R Parser .",
      "observation": "parser.py: ..."
    },
    {
      "prompt": "issue + history + grep result",
      "response": "I will modify parser.py...",
      "action": "edit_file parser.py",
      "observation": "file updated"
    }
  ],
  "final_patch": "...",
  "reward": 1.0
}
```

但 RL 训练框架实际需要的是更底层的 tensor batch：

```text
input_ids
attention_mask
response_mask
old_log_probs
rewards
advantages
kl_penalty
loss_mask
```

因此中间需要一个 **Trajectory Processor**：

```text
raw trajectory
    ↓
conversation format
    ↓
tokenization
    ↓
logprob recomputation or stored old_logprob
    ↓
RL batch
```

建议平台中单独分层：

```text
trajectory/
  raw/          原始事件流
  normalized/   标准对话格式
  training/     可训练样本
```

---

## 8.3 RL 框架内部有哪些角色

一个 RL 框架不是单个函数，而是一套分布式系统。

常见角色：

```text
1. Rollout Worker / Actor
2. Inference Engine
3. Reward Worker
4. Trainer / Learner
5. Reference Model
6. Checkpoint Manager
7. Controller / Scheduler
```

### Rollout Worker / Actor

负责：

```text
拿一批 task
调用当前模型
和环境交互
产生 trajectory
```

在你的系统中，可能是：

```text
AReaL rollout worker
    ↓
POST /rollouts
    ↓
你的 Agent Harness
    ↓
Sandbox 跑 SWE 任务
    ↓
返回 trajectory + reward
```

### Inference Engine

这里通常就是 SGLang。

负责：

```text
部署当前模型
接收 Agent 的 LLM 请求
返回 token / action
可选返回 logprobs
```

### Reward Worker

负责：

```text
运行 verifier
计算 reward
```

在 SWE 场景中：

```text
应用 patch
跑测试
计算 pass/fail
统计失败测试数
检查 patch 是否作弊
```

### Trainer / Learner

这是 RL 框架最核心的训练进程。

负责：

```text
读取 trajectory batch
计算 loss
反向传播
更新模型权重
保存 checkpoint
```

这一步需要 GPU，而且通常是多机多卡。

### Reference Model

RL 训练时通常保留一个 reference model，也就是原始模型或某个稳定版本。

例如：

```text
base model: Qwen2.5-Coder-7B
current policy: qwen-coder-rl-step-100
reference policy: Qwen2.5-Coder-7B
```

训练时会惩罚：

```text
current policy 和 reference policy 差太远
```

直觉是：

```text
可以为了 reward 变强
但不要把原本语言能力、代码能力、格式能力练崩
```

### Checkpoint Manager

负责：

```text
保存 checkpoint
管理版本
把新权重同步给 SGLang
保留历史版本
支持回滚
```

这和镜像版本管理、灰度发布很像。

---

# 9. 模型权重如何通过 trajectory + reward 被更新

## 9.1 “提高成功行为概率”是什么意思

假设模型在某一步输出：

```text
Action: run pytest tests/test_parser.py
```

最终这个 episode 成功了，reward = 1。

RL 框架会认为：

```text
在这个上下文下，模型生成这串 token 是有价值的。
```

于是它会计算：

```text
让这串 token 的概率变高，会产生多大的 loss？
```

然后通过反向传播更新模型参数。

反过来，如果某次 episode 失败，reward = 0，模型输出了很多无效 action：

```text
反复 ls
乱改文件
没有运行测试
最后失败
```

训练框架会降低这些输出在类似上下文下的概率。

---

## 9.2 Advantage：不是只看绝对 reward

更准确地说，RL 不只是看 reward，而是看 **advantage**：

```text
advantage = 这次结果 比 预期结果 好多少
```

比如同一个 task 采样 8 次：

```text
rollout-1 reward = 0
rollout-2 reward = 0
rollout-3 reward = 1
rollout-4 reward = 0
rollout-5 reward = 1
rollout-6 reward = 0
rollout-7 reward = 0
rollout-8 reward = 0
```

成功的 rollout 比平均水平好，应该提高概率。

失败的 rollout 比平均水平差，应该降低概率。

这就是很多 PPO / GRPO / REINFORCE 类算法的基本直觉。

---

## 9.3 为什么需要多次 rollout

一个任务只跑一次，信息太少。

同一个 SWE 任务跑 4 次：

```text
第 1 次：一开始就 grep 正确文件，修好了，reward=1
第 2 次：一直读 README，失败，reward=0
第 3 次：改错文件，失败，reward=0
第 4 次：先运行测试，再定位错误，修好了，reward=1
```

RL 框架可以学到：

```text
在这个问题上，某些探索路径明显更有效。
```

更重要的是，它不是只记忆这个 task，而是通过梯度更新，让模型泛化到类似任务：

```text
以后看到类似错误时：
- 更愿意先定位相关测试
- 更愿意 grep 错误关键字
- 更愿意做最小 patch
- 更愿意运行 targeted tests
- 更少做无关操作
```

---

## 9.4 PPO / GRPO 的直觉

SFT 是：

```text
给模型看正确示范
让模型下次更像这个示范
```

RL 是：

```text
不一定告诉模型唯一标准过程
只告诉它最终做得好不好
让它自己增加好行为概率
```

PPO / GRPO 可以理解成：

```text
让模型向高 reward 行为靠近
但每次不要改太猛
```

如果简单粗暴地说：

```text
成功轨迹概率全部大幅提高
失败轨迹概率全部大幅降低
```

模型可能很快崩掉，例如学到：

```text
永远只输出 pytest
永远提前 finish
永远套模板
```

所以 PPO / GRPO 会限制更新幅度：

```text
这次更新可以让成功 action 概率提高
但不能提高得太夸张
也不能让模型偏离原模型太远
```

这就是常见的：

```text
KL penalty
clip ratio
reference model
old policy
```

用控制器类比：

```text
普通 RL：
  看到 reward 高就猛调参数，容易震荡

PPO / GRPO：
  像带限速器的 controller，每次只允许小步更新
```

---

## 9.5 Loss 的直觉

不用公式也可以理解。

如果一条 trajectory reward 很高，训练框架会问：

```text
当前模型以后是否应该更容易生成这条 trajectory 里的 assistant 输出？
```

答案是：是。

于是 loss 会推动：

```text
这些 assistant tokens 的 log probability 变大
```

如果 reward 低，则推动：

```text
这些 assistant tokens 的 log probability 不要变大，甚至降低
```

但是还要加约束：

```text
不要偏离 reference model 太远
不要一次更新太大
不要让格式能力崩
不要过拟合单个任务
```

所以最终 loss 大概由几部分组成：

```text
policy loss:
  根据 reward / advantage 强化或抑制输出

KL loss:
  限制 current model 偏离 reference model

entropy / exploration:
  保持一定探索能力

value loss:
  如果算法使用 value model，则学习预测未来 reward
```

类比控制系统：

```text
reward 是反馈信号
loss 是控制目标
optimizer 是执行器
model weights 是被调参数
KL 是限幅器
checkpoint 是版本快照
```

---

# 10. SGLang 如何服务训练中的模型

你的理解是对的：

```text
模型部署在 SGLang 上
Agent 解题过程中调用 SGLang 的 LLM 接口
RL 框架需要大量 trajectory + reward 来更新模型权重
模型权重更新后，重新部署或同步到 SGLang
```

完整闭环：

```text
1. SGLang 部署当前 policy model
2. Agent Harness 使用这个 policy model 在 Sandbox 中做任务
3. Harness 采集多轮 prompt / response / action / observation
4. Verifier 给每个 episode reward
5. RL 框架把 raw trajectory 转成 token-level training batch
6. RL 框架计算 advantage / loss / KL
7. Trainer 反向传播更新模型权重
8. 保存 checkpoint
9. checkpoint 同步或重新部署到 SGLang
10. 下一轮 rollout 使用新模型继续采样
```

---

## 10.1 权重更新后 SGLang 怎么办

### 方式一：MVP 方式，重启加载新 checkpoint

流程：

```text
Trainer 保存 checkpoint-v2
停止 SGLang
启动 SGLang 加载 checkpoint-v2
下一轮 rollout 调用 checkpoint-v2
```

优点：

```text
简单
容易理解
适合 MVP
```

缺点：

```text
重启慢
rollout 中断
资源利用率低
```

### 方式二：生产方式，weight sync / hot update

流程：

```text
Trainer 更新权重
通过 weight sync 机制同步到 rollout inference engine
SGLang 不完全重启或最小化中断
继续服务
```

第一阶段不需要一上来做热更新。

可以先：

```text
checkpoint 生成后
部署一个新的 SGLang Deployment
Agent Harness 下一轮指向新的 model endpoint
```

这和 Kubernetes 蓝绿发布很像：

```text
sglang-v1 deployment
sglang-v2 deployment
router 切流量到 v2
```

---

## 10.2 为什么需要 logprob

RL 训练不只是需要 completion text，还经常需要：

```text
每个 token 的 log probability
old policy logprob
new policy logprob
value estimate
KL penalty
entropy
advantage
```

尤其 PPO / GRPO / REINFORCE 类算法，会用到：

```text
模型当时为什么这么输出？
这个输出在旧模型下概率是多少？
更新后概率变化多大？
是否偏离 reference model 太多？
```

old_logprob 有两种来源：

### Rollout 时直接保存

Agent 调 SGLang 时，让 SGLang 返回 logprobs。

优点：

```text
准确
不用后处理
```

缺点：

```text
数据更大
接口更复杂
```

### 训练前重新计算

保存 prompt + response，后续用对应 checkpoint 重新算 logprob。

优点：

```text
trajectory 更轻
```

缺点：

```text
要确保使用的是当时的 policy version
否则会有偏差
```

因此每条 trajectory 最好记录：

```text
policy_version
model_name
sampling_params
tokenizer_version
prompt_template_version
agent_version
```

这和 Infra 里的版本化思维很接近。

---

# 11. 同步训练、异步训练与 policy staleness

## 11.1 同步训练

同步模式：

```text
1. 发出 1024 个 rollout
2. 等所有 rollout 完成
3. 组成一个 batch
4. 更新模型
5. 再发下一批 rollout
```

问题是 Agent 任务耗时差异很大：

```text
有的 2 分钟结束
有的 30 分钟超时
有的环境安装依赖很慢
有的测试卡住
```

于是快的 worker 要等慢的 worker。

---

## 11.2 异步训练

异步模式：

```text
Rollout workers:
  不断跑任务，不断产出 trajectory

Trainer:
  收集到足够 batch 就训练，不等所有人
```

优点：

```text
GPU / CPU / Sandbox 资源利用率更高
适合长任务、变长任务、多环境任务
```

缺点：

```text
trajectory 可能是旧模型产生的
训练时模型已经更新过了
这叫 staleness
```

---

## 11.3 policy staleness 是什么

假设：

```text
checkpoint-v10 产生了一批 trajectory
但这批任务跑了 30 分钟
这期间 Trainer 已经更新到 checkpoint-v15
```

那么现在训练时：

```text
使用 checkpoint-v10 行为产生的数据
去更新 checkpoint-v15
```

这就有点“滞后”。

类比 Kubernetes controller：

```text
你基于旧 resourceVersion 做决策
但对象已经被别人更新过
需要处理冲突或重新 reconcile
```

RL 里这个问题叫：

```text
policy lag
staleness
off-policy drift
```

异步 RL 框架通常会设计机制控制这种 staleness，例如：

```text
限制样本版本差距
调整 loss
丢弃太旧样本
按 policy_version 分桶训练
```

---

# 12. Agentic RL 平台推荐架构

可以分成四个 plane：

```text
agenticx/
  control-plane:
    Run API
    Trial API
    Task API
    Agent API
    Sandbox API

  rollout-plane:
    Agent Harness Worker
    Sandbox Worker
    Verifier Worker
    Trajectory Recorder

  training-plane:
    AReaL Integration
    Dataset Sampler
    Reward Aggregator
    Checkpoint Manager

  serving-plane:
    SGLang Server
    Model Router
    Versioned Model Registry
```

整体流程：

```mermaid
flowchart TD
    A[AReaL / RL Controller] --> B[Agenticx Rollout API]
    B --> C[Agent Harness Worker]
    C --> D[Sandbox Runtime]
    C --> E[SGLang Model Server]
    E --> C
    D --> C
    C --> F[Trajectory Store]
    C --> G[Verifier / Reward Worker]
    G --> H[Reward]
    F --> I[RL Trainer / Learner]
    H --> I
    I --> J[New Checkpoint]
    J --> K[Model Registry]
    K --> L[SGLang Deployment / Weight Sync]
    L --> E
```

---

## 12.1 和 Kubernetes / CI 的类比

| Agentic RL 组件 | Kubernetes / CI 类比 |
|---|---|
| RLExperiment | Argo Workflow / Training Job |
| Task Instance | Test Case / CI Job input |
| AgentRun / Rollout | Job |
| Sandbox | Pod / Container |
| Agent Adapter | CRI shim / runner adapter |
| SGLang | Model Serving Deployment |
| Trajectory Store | Log Store / Trace Store |
| Verifier | Test Runner |
| Reward | Test Result / Score |
| Checkpoint | Image / Model Artifact |
| Model Registry | Image Registry |
| Weight Sync / Redeploy | Rolling Update / Blue-Green Deploy |

---

# 13. Go 后端平台抽象设计

## 13.1 Agent Harness 接口

```go
type AgentHarness interface {
    Run(ctx context.Context, req RunRequest) (*RunResult, error)
}
```

```go
type RunRequest struct {
    RunID     string
    Task      TaskSpec
    Agent     AgentSpec
    Sandbox   SandboxSpec
    Verifier  VerifierSpec
    Limits    ResourceLimits
}
```

```go
type RunResult struct {
    RunID      string
    Status     string
    PatchPath  string
    TracePath  string
    LogsPath   string
    Reward     float64
    Error      string
}
```

---

## 13.2 Agent Adapter 接口

```go
type AgentAdapter interface {
    Prepare(ctx context.Context, req AgentPrepareRequest) error
    Start(ctx context.Context) error
    Wait(ctx context.Context) (*AgentResult, error)
    Stop(ctx context.Context) error
}
```

---

## 13.3 Sandbox / Environment 接口

把 Sandbox 包装成 RL Env：

```go
type Environment interface {
    Reset(ctx context.Context, task TaskSpec) (*Observation, error)
    Step(ctx context.Context, action Action) (*StepResult, error)
    Diff(ctx context.Context) (*Patch, error)
    Close(ctx context.Context) error
}
```

---

## 13.4 Rollout Service

```go
type RolloutService interface {
    Run(ctx context.Context, req RolloutRequest) (*RolloutResult, error)
}
```

```go
type RolloutRequest struct {
    Task      TaskSpec
    Agent     AgentSpec
    Model     ModelSpec
    Sandbox   SandboxSpec
    Verifier  VerifierSpec
    Limits    LimitsSpec
}
```

---

## 13.5 Policy Client

```go
type PolicyClient interface {
    Generate(ctx context.Context, req GenerateRequest) (*GenerateResponse, error)
}
```

背后可以接：

```text
SGLang
vLLM
OpenAI API
Claude API
本地 mock model
```

---

## 13.6 Trajectory Recorder

```go
type TrajectoryRecorder interface {
    Record(ctx context.Context, event TrajectoryEvent) error
    Close(ctx context.Context) (*TrajectoryRef, error)
}
```

---

## 13.7 Reward Evaluator

```go
type RewardEvaluator interface {
    Evaluate(ctx context.Context, req RewardRequest) (*RewardResult, error)
}
```

---

## 13.8 Agent Harness 伪代码

```go
func (h *DefaultAgentHarness) Run(ctx context.Context, req RunRequest) (*RunResult, error) {
    run := h.runs.Create(req)

    sandbox, err := h.sandboxManager.Create(ctx, req.Sandbox)
    if err != nil {
        return nil, err
    }
    defer sandbox.Destroy(ctx)

    err = sandbox.SetupWorkspace(ctx, WorkspaceSetup{
        Repo:       req.Task.Repo,
        BaseCommit: req.Task.BaseCommit,
    })
    if err != nil {
        return nil, err
    }

    recorder := h.recorder.New(run.ID)

    adapter, err := h.agentFactory.New(req.Agent.Type)
    if err != nil {
        return nil, err
    }

    err = adapter.Prepare(ctx, AgentPrepareRequest{
        Task:     req.Task,
        Sandbox:  sandbox,
        Recorder: recorder,
    })
    if err != nil {
        return nil, err
    }

    err = adapter.Start(ctx)
    if err != nil {
        return nil, err
    }

    agentResult, err := adapter.Wait(ctx)
    if err != nil {
        recorder.RecordError(err)
    }

    patch, err := sandbox.GitDiff(ctx)
    if err != nil {
        return nil, err
    }

    artifacts, err := h.artifacts.Collect(ctx, ArtifactCollectRequest{
        RunID:    run.ID,
        Sandbox:  sandbox,
        Patch:    patch,
        Recorder: recorder,
    })
    if err != nil {
        return nil, err
    }

    evalResult, err := h.evalHarness.Evaluate(ctx, EvalRequest{
        Task:  req.Task,
        Patch: patch,
    })
    if err != nil {
        return nil, err
    }

    return &RunResult{
        RunID:     run.ID,
        Status:    agentResult.Status,
        PatchPath: artifacts.PatchPath,
        TracePath: artifacts.TracePath,
        LogsPath:  artifacts.LogsPath,
        Reward:    evalResult.Reward,
    }, nil
}
```

---

# 14. YAML 配置示例

## 14.1 单次 AgentRun

```yaml
apiVersion: agenticx.dev/v1
kind: AgentRun
metadata:
  name: django-swebench-001

spec:
  task:
    benchmark: swe-bench
    instanceId: django__django-12345
    repo: https://github.com/django/django.git
    baseCommit: abc123
    instruction: |
      Fix the issue described in problem_statement.md.

  agent:
    type: mini-swe-agent
    model: qwen-coder-rl-v1
    image: agenticx/mini-swe-agent:latest
    command:
      - mini-swe-agent
      - run

  model:
    provider: sglang
    baseUrl: http://sglang-qwen-v1.default.svc.cluster.local/v1
    temperature: 0.7
    topP: 0.95

  sandbox:
    type: docker
    image: python:3.11
    workspace: /workspace
    cpu: "4"
    memory: "8Gi"
    timeoutSeconds: 1800

  recorder:
    trajectoryFormat: jsonl
    captureStdout: true
    captureStderr: true
    captureFilesystemDiff: true

  verifier:
    type: shell
    command:
      - pytest
      - tests/

  reward:
    type: pass_fail
    success: 1.0
    failure: 0.0
```

---

## 14.2 RLExperiment

```yaml
apiVersion: agenticx.dev/v1
kind: RLExperiment
metadata:
  name: qwen-coder-swe-rl-v1

spec:
  dataset:
    type: swe-bench
    split: train
    maxTasks: 10000

  rollout:
    parallelism: 256

    agent:
      type: mini-swe-agent
      maxTurns: 50

    model:
      provider: sglang
      baseUrl: http://sglang-router.default.svc.cluster.local/v1
      name: qwen-coder-7b-rl-latest
      temperature: 0.7
      topP: 0.95

    sandbox:
      type: kubernetes
      image: agenticx/swe-sandbox:py311
      cpu: "4"
      memory: "8Gi"
      timeoutSeconds: 1800

  verifier:
    type: swe-bench
    cleanRoom: true
    timeoutSeconds: 1200

  reward:
    type: pass_fail
    success: 1.0
    failure: 0.0

  training:
    framework: areal
    algorithm: grpo
    baseModel: Qwen/Qwen2.5-Coder-7B
    referenceModel: Qwen/Qwen2.5-Coder-7B
    checkpointEvery: 100
    maxIterations: 1000

  storage:
    trajectoryStore: s3://agenticx/trajectories/
    artifactStore: s3://agenticx/artifacts/
    checkpointStore: s3://agenticx/checkpoints/
```

---

# 15. MVP 到完整训练系统的演进路线

## 阶段 1：先做离线评测，不训练

目标：

```text
跑通 SWE-bench / Terminal-Bench
统一 Agent Harness
统一 Sandbox
统一 trajectory
统一 verifier
```

产物：

```text
trajectory.jsonl
patch.diff
reward.json
stdout.log
stderr.log
```

---

## 阶段 2：用开源模型做 rollout

目标：

```text
不用 Claude / GPT
改成 SGLang serving Qwen / DeepSeek / Llama
Agent Harness 通过 OpenAI-compatible API 调模型
```

验证：

```text
模型能否稳定输出 action 格式
Agent parser 能否解析
Sandbox 是否能执行
trajectory 是否完整
reward 是否稳定
```

---

## 阶段 3：从 trajectory 构造 SFT 数据

先别急着 RL。

可以先做：

```text
成功 trajectory -> SFT 数据
失败 trajectory -> 分析 bad cases
高质量 action -> imitation learning
```

SFT 优点：

```text
简单
稳定
容易起步
```

缺点：

```text
只学习已有成功样本
不知道失败行为为什么不好
不能直接优化 verifier reward
容易受示范数据限制
```

推荐路线：

```text
Base Coder Model
  ↓
SFT on successful trajectories / tool-use format
  ↓
Agentic RL with verifier reward
  ↓
Eval on held-out SWE / Terminal tasks
```

---

## 阶段 4：接 AReaL 做 RL

当你已经有：

```text
稳定 rollout
稳定 verifier
稳定 reward
稳定 trajectory schema
稳定模型服务
```

再接 AReaL。

此时 AReaL 负责：

```text
采样任务
并发 rollout
收集 reward
训练模型
输出 checkpoint
```

你的平台负责：

```text
环境执行
任务隔离
工具执行
日志和 artifact
verifier
```

---

## 阶段 5：闭环迭代

闭环变成：

```text
checkpoint-v1
  ↓
SGLang serve
  ↓
rollout
  ↓
reward
  ↓
AReaL train
  ↓
checkpoint-v2
  ↓
SGLang serve
  ↓
继续
```

---

# 16. 关键工程难点

## 16.1 环境可复现

需要确保：

```text
同一个 task
同一个 base_commit
同一个 dependency
同一个 test command
同一个 timeout
```

否则 reward 会不稳定。

---

## 16.2 Sandbox 成本

Agentic RL 会大量创建环境：

```text
一次训练可能需要几千到几十万次 rollout
每次 rollout 都需要 repo + dependencies + shell + tests
```

需要优化：

```text
镜像预热
workspace cache
依赖缓存
layer cache
snapshot / restore
ephemeral volume
node-local cache
```

---

## 16.3 Trajectory 太长

Coding Agent trajectory 可能非常大：

```text
长命令输出
长文件内容
长测试日志
多轮上下文
```

需要做：

```text
截断策略
摘要策略
artifact 外链
结构化 observation
token accounting
```

---

## 16.4 Reward 稀疏

SWE 任务大部分尝试可能失败。

需要：

```text
任务分级
简单任务 warmup
partial reward
curriculum learning
成功轨迹 SFT
失败归因
```

---

## 16.5 Agent action 格式稳定

开源模型一开始可能不会稳定输出：

```text
<tool_call>{"tool":"shell","cmd":"pytest"}</tool_call>
```

需要：

```text
prompt 约束
grammar / structured output
action parser 容错
失败重试
格式错误惩罚
```

---

## 16.6 版本化

每条 trajectory 最好记录：

```text
policy_version
checkpoint_id
model_name
tokenizer_version
prompt_template_version
agent_version
sandbox_image
task_version
verifier_version
sampling_params
```

否则后续训练和复现会很困难。

---

# 17. 最终总结

## 17.1 Agent Harness 的一句话总结

**Agent Harness 是 Agentic Benchmark / Agentic RL Infra 中负责“运行 Agent 做任务”的工程编排层。**

它连接：

```text
Task
Agent
Sandbox
Tools
Recorder
Artifacts
Eval Harness
```

它的目标不是让某个 Agent 变聪明，而是让 Agent 的运行过程：

```text
可批量
可复现
可观测
可中断
可评估
可对比
可用于训练数据采集
```

用 Kubernetes / CI 类比：

> Agent Harness 就像 Agent 世界里的 Kubernetes Job Controller + CI Runner + 日志采集 Sidecar + Runtime Adapter。

---

## 17.2 RL 训练框架的一句话总结

**RL 训练框架是一个“模型参数更新系统”。**

它不负责真实执行 shell，也不负责创建 sandbox。

它负责：

```text
把 Agent 在 sandbox 中产生的 trajectory
和 verifier 给出的 reward
转成 token-level 的训练信号
然后通过反向传播更新模型权重
```

---

## 17.3 SGLang 的一句话总结

**SGLang 是当前 policy model 的高性能推理服务。**

它负责：

```text
部署当前 checkpoint
给 Agent 提供 LLM API
支持高并发 generation
可选返回 logprob
在新 checkpoint 产生后重新加载或同步权重
```

---

## 17.4 AReaL 的一句话总结

**AReaL 是面向 Agentic RL 的训练编排框架。**

它负责：

```text
调度 rollout
收集 trajectory + reward
构造训练 batch
计算 loss
更新模型参数
保存 checkpoint
同步模型版本
```

---

## 17.5 完整闭环

```text
当前模型 checkpoint
    ↓
SGLang serving
    ↓
Agent Harness 调用模型
    ↓
Sandbox 执行 SWE / Terminal 任务
    ↓
Trajectory Recorder 记录过程
    ↓
Verifier 计算 reward
    ↓
RL Framework 计算 loss 并更新权重
    ↓
新 checkpoint
    ↓
重新部署 / 同步到 SGLang
    ↓
继续下一轮
```

最终你要构建的不是单个 Agent，而是一套：

> 能够稳定创建环境、运行 Agent、采集轨迹、计算 reward、驱动训练、部署新模型、继续迭代的 Agentic RL Infra。
