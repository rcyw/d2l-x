# Agent Benchmark / Agentic RL Infra 基础概念学习笔记

> 面向背景：后端 / Kubernetes / Linux / Go / 容器 / 云基础设施开发者。  
> 学习目标：理解 Agent Benchmark 与 Agentic RL Infra 的核心抽象，为后续设计一个可以快速创建 sandbox、运行 Claude Code / Codex CLI / Gemini CLI / mini-SWE-agent / OpenHands 等 agent、采集 trajectory / rollout / trace，并通过 verifier / reward 评估任务结果的底层平台打基础。  
> 时间基准：2026-05-14。

---

## 文档索引

### 系列文档导航

- [专题总索引](../README.md)
- [Agent Harness 与 Benchmark 生态](README.md)
- [Agent Benchmark / Agentic RL Infra 学习笔记：Benchmark Task Anatomy + Eval Harness 实现](benchmark-task-anatomy-eval-harness.md)
- [Harbor、Terminal-Bench 与 Agentic RL：整理笔记](harbor-terminal-bench-agentic-rl-notes.md)

### 本文章节导航

- 0. 先给一个整体结论
- 1. 什么是 Bench / Benchmark，为什么 Agent 需要 Benchmark
- 2. Task、Dataset、Split、Instance、Episode
- 3. Gold Path、Oracle、Reference Solution、Canonical Solution
- 4. Gold Path 和真实 Agent Trajectory 的区别
- 5. Verifier、Judge、Unit Test、Integration Test、Reward Function
- 6. SWE-bench、Terminal-Bench、WebArena、OSWorld、GAIA 的共同抽象
- 7. Rollout、Trajectory、Trace、Step、Action、Observation
- 8. Agent Scaffold、Agent Harness、Eval Harness、Sandbox Runtime
- 9. 一个 benchmark task 通常包含哪些文件
- 10. 为什么 Agentic RL 需要 sandbox、verifier、trajectory logging、reward、batch rollout
- 11. Gold Path 在 SFT、RL、Reward Modeling、Eval Debugging 中的作用
- 12. 设计自己的 Agentic RL Infra：核心对象抽象
- 13. 你可以如何分层设计平台
- 14. 一个 trajectory JSONL 示例
- 15. Agentic RL 中的训练视角
- 16. 推荐你自己的 v0.1 平台目标
- 17. 设计时最重要的工程边界
- 18. 常见坑
- 19. 一句话理解各层项目
- 20. 你的最终平台可以长成什么样
- 21. 推荐下一步学习顺序
- 22. 参考资料
- 23. 最后再压缩成一张心智图

---

## 0. 先给一个整体结论

如果用你熟悉的云原生视角理解：

> **Agent Benchmark** 像一套“标准化 e2e 测试集 + 运行规范 + 评分系统”。  
> **Agentic RL Infra** 像一套“面向 AI Agent 的 Kubernetes + CI/CD + Observability + Judge + RL 数据采集平台”。

一个任务不是只给模型一道选择题，而是给一个 agent 一个真实或半真实环境：代码仓库、终端、浏览器、桌面、文件系统、网络服务、数据库、测试脚本、隐藏答案、评分器。agent 需要像人一样多步执行：读题、查文件、编辑代码、运行命令、看报错、修复、验证、提交结果。

你后续要设计的 infra，本质上要抽象这些核心问题：

1. **要跑什么任务**：Task / Dataset / Split / Instance。
2. **用谁来跑**：Agent / Agent Scaffold / Model / Tooling。
3. **在哪里跑**：Environment / Sandbox Runtime / Workspace。
4. **跑一次怎么定义**：Episode / Trial / Rollout / Job。
5. **跑的过程如何记录**：Step / Action / Observation / Trace / Trajectory。
6. **怎么判断成功**：Verifier / Judge / Unit Test / Integration Test / Reward。
7. **数据怎么沉淀**：Dataset / Trajectory Store / Artifact Store / Metrics。
8. **如何变成训练数据**：SFT sample / preference pair / RL transition / reward signal。

---

## 1. 什么是 Bench / Benchmark，为什么 Agent 需要 Benchmark

### 1.1 Benchmark 的基本含义

Benchmark 可以先理解为：

> 一组标准任务 + 统一运行方式 + 统一评分方式，用来比较不同模型、agent、prompt、工具链、sandbox、策略的能力。

在传统后端工程里，你已经见过很多 benchmark：

| 工程领域 | Benchmark 类比 | 衡量什么 |
|---|---|---|
| 数据库 | sysbench / TPC-C | TPS、延迟、事务能力 |
| 网络 | iperf | 吞吐、丢包、延迟 |
| Kubernetes | e2e test / conformance | 集群行为是否符合预期 |
| CI/CD | 单测 / 集成测试 | 代码变更是否正确 |
| Agent | SWE-bench / Terminal-Bench / WebArena / OSWorld / GAIA | agent 是否能完成真实任务 |

传统 LLM Benchmark 常常是“问答式”的：给 prompt，输出 answer，然后比对答案。Agent Benchmark 更复杂，因为 agent 不是一次输出，而是要在环境里多步交互。

### 1.2 为什么 Agent 需要 Benchmark

Agent 能力不能只靠“模型会不会回答”来评估，因为 Agent 真正困难的地方在于：

1. **长链路执行**：需要几十步甚至上百步操作。
2. **环境交互**：要读文件、改代码、运行命令、打开网页、操作 GUI。
3. **错误恢复**：命令失败、测试失败、依赖缺失时能不能自我修正。
4. **工具使用**：是否会正确使用 shell、git、浏览器、数据库、MCP 工具。
5. **状态管理**：是否记得前面做过什么，是否会避免重复试错。
6. **真实结果验证**：最终不是“回答得像”，而是代码测试通过、网页状态正确、文件被正确修改、服务能启动。

所以 Agent Benchmark 的核心价值是：

> 把“看起来聪明”变成“可重复、可量化、可比较、可训练”的工程指标。

---

## 2. Task、Dataset、Split、Instance、Episode

这几个词非常容易混在一起。建议先用 Kubernetes / CI 的类比来理解。

### 2.1 Dataset

Dataset 是任务集合。

例如：

- SWE-bench 是软件工程 issue 修复任务集合。
- Terminal-Bench 是终端环境中的复杂任务集合。
- WebArena 是真实网站环境中的 web 操作任务集合。
- OSWorld 是真实桌面 / Web / 文件系统任务集合。
- GAIA 是通用助手问答与工具使用任务集合。

类比：

```text
Dataset ≈ 一整个 e2e 测试仓库
```

### 2.2 Split

Split 是数据集的划分，例如：

- train
- validation / dev
- test
- public
- private / hidden
- verified / lite / full

类比：

```text
Split ≈ CI 中的 smoke test / full test / hidden test / release gate
```

为什么要 split？

1. 避免模型或 agent 只记住答案。
2. 区分调试集和最终评测集。
3. 控制成本：先跑 lite，再跑 full。
4. 支持训练：train 用于学习，test 用于泛化评估。

### 2.3 Task

Task 是一个任务模板或任务定义。

一个 Task 通常包含：

- instruction：自然语言任务说明。
- environment spec：需要什么环境。
- setup：初始状态如何准备。
- verifier：怎么判断任务完成。
- metadata：标签、难度、来源、依赖、超时等。

类比：

```text
Task ≈ 一条 e2e test case 的定义
```

### 2.4 Instance

Instance 是 Task 的一个具体样本。

有些 benchmark 中 Task 和 Instance 几乎是一一对应；有些系统里 Task 是模板，Instance 是参数化后的具体输入。

例如：

```text
Task: 修复某个 GitHub issue
Instance: django__django-xxxxx 这个具体 issue + repo + base commit + 测试
```

类比：

```text
Instance ≈ e2e 测试里的一个具体 case，带固定参数、固定输入、固定初始状态
```

### 2.5 Episode

Episode 是 agent 在一个 instance 上从开始到结束的一次完整交互过程。

它有开始、有环境初始状态、有多步 action/observation、有最终结果、有 reward。

类比：

```text
Episode ≈ 一次 CI job 执行记录
```

注意：同一个 Instance 可以跑多次 Episode。

例如：

```text
instance_id = django__django-12345
agent = claude-code
run 1: failed
run 2: passed
run 3: timeout
```

每一次都是一个 Episode / Trial / Rollout。

### 2.6 推荐你在自己的 infra 中这样建模

```text
Dataset
  └── Split
        └── Task / Instance
              └── Trial / Episode / Rollout
                    └── Step[]
```

也可以更工程化地理解：

```text
BenchmarkSuite
  └── DatasetVersion
        └── TaskInstance
              └── EvaluationJob
                    └── Sandbox
                    └── AgentRun
                    └── Trajectory
                    └── VerificationResult
                    └── Reward
```

---

## 3. Gold Path、Oracle、Reference Solution、Canonical Solution

这组概念很重要，但不同 benchmark 叫法不完全一样。

### 3.1 Gold Path 是什么

Gold Path 可以理解为：

> 已知能完成任务的一条标准路径、专家路径或参考轨迹。

它可能是：

1. 一段标准操作步骤。
2. 一份参考代码 patch。
3. 一个 oracle shell script。
4. 一组人类专家操作记录。
5. 一个能让测试通过的最小修改。
6. 一个标准答案。

工程类比：

```text
Gold Path ≈ 官方 runbook / 标准修复 SOP / 已知可通过 CI 的 patch
```

### 3.2 Oracle 是什么

Oracle 在 benchmark 里通常表示“知道正确答案或正确做法的机制”。

它可以是：

| Oracle 类型 | 例子 |
|---|---|
| Oracle solution | 一段能完成任务的脚本 |
| Oracle patch | 官方 merged PR 中的 patch |
| Oracle answer | GAIA 这类问答任务中的隐藏答案 |
| Oracle evaluator | 一个可以确定最终状态是否正确的程序 |
| Oracle trajectory | 人类或专家完成任务时的完整操作轨迹 |

在 Terminal-Bench 里，官方任务结构中明确有 oracle solution 的概念：任务由 instruction、Dockerfile、tests、oracle solution 等组成。你的 infra 可以把它抽象为：

```go
type Oracle struct {
    Type string // solution_script, patch, answer, trajectory, evaluator
    URI  string
}
```

### 3.3 Reference Solution / Canonical Solution

Reference Solution 是参考解法。Canonical Solution 是“规范解法”或“官方标准解法”。

区别可以这样理解：

| 概念 | 含义 | 是否唯一 |
|---|---|---|
| Reference Solution | 参考答案，说明至少有一种可行做法 | 不一定唯一 |
| Canonical Solution | 官方认为最标准、最规范的答案 | 通常更接近唯一标准 |
| Gold Path | 完成任务的过程路径，强调过程 | 可以有多条 |
| Oracle | 能判断或产生正确结果的权威机制 | 可以是程序、答案、脚本、patch |

### 3.4 在不同 benchmark 中的表现

| Benchmark | Gold / Oracle 形态 |
|---|---|
| SWE-bench | 真实 GitHub issue 对应的 merged PR / patch / 测试结果 |
| Terminal-Bench | oracle solution 脚本 + tests |
| WebArena | 初始网站状态 + 任务目标 + functional correctness evaluator |
| OSWorld | 初始状态配置 + 自定义执行式评估脚本 |
| GAIA | 问题 + 隐藏/标准答案，很多任务需要工具使用 |

注意：并不是所有 benchmark 都公开完整 gold path。有些只公开 verifier，不公开答案；有些公开 reference solution，但 hidden test 不公开；有些只公开最终答案，不公开过程。

---

## 4. Gold Path 和真实 Agent Trajectory 的区别

### 4.1 Gold Path 是“理想路径”，Trajectory 是“实际路径”

Gold Path：

```text
读 issue -> 定位 bug -> 修改 2 行代码 -> 运行测试 -> 通过
```

真实 Agent Trajectory：

```text
读 issue
-> grep 代码
-> 看错文件
-> 运行测试失败
-> 尝试安装依赖
-> 修改 A 文件
-> 测试仍失败
-> 回滚部分修改
-> 修改 B 文件
-> 运行单测通过
-> 运行全量测试超时
-> 最终提交 patch
```

Gold Path 更像“答案路径”；Trajectory 更像“真实执行日志”。

### 4.2 为什么不能只让 agent 模仿 Gold Path

因为真实任务里：

1. Agent 不知道答案在哪里。
2. 环境可能有噪音：依赖慢、命令失败、输出过长。
3. 同一个任务可能有多种正确路径。
4. 过度模仿 gold path 会导致“路径记忆”，而不是泛化能力。
5. 有些 gold path 对人类合理，但不一定适合模型，比如需要隐含经验。

所以在 RL 或 eval 中，最终更重要的是：

```text
Outcome correctness > Path similarity
```

也就是：只要最终 patch 正确、测试通过、状态正确，不一定要求路径和 gold path 一样。

### 4.3 什么时候 Gold Path 很有用

Gold Path 的价值不在于强制 agent 逐步照抄，而在于：

1. 生成 SFT 训练样本。
2. 辅助 reward model 学习“好过程”的特征。
3. 诊断 agent 为什么失败。
4. 校验 task 是否真的可解。
5. 用作 oracle run，验证 sandbox 和 tests 没问题。
6. 作为 curriculum learning 中的示例。

---

## 5. Verifier、Judge、Unit Test、Integration Test、Reward Function

### 5.1 Verifier

Verifier 是“确定任务是否完成”的程序或规则。

它最好是 deterministic 的，也就是同样输入同样环境下输出一致。

例子：

```bash
pytest tests/test_issue.py
```

或者：

```bash
curl -f http://localhost:8080/healthz
```

或者：

```python
assert browser.page_contains("Order submitted")
assert db.query("select status from orders where id=1") == "paid"
```

Verifier 的输出通常包括：

```json
{
  "passed": true,
  "score": 1.0,
  "details": {
    "tests_passed": 12,
    "tests_failed": 0,
    "duration_ms": 3521
  }
}
```

### 5.2 Judge

Judge 通常指“判断输出质量”的评审器。它可以是：

1. 人类评审。
2. LLM-as-a-judge。
3. 规则 + LLM 混合判断。
4. 多维 rubric 打分器。

Judge 更适合非确定性任务，比如：

- 文档是否写得清晰。
- UI 是否符合需求。
- 答案是否完整。
- 多模态推理是否合理。

但 Judge 有风险：

1. 不稳定。
2. 容易被 prompt injection 影响。
3. 不同模型 judge 标准不同。
4. 可能偏向长答案或格式漂亮的答案。

因此在 Agentic RL 中，优先级通常是：

```text
可执行 verifier > 规则检查 > LLM judge > 人工评审
```

### 5.3 Unit Test

Unit Test 是局部功能验证。

在 SWE 任务里，unit test 可以验证某个函数或 bug fix 是否正确。

优点：

- 快。
- 可定位。
- 适合开发过程中的反馈。

缺点：

- 覆盖不完整。
- 容易被过拟合。

### 5.4 Integration Test

Integration Test 验证端到端行为。

例如：

```text
启动服务 -> 调用 API -> 写入 DB -> 消息队列消费 -> 查询结果
```

对于 agent benchmark，integration test 往往更接近真实任务成功标准。

### 5.5 Reward Function

Reward Function 是 RL 中把任务结果转换成训练信号的函数。

最简单的 reward：

```text
通过 verifier: reward = 1
未通过: reward = 0
```

更工程化的 reward：

```text
reward = success_score
       - 0.01 * normalized_steps
       - 0.01 * normalized_cost
       - 0.02 * unsafe_action_count
```

但要小心 reward hacking。比如你给“少运行命令”加分，agent 可能不验证就提交；你给“测试通过”加分，agent 可能删除测试或 mock 掉关键逻辑。所以 verifier 和 reward 要分层设计。

### 5.6 Verifier 和 Reward 的关系

```text
Verifier: 事实判断，任务是否完成
Reward: 训练信号，完成质量如何量化
```

可以理解为：

```text
VerifierResult -> RewardFunction -> Reward
```

例如：

```go
type VerifierResult struct {
    Passed bool
    Score  float64
    Logs   string
    Metrics map[string]float64
}

type Reward struct {
    Value float64
    Components map[string]float64
}

func ComputeReward(v VerifierResult, traj Trajectory) Reward {
    r := 0.0
    if v.Passed {
        r += 1.0
    }
    r -= 0.001 * float64(len(traj.Steps))
    r -= 0.0001 * traj.TotalCostUSD
    return Reward{Value: r}
}
```

---

## 6. SWE-bench、Terminal-Bench、WebArena、OSWorld、GAIA 的共同抽象

这些 benchmark 表面差异很大：有的修代码，有的操作终端，有的操作网页，有的操作桌面，有的回答复杂问题。但抽象下来都类似。

### 6.1 共同抽象

```text
给定一个初始环境和任务目标，agent 通过一系列动作改变环境状态，最终由 evaluator 判断是否完成。
```

统一公式：

```text
Task = InitialState + Instruction + Tool/Action Space + Success Criteria
Episode = Agent interacts with Environment until Done
Evaluation = Verifier/Judge(EnvironmentFinalState, ExpectedResult)
```

### 6.2 对比表

| Benchmark | 环境 | Agent 动作 | 成功标准 | 典型 verifier |
|---|---|---|---|---|
| SWE-bench | GitHub repo / codebase | 编辑代码、运行测试、生成 patch | issue 被修复，测试通过 | pytest / hidden tests / patch apply |
| Terminal-Bench | Linux terminal / container | shell 命令、文件操作、服务启动 | 终端任务完成 | run-tests.sh / 自定义测试 |
| WebArena | 真实网站环境 | 浏览器点击、输入、导航 | 网站最终状态符合目标 | functional correctness evaluator |
| OSWorld | 真实桌面 / Web / 文件系统 | GUI 操作、键盘鼠标、文件操作 | 桌面任务完成 | 自定义执行式评估脚本 |
| GAIA | 问答 + 工具使用 | 搜索、推理、文件/网页/多模态工具 | 最终答案正确 | 标准答案 / hidden answer |

### 6.3 为什么它们都适合 Agentic RL

因为它们都有 RL 所需的基本结构：

```text
observation -> action -> environment transition -> reward
```

例如 SWE-bench：

```text
Observation: issue 描述 + repo 文件 + test output
Action: shell 命令 / edit file / run tests
Transition: 文件系统变化、命令输出变化、测试状态变化
Reward: 最终 patch 是否通过 verifier
```

例如 WebArena：

```text
Observation: 当前网页 DOM / screenshot / URL
Action: click / type / navigate
Transition: 网页状态变化
Reward: final web state 是否满足任务目标
```

---

## 7. Rollout、Trajectory、Trace、Step、Action、Observation

### 7.1 Rollout

Rollout 是“让 agent 在某个环境中跑一遍”的过程。

```text
rollout = run(agent, task_instance, environment)
```

输出通常包括：

- trajectory
- final answer / patch / artifact
- logs
- verifier result
- reward
- cost
- timing
- sandbox artifacts

类比：

```text
Rollout ≈ 一次 Kubernetes Job / CI Job 的实际执行
```

### 7.2 Trajectory

Trajectory 是 agent 与环境交互的序列，强调可用于训练或评估的数据结构。

典型形式：

```text
Trajectory = [Step1, Step2, Step3, ...]
```

每个 Step：

```text
Step = Observation + Action + ActionResult + Reward(optional) + Metadata
```

### 7.3 Trace

Trace 更偏 observability，强调调试、性能、调用链。

例如：

- LLM request / response。
- tool call。
- shell command。
- file diff。
- browser event。
- token usage。
- latency。
- cost。
- span hierarchy。

可以理解为：

```text
Trajectory: 给训练系统看的“行为序列”
Trace: 给工程师看的“执行链路与调试记录”
```

二者有重叠，但目标不同。

### 7.4 Step

Step 是一次 agent 决策或一次环境交互。

粒度可以有两种：

1. **LLM turn 粒度**：一次 LLM 输出一个或多个 tool calls。
2. **Tool call 粒度**：每一次 shell/browser/file 操作都算一步。

建议你的 infra 同时支持：

```text
Turn
  └── ToolCall[]
```

这样既能保留模型思考回合，又能精确记录工具执行。

### 7.5 Action

Action 是 agent 对环境做的动作。

例子：

```json
{
  "type": "shell.exec",
  "command": "pytest tests/test_parser.py -q",
  "timeout_ms": 120000
}
```

```json
{
  "type": "file.write",
  "path": "src/parser.py",
  "content_hash": "sha256:..."
}
```

```json
{
  "type": "browser.click",
  "selector": "button#submit"
}
```

### 7.6 Observation

Observation 是 agent 当前能看到的信息。

例子：

- shell stdout / stderr / exit code。
- 文件内容。
- git diff。
- 测试失败日志。
- browser screenshot。
- DOM tree。
- 当前 URL。
- verifier 输出。

注意：Observation 不一定等于完整环境状态。很多 Agent 场景更像 POMDP，也就是 partially observable：agent 只能看到部分状态。

---

## 8. Agent Scaffold、Agent Harness、Eval Harness、Sandbox Runtime

这四个概念建议作为 infra 分层来看。

### 8.1 Agent Scaffold

Agent Scaffold 是 agent 的“脚手架逻辑”。

它负责：

1. 如何组织 prompt。
2. 如何调用模型。
3. 如何解析模型输出。
4. 如何选择工具。
5. 如何循环执行。
6. 什么时候停止。
7. 如何做 memory / planning / reflection。

例如：mini-SWE-agent 可以理解为一个轻量 coding agent scaffold；OpenHands 是更完整的软件工程 agent 平台；Claude Code / Codex CLI / Gemini CLI 是面向开发者终端的 coding agent 产品形态。

抽象：

```text
Agent Scaffold = LLM + Prompt Policy + Tool Policy + Loop Controller + Stop Condition
```

### 8.2 Agent Harness

Agent Harness 是把某个具体 agent 接到统一 infra 的适配层。

它解决：

1. 如何启动 agent。
2. 如何传入 instruction。
3. 如何挂载 workspace。
4. 如何设置 API key。
5. 如何捕获 stdout/stderr。
6. 如何截获 LLM request/response。
7. 如何拿到最终 patch / answer。

例如你的平台要支持：

```text
claude-code adapter
codex-cli adapter
gemini-cli adapter
mini-swe-agent adapter
openhands adapter
custom-go-agent adapter
```

每个 adapter 都可以实现统一接口：

```go
type AgentHarness interface {
    Prepare(ctx context.Context, sandbox Sandbox, task TaskInstance) error
    Start(ctx context.Context) (AgentSession, error)
    Stop(ctx context.Context) error
    CollectArtifacts(ctx context.Context) ([]Artifact, error)
}
```

### 8.3 Eval Harness

Eval Harness 是 benchmark 的运行器。

它负责：

1. 加载 dataset。
2. 选择 split。
3. 创建 sandbox。
4. 注入 task。
5. 启动 agent。
6. 记录 trajectory。
7. 运行 verifier。
8. 计算 reward。
9. 聚合 metrics。
10. 输出 leaderboard / report。

类比：

```text
Eval Harness ≈ CI/CD 系统 + e2e test runner
```

### 8.4 Sandbox Runtime

Sandbox Runtime 是安全隔离执行环境。

它负责：

1. 文件系统隔离。
2. 进程隔离。
3. 网络隔离。
4. CPU / memory / disk 限制。
5. 环境初始化。
6. 快照 / 恢复。
7. 命令执行。
8. 文件上传下载。
9. 端口转发。
10. 浏览器 / 桌面 / VNC 等能力。

类比：

```text
Sandbox Runtime ≈ container runtime + workspace manager + remote execution API
```

你的背景里已经熟悉 container runtime、CNI、iptables、Kubernetes controller，所以可以把它理解为：

```text
Agent Sandbox = Pod/VM/Container + Workspace Volume + Tool Server + Network Policy + Lifecycle API
```

---

## 9. 一个 benchmark task 通常包含哪些文件

不同 benchmark 格式不同，但一个工程化 task package 通常可以这样设计：

```text
tasks/
  fix-parser-bug/
    task.yaml
    instruction.md
    Dockerfile
    setup.sh
    run-tests.sh
    tests/
      test_parser.py
    solution/
      fix.patch
      oracle.sh
    metadata.json
    assets/
      input.txt
      expected.json
```

### 9.1 task.yaml

```yaml
id: fix-parser-bug
name: Fix parser bug for quoted fields
type: coding
version: 1
image: ghcr.io/example/fix-parser-bug:2026-05-14
instruction: instruction.md
setup: setup.sh
verifier: run-tests.sh
oracle:
  type: patch
  path: solution/fix.patch
timeout_seconds: 1800
resources:
  cpu: "2"
  memory: "4Gi"
  disk: "20Gi"
tags:
  - python
  - parser
  - swe
```

### 9.2 instruction.md

```markdown
The CSV parser fails when a quoted field contains a comma.
Please fix the bug without changing the public API.
```

### 9.3 Dockerfile

```dockerfile
FROM ubuntu:22.04
RUN apt-get update && apt-get install -y python3 python3-pip git
WORKDIR /workspace
COPY repo/ /workspace/repo/
```

### 9.4 setup.sh

```bash
#!/usr/bin/env bash
set -euo pipefail
cd /workspace/repo
pip install -e .
```

### 9.5 run-tests.sh

```bash
#!/usr/bin/env bash
set -euo pipefail
cd /workspace/repo
pytest tests/test_parser.py -q
```

### 9.6 solution/oracle.sh

```bash
#!/usr/bin/env bash
set -euo pipefail
cd /workspace/repo
python3 - <<'PY'
from pathlib import Path
p = Path('src/parser.py')
s = p.read_text()
s = s.replace('line.split(",")', 'safe_csv_split(line)')
p.write_text(s)
PY
pytest tests/test_parser.py -q
```

### 9.7 metadata.json

```json
{
  "source": "synthetic",
  "difficulty": "medium",
  "expected_duration_minutes": 15,
  "skills": ["debugging", "testing", "python"],
  "created_at": "2026-05-14"
}
```

---

## 10. 为什么 Agentic RL 需要 sandbox、verifier、trajectory logging、reward、batch rollout

### 10.1 Sandbox：因为 agent 会执行不可信动作

Agent 会：

- 运行 shell 命令。
- 修改代码。
- 下载依赖。
- 启动服务。
- 访问网络。
- 操作浏览器。
- 写文件。
- 可能误删内容。

所以必须 sandbox。

你可以把 sandbox 看成三层：

```text
安全隔离层：namespace / cgroup / seccomp / gVisor / Kata / VM
工作空间层：repo / files / volume / snapshot / diff
能力接口层：exec / file / browser / network / port-forward / logs
```

### 10.2 Verifier：因为 RL 需要可靠反馈

没有 verifier，agent 的行为就无法自动评估。

对于 RL 来说，最关键的是：

```text
环境能不能自动告诉我：这次做得好不好？
```

如果 reward 来自人工评审，成本太高；如果 reward 来自不稳定 judge，训练信号会噪声很大。所以工程上最理想的是可执行 verifier。

### 10.3 Trajectory Logging：因为训练需要过程数据

最终成功/失败只是一个标量。真正有价值的是过程：

```text
agent 看到了什么 -> 做了什么 -> 环境返回什么 -> 为什么下一步这样做
```

这些数据可以用于：

1. SFT：学习成功轨迹。
2. RL：把 action 和 reward 关联起来。
3. Reward modeling：学习什么样的过程更可能成功。
4. Debugging：定位失败原因。
5. Regression：比较新 agent 是否变差。
6. Cost optimization：分析 token、命令、时间消耗。

### 10.4 Reward：因为训练需要优化目标

Verifier 只告诉你 pass/fail；reward 可以表达更细的目标：

- 成功。
- 更少步骤。
- 更低成本。
- 更短时间。
- 更少危险操作。
- 更小 patch。
- 更高测试覆盖。

但 reward 不要过度设计。早期建议从简单稳定的 reward 开始：

```text
passed -> 1.0
failed -> 0.0
timeout -> -0.2
unsafe action -> -1.0
```

### 10.5 Batch Rollout：因为单次运行不够

Agent 具有随机性，模型输出也可能受 temperature、上下文、工具状态影响。

所以需要 batch rollout：

```text
same task + same agent + different seed / prompt / model version -> multiple trials
```

这样才能统计：

- pass@1
- pass@k
- average reward
- cost per success
- timeout rate
- tool error rate
- flaky rate

---

## 11. Gold Path 在 SFT、RL、Reward Modeling、Eval Debugging 中的作用

### 11.1 在 SFT 中

SFT 需要高质量示范数据。

Gold Path 可以转成：

```text
instruction -> expert actions -> final answer
```

例如 coding agent 的 SFT 样本：

```json
{
  "instruction": "Fix the parser bug",
  "messages": [
    {"role": "user", "content": "...issue..."},
    {"role": "assistant", "content": "I will inspect parser tests..."},
    {"role": "tool", "name": "shell.exec", "content": "pytest ... failed ..."},
    {"role": "assistant", "content": "The bug is in split logic..."}
  ],
  "final_patch": "..."
}
```

注意：SFT 学的是“好行为的分布”，但不保证 agent 能从失败中恢复。

### 11.2 在 RL 中

RL 不一定需要 gold path。RL 更关心 agent 自己探索后的 reward。

但 gold path 可以用于：

1. 初始化策略，减少冷启动难度。
2. 作为 curriculum 中的 easy mode。
3. 辅助 credit assignment，判断哪些步骤接近成功路径。
4. 对失败轨迹做对比分析。

不建议把“是否匹配 gold path”作为主要 reward，否则 agent 可能只学会模仿某条路径，而不是解决问题。

### 11.3 在 Reward Modeling 中

Gold Path 可以帮助构造偏好对：

```text
成功短路径 > 成功长路径 > 失败但方向正确 > 完全无关路径
```

也可以帮助训练 process reward model：

```text
这个 step 是否让任务更接近成功？
```

但要注意：process reward 很难标注，容易引入偏差。

### 11.4 在 Eval Debugging 中

Gold Path 对 infra 调试尤其重要。

例如一个任务 agent 总是失败，你需要判断：

1. 是 agent 不行？
2. 是 sandbox 环境坏了？
3. 是依赖版本变了？
4. 是测试脚本错误？
5. 是 instruction 不清楚？
6. 是 verifier 太严格？

这时跑 oracle solution 很有用：

```text
如果 oracle solution 都跑不过，说明 task/env/verifier 有问题。
如果 oracle solution 能跑过，而 agent 跑不过，才更可能是 agent 能力问题。
```

---

## 12. 设计自己的 Agentic RL Infra：核心对象抽象

下面是一套适合你后续设计平台的对象模型。

### 12.1 核心对象列表

| 对象 | 作用 |
|---|---|
| Dataset | 一组任务集合 |
| Split | 数据集划分 |
| Task | 任务定义 |
| TaskInstance | 具体任务实例 |
| Agent | agent 类型或配置 |
| AgentHarness | agent 适配器 |
| Environment | 环境定义 |
| Sandbox | 实际运行环境实例 |
| Trial / Episode | 一次 agent 执行 |
| Rollout | 执行过程，可和 Trial 接近 |
| Step | 一次交互步骤 |
| Action | agent 动作 |
| Observation | 环境反馈 |
| Trace | 调用链与日志 |
| Trajectory | 可训练的行为序列 |
| Verifier | 评估器 |
| VerificationResult | verifier 输出 |
| RewardFunction | reward 计算逻辑 |
| Reward | reward 结果 |
| Artifact | patch、log、diff、screenshot、video、文件等产物 |
| Run | 一批任务的一次整体评测运行 |
| Job | 调度执行单元 |

### 12.2 推荐控制面模型

```mermaid
flowchart TD
    A[Dataset] --> B[Split]
    B --> C[TaskInstance]
    C --> D[Eval Run]
    D --> E[Trial / Rollout Job]
    E --> F[Sandbox]
    E --> G[Agent Harness]
    E --> H[Trajectory Logger]
    E --> I[Verifier]
    I --> J[Reward Function]
    H --> K[Trajectory Store]
    J --> L[Metrics / Leaderboard]
    F --> M[Artifact Store]
```

### 12.3 推荐数据面执行流

```mermaid
sequenceDiagram
    participant Scheduler
    participant Sandbox
    participant AgentHarness
    participant Agent
    participant Logger
    participant Verifier
    participant Reward

    Scheduler->>Sandbox: create(task.env)
    Scheduler->>Sandbox: inject repo/assets/instruction
    Scheduler->>AgentHarness: prepare(agent, task, sandbox)
    AgentHarness->>Agent: start
    loop until done/timeout
        Agent->>Sandbox: action(shell/file/browser)
        Sandbox-->>Agent: observation
        AgentHarness->>Logger: record step/action/observation
    end
    AgentHarness->>Sandbox: collect final artifacts
    Scheduler->>Verifier: run verifier in clean/final sandbox
    Verifier-->>Scheduler: verification result
    Scheduler->>Reward: compute reward
    Reward-->>Scheduler: reward
    Scheduler->>Logger: finalize trajectory
    Scheduler->>Sandbox: cleanup/archive/snapshot
```

### 12.4 Go 风格伪代码

```go
type TaskInstance struct {
    ID          string
    DatasetID   string
    Split       string
    Instruction string
    EnvSpec     EnvSpec
    Verifier    VerifierSpec
    Oracle      *OracleSpec
    Metadata    map[string]string
}

type AgentSpec struct {
    ID        string
    Kind      string // claude-code, codex-cli, gemini-cli, mini-swe-agent, openhands
    Image     string
    Command   []string
    Env       map[string]string
    Model     string
    MaxTurns  int
}

type SandboxSpec struct {
    Runtime   string // docker, k8s, vm, gvisor, kata
    Image     string
    CPU       string
    Memory    string
    Disk      string
    Network   NetworkPolicy
    Timeout   time.Duration
}

type Trial struct {
    ID             string
    RunID          string
    TaskInstanceID string
    AgentID        string
    SandboxID      string
    Status         string // pending, running, verifying, succeeded, failed, timeout
    StartedAt      time.Time
    FinishedAt     time.Time
}

type Step struct {
    Index       int
    TurnID      string
    Action      Action
    Observation Observation
    StartedAt   time.Time
    FinishedAt  time.Time
    Cost        Cost
}

type Trajectory struct {
    TrialID      string
    Steps        []Step
    FinalAnswer  string
    FinalPatch   string
    Artifacts    []Artifact
    TotalCostUSD float64
}

type VerifierResult struct {
    Passed  bool
    Score   float64
    Logs    string
    Metrics map[string]float64
}

type Reward struct {
    Value      float64
    Components map[string]float64
}
```

### 12.5 一个最小 evaluator 主流程

```go
func RunTrial(ctx context.Context, task TaskInstance, agent AgentSpec) (*TrialResult, error) {
    sandbox, err := sandboxRuntime.Create(ctx, task.EnvSpec.Sandbox)
    if err != nil {
        return nil, err
    }
    defer sandbox.Cleanup(ctx)

    if err := sandbox.Inject(ctx, task); err != nil {
        return nil, err
    }

    session, err := agentHarness.Start(ctx, AgentStartRequest{
        Agent:   agent,
        Task:    task,
        Sandbox: sandbox,
    })
    if err != nil {
        return nil, err
    }

    trajectory := NewTrajectory()

    for session.Running() {
        event, err := session.NextEvent(ctx)
        if err != nil {
            break
        }
        trajectory.Record(event)
    }

    artifacts, _ := sandbox.CollectArtifacts(ctx)
    verifierResult, err := verifierRunner.Run(ctx, sandbox, task.Verifier)
    if err != nil {
        return nil, err
    }

    reward := rewardFn.Compute(verifierResult, trajectory)

    return &TrialResult{
        Trajectory:       trajectory,
        Artifacts:        artifacts,
        VerifierResult:   verifierResult,
        Reward:           reward,
    }, nil
}
```

---

## 13. 你可以如何分层设计平台

### 13.1 控制面

控制面负责声明式资源管理：

```text
Dataset Controller
Task Controller
Run Controller
Trial Controller
Sandbox Controller
Reward Controller
```

如果用 Kubernetes 思维，可以做成 CRD：

```yaml
apiVersion: agentic.example.com/v1
kind: Trial
metadata:
  name: swebench-django-12345-claude-001
spec:
  taskRef: django-12345
  agentRef: claude-code-sonnet
  sandboxTemplateRef: ubuntu-python
  timeoutSeconds: 3600
status:
  phase: Succeeded
  reward: 1.0
  verifierPassed: true
```

### 13.2 数据面

数据面负责真实执行：

```text
agent process
shell tool server
file server
browser server
trace collector
verifier runner
artifact uploader
```

### 13.3 存储层

建议拆成三类：

| 存储 | 内容 |
|---|---|
| Metadata DB | Run、Trial、Task、Agent、Reward、状态 |
| Object Store | logs、patch、screenshots、videos、workspace snapshot |
| Trajectory Store | JSONL / Parquet / Event log，用于训练和分析 |

### 13.4 可观测性

建议从一开始记录：

- 每次 LLM 调用的 latency、tokens、cost。
- 每次 shell command 的 exit code、duration。
- 每次 file diff。
- 每次 verifier 结果。
- sandbox 创建耗时。
- task success rate。
- timeout rate。
- retry count。
- cost per success。

---

## 14. 一个 trajectory JSONL 示例

```jsonl
{"type":"trial.start","trial_id":"t1","task_id":"fix-parser-bug","agent":"codex-cli"}
{"type":"observation","step":1,"content":"Instruction: CSV parser fails when quoted field contains comma"}
{"type":"action","step":1,"kind":"shell.exec","command":"ls -R ."}
{"type":"observation","step":1,"exit_code":0,"stdout":"src/parser.py\ntests/test_parser.py"}
{"type":"action","step":2,"kind":"shell.exec","command":"pytest -q"}
{"type":"observation","step":2,"exit_code":1,"stdout":"test_quoted_comma failed"}
{"type":"action","step":3,"kind":"file.patch","path":"src/parser.py","diff":"..."}
{"type":"action","step":4,"kind":"shell.exec","command":"pytest -q"}
{"type":"observation","step":4,"exit_code":0,"stdout":"12 passed"}
{"type":"verifier.result","passed":true,"score":1.0}
{"type":"reward","value":0.96,"components":{"success":1.0,"step_penalty":-0.04}}
{"type":"trial.end","status":"succeeded"}
```

这个格式可以同时服务：

1. Debug UI。
2. 离线分析。
3. SFT 数据构造。
4. RL transition 构造。
5. 成本统计。

---

## 15. Agentic RL 中的训练视角

### 15.1 用 RL 语言描述 Agent

在 RL 里通常有：

```text
state -> action -> reward -> next state
```

在 Agent 任务中更像：

```text
observation -> LLM decision -> tool action -> environment result -> next observation
```

对应关系：

| RL 概念 | Agent 场景 |
|---|---|
| State | 环境真实状态：文件系统、网页、数据库、进程等 |
| Observation | agent 可见上下文：命令输出、文件片段、截图等 |
| Action | shell 命令、编辑文件、点击网页、调用工具 |
| Transition | 环境执行 action 后状态变化 |
| Reward | verifier / judge / reward function 输出 |
| Policy | LLM + agent scaffold 决策策略 |
| Episode | 一次完整任务执行 |

### 15.2 为什么 Agentic RL 比普通 RL 难

1. action space 很大：shell 命令几乎无限。
2. observation 很长：代码仓库、日志、网页、截图都很大。
3. reward 稀疏：通常只有最后知道成功失败。
4. episode 很长：几十到几百步。
5. 环境昂贵：每次 rollout 要模型 token + sandbox 资源。
6. credit assignment 难：最终失败可能由第 3 步的错误导致，但第 80 步才暴露。
7. 安全风险高：agent 可以执行危险命令。

### 15.3 Infra 的价值

Agentic RL Infra 的核心价值不是“训练算法本身”，而是给训练算法提供稳定、可复现、高质量的数据与反馈闭环：

```text
大量任务 -> 大量 sandbox -> 大量 rollout -> verifier/reward -> trajectory dataset -> trainer
```

这也是你底层 infra 最有价值的地方。

---

## 16. 推荐你自己的 v0.1 平台目标

不要一开始做完整 RL。建议先做 eval + trajectory capture。

### 16.1 v0.1：统一运行一个 agent + 一个 task

目标：

```text
给定 task.yaml + agent.yaml，创建 sandbox，运行 agent，保存 logs，运行 verifier，输出 reward。
```

CLI：

```bash
agenticx run \
  --task tasks/fix-parser-bug/task.yaml \
  --agent agents/codex-cli.yaml \
  --out runs/run-001
```

输出目录：

```text
runs/run-001/
  trial.json
  trajectory.jsonl
  agent.stdout.log
  agent.stderr.log
  verifier.log
  reward.json
  artifacts/
    final.patch
    workspace.diff
```

### 16.2 v0.2：支持 batch rollout

```bash
agenticx eval \
  --dataset swebench-lite \
  --split dev \
  --agent claude-code \
  --parallel 20
```

### 16.3 v0.3：支持多 agent adapter

```text
AgentHarness
  ├── ClaudeCodeHarness
  ├── CodexCliHarness
  ├── GeminiCliHarness
  ├── MiniSweAgentHarness
  └── OpenHandsHarness
```

### 16.4 v0.4：支持 trajectory store + report

输出：

- success rate
- pass@k
- average cost
- average steps
- timeout rate
- per-task failure reason
- trajectory browser

### 16.5 v0.5：接入 RL / SFT 数据导出

导出格式：

```text
sft.jsonl
preference_pairs.jsonl
rl_transitions.parquet
reward_dataset.jsonl
```

---

## 17. 设计时最重要的工程边界

### 17.1 Task 和 Agent 解耦

Task 不应该知道 agent 是 Claude Code 还是 Codex CLI。

```text
Task = what to do
Agent = who does it
Harness = how to connect them
```

### 17.2 Agent 和 Sandbox 解耦

Agent 不应该直接依赖本地 Docker。

```text
SandboxRuntime interface:
  Create
  Exec
  ReadFile
  WriteFile
  Snapshot
  Destroy
```

底层可以是：

- local Docker
- Kubernetes Pod
- gVisor
- Kata
- VM
- Daytona
- OpenSandbox
- Agent Sandbox CRD

### 17.3 Verifier 和 Reward 解耦

Verifier 只负责事实判断；Reward 负责训练信号。

```text
VerifierResult != Reward
```

### 17.4 Trace 和 Trajectory 解耦

Trace 可以很细、很大、很工程化；Trajectory 要更规范、更适合训练。

```text
Trace: debug everything
Trajectory: trainable behavior sequence
```

### 17.5 Task Package 和 Runtime 解耦

Task package 不要绑定特定运行后端。

```text
task.yaml describes environment requirements
runtime decides how to materialize it
```

---

## 18. 常见坑

### 18.1 Verifier 泄漏

如果 agent 能看到隐藏测试或 verifier 细节，可能会针对测试写 hack。

解决：

- tests 在 agent 完成后再注入。
- hidden tests 不放进 workspace。
- verifier 在隔离环境中运行。

### 18.2 Agent 修改测试

coding task 中 agent 可能修改 tests 让它通过。

解决：

- verifier 使用外部测试副本。
- 运行前重置 tests。
- 对 tests 目录做只读或最终校验。

### 18.3 环境不稳定

依赖下载失败、网络波动、包版本漂移，会导致 benchmark flaky。

解决：

- 固定镜像 digest。
- 固定依赖版本。
- 使用本地缓存。
- 记录环境 hash。

### 18.4 Reward hacking

agent 找到奖励漏洞，而不是完成真实任务。

解决：

- reward 尽量基于不可篡改的 verifier。
- 对危险动作加约束。
- 做人工抽检。
- 多维指标不要过早加入训练主 reward。

### 18.5 Trace 太大

浏览器截图、命令日志、LLM token、workspace diff 都可能很大。

解决：

- metadata 入 DB。
- 大对象入 object store。
- trajectory 做压缩和采样。
- 对敏感信息做脱敏。

### 18.6 成本失控

Agent rollout 很贵。

解决：

- max turns。
- max tokens。
- command timeout。
- sandbox timeout。
- budget per trial。
- early stop。

---

## 19. 一句话理解各层项目

| 项目类型 | 代表 | 你可以怎么理解 |
|---|---|---|
| Benchmark | SWE-bench、Terminal-Bench、WebArena、OSWorld、GAIA | 标准任务集 + 评分方式 |
| Agent Scaffold | mini-SWE-agent、OpenHands、Claude Code、Codex CLI、Gemini CLI | 解决任务的 agent 实现或产品 |
| Eval Harness | Harbor、Terminal-Bench harness、SWE-bench harness | 批量运行 agent 并评分的系统 |
| Sandbox Runtime | Daytona、OpenSandbox、Kubernetes Agent Sandbox、Docker/K8s/VM | 隔离执行环境 |
| RL / Rollout Protocol | Eval Protocol、Agent Lightning | 把 agent 执行过程变成 RL 可用数据与训练接口 |
| Observability | OTel、Langfuse、custom trace store | 记录 LLM/tool/sandbox 执行链路 |

---

## 20. 你的最终平台可以长成什么样

```mermaid
flowchart LR
    subgraph Inputs
        D[Datasets]
        T[Task Packages]
        A[Agent Specs]
        M[Model Providers]
    end

    subgraph ControlPlane[Agentic RL Infra Control Plane]
        R[Run Scheduler]
        Q[Job Queue]
        C[Controllers]
        P[Policy / Budget]
    end

    subgraph Runtime[Runtime Layer]
        S[Sandbox Runtime]
        H[Agent Harness]
        V[Verifier Runner]
        L[Trace Collector]
    end

    subgraph Storage[Storage]
        DB[(Metadata DB)]
        OBJ[(Artifact Store)]
        TS[(Trajectory Store)]
        MT[(Metrics)]
    end

    subgraph Training[Training / Analysis]
        SFT[SFT Export]
        RM[Reward Modeling]
        RL[RL Trainer]
        UI[Trajectory Debug UI]
    end

    D --> R
    T --> R
    A --> R
    M --> H
    R --> Q
    Q --> C
    C --> S
    C --> H
    H --> L
    S --> V
    V --> L
    L --> DB
    L --> OBJ
    L --> TS
    L --> MT
    TS --> SFT
    TS --> RM
    TS --> RL
    DB --> UI
    OBJ --> UI
```

这个平台的核心能力可以描述为：

> 面向 Agentic RL 的可复现任务执行与数据采集平台：用统一 Task/Agent/Sandbox/Verifier 抽象批量运行 agent，记录可训练 trajectory，计算 reward，并沉淀为 eval report、SFT 数据、RL rollout 数据和 reward modeling 数据。

---

## 21. 推荐下一步学习顺序

你已经有 Kubernetes / Linux / runtime 背景，所以建议按下面顺序继续深入：

1. **Benchmark Task Format**  
   深入学习 SWE-bench、Terminal-Bench 的 task packaging、harness、verifier 设计。

2. **Trajectory Schema**  
   设计自己的 JSONL / Parquet 格式，区分 trace event、agent turn、tool call、reward event。

3. **Sandbox Runtime Interface**  
   抽象 Create/Exec/File/Snapshot/Destroy，先用 Docker 实现，再适配 Kubernetes / OpenSandbox / Daytona。

4. **Agent Harness Adapter**  
   为 Claude Code / Codex CLI / mini-SWE-agent 设计统一 adapter。

5. **Verifier & Reward Design**  
   先做 deterministic verifier，再考虑 LLM judge 和 reward shaping。

6. **Batch Rollout Scheduler**  
   做并发、重试、超时、资源配额、成本统计。

7. **RL 数据导出**  
   从成功/失败 trajectory 导出 SFT、preference、transition 数据。

---

## 22. 参考资料

以下资料用于校准概念和项目事实。后续如果你要真正实现平台，建议优先阅读官方文档、论文和仓库，而不是二手博客。

| 主题 | 资料 |
|---|---|
| SWE-bench | https://www.swebench.com/SWE-bench/ |
| SWE-bench GitHub | https://github.com/swe-bench/SWE-bench |
| SWE-bench paper | https://arxiv.org/pdf/2310.06770 |
| Terminal-Bench docs | https://www.tbench.ai/docs |
| Terminal-Bench task overview | https://www.tbench.ai/docs/task-overview |
| Terminal-Bench paper | https://arxiv.org/html/2601.11868v1 |
| Harbor | https://github.com/harbor-framework/harbor |
| Harbor docs | https://harbor-framework-harbor.mintlify.app/introduction |
| WebArena paper | https://arxiv.org/abs/2307.13854 |
| WebArena project | https://webarena.dev/ |
| OSWorld | https://os-world.github.io/ |
| OSWorld paper | https://arxiv.org/abs/2404.07972 |
| GAIA paper | https://arxiv.org/abs/2311.12983 |
| GAIA Meta Research | https://ai.meta.com/research/publications/gaia-a-benchmark-for-general-ai-assistants/ |
| Eval Protocol spec | https://evalprotocol.io/specification |
| Eval Protocol GitHub | https://github.com/eval-protocol |
| Agent Lightning paper | https://arxiv.org/abs/2508.03680 |
| Agent Lightning docs | https://microsoft.github.io/agent-lightning/latest/ |
| OpenHands | https://github.com/OpenHands/OpenHands |
| mini-SWE-agent | https://github.com/SWE-agent/mini-swe-agent |
| Claude Code docs | https://code.claude.com/docs/en/overview |
| Codex CLI docs | https://developers.openai.com/codex/cli |
| Daytona docs | https://www.daytona.io/docs/en/ |
| OpenSandbox architecture | https://github.com/alibaba/OpenSandbox/blob/main/docs/architecture.md |
| Kubernetes Agent Sandbox | https://agent-sandbox.sigs.k8s.io/ |
| Kubernetes Agent Sandbox blog | https://kubernetes.io/blog/2026/03/20/running-agents-on-kubernetes-with-agent-sandbox/ |

---

## 23. 最后再压缩成一张心智图

```text
Agent Benchmark
  = Dataset + Task + Environment + Evaluator

Agentic Eval
  = Agent + Sandbox + Task + Rollout + Verifier + Metrics

Agentic RL Infra
  = Agentic Eval
  + Trajectory Store
  + Reward Function
  + Batch Rollout
  + Training Data Export
  + RL Trainer Interface

你要设计的核心对象：
  Dataset / Split / Task / Instance
  Agent / AgentHarness
  Environment / SandboxRuntime
  Run / Job / Trial / Episode / Rollout
  Step / Action / Observation
  Trace / Trajectory / Artifact
  Verifier / Judge / RewardFunction / Reward
```

最关键的工程原则：

```text
Task 和 Agent 解耦
Agent 和 Sandbox 解耦
Verifier 和 Reward 解耦
Trace 和 Trajectory 解耦
Task Package 和 Runtime 解耦
```

只要这几个边界清晰，你后续就可以逐步扩展：先跑 benchmark，再做 trajectory capture，再做 batch rollout，最后再接 SFT / RM / RL。
