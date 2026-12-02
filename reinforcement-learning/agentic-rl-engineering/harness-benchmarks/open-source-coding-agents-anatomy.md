# Open Source Coding Agents Anatomy：面向 Agentic RL Infra 的工程拆解

> 适合背景：后端 / Kubernetes / Linux / Go / 容器 / CNI / runtime / controller / sandbox / 云基础设施。  
> 目标：理解 OpenHands、SWE-agent、mini-SWE-agent、Claude Code、Codex CLI、Gemini CLI 这类 Coding Agent 的共同架构，并抽象出可落地的 Agentic RL Infra 平台模型。

---

## 0. 一句话总览

Coding Agent 本质上是一个“带工具调用能力的自动化开发者进程”。

它拿到一个任务，例如 GitHub Issue、SWE-bench instance、Terminal-Bench task 或自定义需求，然后反复执行：

```text
读任务 -> 思考/规划 -> 调用工具 -> 观察结果 -> 更新上下文 -> 继续行动 -> 产出 patch -> verifier 评估
```

如果类比 Kubernetes：

| Coding Agent 世界 | Kubernetes / Infra 类比 |
|---|---|
| Task / Instance | Job spec / TestCase |
| Agent Run | Job / Pod 一次执行 |
| Sandbox | Pod sandbox / container runtime environment |
| Tool Call | kubelet 调 CRI / container 内 exec / CI step |
| Observation | container stdout/stderr/status / event |
| Trajectory | controller reconcile history + logs + events |
| Reward / Verifier | CI test result / admission check / conformance test |
| Eval Harness | Job controller + test runner + result collector |
| Agent Harness | 负责驱动模型和工具循环的 controller |

从 Agentic RL Infra 视角看，你真正要建设的不是“某一个 Agent”，而是一套可以运行不同 Agent 的 **统一运行、采集、评估、对比、复现平台**。

---

## 1. OpenHands 是什么？它和 OpenDevin、Software Agent SDK、Agent Canvas 的关系

### 1.1 OpenHands 的定位

OpenHands 是一个面向软件工程任务的 Coding Agent 系统。它的目标不是只做聊天，而是让 AI Agent 在一个可控工作区中：

- 读代码；
- 修改文件；
- 运行 shell 命令；
- 启动服务；
- 浏览上下文；
- 执行测试；
- 最终完成软件工程任务。

可以把 OpenHands 理解成：

```text
OpenHands = Coding Agent UI / Backend / Runtime / Tools / Workspace / Agent Loop 的完整产品化系统
```

它比 mini-SWE-agent 更“平台化”，比 Claude Code / Codex CLI / Gemini CLI 更“开源可研究”。

### 1.2 OpenHands 与 OpenDevin

OpenHands 的前身是 OpenDevin。OpenDevin 早期更像一个“开源 Devin 替代品”的实验项目；后来项目演进为 OpenHands，定位更清晰：

```text
OpenDevin 早期项目名 / 起点
        ↓
OpenHands 当前项目与生态名称
```

你在学习时可以把 OpenDevin 看作历史名称，把 OpenHands 看作当前生态主体。

### 1.3 OpenHands Software Agent SDK

OpenHands Software Agent SDK 是 OpenHands 生态中更底层、更可组合的 Agent 开发 SDK。官方文档描述它是用于构建处理代码任务的 Python 和 REST API，内置 Bash、文件编辑、浏览器、MCP 等工具，并提供 REST-based Agent Server，可在 Docker / Kubernetes 等环境中运行 Agent。

从你的 Infra 视角看：

```text
OpenHands 产品 / Cloud / CLI
        ↓ 使用
Software Agent SDK
        ↓ 提供
Agent API + Tool API + Workspace API + Agent Server
```

也就是说：

- OpenHands 是更完整的应用；
- Software Agent SDK 是可复用的 Agent 工程内核；
- 你自己的平台可以把它当成一个 Agent Adapter 的底层实现之一。

### 1.4 Agent Canvas

Agent Canvas 通常可以理解为 OpenHands 这类系统中的交互界面 / 工作台：

- 展示 Agent 当前做了什么；
- 展示命令、文件 diff、浏览器、日志；
- 支持用户介入、批准、暂停、继续；
- 类似一个“人类可观察的 Agent 控制台”。

类比 Kubernetes Dashboard / Argo Workflows UI / CI Pipeline UI：

```text
Agent Canvas 不是 Agent Loop 本身，而是 Agent Loop 的可视化与人机协作界面。
```

在你自己的 Agentic RL Infra 中，Canvas 可以先不做复杂 UI，但底层数据模型必须支持：

- event timeline；
- tool call detail；
- stdout/stderr；
- file diff；
- reward result；
- replay。

---

## 2. SWE-agent 和 mini-SWE-agent 是什么？它们和 OpenHands 的区别

### 2.1 SWE-agent

SWE-agent 是面向软件工程任务的开源 Coding Agent，典型目标是：

```text
输入 GitHub issue / problem statement
        ↓
Agent 在 repo 中修改代码
        ↓
生成 patch
        ↓
用 SWE-bench 等 verifier 评估 patch 是否修复问题
```

官方架构中，SWE-agent 有几个关键部分：

- `sweagent` CLI 作为入口；
- `SWEEnv` 管理环境；
- SWE-ReX 负责本地 Docker 或远程环境中的执行；
- container 内启动 shell session；
- Agent 根据 history prompt 调模型；
- HistoryProcessor 压缩历史；
- Action Parser 从模型输出中解析命令；
- 命令通过 shell session 执行，返回 observation。

可以类比为：

```text
SWE-agent = 一个专门为 SWE 任务设计的 Agent Harness + Shell Runtime + Patch 生成器
```

### 2.2 mini-SWE-agent

mini-SWE-agent 是 SWE-agent 团队后来推出的极简 Coding Agent。它的特点是：

- 代码量极少；
- 核心机制清晰；
- 主要依赖模型本身能力，而不是复杂 scaffold；
- 适合学习 Agent Loop 的最小闭环；
- 适合做 baseline / adapter / research harness。

你可以把它理解成：

```text
mini-SWE-agent = 最小可运行 Coding Agent 内核
```

它尤其适合你做 Agentic RL Infra 初期实验，因为它的系统复杂度低，方便你观察每一步：

```text
prompt -> model response -> parse action -> bash exec -> observation -> next turn
```

### 2.3 OpenHands vs SWE-agent vs mini-SWE-agent

| 维度 | OpenHands | SWE-agent | mini-SWE-agent |
|---|---|---|---|
| 定位 | 完整 Coding Agent 平台 / 产品 | SWE 任务研究框架 | 极简 SWE Agent baseline |
| UI | 有较强 UI / Canvas 倾向 | 主要 CLI / Research | CLI / 极简 |
| Runtime | Docker / Process / Remote sandbox | SWE-ReX + Docker/remote | 更轻量，通常命令行 / shell 为主 |
| 工具系统 | Bash、编辑器、浏览器、MCP、workspace | Shell + ACI/custom tools | 主要 shell loop |
| 配置复杂度 | 中高 | 中 | 低 |
| 适合你复用 | 复杂 Agent / UI / SDK / sandbox 思路 | SWE-bench pipeline / action parser / history | baseline / 最小 Agent adapter |
| 适合做 Infra 底座吗 | 可参考，不建议完全绑定 | 可参考，不建议完全绑定 | 非常适合第一版集成 |

核心判断：

```text
OpenHands 更像完整平台；
SWE-agent 更像 SWE Benchmark Agent Harness；
mini-SWE-agent 更像最小 Agent Loop 教材和 baseline。
```

---

## 3. Claude Code / Codex CLI / Gemini CLI 这类商业或半商业 Coding Agent 的定位

Claude Code、Codex CLI、Gemini CLI 都是“终端中的 Coding Agent”。

它们一般具备：

- 读取当前 repo；
- 修改文件；
- 执行命令；
- 调用模型；
- 管理上下文；
- 支持工具确认；
- 可能支持 MCP；
- 可能支持 hooks / plugins / rules；
- 最终产出代码变更。

从平台集成视角看，不要试图深入侵入它们内部，而应该把它们看作黑盒 Agent Process：

```text
你的平台
  -> 创建 sandbox
  -> checkout repo
  -> 注入 task prompt / env / credential
  -> 启动 claude / codex / gemini CLI
  -> 捕获 stdout/stderr / file diff / shell history / API tunnel trace
  -> 运行 verifier
  -> 记录 trajectory / reward
```

也就是说：

```text
开源 Agent 可以白盒集成；
商业 CLI Agent 优先黑盒进程集成。
```

---

## 4. Coding Agent 的共同架构

### 4.1 总体架构图

```mermaid
flowchart TD
    A[Task / Instance] --> B[Agent Adapter]
    B --> C[Agent Loop]
    C --> D[Model Client]
    C --> E[Tool Registry]
    E --> F[Shell Tool]
    E --> G[File Editor]
    E --> H[Browser Tool]
    E --> I[Search / Repo Tool]
    C --> J[Action Parser]
    F --> K[Sandbox Runtime]
    G --> K
    H --> K
    K --> L[Observation]
    L --> C
    C --> M[Trajectory Recorder]
    K --> N[Workspace Diff]
    N --> O[Verifier]
    O --> P[Reward]
```

### 4.2 Agent Loop

Agent Loop 是 Coding Agent 的核心控制循环。

伪代码：

```go
for step := 0; step < maxSteps; step++ {
    prompt := BuildPrompt(task, history, workspaceState)
    modelOutput := model.Generate(ctx, prompt)

    action, err := parser.Parse(modelOutput)
    if err != nil {
        history.Add(ParseErrorObservation(err))
        continue
    }

    obs := tools.Execute(ctx, action)
    history.Add(modelOutput, action, obs)

    recorder.Record(step, modelOutput, action, obs)

    if action.IsFinish() {
        break
    }
}

patch := sandbox.Diff()
reward := verifier.Verify(patch)
```

类比 Kubernetes controller：

```text
Agent Loop 类似 reconcile loop。

每一轮：
- 读当前状态：history + repo + observation；
- 计算期望动作：model output；
- 执行动作：tool call；
- 观察实际状态：observation；
- 继续 reconcile，直到任务完成或失败。
```

### 4.3 Model Client

Model Client 负责屏蔽不同模型提供商：

- OpenAI；
- Anthropic；
- Gemini；
- DeepSeek；
- Kimi；
- local model；
- LiteLLM proxy；
- 企业内部 LLM Gateway。

你自己的平台不要让 Agent 直接散落调用各家模型 API，而应该统一走：

```text
Model Gateway / LLM Tunnel / Model Client Abstraction
```

这样你才能采集：

- request；
- response；
- streaming chunk；
- token usage；
- latency；
- cost；
- tool call；
- safety event；
- retry。

### 4.4 Tool Registry

Tool Registry 是 Agent 可调用工具的注册中心。

常见工具：

| Tool | 作用 |
|---|---|
| Shell Tool | 执行 bash / zsh / sh 命令 |
| File Read | 读取文件 |
| File Edit | 修改文件，最好支持 patch-based edit |
| Search Tool | ripgrep / AST / symbol search |
| Browser Tool | 打开网页、文档、issue |
| Git Tool | diff / status / commit / apply patch |
| Test Tool | 运行测试并结构化解析结果 |
| MCP Tool | 接入外部工具生态 |

类比 Kubernetes：

```text
Tool Registry 类似 CRI / CSI / CNI plugin registry。
Agent 不应该直接知道底层所有实现，只需要知道 tool schema 和 observation schema。
```

### 4.5 Action Parser

Action Parser 负责把模型输出解析成可执行动作。

模型输出可能是：

```text
Run: pytest tests/test_x.py
```

也可能是：

```json
{"tool": "shell", "args": {"cmd": "pytest tests/test_x.py"}}
```

Action Parser 的职责：

- 提取工具名；
- 校验参数；
- 防止非法命令；
- 处理解析失败；
- 生成结构化 `Action`。

从 RL 数据角度，Action Parser 很关键，因为你最终要记录的是：

```text
state -> action -> observation -> reward
```

如果 action 只是非结构化文本，后续训练和分析会困难很多。

### 4.6 Observation

Observation 是工具执行后的反馈。

典型字段：

```yaml
observation:
  tool: shell
  exit_code: 1
  stdout: "..."
  stderr: "..."
  duration_ms: 1320
  truncated: false
  artifacts:
    - path: test-results.xml
```

Observation 相当于：

- container log；
- kube event；
- CI step output；
- controller reconcile result。

### 4.7 Planner / Memory / History Processor

复杂 Agent 通常会有：

- Planner：把大任务拆成子任务；
- Memory：保存长期偏好、repo knowledge、历史经验；
- History Processor：压缩上下文，避免 token 爆炸；
- Reflection：失败后总结并重试；
- Critic：评估当前 patch 是否合理。

从第一版平台角度，这些可以先不自己做复杂，但数据结构要预留。

---

## 5. Coding Agent 如何和 Sandbox Runtime 交互

### 5.1 Sandbox 的本质

Sandbox 是 Agent 执行动作的隔离环境。

它需要提供：

- workspace filesystem；
- shell session；
- process isolation；
- network policy；
- resource limit；
- env / secret injection；
- artifact collection；
- diff collection；
- cleanup。

类比：

```text
Sandbox ≈ Kubernetes Pod + container filesystem + exec API + volume + resource limit
```

### 5.2 Docker 模式

最常见模式：

```text
Agent Harness
  -> docker create/run
  -> mount workspace
  -> docker exec bash
  -> collect stdout/stderr
  -> git diff
  -> docker rm
```

优点：

- 简单；
- 本地可复现；
- 和 SWE-bench / Terminal-Bench 很契合。

缺点：

- 多租户隔离一般；
- 大规模调度弱；
- 网络与安全策略需要额外控制。

### 5.3 Kubernetes 模式

你的背景非常适合这个模式：

```text
Run CRD / Job
  -> Controller 创建 Pod
  -> InitContainer checkout repo / restore dataset
  -> MainContainer 运行 Agent
  -> Sidecar 采集日志 / trajectory / diff
  -> Verifier Job 运行测试
  -> Status 写回 Run / Trial
```

类比架构：

```mermaid
flowchart TD
    A[Run CRD] --> B[Run Controller]
    B --> C[Agent Pod]
    C --> D[Agent Container]
    C --> E[Recorder Sidecar]
    C --> F[Workspace Volume]
    D --> F
    E --> G[Trajectory Store]
    B --> H[Verifier Job]
    H --> I[Reward Result]
    I --> A
```

### 5.4 Ephemeral Workspace

每个 Trial 应该有独立 workspace：

```text
/workspace/{run_id}/{trial_id}/repo
```

生命周期：

```text
Prepare -> Run Agent -> Freeze -> Diff -> Verify -> Archive -> Cleanup
```

这和 CI pipeline 的 workspace 很像，但 Agent 场景更强调：

- 过程轨迹保存；
- 中间文件保存；
- 失败现场可复现；
- 多 trial 对比。

### 5.5 Shell Session

很多 Coding Agent 不是每次命令都新开 shell，而是维护一个 session：

```text
cd repo
source venv/bin/activate
export ENV=xxx
pytest ...
```

如果每次命令都是独立 `docker exec`，上下文可能丢失。平台设计时建议抽象：

```go
type ShellSession interface {
    Exec(ctx context.Context, cmd string, opts ExecOptions) (*ExecResult, error)
    Close(ctx context.Context) error
}
```

底层可以是：

- Docker exec；
- Kubernetes exec；
- PTY session；
- tmux session；
- SSH session；
- SWE-ReX-like server。

### 5.6 Filesystem Diff

最终评价一般依赖 patch：

```bash
git diff > patch.diff
```

建议平台统一采集：

- `git status --short`；
- `git diff`；
- changed files list；
- binary artifact；
- test result；
- final answer。

---

## 6. Trajectory / Rollout / Trace 如何采集

### 6.1 三个概念的区别

| 概念 | 含义 | 类比 |
|---|---|---|
| Trace | 一次运行的技术链路日志 | OpenTelemetry trace / request trace |
| Trajectory | Agent 决策轨迹：state-action-observation | RL trajectory / controller reconcile history |
| Rollout | 对一个 task 的一次完整尝试 | 一次 Job run / CI pipeline run |

### 6.2 推荐事件模型

```yaml
trajectory_event:
  run_id: run-001
  trial_id: trial-001
  step: 12
  type: tool_call
  timestamp: "2026-05-19T10:00:00Z"
  actor: agent
  payload:
    tool: shell
    command: pytest tests/test_api.py
```

事件类型：

```text
run_started
sandbox_created
model_request
model_response
thought
action_parsed
tool_call_started
tool_call_finished
observation
file_changed
diff_collected
verifier_started
verifier_finished
reward_computed
run_finished
```

### 6.3 LLM Tunnel / Gateway 采集

如果你通过 LLM Tunnel 代理模型流量，可以采集：

- prompt；
- system prompt；
- model response；
- streaming chunk；
- tool call；
- token；
- latency；
- cost；
- retry；
- error。

这非常适合 Agentic RL，因为你能得到真实的：

```text
state -> model distribution-ish output -> action -> observation -> final reward
```

### 6.4 对接 SWE-bench

SWE-bench 的核心是：

```text
给定真实 GitHub issue + repo version
Agent 生成 patch
Evaluation Harness 在 Docker 环境中应用 patch 并跑测试
判断 pass / fail
```

平台对接方式：

```text
SWE-bench Instance
  -> 创建 Sandbox
  -> checkout repo at base commit
  -> 输入 problem statement
  -> Agent 运行
  -> 收集 patch
  -> 调 SWE-bench harness verify
  -> reward = resolved ? 1 : 0
```

### 6.5 对接 Terminal-Bench

Terminal-Bench 更关注终端环境中的真实任务，例如配置系统、修复环境、运行脚本、完成数据处理等。

对接方式：

```text
Terminal-Bench Task
  -> 创建 task container / sandbox
  -> Agent 通过 shell 完成任务
  -> verifier 脚本检查环境状态 / 文件 / 输出
  -> reward = verifier result
```

它和 SWE-bench 的区别：

| 维度 | SWE-bench | Terminal-Bench |
|---|---|---|
| 输入 | GitHub issue + repo | 终端任务说明 + 环境 |
| 输出 | patch | 环境状态 / 文件 / 命令结果 |
| Verifier | apply patch + tests | custom checks / scripts |
| Agent 重点 | 代码修改 | 终端操作、系统理解、调试 |

---

## 7. 从 Agentic RL Infra 角度：复用什么，自己设计什么

### 7.1 建议复用

| 部分 | 建议 |
|---|---|
| Agent 实现 | 复用 OpenHands / mini-SWE-agent / SWE-agent / CLI Agents |
| Benchmark Dataset | 复用 SWE-bench / Terminal-Bench / Harbor |
| Verifier 逻辑 | 优先复用官方 harness |
| Sandbox 镜像 | 复用官方镜像，再逐步标准化 |
| Agent 工具协议 | 参考 OpenHands / SWE-agent / MCP |
| 单机实验 | 优先 Docker |

### 7.2 建议自己设计

| 部分 | 原因 |
|---|---|
| Run / Trial / Trajectory 数据模型 | 这是你的平台核心资产 |
| Agent Adapter 接口 | 需要统一接入不同 Agent |
| Sandbox 抽象 | 你需要支持 Docker、K8s、远程 sandbox、未来 Daytona/OpenSandbox |
| LLM Gateway / Tunnel | 用于采集、限流、审计、成本统计、RL 数据 |
| Reward Store | 训练和评估依赖统一 reward schema |
| Artifact Store | patch、日志、trace、workspace snapshot 都要保存 |
| Scheduler | 大规模并发 trial、资源隔离、重试 |
| Replay / Debug | RL Infra 必须可复现 |

关键原则：

```text
不要自己从 0 写所有 Agent。
应该自己写“能运行所有 Agent 的 Infra”。
```

---

## 8. Go 后端平台核心抽象

### 8.1 核心对象关系

```mermaid
classDiagram
    class AgentAdapter {
      +Prepare(ctx, run)
      +Start(ctx, sandbox, task)
      +Stop(ctx)
      +CollectResult(ctx)
    }

    class Sandbox {
      +Create(ctx)
      +Exec(ctx, cmd)
      +Upload(ctx, files)
      +Download(ctx, path)
      +Diff(ctx)
      +Destroy(ctx)
    }

    class Run {
      +ID
      +Benchmark
      +Agent
      +Status
    }

    class Trial {
      +ID
      +RunID
      +InstanceID
      +Seed
      +Status
    }

    class ToolCall {
      +ID
      +TrialID
      +Step
      +Tool
      +Input
      +Output
    }

    class Observation {
      +ExitCode
      +Stdout
      +Stderr
      +Artifacts
    }

    class Trajectory {
      +TrialID
      +Events
    }

    class Reward {
      +TrialID
      +Score
      +Passed
      +Details
    }

    Run "1" --> "many" Trial
    Trial "1" --> "1" Sandbox
    Trial "1" --> "many" ToolCall
    ToolCall "1" --> "1" Observation
    Trial "1" --> "1" Trajectory
    Trial "1" --> "1" Reward
```

### 8.2 Go 风格接口

```go
type AgentAdapter interface {
    Name() string
    Prepare(ctx context.Context, sandbox Sandbox, task TaskSpec) error
    Start(ctx context.Context, sandbox Sandbox, task TaskSpec, rec Recorder) (*AgentResult, error)
    Stop(ctx context.Context) error
}

type Sandbox interface {
    ID() string
    Create(ctx context.Context, spec SandboxSpec) error
    Exec(ctx context.Context, req ExecRequest) (*ExecResult, error)
    Upload(ctx context.Context, req UploadRequest) error
    Download(ctx context.Context, req DownloadRequest) (*Artifact, error)
    Diff(ctx context.Context, req DiffRequest) (*WorkspaceDiff, error)
    Destroy(ctx context.Context) error
}

type Verifier interface {
    Name() string
    Verify(ctx context.Context, sandbox Sandbox, task TaskSpec, diff WorkspaceDiff) (*Reward, error)
}

type Recorder interface {
    Record(ctx context.Context, event TrajectoryEvent) error
}
```

### 8.3 Agent Adapter 示例

#### mini-SWE-agent adapter

```go
type MiniSWEAgentAdapter struct {
    Image string
    Cmd   []string
}

func (a *MiniSWEAgentAdapter) Start(
    ctx context.Context,
    sandbox Sandbox,
    task TaskSpec,
    rec Recorder,
) (*AgentResult, error) {
    rec.Record(ctx, Event("agent_started", map[string]any{
        "agent": "mini-swe-agent",
    }))

    result, err := sandbox.Exec(ctx, ExecRequest{
        Command: []string{
            "mini-swe-agent",
            "--problem-statement", task.ProblemStatementPath,
            "--repo", "/workspace/repo",
        },
        Stream: true,
    })
    if err != nil {
        return nil, err
    }

    diff, err := sandbox.Diff(ctx, DiffRequest{Path: "/workspace/repo"})
    if err != nil {
        return nil, err
    }

    return &AgentResult{
        ExitCode: result.ExitCode,
        Diff:     diff,
    }, nil
}
```

#### Claude Code / Codex CLI / Gemini CLI adapter

```go
type CLIAdapter struct {
    Name      string
    Binary    string
    Args      []string
    PromptTpl string
}

func (a *CLIAdapter) Start(
    ctx context.Context,
    sandbox Sandbox,
    task TaskSpec,
    rec Recorder,
) (*AgentResult, error) {
    prompt := Render(a.PromptTpl, task)

    // Write prompt into sandbox.
    if err := sandbox.Upload(ctx, UploadRequest{
        Path:    "/workspace/task.md",
        Content: []byte(prompt),
    }); err != nil {
        return nil, err
    }

    cmd := append([]string{a.Binary}, a.Args...)

    execResult, err := sandbox.Exec(ctx, ExecRequest{
        Command: cmd,
        Env: map[string]string{
            "AGENT_TASK_FILE": "/workspace/task.md",
        },
        Workdir: "/workspace/repo",
        Stream:  true,
    })
    if err != nil {
        return nil, err
    }

    diff, err := sandbox.Diff(ctx, DiffRequest{Path: "/workspace/repo"})
    if err != nil {
        return nil, err
    }

    return &AgentResult{
        ExitCode: execResult.ExitCode,
        Diff:     diff,
    }, nil
}
```

---

## 9. 推荐目录结构

```text
agenticx/
├── cmd/
│   ├── agenticx/                 # CLI：提交 run、查看结果、下载 trajectory
│   └── agenticx-controller/      # K8s controller / worker
├── api/
│   └── v1alpha1/                 # CRD / API types
├── internal/
│   ├── adapters/
│   │   ├── openhands/
│   │   ├── sweagent/
│   │   ├── miniswe/
│   │   ├── claude/
│   │   ├── codex/
│   │   └── gemini/
│   ├── sandbox/
│   │   ├── docker/
│   │   ├── kubernetes/
│   │   ├── remote/
│   │   └── fake/
│   ├── benchmark/
│   │   ├── swebench/
│   │   ├── terminalbench/
│   │   └── custom/
│   ├── verifier/
│   │   ├── swebench/
│   │   ├── terminalbench/
│   │   └── script/
│   ├── trajectory/
│   │   ├── recorder.go
│   │   ├── schema.go
│   │   └── store.go
│   ├── reward/
│   │   ├── schema.go
│   │   └── store.go
│   ├── llmproxy/
│   │   ├── tunnel.go
│   │   ├── recorder.go
│   │   └── cost.go
│   └── scheduler/
│       ├── run_controller.go
│       └── trial_worker.go
├── configs/
│   ├── agents/
│   ├── benchmarks/
│   └── sandboxes/
├── deployments/
│   ├── docker-compose/
│   └── kubernetes/
├── examples/
│   ├── swebench-mini.yaml
│   ├── terminalbench-codex.yaml
│   └── custom-claude.yaml
├── pkg/
│   ├── types/
│   └── client/
└── docs/
    ├── architecture.md
    ├── adapter.md
    ├── sandbox.md
    └── trajectory.md
```

---

## 10. YAML 配置示例

### 10.1 Run 配置

```yaml
apiVersion: agenticx.io/v1alpha1
kind: Run
metadata:
  name: swebench-miniswe-demo
spec:
  benchmark:
    type: swebench
    dataset: SWE-bench_Verified
    split: test
    instances:
      - django__django-11039

  agent:
    type: mini-swe-agent
    image: ghcr.io/example/mini-swe-agent:latest
    model:
      provider: anthropic
      name: claude-sonnet-4
      baseURL: http://llm-gateway.default.svc.cluster.local

  sandbox:
    provider: kubernetes
    image: ghcr.io/example/swebench-runtime:py311
    resources:
      cpu: "4"
      memory: 8Gi
    networkPolicy: restricted
    workspace:
      type: ephemeral-volume
      size: 20Gi

  rollout:
    trialsPerInstance: 3
    maxSteps: 100
    timeout: 2h

  recorder:
    trajectory: true
    modelIO: true
    shell: true
    fileDiff: true
    artifacts: true

  verifier:
    type: swebench
    mode: docker-harness
```

### 10.2 自定义 Terminal-Bench 风格任务

```yaml
apiVersion: agenticx.io/v1alpha1
kind: Task
metadata:
  name: fix-nginx-config
spec:
  instruction: |
    The nginx server fails to start because of a broken config.
    Fix the configuration and make sure `nginx -t` passes.

  sandbox:
    image: ubuntu:24.04
    setup:
      - apt-get update
      - apt-get install -y nginx
      - cp /fixtures/broken.conf /etc/nginx/nginx.conf

  verifier:
    type: script
    script: |
      nginx -t
      curl -f http://localhost:8080/healthz

  reward:
    pass: 1.0
    fail: 0.0
```

---

## 11. 推荐 MVP 路线

### Phase 1：单机 Docker MVP

目标：跑通一个 instance。

```text
输入 task -> 创建 Docker sandbox -> 运行 mini-SWE-agent -> 收集 diff -> verifier -> reward
```

必须实现：

- DockerSandbox；
- MiniSWEAgentAdapter；
- ScriptVerifier；
- Trajectory JSONL recorder；
- Artifact directory。

### Phase 2：多 Agent Adapter

加入：

- OpenHands adapter；
- SWE-agent adapter；
- Claude Code adapter；
- Codex CLI adapter；
- Gemini CLI adapter。

统一输出：

```text
patch.diff
trajectory.jsonl
model_io.jsonl
shell.jsonl
reward.json
metadata.yaml
```

### Phase 3：Kubernetes Run Controller

抽象：

- Run；
- Trial；
- Sandbox；
- VerifierJob；
- ArtifactStore；
- RewardStore。

### Phase 4：RL 数据集生产

将每次 rollout 变成训练数据：

```text
(task, state_t, action_t, observation_t, final_reward, metadata)
```

支持：

- 成功轨迹；
- 失败轨迹；
- 多 trial 对比；
- best-of-N；
- reward shaping；
- verifier 结果回放。

---

## 12. 最重要的工程判断

### 12.1 不要把平台绑定到某一个 Agent

错误设计：

```text
平台 = OpenHands 二次开发
```

更合理：

```text
平台 = Agent Runtime Orchestrator + Sandbox Manager + Trajectory Collector + Verifier Harness
OpenHands / SWE-agent / Claude Code / Codex CLI / Gemini CLI 都只是 Adapter
```

### 12.2 不要只采 stdout

stdout 不等于 trajectory。

至少要采集：

- model request / response；
- parsed action；
- tool call；
- observation；
- shell command；
- exit code；
- file diff；
- verifier output；
- reward；
- resource usage。

### 12.3 Sandbox 是核心边界

你的平台边界应该是：

```text
Agent 可以自由操作 sandbox；
但不能直接污染宿主机；
所有输入输出都通过平台 API 被记录。
```

这和 Kubernetes 的 Pod sandbox / CRI 思路完全一致。

### 12.4 Verifier 比 Agent 更重要

对于 RL Infra 来说，Agent 只是数据生产者，Verifier / Reward 才决定数据质量。

```text
弱 verifier 会制造错误 reward；
错误 reward 会污染训练数据；
污染训练数据会让 RL 方向跑偏。
```

---

## 13. 总结

你现在可以用下面这句话理解 Open Source Coding Agents Anatomy：

```text
Coding Agent = Agent Loop + Model Client + Tool Registry + Sandbox Runtime + Trajectory Recorder + Verifier。
```

而你要设计的 Agentic RL Infra 应该是：

```text
一个类似 Kubernetes Job / CI Pipeline / Eval Harness 的平台，
能够批量运行不同 Coding Agent，
在隔离 sandbox 中执行真实任务，
完整采集 trajectory / rollout / trace，
并通过 verifier 生成可复现 reward。
```

最推荐的下一步实践：

```text
先用 Go 写一个 DockerSandbox + MiniSWEAgentAdapter + ScriptVerifier 的最小闭环。
然后再扩展到 SWE-bench / Terminal-Bench / Kubernetes controller / 多 Agent adapter。
```

---

## 14. 参考链接

- OpenHands docs: https://docs.openhands.dev/
- OpenHands Software Agent SDK: https://docs.openhands.dev/sdk
- OpenHands sandbox overview: https://docs.openhands.dev/openhands/usage/sandboxes/overview
- OpenHands runtime architecture: https://docs.openhands.dev/openhands/usage/architecture/runtime
- SWE-agent docs: https://swe-agent.com/latest/
- SWE-agent architecture: https://swe-agent.com/latest/background/architecture/
- mini-SWE-agent GitHub: https://github.com/SWE-agent/mini-swe-agent
- SWE-bench: https://www.swebench.com/SWE-bench/
- Terminal-Bench: https://www.tbench.ai/
- Harbor Terminal-Bench tutorial: https://harborframework.com/docs/tutorials/running-terminal-bench
- Claude Code docs: https://code.claude.com/docs/
- OpenAI Codex CLI: https://github.com/openai/codex
- OpenAI Codex cloud: https://developers.openai.com/codex/cloud
- Gemini CLI docs: https://developers.google.com/gemini-code-assist/docs/gemini-cli
