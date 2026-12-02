# Agent Benchmark / Agentic RL Infra 学习笔记：Benchmark Task Anatomy + Eval Harness 实现

> 面向背景：后端 / Kubernetes / Linux / Go / 容器 / CNI / runtime / controller / sandbox / 云基础设施开发者。  
> 学习目标：理解 benchmark task 的工程结构、SWE-bench / Terminal-Bench 的共同抽象、Eval Harness 的职责边界，并设计一个最小可行的 Go 风格 mini benchmark runner。

---

## 0. 本阶段先建立一个总图

你现在要设计的不是“一个 benchmark 脚本”，而是一套类似 Kubernetes Job Controller + CRI Runtime + CI Pipeline + 日志采集平台的 Agentic RL Infra。

可以先用一句话概括：

> **Benchmark Task 是一个可复现的问题实例；Agent Harness 负责让某个 agent 去尝试解决它；Sandbox Runtime 负责提供隔离执行环境；Eval Harness 负责把 task、agent、sandbox、verifier、trajectory、reward 串成一次可审计的 evaluation run。**

整体关系如下：

```mermaid
flowchart LR
    Dataset[Dataset<br/>任务集合] --> Instance[Task Instance<br/>具体题目实例]
    Instance --> EvalHarness[Eval Harness<br/>调度与评估编排]
    EvalHarness --> SandboxRuntime[Sandbox Runtime<br/>创建隔离环境]
    EvalHarness --> AgentHarness[Agent Harness<br/>启动 Claude Code/Codex/OpenHands 等]
    AgentHarness --> Sandbox[Sandbox<br/>容器/VM/K8s Pod]
    Sandbox --> Trajectory[Trajectory / Trace<br/>命令、文件 diff、LLM 调用、日志]
    EvalHarness --> Verifier[Verifier<br/>测试/脚本/判定器]
    Verifier --> Reward[Reward<br/>pass/fail/score/diagnostics]
    EvalHarness --> Report[Run Report<br/>指标、失败原因、产物归档]
```

如果类比 Kubernetes：

| Agentic RL Infra 概念 | Kubernetes / CI 类比 | 说明 |
|---|---|---|
| Dataset | 一批 Job 模板 | 任务集合，通常有 split：train/dev/test |
| Task / Instance | 一个 Job spec | 一个具体要解决的问题 |
| Sandbox | Pod / VM / CI Runner | 隔离执行环境 |
| Sandbox Runtime | CRI / containerd / kubelet runtime manager | 创建、销毁、exec、拷贝文件、收集日志 |
| Agent Harness | init container + main command wrapper | 适配不同 agent 的启动方式 |
| Eval Harness | Job Controller + CI Orchestrator | 负责编排 task 生命周期 |
| Verifier | CI test stage / admission check | 判断最终状态是否满足要求 |
| Reward | Job condition / test summary / metric | 评估结果，可用于 RL |
| Trajectory | Pod logs + audit events + tracing | 过程数据，用于分析和训练 |

---

## 1. 一个 benchmark task 通常由哪些文件组成？

不同 benchmark 的具体格式不同，但从工程抽象看，一个 task 通常由以下几类文件组成：

```text
task-id/
├── instruction / task.yaml / problem_statement
├── metadata.yaml / metadata.json
├── Dockerfile
├── docker-compose.yaml
├── setup.sh
├── run-tests.sh
├── tests/
│   ├── test_outputs.py
│   └── ...
├── solution.sh / solution.yaml / patch.diff
├── verifier.py / verifier.sh
├── expected_output.json / expected.txt
└── assets/
    ├── input files
    ├── fixtures
    └── screenshots / data / repositories
```

### 1.1 instruction：给 agent 的任务说明

这是 agent 能看到的主要输入。

可能叫：

- `instruction.md`
- `task.yaml` 中的 `description`
- `problem_statement`
- GitHub issue description
- prompt template 渲染后的最终 prompt

它的作用类似 Kubernetes Job 里的 `spec.template.spec.containers[].args`，但它不是机器执行命令，而是给 agent 的自然语言目标。

例子：

```yaml
descriptions:
  - key: base
    description: |
      The repository contains a Go CLI tool.
      Fix the bug where `deck render` panics when the input markdown file is empty.
      Do not change the public CLI flags.
      All tests must pass.
```

好的 instruction 需要满足：

1. **目标清晰**：最终要达成什么状态。
2. **边界清晰**：哪些文件、接口、命令不能改。
3. **验收清晰**：测试会检查什么，但不能泄露测试答案。
4. **不依赖隐藏上下文**：agent 只拿到 instruction 和环境，也能理解任务。

### 1.2 metadata：任务元信息

metadata 不一定给 agent 看，但 Eval Harness 必须使用。

常见字段：

```yaml
id: go-cli-empty-input
benchmark: mini-bench
split: dev
difficulty: easy
tags:
  - go
  - cli
  - bugfix
timeout:
  agent_sec: 600
  verifier_sec: 120
resources:
  cpu: "2"
  memory: "4Gi"
  disk: "10Gi"
repository:
  url: https://github.com/example/deck-mini
  base_commit: abcdef123456
```

它类似 Kubernetes object metadata + spec：

- `id`：任务唯一标识。
- `split`：train/dev/test。
- `difficulty/tags`：后续做采样、分桶、报表。
- `timeout/resources`：调度 sandbox 的资源约束。
- `repository/base_commit`：保证可复现。

### 1.3 Dockerfile / docker-compose.yaml：环境定义

环境定义用于创建 sandbox 的初始状态。

Terminal-Bench 任务通常包含 Docker 环境，例如 `Dockerfile` 和 `docker-compose.yaml`，并且 task 目录中会有 `task.yaml`、`solution.sh` 或 `solution.yaml`、`run-tests.sh`、`tests/` 等文件。官方文档明确说明 task 由 Docker 环境、task.yaml、solution、run-tests、tests 和其他依赖组成。

在你自己的 Infra 中可以抽象成：

```go
type EnvironmentSpec struct {
    Type        string   // dockerfile, image, repo, k8s, vm
    Image       string
    Dockerfile  string
    ComposeFile string
    Workdir     string
    Env         map[string]string
}
```

工程类比：

| Task 环境 | 类比 |
|---|---|
| Dockerfile | CI image / Pod image |
| docker-compose.yaml | 多容器集成测试环境 |
| setup.sh | init container / before_script |
| workdir | container workingDir |
| env | Pod env / CI variables |

### 1.4 setup script：准备环境

`setup.sh` 通常负责：

- clone repo
- checkout base commit
- install dependencies
- generate fixtures
- start background services
- prepare database
- compile project

但需要注意一个原则：

> **setup 是为了创建 agent 的初始环境，不应该把答案、隐藏测试、verifier secret 暴露给 agent。**

在 Terminal-Bench 的设计里，测试文件和测试依赖通常不要提前放进 agent 镜像中；测试资源可以在 agent 运行之后再由 harness 复制到测试目录。这样可以降低 agent 直接读取测试答案的风险。

### 1.5 test script / tests：验证逻辑

测试脚本是 verifier 的核心。

常见形式：

```text
run-tests.sh
tests/test_outputs.py
tests/test_api.py
tests/fixtures/
```

测试内容可以是：

- 单元测试：`pytest`, `go test`, `npm test`
- 集成测试：启动服务后 curl / grpcurl
- 文件状态检查：文件是否存在、内容是否正确
- 命令输出检查：CLI 输出是否符合预期
- 网络检查：端口是否监听、服务是否响应
- 性能/资源检查：耗时、内存、并发行为

这类似 CI 的 test stage：

```yaml
stages:
  - setup
  - agent
  - test
  - report
```

### 1.6 solution / oracle / gold patch：参考解

solution 是“人类或官方认为可通过的解法”。

形式包括：

| Benchmark 类型 | 常见 solution 形式 |
|---|---|
| SWE-bench | `patch` / gold patch |
| Terminal-Bench | `solution.sh` / `solution.yaml` |
| 数据处理任务 | expected output / reference file |
| Web task | DOM state / screenshot / action trace |
| CTF / terminal task | shell commands + expected final state |

solution 的主要用途不是给 agent 看，而是：

1. 验证 task 是可解的。
2. 检查测试是否能被正确解法通过。
3. 开发 benchmark 时做 oracle run。
4. 作为 reward/verifier 的 sanity check。

### 1.7 verifier：最终裁判

Verifier 是“把最终状态转换成结果”的组件。

它可能直接是：

- `run-tests.sh`
- `pytest`
- `go test`
- `verifier.py`
- 自定义二进制
- 外部评测服务

也可以是更结构化的：

```json
{
  "passed": true,
  "score": 1.0,
  "metrics": {
    "fail_to_pass": 3,
    "pass_to_pass": 42,
    "duration_ms": 9134
  },
  "diagnostics": "all tests passed"
}
```

你可以把 verifier 看成 Kubernetes readiness/liveness probe + CI test runner + admission webhook 的组合：

- 它不负责解决任务。
- 它不负责创建环境。
- 它只读取最终状态并判定是否满足条件。

### 1.8 expected output：更轻量的 verifier 输入

有些 task 不需要复杂测试，只要比较输出即可：

```json
{
  "expected_stdout_contains": ["render success", "empty document"],
  "expected_exit_code": 0,
  "expected_files": [
    {
      "path": "dist/index.html",
      "sha256": "..."
    }
  ]
}
```

但对于 Agent Benchmark，建议尽量用行为测试，而不是纯字符串匹配。因为 agent 可能通过 hardcode 输出绕过真实任务。

---

## 2. SWE-bench / Terminal-Bench 的共同抽象是什么？

### 2.1 SWE-bench 的 task 抽象

SWE-bench 评估的是 agent / model 解决真实 GitHub issue 的能力。官方文档中，SWE-bench instance 通常包含：

- `instance_id`
- `repo`
- `issue_id`
- `base_commit`
- `problem_statement`
- `patch`
- `test_patch`
- `FAIL_TO_PASS`
- `PASS_TO_PASS`

核心流程是：

```text
加载 instance
  -> 准备 repo@base_commit
  -> 给 agent / model problem_statement
  -> 生成 patch
  -> 在 Docker 环境中应用 patch
  -> 运行测试
  -> 判断 FAIL_TO_PASS 是否通过，PASS_TO_PASS 是否保持通过
```

SWE-bench 官方 evaluation harness 的职责包括：准备 Docker 环境、应用模型生成的 patch、运行测试，并判断 patch 是否解决 issue。它的 evaluation process 可以概括为 setup、patch application、test execution、grading、reporting。

### 2.2 Terminal-Bench 的 task 抽象

Terminal-Bench 评估的是 agent 在真实终端环境中完成端到端任务的能力。一个 task 通常包含：

- instruction / `task.yaml`
- Dockerfile / docker-compose
- tests
- oracle solution
- time limit

它是 outcome-driven 的：测试检查最终容器状态，而不是检查 agent 具体执行了哪些命令。也就是说，agent 可以用不同路径完成任务，只要最终状态满足测试即可。

核心流程是：

```text
加载 task
  -> 构建/启动 Docker 环境
  -> 把 instruction 给 agent
  -> agent 在终端中交互执行
  -> agent 结束后复制/运行 tests
  -> verifier 检查最终 container state
  -> 输出 pass/fail/score/logs
```

### 2.3 两者共同抽象

SWE-bench 和 Terminal-Bench 形式不同，但共同抽象高度一致：

```text
Task = Initial State + Instruction + Hidden/Visible Test + Oracle + Resource Limit

Evaluation = Run Agent in Isolated Environment
             -> Collect Trajectory
             -> Verify Final State
             -> Produce Reward and Report
```

更工程化一点：

```go
type BenchmarkTask struct {
    ID          string
    Instruction string
    InitialState InitialStateSpec
    Environment EnvironmentSpec
    Verifier    VerifierSpec
    Oracle      *OracleSpec
    Resources   ResourceSpec
    Timeout     TimeoutSpec
    Metadata    map[string]string
}
```

### 2.4 差异对比

| 维度 | SWE-bench | Terminal-Bench | 统一抽象 |
|---|---|---|---|
| 输入 | GitHub issue / problem statement | 自然语言 instruction | Instruction |
| 初始状态 | repo@base_commit | Docker/compose 环境 | Initial State |
| agent 输出 | patch | 对环境的一系列操作 | Action / Final State |
| verifier | 应用 patch 后跑测试 | 检查最终容器状态 | Verifier |
| oracle | gold patch | solution.sh / solution.yaml | Reference Solution |
| 轨迹 | patch 生成过程、工具调用 | terminal commands、stdout/stderr | Trajectory |
| reward | resolved / unresolved | pass / fail / score | Reward |

你后续要做的 Infra 最好不要被某一个 benchmark 格式绑死，而是面向共同抽象设计。

---

## 3. Eval Harness、Agent Harness、Sandbox Runtime 的边界

这是这一阶段最重要的工程边界。

### 3.1 三者边界总图

```mermaid
flowchart TB
    subgraph EvalHarness["Eval Harness：评测编排层"]
        LoadTask[Load Task]
        CreateTrial[Create Trial]
        Schedule[Schedule Sandbox]
        StartAgent[Invoke Agent Harness]
        RunVerifier[Run Verifier]
        Grade[Grade Reward]
        Report[Persist Report]
    end

    subgraph AgentHarness["Agent Harness：Agent 适配层"]
        Prompt[Build Prompt]
        Launch[Launch Agent CLI]
        Stream[Stream Events]
        Stop[Stop Agent]
    end

    subgraph SandboxRuntime["Sandbox Runtime：执行环境层"]
        Create[Create Sandbox]
        Exec[Exec Command]
        Copy[Copy Files]
        Snapshot[Snapshot / Diff]
        Logs[Collect Logs]
        Destroy[Destroy]
    end

    LoadTask --> CreateTrial --> Schedule --> Create
    StartAgent --> Prompt --> Launch --> Exec
    Exec --> Stream
    RunVerifier --> Copy
    RunVerifier --> Exec
    Grade --> Report
```

### 3.2 Eval Harness：编排者，不是执行者

Eval Harness 类似 Kubernetes Job Controller + CI Orchestrator。

它负责：

1. 加载 dataset / split / task。
2. 为每个 task 创建 trial。
3. 申请 sandbox。
4. 调用 agent harness。
5. 控制 timeout / retry / cancellation。
6. 调用 verifier。
7. 计算 reward。
8. 收集 trajectory / logs / artifacts。
9. 生成 run report。
10. 控制并发、资源、缓存、失败重试。

它不应该负责：

- 不直接内嵌 Claude Code / Codex / OpenHands 的具体逻辑。
- 不直接依赖 Docker CLI 的细节。
- 不把 verifier 写死成某种测试框架。
- 不把 reward 简化为只支持 pass/fail。

### 3.3 Agent Harness：agent 适配器

Agent Harness 的职责是把统一的 `AgentSpec` 转换成某个 agent 的实际运行方式。

例如：

| Agent | Agent Harness 负责 |
|---|---|
| Claude Code | 构造 prompt，设置 API key，启动 CLI，采集输出 |
| Codex CLI | 准备配置，启动 codex，采集 patch / diff |
| Gemini CLI | 适配命令、模型、权限 |
| mini-SWE-agent | 调用 Python entrypoint，传入 repo 和 issue |
| OpenHands | 启动 runtime / server / controller，收集 event stream |

统一接口可以是：

```go
type AgentHarness interface {
    Run(ctx context.Context, req AgentRunRequest) (*AgentRunResult, error)
}
```

Agent Harness 应该输出：

- exit code
- final message
- generated patch 或 workspace diff
- token usage
- tool calls
- stdout/stderr
- event stream
- artifact paths

### 3.4 Sandbox Runtime：隔离环境提供者

Sandbox Runtime 类似 CRI runtime / containerd / kubelet 的 runtime manager。

它负责：

1. 创建 sandbox。
2. exec 命令。
3. 上传 / 下载文件。
4. 注入环境变量。
5. 设置网络、磁盘、CPU、内存。
6. 收集日志。
7. 做 snapshot / diff。
8. 销毁资源。

统一接口可以是：

```go
type SandboxRuntime interface {
    Create(ctx context.Context, spec SandboxSpec) (*Sandbox, error)
    Exec(ctx context.Context, id string, cmd ExecSpec) (*ExecResult, error)
    CopyTo(ctx context.Context, id string, src string, dst string) error
    CopyFrom(ctx context.Context, id string, src string, dst string) error
    Snapshot(ctx context.Context, id string) (*Snapshot, error)
    Destroy(ctx context.Context, id string) error
}
```

Sandbox Runtime 不应该知道：

- 哪个 task 是 SWE-bench。
- 哪个 agent 是 Claude Code。
- 什么叫 reward。
- 哪些测试代表 pass/fail。

它只提供执行能力。

---

## 4. 一个 task 从加载到完成的完整生命周期

下面是一条完整链路，可以直接作为你未来系统的 controller reconcile 逻辑。

### 4.1 生命周期状态机

```mermaid
stateDiagram-v2
    [*] --> Loaded
    Loaded --> Validated
    Validated --> Prepared
    Prepared --> SandboxCreated
    SandboxCreated --> AgentRunning
    AgentRunning --> AgentSucceeded
    AgentRunning --> AgentFailed
    AgentRunning --> AgentTimeout
    AgentSucceeded --> Verifying
    AgentFailed --> Verifying
    AgentTimeout --> Verifying
    Verifying --> Graded
    Graded --> ArtifactsPersisted
    ArtifactsPersisted --> Completed
    SandboxCreated --> Cleanup
    Completed --> Cleanup
    Cleanup --> [*]
```

注意：即使 agent failed / timeout，也通常仍然应该跑 verifier。

原因是：

- 有些 agent CLI 退出码不可靠。
- 有些任务可能已经修改了环境但进程异常退出。
- RL 场景下需要失败样本的 reward 和 trajectory。
- 你需要知道失败是“没改对”还是“没跑起来”。

### 4.2 详细生命周期

#### Step 1：加载 Task

输入：

```text
dataset=mini-terminal
split=dev
task_id=go-cli-empty-input
```

Eval Harness 读取：

- task.yaml
- Dockerfile / image
- setup script
- verifier spec
- resource spec
- timeout spec

输出：

```go
TaskInstance{
    ID: "go-cli-empty-input",
    Instruction: "...",
    Environment: ...,
    Verifier: ...,
}
```

#### Step 2：校验 Task

校验内容：

- 必需文件是否存在。
- YAML/JSON schema 是否合法。
- timeout/resource 是否合理。
- verifier 是否可执行。
- 是否存在 solution/oracle。
- 是否有明显泄露测试的问题。

类似 Kubernetes admission validation。

#### Step 3：准备环境

可能包括：

- build image
- pull image
- checkout repo
- cache dependency
- prepare base snapshot

这里非常适合做缓存分层：

```text
Base Image       -> 语言/系统层，例如 ubuntu + go + python
Environment Image -> repo dependency 层
Instance Image    -> task-specific 初始状态
```

SWE-bench 官方 harness 也采用类似 base images、environment images、instance images 的三层架构，用于复用和隔离。

#### Step 4：创建 Sandbox

Eval Harness 调用 Sandbox Runtime：

```go
sandbox, err := runtime.Create(ctx, SandboxSpec{
    Image: task.Environment.Image,
    CPU: "2",
    Memory: "4Gi",
    Workdir: "/workspace",
})
```

这里可以对应：

- Docker container
- Kubernetes Pod
- Firecracker microVM
- gVisor sandbox
- Daytona / OpenSandbox workspace
- 你自己的 Sandbox API

#### Step 5：注入 Task 初始文件

根据 task 类型不同：

- copy repo
- copy assets
- copy visible tests
- copy instruction
- setup env

注意隐藏测试的处理：

```text
agent-visible files:
  - instruction
  - repo
  - public fixtures

agent-hidden files:
  - hidden tests
  - verifier secrets
  - expected output
```

#### Step 6：运行 Agent

Eval Harness 调用 Agent Harness：

```go
agentResult, err := agentHarness.Run(ctx, AgentRunRequest{
    Agent: agentSpec,
    SandboxID: sandbox.ID,
    Instruction: task.Instruction,
    Workdir: task.Workdir,
    Timeout: task.Timeout.Agent,
})
```

Agent Harness 内部可能做：

```text
Claude Code:
  claude --dangerously-skip-permissions < prompt

Codex CLI:
  codex exec --model gpt-... < prompt

OpenHands:
  start server + runtime + task controller

mini-SWE-agent:
  python -m mini_swe_agent.run --model ...
```

#### Step 7：采集 Trajectory / Trace

Trajectory 不只是日志。建议至少采集：

```text
trajectory/
├── llm-events.jsonl
├── tool-calls.jsonl
├── commands.jsonl
├── stdout.log
├── stderr.log
├── filesystem-diff.patch
├── network-events.jsonl
├── token-usage.json
└── timeline.json
```

对 RL 来说，trajectory 是后续训练和分析的核心资产。

#### Step 8：运行 Verifier

agent 结束后，Eval Harness 运行 verifier：

```go
verifyResult, err := verifier.Run(ctx, VerifyRequest{
    SandboxID: sandbox.ID,
    TaskID: task.ID,
    Timeout: task.Timeout.Verifier,
})
```

这一步通常要在同一个 sandbox 最终状态中执行。

对于 Terminal-Bench，测试检查的是最终容器状态；对于 SWE-bench，通常是应用 patch 后运行 repo 的测试。

#### Step 9：计算 Reward

最小 reward：

```text
pass -> 1.0
fail -> 0.0
timeout -> 0.0
infra error -> null / invalid
```

更实用的 reward：

```json
{
  "score": 0.67,
  "passed": false,
  "subscores": {
    "fail_to_pass": 0.5,
    "pass_to_pass": 1.0,
    "style": 0.8
  },
  "penalties": {
    "timeout": 0.0,
    "cheating_detected": 0.0
  }
}
```

注意区分：

| 类型 | 含义 |
|---|---|
| Agent failure | agent 没解决 |
| Verifier failure | 测试没过 |
| Infra failure | sandbox / image / network / harness 异常 |
| Invalid task | task 本身坏了 |
| Timeout | agent 或 verifier 超时 |

这对 RL 数据质量非常重要。

#### Step 10：归档 Artifacts

建议保存：

```text
runs/{run_id}/{task_id}/{trial_id}/
├── task.json
├── agent.json
├── sandbox.json
├── result.json
├── reward.json
├── trajectory/
├── verifier/
├── logs/
├── workspace-diff.patch
└── report.md
```

#### Step 11：清理 Sandbox

清理策略可以配置：

| 策略 | 用途 |
|---|---|
| always cleanup | 大规模批跑 |
| keep on failure | 调试失败任务 |
| keep sample | 抽样保留 |
| snapshot only | 保存镜像/文件 diff，销毁运行环境 |

---

## 5. Go 后端对象模型设计

下面是一套适合你背景的 Go 风格对象模型。

### 5.1 Dataset / Split / Instance

```go
type Dataset struct {
    ID          string
    Name        string
    Version     string
    Description string
    Splits      map[string]Split
}

type Split struct {
    Name        string // train, dev, test
    InstanceIDs []string
}

type TaskInstance struct {
    ID           string
    DatasetID    string
    Split        string
    Instruction  string
    Metadata     TaskMetadata
    Environment  EnvironmentSpec
    InitialState InitialStateSpec
    Verifier     VerifierSpec
    Oracle       *OracleSpec
    Timeout      TimeoutSpec
    Resources    ResourceSpec
}
```

类比：

- Dataset：一个 benchmark CRD 集合。
- Split：不同环境或 namespace。
- Instance：一个 Job spec。

### 5.2 TaskMetadata

```go
type TaskMetadata struct {
    Difficulty string
    Tags       []string
    Author     string
    Source     string

    Repo       string
    BaseCommit string
    IssueURL   string
    PRURL      string

    Extra map[string]string
}
```

SWE-bench 可以映射：

```text
repo -> Repo
base_commit -> BaseCommit
problem_statement -> Instruction
patch -> Oracle
test_patch -> Verifier/TestPatch
```

Terminal-Bench 可以映射：

```text
task.yaml.descriptions[base] -> Instruction
Dockerfile/docker-compose -> Environment
solution.sh -> Oracle
tests/run-tests.sh -> Verifier
```

### 5.3 Agent

```go
type Agent struct {
    ID       string
    Name     string
    Kind     AgentKind
    Version  string
    Image    string
    Command  []string
    Env      map[string]string
    Config   map[string]any
}

type AgentKind string

const (
    AgentClaudeCode AgentKind = "claude-code"
    AgentCodexCLI   AgentKind = "codex-cli"
    AgentGeminiCLI  AgentKind = "gemini-cli"
    AgentMiniSWE    AgentKind = "mini-swe-agent"
    AgentOpenHands  AgentKind = "openhands"
)
```

### 5.4 Sandbox

```go
type SandboxSpec struct {
    Runtime     string // docker, k8s, firecracker, gvisor, daytona
    Image       string
    Workdir     string
    Env         map[string]string
    CPU         string
    Memory      string
    Disk        string
    NetworkMode string
    Mounts      []MountSpec
}

type Sandbox struct {
    ID        string
    Runtime   string
    Endpoint  string
    Workdir   string
    CreatedAt time.Time
    Status    SandboxStatus
}
```

### 5.5 Trial / Run

这是非常关键的建模。

```go
type Run struct {
    ID        string
    DatasetID string
    Split     string
    AgentID   string
    Status    RunStatus
    CreatedAt time.Time
    Summary   RunSummary
}

type Trial struct {
    ID          string
    RunID       string
    TaskID      string
    AgentID     string
    SandboxID   string
    Attempt     int

    Status      TrialStatus
    StartedAt   time.Time
    FinishedAt  *time.Time

    AgentResult  *AgentRunResult
    VerifyResult *VerifyResult
    Reward       *Reward
    Artifacts    ArtifactIndex
}
```

建议把 `Run` 和 `Trial` 区分开：

- Run：一次批量评测，例如 `claude-code-v1 on mini-terminal dev`。
- Trial：某个 task 的某次尝试。
- 一个 task 可以跑多次 trial，用于采样、rollout、RL exploration。

类比：

| 对象 | 类比 |
|---|---|
| Run | CI pipeline / K8s JobSet |
| Trial | 单个 Job / Pod run |
| Attempt | Job retry count |
| Reward | Job condition + test score |

### 5.6 Verifier / Reward

```go
type VerifierSpec struct {
    Type       string // shell, pytest, go-test, custom, swebench
    Command    []string
    Workdir     string
    TimeoutSec int
    HiddenFiles []FileSpec
    Expected    *ExpectedOutputSpec
}

type VerifyResult struct {
    Passed      bool
    ExitCode    int
    Duration    time.Duration
    Stdout      string
    Stderr      string
    Metrics     map[string]float64
    Diagnostics string
}

type Reward struct {
    Score       float64
    Passed      bool
    Invalid     bool
    Reason      string
    Subscores   map[string]float64
    Diagnostics map[string]string
}
```

### 5.7 Trajectory

```go
type Trajectory struct {
    TrialID    string
    Events     []TrajectoryEvent
    Artifacts  []ArtifactRef
    StartedAt  time.Time
    FinishedAt time.Time
}

type TrajectoryEvent struct {
    Time      time.Time
    Type      string // llm_call, tool_call, command, file_diff, stdout, stderr
    Source    string // agent, sandbox, verifier, harness
    Payload   json.RawMessage
}
```

建议用 JSONL 保存 event：

```json
{"ts":"2026-05-18T10:00:00Z","type":"agent.start","source":"eval-harness","payload":{"agent":"codex-cli"}}
{"ts":"2026-05-18T10:00:05Z","type":"command.exec","source":"agent","payload":{"cmd":"go test ./..."}}
{"ts":"2026-05-18T10:00:08Z","type":"file.diff","source":"sandbox","payload":{"path":"main.go","added":3,"deleted":1}}
```

---

## 6. 如何设计一个最小可行 mini benchmark runner？

建议你第一版不要直接兼容 SWE-bench / Terminal-Bench 全量格式，而是先设计一个“你自己的最小 task schema”，然后写 adapter 去转换外部 benchmark。

### 6.1 MVP 目标

MVP 只做 7 件事：

1. 读取本地 `tasks/` 目录。
2. 解析 `task.yaml`。
3. 用 Docker 或你自己的 sandbox API 创建环境。
4. 把 instruction 传给一个简单 agent。
5. agent 在 sandbox 中执行。
6. 运行 `run-tests.sh`。
7. 输出 `result.json`、`trajectory.jsonl`、`logs`。

### 6.2 MVP 不做什么

第一版可以暂时不做：

- 分布式调度。
- RL 训练。
- 多轮采样。
- 复杂 reward shaping。
- 多 agent 对比。
- Web UI。
- Kubernetes CRD。
- 完整权限沙箱。
- 复杂 cache。

先把“单机可复现跑通”做扎实。

### 6.3 推荐目录结构

```text
agenticx/
├── cmd/
│   └── benchctl/
│       └── main.go
├── internal/
│   ├── dataset/
│   │   ├── loader.go
│   │   └── schema.go
│   ├── eval/
│   │   ├── runner.go
│   │   ├── trial.go
│   │   └── report.go
│   ├── agent/
│   │   ├── harness.go
│   │   ├── shell_agent.go
│   │   ├── codex_cli.go
│   │   └── claude_code.go
│   ├── sandbox/
│   │   ├── runtime.go
│   │   ├── docker_runtime.go
│   │   └── k8s_runtime.go
│   ├── verifier/
│   │   ├── verifier.go
│   │   └── shell_verifier.go
│   ├── trajectory/
│   │   ├── recorder.go
│   │   └── event.go
│   └── reward/
│       └── scorer.go
├── tasks/
│   └── go-cli-empty-input/
│       ├── task.yaml
│       ├── Dockerfile
│       ├── setup.sh
│       ├── run-tests.sh
│       ├── solution.sh
│       └── tests/
│           └── test_cli.sh
├── runs/
│   └── ...
├── adapters/
│   ├── swebench/
│   └── terminalbench/
└── docs/
```

### 6.4 mini task.yaml 示例

```yaml
id: go-cli-empty-input
benchmark: mini-terminal
split: dev

instruction: |
  The repository contains a Go CLI named `deck`.
  Running `deck render empty.md` currently panics when the input file is empty.
  Fix the bug so that empty markdown renders to an empty HTML document.
  Do not remove existing CLI flags.
  All tests must pass.

environment:
  type: dockerfile
  dockerfile: Dockerfile
  workdir: /workspace

setup:
  script: setup.sh

agent:
  timeout_sec: 600

verifier:
  type: shell
  script: run-tests.sh
  timeout_sec: 120

resources:
  cpu: "2"
  memory: "4Gi"

metadata:
  difficulty: easy
  tags:
    - go
    - cli
    - bugfix
```

### 6.5 Dockerfile 示例

```dockerfile
FROM golang:1.23-bookworm

RUN apt-get update && apt-get install -y \
    git bash ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
```

### 6.6 setup.sh 示例

```bash
#!/usr/bin/env bash
set -euo pipefail

cat > go.mod <<'EOF'
module example.com/deck-mini

go 1.23
EOF

cat > main.go <<'EOF'
package main

import (
    "fmt"
    "os"
)

func main() {
    if len(os.Args) < 3 || os.Args[1] != "render" {
        fmt.Println("usage: deck render <file>")
        os.Exit(1)
    }
    b, err := os.ReadFile(os.Args[2])
    if err != nil {
        panic(err)
    }
    // bug: empty input causes panic
    if len(b) == 0 {
        panic("empty input")
    }
    fmt.Println("<html><body>" + string(b) + "</body></html>")
}
EOF
```

### 6.7 run-tests.sh 示例

```bash
#!/usr/bin/env bash
set -euo pipefail

cd /workspace

go build -o deck .

: > empty.md

set +e
output=$(./deck render empty.md 2>&1)
code=$?
set -e

if [ "$code" -ne 0 ]; then
  echo "expected exit code 0, got $code"
  echo "$output"
  exit 1
fi

if ! echo "$output" | grep -q "<html>"; then
  echo "expected html output"
  echo "$output"
  exit 1
fi

echo "PASS"
```

### 6.8 solution.sh 示例

```bash
#!/usr/bin/env bash
set -euo pipefail

python3 - <<'PY'
from pathlib import Path
p = Path("main.go")
s = p.read_text()
s = s.replace(
'''if len(b) == 0 {
        panic("empty input")
    }''',
'''if len(b) == 0 {
        fmt.Println("<html><body></body></html>")
        return
    }'''
)
p.write_text(s)
PY
```

---

## 7. Go 风格伪代码：mini benchmark runner

### 7.1 main.go

```go
func main() {
    ctx := context.Background()

    cfg := eval.RunConfig{
        DatasetPath: "./tasks",
        RunID:       "local-dev-001",
        AgentID:     "shell-agent",
        MaxWorkers:  4,
        OutputDir:   "./runs/local-dev-001",
    }

    taskLoader := dataset.NewLocalLoader(cfg.DatasetPath)

    runtime := sandbox.NewDockerRuntime()
    agentHarness := agent.NewShellAgentHarness()
    verifier := verifier.NewShellVerifier()
    recorder := trajectory.NewFileRecorder(cfg.OutputDir)
    scorer := reward.NewDefaultScorer()

    runner := eval.NewRunner(eval.RunnerDeps{
        Loader:       taskLoader,
        Runtime:      runtime,
        AgentHarness: agentHarness,
        Verifier:     verifier,
        Recorder:     recorder,
        Scorer:       scorer,
    })

    report, err := runner.Run(ctx, cfg)
    if err != nil {
        log.Fatal(err)
    }

    fmt.Printf("run completed: pass=%d fail=%d invalid=%d\n",
        report.Passed, report.Failed, report.Invalid)
}
```

### 7.2 Runner 核心逻辑

```go
type Runner struct {
    loader       dataset.Loader
    runtime      sandbox.Runtime
    agentHarness agent.Harness
    verifier     verifier.Verifier
    recorder     trajectory.Recorder
    scorer       reward.Scorer
}

func (r *Runner) Run(ctx context.Context, cfg RunConfig) (*RunReport, error) {
    tasks, err := r.loader.Load(ctx, cfg.DatasetPath)
    if err != nil {
        return nil, err
    }

    run := NewRun(cfg)

    // MVP 可以先串行；后续加 worker pool
    for _, task := range tasks {
        trial := NewTrial(run.ID, task.ID, cfg.AgentID)

        result, err := r.runTrial(ctx, task, trial, cfg)
        if err != nil {
            // 注意：infra error 和 task fail 要分开
            result = MarkInvalid(trial, err)
        }

        run.AddResult(result)
    }

    return run.Report(), nil
}
```

### 7.3 runTrial 逻辑

```go
func (r *Runner) runTrial(
    parent context.Context,
    task dataset.TaskInstance,
    trial Trial,
    cfg RunConfig,
) (*TrialResult, error) {
    ctx, cancel := context.WithCancel(parent)
    defer cancel()

    rec := r.recorder.ForTrial(trial.ID)
    rec.Event(ctx, "trial.start", map[string]any{
        "task_id": task.ID,
        "agent": cfg.AgentID,
    })

    // 1. Create sandbox
    sb, err := r.runtime.Create(ctx, sandbox.SpecFromTask(task))
    if err != nil {
        return nil, fmt.Errorf("create sandbox: %w", err)
    }
    defer r.runtime.Destroy(context.Background(), sb.ID)

    rec.Event(ctx, "sandbox.created", map[string]any{"sandbox_id": sb.ID})

    // 2. Setup task
    if task.Setup.Script != "" {
        setupRes, err := r.runtime.Exec(ctx, sb.ID, sandbox.ExecSpec{
            Cmd:     []string{"bash", task.Setup.Script},
            Workdir: task.Environment.Workdir,
        })
        rec.Command(ctx, "setup", setupRes)
        if err != nil {
            return nil, fmt.Errorf("setup task: %w", err)
        }
    }

    // 3. Run agent
    agentCtx, agentCancel := context.WithTimeout(ctx, task.Timeout.Agent)
    defer agentCancel()

    agentRes, agentErr := r.agentHarness.Run(agentCtx, agent.RunRequest{
        SandboxID:   sb.ID,
        Instruction: task.Instruction,
        Workdir:     task.Environment.Workdir,
        Runtime:     r.runtime,
        Recorder:    rec,
    })

    rec.Event(ctx, "agent.finished", map[string]any{
        "err": fmt.Sprint(agentErr),
        "exit_code": agentRes.ExitCode,
    })

    // 4. Snapshot diff after agent
    diff, _ := r.runtime.Diff(ctx, sb.ID)
    rec.Artifact(ctx, "workspace.diff", diff.Path)

    // 5. Run verifier even if agent failed
    verifyCtx, verifyCancel := context.WithTimeout(ctx, task.Timeout.Verifier)
    defer verifyCancel()

    verifyRes, verifyErr := r.verifier.Run(verifyCtx, verifier.Request{
        SandboxID: sb.ID,
        Task:      task,
        Runtime:   r.runtime,
        Recorder:  rec,
    })

    rec.Event(ctx, "verifier.finished", map[string]any{
        "passed": verifyRes.Passed,
        "err":    fmt.Sprint(verifyErr),
    })

    // 6. Score reward
    rw := r.scorer.Score(reward.Input{
        Task:         task,
        AgentResult:  agentRes,
        AgentError:   agentErr,
        VerifyResult: verifyRes,
        VerifyError:  verifyErr,
    })

    rec.Event(ctx, "reward.computed", rw)

    return &TrialResult{
        Trial:        trial,
        AgentResult:  agentRes,
        VerifyResult: verifyRes,
        Reward:       rw,
    }, nil
}
```

### 7.4 Agent Harness 示例：Shell Agent

第一版可以做一个“假 agent”，读取 instruction 后直接执行一个固定脚本，方便验证 harness。

```go
type ShellAgentHarness struct{}

func (h *ShellAgentHarness) Run(ctx context.Context, req agent.RunRequest) (*agent.RunResult, error) {
    req.Recorder.Event(ctx, "agent.prompt", map[string]any{
        "instruction": req.Instruction,
    })

    // MVP: 先运行 /agent/solve.sh
    // 后续替换成 claude-code/codex-cli/openhands
    res, err := req.Runtime.Exec(ctx, req.SandboxID, sandbox.ExecSpec{
        Cmd:     []string{"bash", "-lc", "/agent/solve.sh"},
        Workdir: req.Workdir,
        Env: map[string]string{
            "TASK_INSTRUCTION": req.Instruction,
        },
    })

    req.Recorder.Command(ctx, "agent", res)

    return &agent.RunResult{
        ExitCode: res.ExitCode,
        Stdout:   res.Stdout,
        Stderr:   res.Stderr,
    }, err
}
```

### 7.5 Verifier 示例：Shell Verifier

```go
type ShellVerifier struct{}

func (v *ShellVerifier) Run(ctx context.Context, req verifier.Request) (*verifier.Result, error) {
    res, err := req.Runtime.Exec(ctx, req.SandboxID, sandbox.ExecSpec{
        Cmd:     []string{"bash", req.Task.Verifier.Script},
        Workdir: req.Task.Environment.Workdir,
    })

    req.Recorder.Command(ctx, "verifier", res)

    passed := err == nil && res.ExitCode == 0

    return &verifier.Result{
        Passed:   passed,
        ExitCode: res.ExitCode,
        Stdout:   res.Stdout,
        Stderr:   res.Stderr,
        Metrics: map[string]float64{
            "exit_code": float64(res.ExitCode),
        },
    }, err
}
```

---

## 8. Mini Benchmark Runner 的流程图

```mermaid
sequenceDiagram
    participant CLI as benchctl
    participant EH as Eval Harness
    participant DL as Dataset Loader
    participant SR as Sandbox Runtime
    participant AH as Agent Harness
    participant VF as Verifier
    participant TR as Trajectory Recorder
    participant RW as Reward Scorer

    CLI->>EH: Run(dataset, split, agent)
    EH->>DL: Load tasks
    DL-->>EH: []TaskInstance

    loop each task
        EH->>TR: trial.start
        EH->>SR: Create sandbox
        SR-->>EH: SandboxID
        EH->>SR: Exec setup
        EH->>AH: Run agent
        AH->>SR: Exec agent command / CLI
        AH->>TR: stream events
        AH-->>EH: AgentResult
        EH->>SR: Snapshot/Diff
        EH->>VF: Run verifier
        VF->>SR: Exec run-tests.sh
        VF-->>EH: VerifyResult
        EH->>RW: Score
        RW-->>EH: Reward
        EH->>TR: persist artifacts
        EH->>SR: Destroy sandbox
    end

    EH-->>CLI: RunReport
```

---

## 9. 设计时最容易踩的坑

### 9.1 把 agent failure 和 infra failure 混在一起

错误示例：

```json
{"passed": false}
```

这太粗糙了。

应该区分：

```json
{
  "status": "infra_error",
  "stage": "sandbox_create",
  "retryable": true,
  "message": "image pull timeout"
}
```

和：

```json
{
  "status": "completed",
  "passed": false,
  "stage": "verify",
  "message": "2 tests failed"
}
```

### 9.2 测试文件提前暴露给 agent

如果 agent 可以直接读取 hidden tests，它可能针对测试 hardcode。

建议：

- public tests 可以在环境中。
- hidden tests 由 Eval Harness 在 agent 结束后 copy in。
- verifier secret 不进入 agent-visible filesystem。
- 测试目录用只读挂载或独立路径。

### 9.3 只保存最终分数，不保存过程

RL 场景下，只有 reward 没有 trajectory，价值大幅下降。

你需要保存：

- agent 看到的 instruction
- 每轮 LLM 输入输出
- tool call
- terminal command
- stdout/stderr
- 文件 diff
- verifier log
- timeout/cancel 原因

### 9.4 Verifier 不可复现

Verifier 必须尽量 deterministic。

建议：

- 固定镜像版本。
- 固定依赖版本。
- 固定随机种子。
- 禁止依赖实时外部服务。
- 如果必须访问网络，记录外部依赖版本和响应。
- 超时要稳定。

### 9.5 Reward 过早复杂化

第一版 reward 推荐：

```text
pass -> 1
fail -> 0
invalid/infra_error -> null
```

等 runner 稳定后，再考虑：

- partial tests
- time penalty
- token cost penalty
- diff size penalty
- style score
- safety penalty

---

## 10. 从 MVP 到 Agentic RL Infra 的演进路线

### Phase 1：Local Mini Runner

目标：

- 本地目录 task。
- Docker sandbox。
- shell agent。
- shell verifier。
- result.json + trajectory.jsonl。

### Phase 2：真实 Agent Adapter

接入：

- Claude Code
- Codex CLI
- Gemini CLI
- mini-SWE-agent
- OpenHands

重点：

- 统一 Agent Harness 接口。
- 捕获 stdout/stderr/event stream。
- 保存 token usage。
- 捕获 workspace diff。

### Phase 3：Benchmark Adapter

接入：

- SWE-bench adapter
- Terminal-Bench adapter
- 自定义 terminal tasks
- 自定义 repo bugfix tasks

重点：

```text
external benchmark format -> internal TaskInstance
```

不要让内部系统被外部格式污染。

### Phase 4：Sandbox Runtime 抽象

支持：

- Docker
- Kubernetes Pod
- gVisor
- Firecracker
- Daytona/OpenSandbox
- 自研 sandbox platform

重点：

```text
Create / Exec / Copy / Snapshot / Destroy
```

### Phase 5：Trajectory / Trace 平台化

支持：

- JSONL local file
- object storage
- database index
- OTel trace
- Langfuse / LLM trace
- replay UI

### Phase 6：RL Rollout 支持

加入：

- 同 task 多 trial 采样。
- temperature / seed / prompt variant。
- rollout group。
- reward model / verifier reward。
- trajectory dataset export。
- offline RL / GRPO / DPO 数据准备。

---

## 11. 推荐内部统一 Schema

### 11.1 TaskInstance JSON

```json
{
  "id": "go-cli-empty-input",
  "dataset_id": "mini-terminal",
  "split": "dev",
  "instruction": "Fix the bug where deck render panics on empty input.",
  "environment": {
    "type": "dockerfile",
    "dockerfile": "Dockerfile",
    "workdir": "/workspace"
  },
  "setup": {
    "script": "setup.sh"
  },
  "verifier": {
    "type": "shell",
    "script": "run-tests.sh",
    "timeout_sec": 120
  },
  "oracle": {
    "type": "shell",
    "script": "solution.sh"
  },
  "timeout": {
    "agent_sec": 600,
    "verifier_sec": 120
  },
  "resources": {
    "cpu": "2",
    "memory": "4Gi",
    "disk": "10Gi"
  },
  "metadata": {
    "difficulty": "easy",
    "tags": ["go", "cli", "bugfix"]
  }
}
```

### 11.2 Trial Result JSON

```json
{
  "trial_id": "trial-001",
  "run_id": "run-20260518-001",
  "task_id": "go-cli-empty-input",
  "agent_id": "codex-cli-gpt-5.5",
  "status": "completed",
  "agent": {
    "exit_code": 0,
    "duration_ms": 312000,
    "tokens": {
      "input": 12000,
      "output": 3000
    }
  },
  "verifier": {
    "passed": true,
    "exit_code": 0,
    "duration_ms": 9134
  },
  "reward": {
    "score": 1.0,
    "passed": true,
    "invalid": false
  },
  "artifacts": {
    "trajectory": "trajectory/events.jsonl",
    "stdout": "logs/agent.stdout.log",
    "stderr": "logs/agent.stderr.log",
    "diff": "workspace.diff"
  }
}
```

---

## 12. 你可以如何理解这一阶段的核心

### 12.1 用 Kubernetes Controller 类比

Eval Harness 的核心循环就像 controller reconcile：

```text
期望状态：
  task instance 应该被某个 agent 尝试解决，并得到 reward。

当前状态：
  sandbox 未创建 / agent 正在跑 / verifier 未跑 / artifact 未保存。

reconcile 动作：
  创建 sandbox -> 运行 agent -> verifier -> reward -> report -> cleanup。
```

伪代码：

```go
func Reconcile(trial Trial) {
    switch trial.Status {
    case Pending:
        CreateSandbox()
        Mark(SandboxCreated)
    case SandboxCreated:
        RunAgent()
        Mark(AgentFinished)
    case AgentFinished:
        RunVerifier()
        Mark(Verified)
    case Verified:
        ComputeReward()
        PersistArtifacts()
        Mark(Completed)
    case Completed:
        Cleanup()
    }
}
```

### 12.2 用 CI Pipeline 类比

```text
checkout -> setup -> run agent -> test -> publish artifacts
```

差别在于：

- CI 的主体是人写的代码。
- Agent benchmark 的主体是 agent 在环境中动态修改代码/系统状态。
- CI 只关心 pass/fail。
- Agentic RL 还关心 trajectory、reward、rollout、trace。

### 12.3 用 CRI Runtime 类比

Sandbox Runtime 就像 CRI：

```text
RunPodSandbox
CreateContainer
StartContainer
ExecSync
Copy
StopContainer
RemovePodSandbox
```

你自己的接口：

```text
Create
Exec
CopyTo
CopyFrom
Snapshot
Destroy
```

这样你未来可以把底层从 Docker 换成 Kubernetes、gVisor、Firecracker、Daytona，而 Eval Harness 不需要重写。

---

## 13. 下一步学习建议

这一阶段之后，建议继续学习：

1. **Benchmark Adapter 设计**
   - 如何把 SWE-bench / Terminal-Bench / 自定义任务转换成统一 TaskInstance。
   - 如何处理不同 benchmark 的 verifier 差异。
   - 如何避免 schema 被外部格式污染。

2. **Trajectory 数据模型**
   - LLM request/response。
   - tool call。
   - command execution。
   - file diff。
   - token usage。
   - timeline/replay。

3. **Verifier 与 Reward Engineering**
   - binary reward。
   - partial reward。
   - unit-test reward。
   - hidden tests。
   - reward hacking 防护。

4. **Sandbox Runtime 深入设计**
   - workspace snapshot。
   - filesystem diff。
   - network isolation。
   - secret 注入。
   - cleanup 策略。
   - K8s Pod / gVisor / Firecracker / Docker 的统一抽象。

5. **Rollout Orchestrator**
   - 同一 task 多次采样。
   - 多 agent 对比。
   - 并发调度。
   - 失败重试。
   - 成本控制。
   - 数据导出给 RL pipeline。

---

## 14. 本文参考资料

- SWE-bench Datasets 文档：介绍 SWE-bench 数据集变体和 instance 字段结构。
  - https://www.swebench.com/SWE-bench/guides/datasets/
- SWE-bench Evaluation Guide：介绍通过 Docker 环境应用模型 patch 并运行测试。
  - https://github.com/SWE-bench/SWE-bench/blob/main/docs/guides/evaluation.md
- SWE-bench Evaluation Harness Reference：介绍 harness 的 Docker 环境、镜像分层、evaluation process。
  - https://www.swebench.com/SWE-bench/reference/harness/
- Terminal-Bench Task 文档：介绍 task 目录结构、task.yaml、solution、tests、run-tests.sh。
  - https://www.tbench.ai/docs/task-overview
- Terminal-Bench paper：介绍 instruction、Docker image、tests、oracle solution、time limit，以及 outcome-driven verification。
  - https://arxiv.org/html/2601.11868v1
- Terminal-Bench trial handler 源码：展示 task paths 与 trial output paths 的工程组织。
  - https://github.com/harbor-framework/terminal-bench/blob/main/terminal_bench/handlers/trial_handler.py
