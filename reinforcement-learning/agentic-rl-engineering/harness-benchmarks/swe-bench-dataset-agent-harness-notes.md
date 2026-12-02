# SWE-bench 数据集与 Agent Harness / Eval Harness 学习笔记

> 面向 Agentic RL Infra 的 SWE-bench 数据集理解、执行链路、Claude Code 接入、多语言 Harness 设计与 Eval / Reward 抽象。

---

## 目录

1. [SWE-bench 是什么](#1-swe-bench-是什么)
2. [SWE-bench 数据集不是普通 QA 数据集](#2-swe-bench-数据集不是普通-qa-数据集)
3. [SWE-bench 家族数据集关系](#3-swe-bench-家族数据集关系)
4. [SWE-bench Multilingual 是什么](#4-swe-bench-multilingual-是什么)
5. [SWE-bench Pro 是什么](#5-swe-bench-pro-是什么)
6. [SWE-bench 数据字段如何理解](#6-swe-bench-数据字段如何理解)
7. [以 apache/druid 的 Multilingual case 为例](#7-以-apachedruid-的-multilingual-case-为例)
8. [FAIL_TO_PASS 和 PASS_TO_PASS 如何执行](#8-fail_to_pass-和-pass_to_pass-如何执行)
9. [Agent Harness 和 Eval Harness 的职责边界](#9-agent-harness-和-eval-harness-的职责边界)
10. [使用 Claude Code 完成 SWE 任务的完整链路](#10-使用-claude-code-完成-swe-任务的完整链路)
11. [多语言 SWE Harness 的核心抽象](#11-多语言-swe-harness-的核心抽象)
12. [TaskSpec / EnvSpec / RunnerSpec / EvalSpec 设计](#12-taskspec--envspec--runnerspec--evalspec-设计)
13. [多语言测试命令如何抽象](#13-多语言测试命令如何抽象)
14. [Eval 结果与 Reward 设计](#14-eval-结果与-reward-设计)
15. [SWE 数据集的工程难点](#15-swe-数据集的工程难点)
16. [推荐的落地路线](#16-推荐的落地路线)
17. [最终认知模型](#17-最终认知模型)

---

## 1. SWE-bench 是什么

SWE-bench 是一类用于评估 AI Agent 解决真实软件工程问题能力的 benchmark。

它的核心不是让模型回答一个问题，而是让模型进入一个真实代码仓库，在某个历史 commit 上，根据 GitHub issue 描述修改代码，并最终通过测试验证修复是否正确。

可以简单理解为：

```text
给 Agent 一个真实 GitHub issue
        +
给 Agent 一个修复前的代码仓库状态
        +
让 Agent 修改代码
        +
用测试判断是否真的修复
```

一个 SWE-bench instance 通常来自真实的：

```text
GitHub Issue
    +
对应解决该 issue 的 PR
    +
修复前的 base_commit
    +
人类开发者的 patch
    +
新增或修改的测试
```

---

## 2. SWE-bench 数据集不是普通 QA 数据集

普通 QA 数据集通常是：

```text
input -> output
```

例如：

```text
问题：Kubernetes Service 是什么？
答案：...
```

但 SWE-bench 类型数据集是：

```text
repo + base_commit + issue
        |
    Agent 进入代码仓库
        |
    阅读代码 / 搜索代码 / 修改代码 / 执行测试
        |
    生成 patch
        |
    Eval Harness 应用 patch
        |
    执行测试
        |
    得到 resolved / unresolved
```

所以 SWE-bench 更像一个 **可执行的软件工程任务集合**，而不是静态问答数据集。

这也是它适合 Agentic RL 的原因，因为它天然包含一个完整 episode：

```text
初始状态：repo at base_commit + issue
动作：Agent 的工具调用、shell 命令、文件编辑、测试运行
轨迹：trajectory / rollout / trace
结果：patch
验证：fail_to_pass / pass_to_pass
奖励：resolved / unresolved 或更细粒度 reward
```

---

## 3. SWE-bench 家族数据集关系

SWE-bench 不是单一数据集，而是一组相关数据集和扩展。

可以大致分成：

```text
SWE-bench 原始系列
  ├── SWE-bench Full
  ├── SWE-bench Lite
  └── SWE-bench Verified

SWE-bench 扩展系列
  ├── SWE-bench Multilingual
  ├── SWE-bench Pro
  ├── Multi-SWE-bench
  └── SWE-rebench / SWE-rebench V2 等后续研究数据集
```

### 3.1 SWE-bench Full

原始大集合，主要来自真实 GitHub issue / PR。

特点：

```text
优点：
  数据量较大
  真实 repo
  真实 issue
  真实开发者修复

缺点：
  Python 为主
  环境复现成本高
  部分任务质量参差不齐
  可能存在数据污染或泄漏问题
```

---

### 3.2 SWE-bench Lite

SWE-bench Lite 是更小、更适合快速实验的子集。

它适合用于：

```text
Agent Harness MVP
Sandbox 生命周期测试
Patch 采集测试
Eval Pipeline 测试
Reward Builder 测试
```

早期做 Agentic RL Infra 时，不建议直接从 Full 开始，因为 Full 的环境复现、依赖安装、超时排查成本都更高。

---

### 3.3 SWE-bench Verified

SWE-bench Verified 是人工验证过质量的子集，通常包含 500 个任务。

它更适合用于公开 baseline 对齐和标准能力评估。

可以理解为：

```text
SWE-bench Verified = 更高质量、更可靠、更适合 leaderboard 比较的 SWE-bench 子集
```

如果你要做 Agent baseline，建议优先支持：

```text
SWE-bench Lite -> SWE-bench Verified
```

---

### 3.4 SWE-bench Multilingual

SWE-bench Multilingual 是官方多语言扩展。

它主要解决原始 SWE-bench 过度偏 Python 的问题。

特点：

```text
300 个 curated software engineering tasks
42 个真实 GitHub repositories
覆盖 9 种编程语言
```

覆盖语言包括：

```text
C
C++
Go
Java
JavaScript / TypeScript
PHP
Ruby
Rust
```

它的价值是：

```text
测试 Agent 是否只会 Python
测试 Sandbox 是否支持多语言构建系统
测试 Harness 是否能抽象不同语言和不同 build tool 的 test runner
```

对你做 Agentic RL Infra 很关键，因为它会逼着你的系统支持：

```text
Java / Maven / Gradle
Go / go test
Rust / cargo test
Node / npm / pnpm / yarn
Ruby / bundle
PHP / composer / phpunit
C/C++ / cmake / make / ctest
```

---

### 3.5 SWE-bench Pro

SWE-bench Pro 是 Scale AI 推出的更难版本。

它更偏：

```text
long-horizon software engineering tasks
enterprise-level repository
更复杂依赖
更大 patch
更多文件修改
更高测试和环境复现难度
```

你可以把它理解成：

```text
SWE-bench Pro = 更难、更复杂、更接近企业级真实开发任务的 SWE-bench 风格数据集
```

相比 Verified / Lite，Pro 更适合后期验证：

```text
长上下文能力
长链路 Agent loop
复杂依赖安装
多文件修改
更大 patch
更高 eval 成本
更复杂 reward 设计
```

---

### 3.6 Multi-SWE-bench

Multi-SWE-bench 容易和 SWE-bench Multilingual 混淆。

二者区别：

```text
SWE-bench Multilingual:
  SWE-bench 官方家族的多语言扩展
  300 tasks
  42 repositories
  9 种语言

Multi-SWE-bench:
  另一个独立的多语言 issue resolving benchmark
  规模更大
  独立项目
```

---

### 3.7 SWE-rebench / SWE-rebench V2

SWE-rebench 这类后续研究更关注：

```text
自动化构造新的 SWE tasks
降低公开 benchmark 数据污染
持续生成 fresh benchmark
面向 RL 大规模训练
```

这对你有启发意义，因为你的长期目标可能不是只跑公开 benchmark，而是构建自己的：

```text
internal SWE task generation pipeline
```

---

## 4. SWE-bench Multilingual 是什么

SWE-bench Multilingual 是 SWE-bench 官方面向多语言真实软件工程任务的扩展。

它依然遵循 SWE-bench 的基本协议：

```text
Agent 得到 issue 描述
Agent 得到修复前的仓库 snapshot
Agent 修改代码
Eval Harness 用测试判断是否修复
```

它和原始 SWE-bench 最大区别是：

```text
原始 SWE-bench：主要偏 Python
SWE-bench Multilingual：覆盖多种语言和构建系统
```

因此，Multilingual 不只是模型能力更难，对底层 infra 也更难。

你需要支持：

```text
不同语言 runtime
不同依赖安装方式
不同测试命令格式
不同 build tool
不同测试结果解析方式
不同 timeout 策略
不同缓存策略
```

---

## 5. SWE-bench Pro 是什么

SWE-bench Pro 可以理解成更高难度版本。

它关注的问题包括：

```text
公开 benchmark 数据污染
任务过于简单
代码库过于小型
issue 描述过于明确
测试环境不够稳定
任务不够接近真实企业开发
```

SWE-bench Pro 的任务通常更复杂：

```text
更长的 problem statement
更大的 patch
更多文件变更
更复杂依赖
更长的 Agent 交互链路
更高 token 成本
更高执行成本
```

对你的 infra 来说，SWE-bench Pro 适合后期再接入。

推荐顺序：

```text
先跑通 Lite / Verified
再跑通 Multilingual
最后接入 Pro
```

---

## 6. SWE-bench 数据字段如何理解

一个 SWE-bench instance 里的字段不要混在一起看，应该分三类：

1. Agent 可见字段
2. Eval 专用字段
3. Infra 辅助字段

---

### 6.1 Agent 可见字段

这些字段可以给 Agent：

```text
repo
base_commit
problem_statement
hints_text    // 是否给要看具体 benchmark 协议
created_at    // 通常不重要
version       // 通常不重要
```

Agent 看到的本质是：

```text
这个仓库在这个 commit 上有一个 issue，请你修复它。
```

---

### 6.2 Eval 专用字段

这些字段不应该给 Agent：

```text
patch
test_patch
FAIL_TO_PASS
PASS_TO_PASS
```

原因：

```text
patch:
  人类开发者的 gold solution，不能泄漏给 Agent

test_patch:
  验证用 oracle tests，一般也不应该泄漏给 Agent

FAIL_TO_PASS / PASS_TO_PASS:
  精确测试名，给 Agent 会增加过拟合风险
```

---

### 6.3 Infra 辅助字段

这些字段用于 harness 调度和环境准备：

```text
language
repo_language
requirements
interface
environment image
test command spec
timeout
```

不同数据集字段不完全一样，所以你需要在自己的系统里做统一抽象。

---

## 7. 以 apache/druid 的 Multilingual case 为例

你给出的 SWE-bench Multilingual case 是：

```json
{
  "repo": "apache/druid",
  "instance_id": "apache__druid-14136",
  "base_commit": "a7d4162195a630c380d75516c24229cc23e25271",
  "problem_statement": "Zero-length interval matches too much data...",
  "hints_text": "",
  "created_at": "2023-04-20 22:54:25",
  "version": "14136",
  "FAIL_TO_PASS": [
    "org.apache.druid.timeline.VersionedIntervalTimelineTest#testOverlapSecondContainsFirstZeroLengthInterval",
    "org.apache.druid.timeline.VersionedIntervalTimelineTest#testOverlapSecondContainsFirstZeroLengthInterval2",
    "org.apache.druid.timeline.VersionedIntervalTimelineTest#testOverlapSecondContainsFirstZeroLengthInterval3"
  ],
  "PASS_TO_PASS": [
    "org.apache.druid.timeline.VersionedIntervalTimelineTest#testOverlapFirstContainsSecond",
    "org.apache.druid.timeline.VersionedIntervalTimelineTest#testOverlapSecondContainsFirst"
  ]
}
```

这个 instance 表示：

```text
repo = apache/druid
base_commit = bug 修复前的代码版本
problem_statement = GitHub issue 内容
patch = 人类开发者最终修复代码，评测时不能给 Agent
test_patch = 人类 PR 中新增/修改的测试，Eval 时使用
FAIL_TO_PASS = 修复前失败，修复后必须通过的测试
PASS_TO_PASS = 修复前通过，修复后仍然必须通过的测试
```

---

## 8. FAIL_TO_PASS 和 PASS_TO_PASS 如何执行

### 8.1 它们不是直接给 Agent 的任务列表

`FAIL_TO_PASS` 和 `PASS_TO_PASS` 不是直接给 Agent 的任务列表，而是 **Eval Harness 用来验证 Agent patch 是否正确的测试集合**。

标准流程不是：

```text
给 Agent FAIL_TO_PASS 列表
让 Agent 直接修到这些测试通过
```

而是：

```text
Step 1: checkout base_commit
Step 2: 给 Agent problem_statement
Step 3: Agent 修改源码
Step 4: 收集 Agent patch
Step 5: 重置一个干净 eval 环境
Step 6: 应用 Agent patch
Step 7: 应用 test_patch
Step 8: 运行 FAIL_TO_PASS 和 PASS_TO_PASS
Step 9: 计算 resolved / unresolved
```

---

### 8.2 FAIL_TO_PASS 的含义

`FAIL_TO_PASS` 表示：

```text
在 base_commit 上，这些测试应该失败
应用正确修复后，这些测试应该通过
```

它验证的是：

```text
Agent 是否真的修复了 issue
```

例如：

```text
org.apache.druid.timeline.VersionedIntervalTimelineTest#testOverlapSecondContainsFirstZeroLengthInterval
```

表示：

```text
测试类：org.apache.druid.timeline.VersionedIntervalTimelineTest
测试方法：testOverlapSecondContainsFirstZeroLengthInterval
```

---

### 8.3 PASS_TO_PASS 的含义

`PASS_TO_PASS` 表示：

```text
在 base_commit 上，这些测试本来就通过
应用 Agent patch 后，这些测试仍然必须通过
```

它验证的是：

```text
Agent 是否破坏了已有功能
```

也就是回归测试。

---

### 8.4 为什么 Eval 时要应用 test_patch

真实 PR 通常包含两类变更：

```text
1. 源码修复
2. 新增或修改测试
```

SWE-bench 数据集里通常拆成：

```text
patch      = 人类源码修复
test_patch = 测试变更
```

评测时：

```text
不能应用 patch
因为那是人类答案

可以应用 test_patch
因为需要用新增测试来验证 Agent 是否修复了问题
```

所以 Eval 环境是：

```text
base_commit
  + agent_patch
  + test_patch
  -> run tests
```

而不是：

```text
base_commit
  + human patch
  -> run tests
```

---

### 8.5 Druid case 的 Java / Maven 测试命令示例

对于 Java / Maven 项目，测试项：

```text
org.apache.druid.timeline.VersionedIntervalTimelineTest#testOverlapSecondContainsFirstZeroLengthInterval
```

可以转成 Maven Surefire 命令：

```bash
./mvnw test \
  -Dtest=VersionedIntervalTimelineTest#testOverlapSecondContainsFirstZeroLengthInterval
```

因为 Druid 的测试类属于 `processing` module，实际可能需要：

```bash
./mvnw -pl processing \
  -Dtest=VersionedIntervalTimelineTest#testOverlapSecondContainsFirstZeroLengthInterval \
  test
```

三个 FAIL_TO_PASS 可以分别执行：

```bash
./mvnw -pl processing \
  -Dtest=VersionedIntervalTimelineTest#testOverlapSecondContainsFirstZeroLengthInterval \
  test

./mvnw -pl processing \
  -Dtest=VersionedIntervalTimelineTest#testOverlapSecondContainsFirstZeroLengthInterval2 \
  test

./mvnw -pl processing \
  -Dtest=VersionedIntervalTimelineTest#testOverlapSecondContainsFirstZeroLengthInterval3 \
  test
```

两个 PASS_TO_PASS 可以分别执行：

```bash
./mvnw -pl processing \
  -Dtest=VersionedIntervalTimelineTest#testOverlapFirstContainsSecond \
  test

./mvnw -pl processing \
  -Dtest=VersionedIntervalTimelineTest#testOverlapSecondContainsFirst \
  test
```

也可以尝试一次执行多个方法，但工程上分开执行更容易记录每个 test case 的状态。

---

## 9. Agent Harness 和 Eval Harness 的职责边界

你应该把系统拆成两个核心部分：

```text
Agent Harness:
  负责“解题”

Eval Harness:
  负责“判题”
```

---

### 9.1 Agent Harness 输入

Agent Harness 可以使用：

```text
repo
base_commit
problem_statement
language
maybe hints_text
```

Agent Harness 不应该使用：

```text
patch
test_patch
FAIL_TO_PASS
PASS_TO_PASS
```

除非你是在做 training / debugging / oracle agent，而不是标准 benchmark evaluation。

---

### 9.2 Eval Harness 输入

Eval Harness 使用：

```text
repo
base_commit
agent_patch
test_patch
FAIL_TO_PASS
PASS_TO_PASS
test command spec
```

Eval Harness 不需要 LLM。

它应该是 deterministic execution：

```text
apply patch
run tests
parse results
compute resolved
```

---

### 9.3 为什么二者必须分开

因为 Agent 的执行环境可能是脏的：

```text
Agent 可能运行过很多命令
Agent 可能生成临时文件
Agent 可能修改测试
Agent 可能下载依赖
Agent 可能留下 target/、node_modules/、cache 等目录
```

而 Eval 环境必须尽量干净：

```text
clean repo
same base_commit
only apply agent_patch
test_patch controlled by dataset
run official tests
```

标准链路是：

```text
agent sandbox:
  base_commit -> agent 修改 -> prediction.patch

eval sandbox:
  base_commit -> apply prediction.patch -> apply test_patch -> run tests -> score
```

---

## 10. 使用 Claude Code 完成 SWE 任务的完整链路

假设我们要使用 Claude Code 解决 `apache__druid-14136`。

### 10.1 Agent 阶段

创建 sandbox：

```bash
git clone https://github.com/apache/druid.git
cd druid
git checkout a7d4162195a630c380d75516c24229cc23e25271
```

然后给 Claude Code 的 prompt 可以类似：

```text
You are solving a real software engineering task.

Repository: apache/druid
Base commit: a7d4162195a630c380d75516c24229cc23e25271

Issue:
Zero-length interval matches too much data.
On the example wikipedia dataset, this query matches all data after
2016-06-27T00:00:11.080Z, but should really match nothing.
The problem is in VersionedIntervalTimeline.lookup ...

Instructions:
- Inspect the codebase.
- Make the minimal source code changes needed.
- Run relevant tests if possible.
- Do not modify unrelated files.
- Do not change tests unless necessary for local debugging.
- When done, leave the final code changes in the working tree.
```

Claude Code 可以自己做：

```bash
grep -R "class VersionedIntervalTimeline" -n .
grep -R "lookup(" -n processing server indexing-service
./mvnw -pl processing -DskipTests compile
./mvnw -pl processing -Dtest=VersionedIntervalTimelineTest test
```

Agent 完成后，Patch Collector 收集 diff：

```bash
git diff > /outputs/apache__druid-14136.patch
```

同时保存轨迹：

```text
trajectory.jsonl
commands.log
stdout.log
stderr.log
tool_calls.jsonl
final_patch.diff
workspace_snapshot_meta.json
```

---

### 10.2 Eval 阶段

Eval Harness 应该重新开一个干净环境：

```bash
git clone https://github.com/apache/druid.git /eval/druid
cd /eval/druid
git checkout a7d4162195a630c380d75516c24229cc23e25271
```

应用 Agent patch：

```bash
git apply /outputs/apache__druid-14136.patch
```

应用 dataset 的 test_patch：

```bash
git apply /dataset/apache__druid-14136.test.patch
```

执行 FAIL_TO_PASS 和 PASS_TO_PASS 中的测试：

```bash
./mvnw -pl processing \
  -Dtest=VersionedIntervalTimelineTest#testOverlapSecondContainsFirstZeroLengthInterval \
  test
```

最终生成结果：

```json
{
  "instance_id": "apache__druid-14136",
  "patch_applied": true,
  "fail_to_pass": {
    "total": 3,
    "passed": 3,
    "failed": []
  },
  "pass_to_pass": {
    "total": 2,
    "passed": 2,
    "failed": []
  },
  "resolved": true
}
```

---

## 11. 多语言 SWE Harness 的核心抽象

如果你的 Agent Harness 要支持所有 SWE 数据集，不能写死某个语言或某个命令。

你需要一组核心抽象：

```text
Dataset Adapter
    |
TaskSpec
    |
Sandbox Runtime
    |
Agent Runner
    |
Patch Collector
    |
Eval Runner
    |
Reward Builder
```

整体架构：

```text
                  ┌──────────────────────┐
                  │ HuggingFace Dataset   │
                  │ SWE-bench / Pro / ML  │
                  └───────────┬──────────┘
                              │
                              ▼
                  ┌──────────────────────┐
                  │ Dataset Adapter       │
                  │ instance -> TaskSpec  │
                  └───────────┬──────────┘
                              │
                              ▼
                  ┌──────────────────────┐
                  │ Sandbox Runtime       │
                  │ clone + checkout      │
                  │ install deps          │
                  └───────────┬──────────┘
                              │
                              ▼
                  ┌──────────────────────┐
                  │ Agent Harness         │
                  │ run Claude Code       │
                  │ collect trajectory    │
                  └───────────┬──────────┘
                              │
                              ▼
                  ┌──────────────────────┐
                  │ Patch Collector       │
                  │ git diff -> patch     │
                  └───────────┬──────────┘
                              │
                              ▼
                  ┌──────────────────────┐
                  │ Eval Harness          │
                  │ clean env             │
                  │ apply agent_patch     │
                  │ apply test_patch      │
                  │ run F2P/P2P           │
                  └───────────┬──────────┘
                              │
                              ▼
                  ┌──────────────────────┐
                  │ Reward Builder        │
                  │ resolved / reward     │
                  └──────────────────────┘
```

---

## 12. TaskSpec / EnvSpec / RunnerSpec / EvalSpec 设计

### 12.1 TaskSpec

不要让下层 harness 直接依赖 Hugging Face 原始 JSON。

建议先转成统一 TaskSpec：

```go
type TaskSpec struct {
    DatasetName       string
    InstanceID        string

    Repo              string
    BaseCommit        string
    Language          string
    ProblemStatement  string
    HintsText         string

    GoldPatch         string // 不给 Agent
    TestPatch         string // 不给 Agent
    FailToPass        []string
    PassToPass        []string

    Requirements      string
    Interface         string

    EnvSpec           EnvSpec
    RunnerSpec        RunnerSpec
}
```

这样不同数据集都可以接入：

```text
SWE-bench Full
SWE-bench Lite
SWE-bench Verified
SWE-bench Multilingual
SWE-bench Pro
Multi-SWE-bench
内部自定义 benchmark
```

---

### 12.2 EnvSpec

EnvSpec 描述环境：

```go
type EnvSpec struct {
    Image            string
    Language         string
    RuntimeVersion   string
    SystemPackages   []string
    SetupCommands    []string
    NetworkEnabled   bool
    TimeoutSeconds   int
}
```

例子：

```yaml
language: java
runtime_version: "11"
system_packages:
  - git
  - bash
  - maven
  - openjdk-11-jdk
setup_commands:
  - ./mvnw -version
network_enabled: true
timeout_seconds: 1800
```

---

### 12.3 RunnerSpec

RunnerSpec 描述如何执行测试：

```go
type RunnerSpec struct {
    Language            string
    BuildTool           string
    WorkingDir          string
    SetupCommands       []string
    TestCommandTemplate string
    TimeoutSeconds      int
}
```

Druid case：

```yaml
repo: apache/druid
language: java
build_tool: maven
working_dir: .
module_detection: nearest_pom
test_command_template: "./mvnw -pl {{module}} -Dtest={{class_short}}#{{method}} test"
timeout_seconds: 1200
```

---

### 12.4 EvalSpec

EvalSpec 描述判题逻辑：

```go
type EvalSpec struct {
    InstanceID      string
    AgentPatchPath  string
    TestPatch       string
    FailToPass      []TestCase
    PassToPass      []TestCase
    RunnerSpec      RunnerSpec
}
```

---

## 13. 多语言测试命令如何抽象

真正难点是：

```text
test case string -> executable command
```

这个映射不是纯语言决定的，而是：

```text
language + repo + build tool + module path + test framework
```

共同决定的。

---

### 13.1 Java / Maven

测试 case：

```text
org.apache.druid.timeline.VersionedIntervalTimelineTest#testOverlapSecondContainsFirstZeroLengthInterval
```

解析为：

```text
class_full = org.apache.druid.timeline.VersionedIntervalTimelineTest
class_short = VersionedIntervalTimelineTest
method = testOverlapSecondContainsFirstZeroLengthInterval
```

命令模板：

```bash
./mvnw -pl {{module}} -Dtest={{class_short}}#{{method}} test
```

Druid 中 module 是 `processing`，所以：

```bash
./mvnw -pl processing \
  -Dtest=VersionedIntervalTimelineTest#testOverlapSecondContainsFirstZeroLengthInterval \
  test
```

---

### 13.2 如何知道 Druid 的 module 是 processing

因为测试文件路径大概是：

```text
processing/src/test/java/org/apache/druid/timeline/VersionedIntervalTimelineTest.java
```

可以推断：

```text
module = processing
```

实现方式可以有几种：

```text
方式一：使用官方 SWE-bench 的 instance spec
方式二：从 test_patch 解析测试文件路径
方式三：扫描 Maven module，找最近的 pom.xml
方式四：维护 repo-specific config
```

最稳的是 repo-specific config：

```yaml
repo: apache/druid
language: java
build_tool: maven
module_detection: nearest_pom
default_test_command: "./mvnw -pl {{module}} -Dtest={{class_short}}#{{method}} test"
```

---

### 13.3 Go

Go 测试通常是：

```bash
go test {{package}} -run '^{{method}}$'
```

RunnerSpec：

```yaml
language: go
build_tool: go
test_command_template: "go test {{package}} -run '^{{method}}$'"
```

需要解决：

```text
测试名 -> 所在 package 路径
```

---

### 13.4 Rust

Rust 测试通常是：

```bash
cargo test {{method}}
```

RunnerSpec：

```yaml
language: rust
build_tool: cargo
test_command_template: "cargo test {{method}}"
```

---

### 13.5 JavaScript / TypeScript

JS / TS 差异较大，可能是：

```bash
npm test -- {{file}} -t '{{method}}'
pnpm test {{file}} -t '{{method}}'
yarn test {{file}} -t '{{method}}'
```

RunnerSpec：

```yaml
language: typescript
build_tool: pnpm
test_command_template: "pnpm test {{file}} -t '{{method}}'"
```

---

### 13.6 Ruby

Ruby 可能是：

```bash
bundle exec ruby -Itest {{file}} -n {{method}}
```

---

### 13.7 PHP

PHP 可能是：

```bash
vendor/bin/phpunit --filter {{method}} {{file}}
```

---

### 13.8 C / C++

C / C++ 变化最大，可能涉及：

```text
cmake
make
ninja
ctest
custom test binary
```

例子：

```bash
ctest -R {{test_name}} --output-on-failure
```

所以 C / C++ 通常更依赖 repo-specific RunnerSpec。

---

## 14. Eval 结果与 Reward 设计

### 14.1 基础 EvalResult

可以定义：

```go
type EvalResult struct {
    InstanceID string

    PatchApplied bool
    Timeout      bool
    Error        string

    FailToPassTotal  int
    FailToPassPassed int
    FailToPassFailed []string

    PassToPassTotal  int
    PassToPassPassed int
    PassToPassFailed []string

    Resolved bool
}
```

---

### 14.2 Resolved 判断

严格 benchmark 下：

```text
FAIL_TO_PASS 全部通过
且
PASS_TO_PASS 全部通过
=> resolved = true
```

否则：

```text
resolved = false
```

---

### 14.3 基础 Reward

最简单：

```text
resolved = true  -> reward = 1.0
resolved = false -> reward = 0.0
```

---

### 14.4 更细粒度 Reward

如果是 RL 训练，可以设计更 dense 的 reward：

```text
reward =
  0.5 * compile_success
+ 0.3 * fail_to_pass_ratio
+ 0.1 * pass_to_pass_ratio
+ 0.1 * patch_apply_success
```

也可以加入：

```text
patch 行数
修改文件数量
测试运行次数
token 成本
执行耗时
是否有无关改动
是否修改测试文件
```

但是如果要对齐 leaderboard，最终应该报告：

```text
resolved / unresolved
```

---

## 15. SWE 数据集的工程难点

很多人以为 SWE-bench 的难点是：

```text
让 Agent 写代码
```

但工程上更大的难点通常是：

```text
让每个 instance 的环境稳定复现
```

你需要关注：

```text
repo clone 是否稳定
base_commit 是否存在
依赖源是否稳定
语言版本是否正确
系统包是否齐全
测试命令是否正确
timeout 如何设置
flaky test 如何处理
是否允许网络
依赖 cache 如何复用
Docker image 如何构建
workspace 如何隔离
日志如何采集
```

对于 Agentic RL Infra 来说，环境复现能力甚至比 Agent 本身更关键。

---

### 15.1 数据污染问题

SWE-bench 已经很热门，很多模型训练数据里可能已经见过：

```text
issue
PR
patch
commit
GitHub discussion
测试代码
```

所以公开 SWE-bench 分数不能完全代表真实能力。

后续需要支持：

```text
公开 benchmark eval
内部私有 benchmark eval
fresh benchmark eval
时间切分 benchmark eval
held-out benchmark eval
```

---

### 15.2 测试泄漏问题

如果 Agent 看到：

```text
test_patch
FAIL_TO_PASS
PASS_TO_PASS
```

它可能不是通过理解 issue 修复问题，而是针对测试过拟合。

因此标准评测里应该避免把这些字段给 Agent。

---

### 15.3 Harness 复用问题

你的平台不一定要完全重写官方 harness。

更合理的是：

```text
你的平台负责：
  sandbox lifecycle
  agent execution
  trajectory collection
  patch collection
  result storage

官方 / 兼容 harness 负责：
  test spec
  test execution
  grading
```

---

## 16. 推荐的落地路线

不要一开始就支持所有 SWE 数据集和所有语言。

建议按阶段推进。

---

### 阶段 1：只支持一个 Druid case

目标：跑通最小闭环。

硬编码：

```yaml
instance_id: apache__druid-14136
repo: apache/druid
base_commit: a7d4162195a630c380d75516c24229cc23e25271
language: java
build_tool: maven
module: processing
test_template: "./mvnw -pl processing -Dtest=VersionedIntervalTimelineTest#{{method}} test"
```

跑通：

```text
clone repo
checkout base_commit
run Claude Code
collect patch
new eval sandbox
apply patch
apply test_patch
run 5 tests
produce result.json
```

---

### 阶段 2：支持 Java Maven 通用 case

实现：

```text
parse test case:
  org.xxx.ClassName#methodName

find module:
  search src/test/java/org/xxx/ClassName.java
  nearest pom.xml
  module = relative path from repo root

command:
  ./mvnw -pl {{module}} -Dtest={{ClassName}}#{{method}} test
```

---

### 阶段 3：支持 Go Runner

实现：

```text
Go test case -> package + method
command:
  go test {{package}} -run '^{{method}}$'
```

这样你可以优先支持 Java + Go，结合你的背景更容易落地。

---

### 阶段 4：接入 SWE-bench Lite / Verified

目标：和公开 benchmark 结果对齐。

```text
Dataset Adapter
TaskSpec
Sandbox Runtime
Agent Runner
Patch Collector
Eval Harness
Reward Builder
```

---

### 阶段 5：支持 SWE-bench Multilingual 所有语言

逐步补齐：

```text
JavaMavenRunner
JavaGradleRunner
GoRunner
RustRunner
NodeRunner
RubyRunner
PHPRunner
CppRunner
```

---

### 阶段 6：接入 SWE-bench Pro

等基础能力稳定后再接入 Pro。

因为 Pro 对下面这些要求更高：

```text
复杂依赖
长链路 agent loop
更高 token 成本
更大 patch
更长 timeout
更复杂日志
更强 sandbox 复现能力
```

---

## 17. 最终认知模型

SWE-bench 系列数据集的价值不是只用于“评测模型分数”。

对 Agentic RL Infra 来说，它提供了一套真实软件工程任务协议：

```text
Task Source:
  Hugging Face / GitHub / internal issue

TaskSpec:
  repo / base_commit / problem_statement / tests

Sandbox:
  reproducible repo environment

Agent:
  Claude Code / Codex CLI / Gemini CLI / OpenHands / mini-SWE-agent

Patch:
  prediction diff

Verifier:
  apply patch + test_patch + run F2P/P2P

Reward:
  resolved / partial reward / cost-aware reward

Trajectory:
  rollout logs for SFT / RL / analysis
```

最终你要构建的不是某个单点脚本，而是一套统一抽象：

```text
Dataset Instance
    -> TaskSpec
    -> EnvSpec
    -> RunnerSpec
    -> Agent Execution
    -> Patch
    -> Eval Execution
    -> Reward
    -> Trajectory
```

一句话总结：

> SWE-bench / SWE-bench Multilingual / SWE-bench Pro 的本质是“可执行的软件工程任务数据集”。Agent Harness 负责让 Claude Code 等 Agent 在 sandbox 中解题，Eval Harness 负责在干净环境中应用 Agent patch、应用 test_patch、执行 FAIL_TO_PASS 和 PASS_TO_PASS，并产出 resolved / reward。你的 Agentic RL Infra 应该围绕 TaskSpec、EnvSpec、RunnerSpec、EvalSpec、Trajectory 和 Reward 做统一抽象，这样才能同时支持 SWE-bench Verified、Multilingual、Pro 以及未来自定义内部 benchmark。

