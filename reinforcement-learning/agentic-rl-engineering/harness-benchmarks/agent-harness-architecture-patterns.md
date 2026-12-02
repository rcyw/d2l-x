# Agent Harness 架构模式：从 Agent Loop 到可验证评测闭环

> Agent Harness 是连接 LLM Agent、工具系统、运行环境、任务数据和评测反馈的工程骨架。
> 它不直接“解题”，而是让 Agent 能在可控环境里行动，并把行动结果变成可复现、可评测、
> 可排障的结构化产物。

## 核心问题

一个可用的 Agent Harness 至少要回答四个问题：

1. Agent 在哪里运行？
2. Agent 可以使用哪些工具？
3. Agent 做出的修改或产物如何被提取？
4. 如何判断这次尝试是否成功？

如果把 LLM 看作“决策器”，那么 Harness 就是“实验室”：

- 提供任务输入。
- 准备干净环境。
- 暴露工具接口。
- 记录每一步行为。
- 提取最终产物。
- 在独立评测环境中验证结果。
- 归档日志与错误。

## 总体架构

```mermaid
flowchart LR
    D["Dataset / Task Spec"] --> O["Orchestrator"]
    M["Model Config"] --> O
    O --> R["Runtime Environment"]
    O --> A["Agent Loop"]
    A --> T["Tool Layer"]
    T --> R
    R --> P["Patch / Artifact Extraction"]
    P --> E["Evaluation Driver"]
    E --> RR["Result / Reward / Report"]
    A --> TR["Trajectory"]
    T --> TR
    E --> LOG["Logs / Diagnostics"]
    RR --> O
```

组件职责：

| 组件 | 主要职责 |
| --- | --- |
| Dataset / Task Spec | 描述任务、输入、初始状态、评测方式 |
| Orchestrator | 调度样本、合并参数、管理生命周期 |
| Runtime Environment | 提供隔离文件系统、进程、网络和资源 |
| Agent Loop | 驱动 LLM 思考、调用工具、判断是否完成 |
| Tool Layer | 把 shell、文件编辑、浏览器、检索等能力暴露给 Agent |
| Patch / Artifact Extraction | 从工作区提取候选答案，如 git patch、文件、报告 |
| Evaluation Driver | 在干净环境里验证候选答案 |
| Result / Reward / Report | 输出成功与否、分数、结构化评测信息 |
| Logs / Diagnostics | 保留可追溯证据，用于批量分析和排障 |

## 二阶段闭环

多数代码类 Agent Harness 都适合采用二阶段设计。

```mermaid
flowchart TD
    S["Task Spec"] --> P1["Phase 1: Agent Solve"]
    P1 --> W["Mutable Workspace"]
    W --> X["Extract Candidate Artifact"]
    X --> P2["Phase 2: Independent Evaluation"]
    P2 --> C["Clean Workspace"]
    C --> R["Result / Reward"]
```

### Phase 1：Agent Solve

Phase 1 是 Agent 的自由探索阶段：

- 读取任务描述。
- 查看代码或上下文。
- 修改文件。
- 执行命令。
- 运行局部测试。
- 生成最终候选答案。

这个阶段允许工作区变脏，因为 Agent 需要试错。

### Phase 2：Independent Evaluation

Phase 2 是独立评测阶段：

- 从干净环境开始。
- 只应用 Phase 1 的最终候选产物。
- 执行固定评测逻辑。
- 输出结构化结果。

这个阶段不应该复用 Phase 1 的脏工作区。否则 Agent 产生的缓存、临时依赖、环境变量、
后台进程都可能污染评测，使结果不可复现。

## 数据契约

Harness 的稳定性很大程度取决于数据契约是否清晰。

一个通用 task spec 可以包含：

```json
{
  "sample_id": "unique-task-id",
  "task_type": "code_fix",
  "prompt": "User-visible task description",
  "source": {
    "kind": "git",
    "repo": "https://example.com/org/repo.git",
    "base_revision": "abcdef123456"
  },
  "runtime": {
    "image": "registry.example.com/project/runtime:tag",
    "workdir": "/workspace/repo",
    "resources": {
      "cpu": 2,
      "memory": "4Gi"
    }
  },
  "evaluation": {
    "kind": "script",
    "command": "bash /eval/eval.sh",
    "success_exit_code": 0
  }
}
```

字段建议：

| 字段 | 说明 |
| --- | --- |
| `sample_id` | 全链路唯一标识，用于日志、产物和路由 |
| `prompt` | Agent 可见任务描述 |
| `source.repo` | 代码来源，可以是 git、对象存储、镜像内置仓库等 |
| `source.base_revision` | 初始版本，用于 checkout 和 diff |
| `runtime.image` | 运行环境镜像 |
| `runtime.workdir` | Agent 工作目录 |
| `evaluation.kind` | 评测类型，例如 script、unit-test、golden-output |
| `evaluation.command` | 评测入口 |

经验：

- 数据最好是 full-row 自包含，避免运行时到处查隐式配置。
- 评测脚本依赖的测试补丁、输入文件、环境变量应显式声明或内嵌。
- 运行镜像和评测脚本必须匹配，例如脚本调用的命令在镜像中必须存在。
- 每个样本都应能单独运行、单独复现、单独排障。

## Runtime Environment 抽象

Runtime 是 Agent 实际行动的隔离环境，可以有多种实现：

| 实现 | 适用场景 |
| --- | --- |
| 本地目录 | 快速开发和单元测试 |
| Docker 容器 | 本地或小规模评测 |
| Kubernetes Pod | 批量任务和资源调度 |
| 远端 sandbox | 大规模隔离执行 |
| MicroVM | 高隔离、多租户 |
| 浏览器环境 | Web Agent 和 UI 自动化 |

不管底层实现是什么，上层 Harness 需要的能力通常是稳定的：

```text
create(runtime_spec) -> environment
exec(command, timeout) -> stdout/stderr/exit_code
read_file(path) -> bytes/text
write_file(path, content)
list_files(path)
snapshot() / diff()
destroy()
```

设计建议：

- 上层只依赖 Runtime 接口，不依赖具体容器或集群实现。
- 所有命令都要有 timeout。
- 所有工具调用都要记录输入、输出、耗时、退出码。
- 资源规格要可配置，但任务默认值要保守。
- 清理动作要幂等，避免失败任务泄漏环境。

## 代码获取与初始化

代码任务通常有两种初始化方式。

### 方式一：运行时 clone

```bash
mkdir -p /workspace
cd /workspace
git clone https://example.com/org/repo.git repo
cd repo
git checkout <base_revision>
git clean -fdx
```

优点：

- 数据准备简单。
- 适合实验和小规模任务。

缺点：

- 依赖网络。
- 慢。
- 对大仓库和私有仓库不稳定。

### 方式二：镜像或快照内置仓库

```bash
cd /workspace/repo
git checkout <base_revision>
git clean -fdx
```

优点：

- 启动快。
- 网络依赖前移到镜像构建阶段。
- 更适合大规模评测和训练。

缺点：

- 数据准备复杂。
- 镜像和样本版本需要严格对齐。

实践建议：

- 小规模原型可以先 runtime clone。
- 稳定评测和训练建议使用预构建镜像或快照。
- 无论哪种方式，Phase 1 和 Phase 2 都必须从同一个 `base_revision` 出发。

## 工作目录契约

无论底层是本地目录、容器、远端 sandbox 还是 Pod，Agent Harness 最好给 Agent 一个稳定的
“仓库工作目录”概念。实现时可以把它抽象成：

```text
runtime_root      = /workspace
repo_dir          = /workspace/repo
artifact_dir      = /workspace/.harness/artifacts
eval_input_dir    = /workspace/.harness/eval-input
```

典型初始化命令：

```bash
set -euo pipefail

mkdir -p /workspace
mkdir -p /workspace/.harness/artifacts
mkdir -p /workspace/.harness/eval-input

cd /workspace/repo
git status --short
git rev-parse HEAD
```

如果镜像或快照里已经有仓库，Harness 只需要确认它在正确版本：

```bash
cd /workspace/repo
git fetch --all --tags || true
git checkout <base_revision>
git reset --hard <base_revision>
git clean -fdx
```

如果需要运行时 clone：

```bash
cd /workspace
git clone <repo_url> repo
cd repo
git checkout <base_revision>
git reset --hard <base_revision>
git clean -fdx
```

工作目录契约的重点不是路径本身，而是让后续所有步骤都能用同一组变量表达：

| 变量 | 用途 |
| --- | --- |
| `repo_dir` | Agent 读写和运行命令的主要目录 |
| `base_revision` | 导出 patch 的基准 |
| `artifact_dir` | 保存 patch、轨迹、报告 |
| `eval_input_dir` | Phase 2 输入，例如 model patch、测试补丁、数据文件 |

## Agent Loop

Agent Loop 是 Harness 中最像“交互系统”的部分。

```mermaid
sequenceDiagram
    participant H as Harness
    participant A as Agent
    participant L as LLM
    participant T as Tool Layer
    participant R as Runtime

    H->>A: task prompt + tool specs
    loop until finish / timeout / max iterations
        A->>L: messages
        L-->>A: action
        A->>T: tool call
        T->>R: execute / read / write
        R-->>T: observation
        T-->>A: observation
    end
    A-->>H: final state
```

常见 action：

| Action | 说明 |
| --- | --- |
| `think` | 模型内部规划或解释 |
| `read_file` / `view` | 查看文件 |
| `edit_file` | 修改文件 |
| `shell` | 执行命令 |
| `search` | 检索文件或上下文 |
| `finish` | 声明完成 |

关键设计点：

- Tool schema 要简单稳定，不要频繁变化。
- Observation 要完整、可读、可被模型继续利用。
- 大输出要截断，但必须说明截断位置和继续读取方式。
- 工具错误要清晰返回，不要吞异常。
- max iterations、wall-clock timeout、单命令 timeout 要分层控制。

## 最小 Prompt 结构

很多 Agent Harness 的 Phase 1，本质上都是给模型一个“你在一个代码仓库中”的上下文，
然后让它使用工具完成任务。可以从下面的最小 prompt 结构开始。

### System Prompt 示例

```text
You are an autonomous coding agent running inside a prepared repository.

You can inspect files, edit files, and run shell commands through the provided tools.
Your goal is to modify the repository so that it satisfies the user task.

Rules:
- Work inside the repository directory unless explicitly instructed otherwise.
- Prefer small, targeted changes.
- Use tests or lightweight checks when possible.
- Do not modify unrelated files.
- When you believe the task is complete, call the finish tool.
```

### User Prompt 示例

```text
Repository: <repo_name>
Base revision: <base_revision>
Working directory: <repo_dir>

Task:
<problem_statement>

Please inspect the repository, implement the required fix, and finish when done.
```

如果任务是代码修复，通常不需要直接要求模型“输出 patch”。更稳的方式是：

1. 让模型像开发者一样修改工作区。
2. Harness 在模型 finish 后统一执行 `git diff`。
3. Phase 2 只消费 Harness 导出的 patch。

这样可以避免模型手写 patch 时出现格式错误，也能保留完整工具轨迹。

### Prompt 中应该告诉模型什么

建议明确：

- 当前仓库是什么。
- 工作目录在哪里。
- 任务描述是什么。
- 可用工具有哪些。
- 完成时应该调用 finish。
- 可以运行测试，但要注意命令耗时。

不建议在 prompt 中塞入：

- 过多基础设施细节。
- 真实密钥或内部 endpoint。
- 评测隐藏答案。
- 与任务无关的系统实现。

## Phase 1 命令骨架

不同 Agent 和 sandbox 的实现可以不同，但 Phase 1 的固定动作通常是一样的。

```mermaid
flowchart TD
    A["Prepare repo"] --> B["Run Agent Loop"]
    B --> C["Agent edits workspace"]
    C --> D["Agent calls finish or hits limit"]
    D --> E["Collect trajectory"]
    E --> F["Extract patch"]
```

一个最小 Phase 1 runner 可以分成这些步骤。

### 1. 准备仓库

```bash
set -euo pipefail

cd <repo_dir>
git checkout <base_revision>
git reset --hard <base_revision>
git clean -fdx

git status --short
```

### 2. 暴露工具给 Agent

最小工具集合：

```text
shell(command, timeout)
read_file(path)
write_file(path, content)
edit_file(path, patch_or_operation)
finish(message)
```

Shell 工具最终还是执行命令，例如：

```bash
cd <repo_dir> && pytest -q
cd <repo_dir> && grep -R "target_symbol" -n .
cd <repo_dir> && sed -n '1,200p' path/to/file.py
```

File editor 工具最终也是文件读写，只是给模型更稳定的结构化接口：

```text
view(path, start_line, end_line)
replace(path, old_text, new_text)
insert(path, line, text)
```

### 3. Agent loop 结束条件

常见结束条件：

| 条件 | 说明 |
| --- | --- |
| `finish` | 模型显式声明完成 |
| `max_iterations` | 达到最大轮次 |
| `wall_clock_timeout` | 达到样本总时长 |
| `tool_error_budget` | 工具连续失败过多 |
| `external_cancel` | 调度层取消 |

如果达到 `max_iterations` 但工作区里已经有 patch，Harness 可以选择继续进入 Phase 2，
也可以单独分桶为 `max_iterations_with_patch`。这取决于评测策略。

### 4. 导出 patch

Phase 1 的关键收尾命令：

```bash
set -euo pipefail

cd <repo_dir>

git status --short
git add -A

git config user.email "agent@example.invalid"
git config user.name "agent"

git commit --no-verify -m "agent changes" || true
git diff --no-color <base_revision> HEAD > <artifact_dir>/model.patch

wc -c <artifact_dir>/model.patch
sha256sum <artifact_dir>/model.patch 2>/dev/null || shasum -a 256 <artifact_dir>/model.patch
```

注意：

- `git commit` 可能因为没有变更而失败，Harness 要能区分“无变更”和“git 命令异常”。
- `git diff` 必须有独立 timeout。
- patch 为空时，仍然要输出结构化失败原因。
- 如果不想 commit，也可以直接 `git diff <base_revision>`，但 commit 后 diff 通常更稳定。

## Git 作为代码类 Harness 的事实协议层

代码类 Agent Harness 表面上是在调度 LLM、工具和 sandbox，但真正把“模型尝试”变成
可复现工程实验的，往往是 git。

无论底层 runtime 是本地目录、Docker、Kubernetes Pod、远端 sandbox 还是 MicroVM，
只要任务目标是修改代码，Harness 通常都需要依赖同一组 git 语义：

- 用 `checkout` / `reset` / `clean` 恢复干净基线。
- 用 `status` / `diff` 判断 Agent 是否真正修改了工作区。
- 用 `diff` 导出候选 patch 或 artifact。
- 用 `apply` 在 Phase 2 的干净环境里验证 patch 是否可应用。
- 用 `base_revision` 绑定数据样本、镜像、源码和评测逻辑。
- 用 git 错误区分模型失败、Harness bug、数据版本不一致和评测环境问题。

因此，Git 不只是实现细节，而是代码类 Harness 的事实协议层。Harness 如果不理解这些
语义，很容易把系统问题误判成模型能力问题，或者把模型输出问题误判成 runtime 问题。

### Git Invariants

建议把下面这些约束当成代码类 Harness 的不变量：

| 不变量 | 含义 |
| --- | --- |
| Phase 1 和 Phase 2 使用同一个 `base_revision` | 防止 patch 在生成环境可用、评测环境不可用 |
| Phase 2 总是从干净工作区开始 | 防止 Phase 1 的缓存、临时文件、依赖安装污染 reward |
| Patch 由 Harness 统一提取和校验 | 尽量避免模型手写 patch 格式错误 |
| Git 命令有独立 timeout 和日志 | 避免 `git diff` / `git apply` 卡住后只表现为样本超时 |
| Git 失败要结构化分桶 | 区分空 patch、损坏 patch、base mismatch、评测脚本失败 |

最常见的干净基线命令是：

```bash
cd <repo_dir>
git checkout <base_revision>
git reset --hard <base_revision>
git clean -fdx
git status --short
```

如果 `git clean -fdx` 会删除评测必须的外部输入，应把这些输入放在仓库外的
`eval_input_dir`，或者在数据契约中明确 materialize 的时机。不要依赖 Phase 1
工作区里偶然残留的临时文件。

### Patch Normalization

Patch 是 git 协议的一种文本格式。它看起来像普通字符串，但有自己的格式细节。

实践中建议在 Harness 侧做轻量归一化和校验：

- 使用 `git diff --no-color`，避免 ANSI 颜色污染 patch。
- 文本 patch 末尾应保证有 final newline。
- 记录 patch 的字节数、sha256、头尾摘要。
- 明确是否支持 binary diff；不支持时要剥离或报出独立分桶。
- 用 `git apply --stat` 或等价方式做语法校验，再进入 Phase 2。

一个常见陷阱是：模型或远端终端传输返回的 patch 语义上完整，但末尾缺少 final newline。
这种 patch 可能会被 `git apply` 报成 `corrupt patch`。如果 Harness 不做归一化，
就会把可修复的格式兼容问题误判成模型没有生成有效答案。

推荐的最小归一化原则是保守的：

```text
if patch contains "diff --git " and patch does not end with "\n":
    append "\n"
```

这不会改变文本 patch 的语义，但可以让 Phase 1 patch 校验和 Phase 2 apply 行为保持一致。

### Patch Extraction Contract

Agent 最好不要被要求“手写最终 patch”。更稳的设计是：

1. Agent 像开发者一样修改工作区。
2. Harness 在 Agent finish 或到达终止条件后统一提取 patch。
3. Harness 保存 patch、hash、大小、摘要和 git 命令日志。
4. Phase 2 只消费这个候选 patch。

示例：

```bash
cd <repo_dir>
git status --short

git add -A
git config user.email "agent@example.invalid"
git config user.name "agent"
git commit --no-verify -m "agent changes" || true

git diff --no-color <base_revision> HEAD > <artifact_dir>/model.patch
```

需要注意：

- `git commit` 返回非 0 不一定是系统错误，可能只是没有变更。
- `git diff` 为空应分桶为 `empty_patch` 或 `no_candidate_artifact`。
- 如果达到 `max_iterations` 但已经有非空 patch，可以选择继续 Phase 2，并把结果标注为
  `max_iterations_with_patch`，避免丢掉可评测候选答案。

### Initial Dirtiness Baseline

在预构建镜像或快照内置仓库的场景里，工作区未必天然干净。镜像可能为了加速运行保留
依赖、缓存、生成目录或占位文件。如果这些文件是 untracked，又没有被 `.gitignore`
排除，就可能在 Phase 1 patch extraction 时被 `git add -A` 误纳入候选 patch。

典型问题链路：

1. Phase 1 初始工作区存在 untracked 文件。
2. Agent 并没有真正修改这个文件。
3. Harness 在收尾阶段执行 `git add -A`。
4. 初始 untracked 文件被 stage 并进入 model patch。
5. Phase 2 从同样镜像或快照启动，工作区里仍然存在该文件。
6. `git apply` 试图以 `new file` 形式创建它，失败为
   `already exists in working directory`。

这类问题容易被误判为模型生成了坏 patch，实际根因是 Harness 没有区分“初始脏状态”
和“模型产生的改动”。

一种安全做法是：在 Agent Loop 开始前记录初始 untracked 文件的路径和内容 hash，在
patch extraction 前只排除“路径仍是 untracked，且内容 hash 仍和初始一致”的文件，而不是
删除它们。这样可以最大限度避免影响 Agent 真实创建或修改过的候选答案。

```bash
cd <repo_dir>

# Agent 开始前记录初始 untracked 文件的路径和内容 hash。
# 注意 marker 文件应放在 repo 外，避免自己被 git add -A 纳入 patch。
git ls-files --others --exclude-standard -z |
  while IFS= read -r -d '' path; do
    hash="$(git hash-object -- "$path" 2>/dev/null || true)"
    if [ -n "$hash" ]; then
      printf '%s\t%s\0' "$hash" "$path"
    fi
  done > /tmp/initial-untracked-manifest.z

# ... run agent loop ...

# patch extraction 前只排除内容仍和初始一致的 untracked 文件。
if [ -s /tmp/initial-untracked-manifest.z ]; then
  : > /tmp/initial-untracked-unchanged.z

  while IFS=$'\t' read -r -d '' initial_hash path; do
    current_hash="$(git hash-object -- "$path" 2>/dev/null || true)"
    if [ -n "$current_hash" ] && [ "$current_hash" = "$initial_hash" ]; then
      printf '%s\0' "$path" >> /tmp/initial-untracked-unchanged.z
    fi
  done < /tmp/initial-untracked-manifest.z

  if [ -s /tmp/initial-untracked-unchanged.z ]; then
    # 如果 Agent 误把这些初始文件 stage 了，先只从 index 中移除，不删除工作区文件。
    xargs -0 git reset -q -- < /tmp/initial-untracked-unchanged.z

    # 让后续 git add -A 忽略这些“启动前就存在且内容未变化”的 untracked 文件。
    tr '\0' '\n' < /tmp/initial-untracked-unchanged.z |
      sed '/^$/d; s#^#/#' >> .git/info/exclude
  fi
fi

git add -A
git commit --no-verify -m "agent changes" || true
git diff --no-color <base_revision> HEAD > <artifact_dir>/model.patch
```

注意不要简单使用 `git clean -fd` 或 `git clean -fdx` 作为通用修复。它们可能删除镜像中
刻意保留的依赖、缓存或构建产物，导致 Agent 环境与评测环境不一致。更稳妥的原则是：

- 数据镜像最好保持 `<repo_dir>` 初始干净。
- 如果必须保留未跟踪文件，应在数据契约中说明。
- Harness 应记录初始 untracked baseline，最好同时记录路径和 `git hash-object`。
- marker 文件应放在 repo 外，例如 `/tmp` 或 Harness artifact 目录。
- 只按路径过滤会误伤 Agent 后续修改过的同路径文件；按 hash 过滤可以只排除“内容仍和
  初始一致”的文件。
- 这个模式默认“启动前就存在且内容未变化的 untracked 文件不是候选答案的一部分”。如果
  任务确实需要依赖这些文件，应让数据准备阶段把它们纳入 git 跟踪，或调整数据契约，而
  不是依赖 untracked 状态。
- Phase 2 不应依赖 Phase 1 的脏工作区。
- `git apply` 失败时要区分 patch 格式问题、base mismatch、初始 untracked 冲突和真正的
  模型 patch 错误。

上面的 `xargs -0 git reset -q --` 写法刻意避免依赖较新的
`git reset --pathspec-from-file`。如果运行环境可以保证 Git 版本足够新，也可以使用：

```bash
git reset -q --pathspec-from-file=/tmp/initial-untracked-unchanged.z --pathspec-file-nul
```

### Phase 2 Apply Contract

Phase 2 中 `git apply` 和评测脚本应分开执行、分开记录。

```bash
cd <repo_dir>
git checkout <base_revision>
git reset --hard <base_revision>
git clean -fdx

cp <artifact_dir>/model.patch /tmp/model.patch
git apply --verbose /tmp/model.patch

bash <eval_script_path>
```

如果 `git apply` 失败，优先检查：

| 检查项 | 典型原因 |
| --- | --- |
| `base_revision` 是否一致 | 样本、镜像或源码版本不匹配 |
| patch 是否完整 | LLM 输出截断、artifact 上传截断 |
| patch 是否缺少末尾换行 | 文本 diff 被传输层裁掉最后一个字节 |
| 文件路径是否正确 | Phase 1 / Phase 2 工作目录不同 |
| CRLF / 编码是否变化 | Windows 文本、跨平台工具链 |
| binary diff 是否被支持 | 图片、锁文件、生成物等二进制变更 |

只有 `git apply` 成功之后，`eval_script` 的非 0 退出码才更接近“候选解法没有通过测试”。
否则 reward=0 里会混入基础设施和 Harness 问题。

### Git 类失败分桶

建议把 Git 相关错误从普通 `reward=0` 中拆出来：

| 分桶 | 含义 |
| --- | --- |
| `empty_patch` | Agent 没有产生代码变更 |
| `invalid_patch_syntax` | patch 文本结构不合法 |
| `patch_apply_failed` | patch 语法合法，但无法应用到 Phase 2 基线 |
| `base_revision_mismatch` | Phase 1 / Phase 2 使用的源码版本不一致 |
| `dirty_phase2_workspace` | Phase 2 没有从干净工作区开始 |
| `artifact_extraction_failed` | patch 导出命令失败或超时 |
| `git_command_timeout` | git 命令卡住或超过预算 |

这些分桶能帮助判断问题归因：

- `invalid_patch_syntax` 更偏模型输出或 patch 传输格式。
- `patch_apply_failed` 更偏 base revision、路径或数据镜像版本。
- `dirty_phase2_workspace` 更偏 Harness 隔离问题。
- `empty_patch` 可能是模型没做题，也可能是工具层没有真正写入文件。

## Patch 与 Artifact Extraction

Agent 的最终答案不一定是文本。代码类任务通常需要从工作区提取 patch。

典型流程：

```bash
cd /workspace/repo
git add -A
git commit --no-verify -m "agent changes"
git diff --no-color <base_revision> HEAD > /tmp/model.patch
```

也可以提取其他 artifact：

- 生成的文件。
- JSON report。
- 测试结果。
- notebook。
- 浏览器录制。
- 结构化 API 输出。

经验：

- Patch extraction 要有独立 timeout，不要复用已经耗尽的 Agent loop timeout。
- `git diff` 失败时要保留 stdout、stderr、exit code。
- 空 patch 要作为一类明确失败，而不是静默当作评测失败。
- 生成 artifact 时要记录 hash、大小、路径和摘要。

## Phase 2 命令骨架

Phase 2 是“验证候选答案”的阶段。它应该从干净环境开始，只应用 Phase 1 导出的产物。

```mermaid
flowchart TD
    A["Create clean runtime"] --> B["Prepare repo at base_revision"]
    B --> C["Copy model.patch"]
    C --> D["Apply patch"]
    D --> E["Run eval command"]
    E --> F["Collect report and logs"]
```

最小命令骨架：

```bash
set -euo pipefail

cd <repo_dir>
git checkout <base_revision>
git reset --hard <base_revision>
git clean -fdx

cp <artifact_dir>/model.patch /tmp/model.patch

if [ ! -s /tmp/model.patch ]; then
  echo "model.patch is empty" >&2
  exit 2
fi

git apply /tmp/model.patch

bash <eval_script_path>
```

如果 `eval_script` 是数据样本中的字符串，可以先 materialize 到文件：

```bash
cat > /tmp/eval.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

cd /workspace/repo
./run_tests.sh
EOF

chmod +x /tmp/eval.sh
bash /tmp/eval.sh
```

推荐保存：

```bash
mkdir -p <artifact_dir>/phase2

{
  bash /tmp/eval.sh
} > <artifact_dir>/phase2/stdout.txt \
  2> <artifact_dir>/phase2/stderr.txt

exit_code=$?

cat > <artifact_dir>/phase2/report.json <<EOF
{
  "patch_successfully_applied": true,
  "exit_code": ${exit_code}
}
EOF

exit ${exit_code}
```

实现时通常会把 `git apply` 和 `eval_script` 分开记录：

| 步骤 | 失败含义 |
| --- | --- |
| `git apply` 失败 | patch 格式、base revision 或路径问题 |
| `eval_script` 退出非 0 | 测试失败、环境缺失或脚本错误 |
| `eval_script` timeout | 测试过慢、死锁或资源不足 |

## Evaluation Driver

Evaluation Driver 把候选产物变成可判断结果。

```mermaid
flowchart TD
    A["Candidate Artifact"] --> B["Clean Runtime"]
    B --> C["Apply Artifact"]
    C --> D["Run Evaluation"]
    D --> E{"Success?"}
    E -->|yes| F["reward=1 / resolved=true"]
    E -->|no| G["reward=0 / resolved=false"]
    D --> H["stdout / stderr / report"]
```

常见评测方式：

| 类型 | 说明 |
| --- | --- |
| `script` | 运行用户提供脚本，按退出码判定 |
| `unit_test` | 执行指定测试集合 |
| `golden_output` | 比较输出和标准答案 |
| `static_check` | lint、type check、安全扫描 |
| `human_review` | 人工审核或延迟标注 |
| `model_judge` | 模型裁判，适合主观任务，但要谨慎 |

脚本评测建议：

```bash
#!/usr/bin/env bash
set -euo pipefail

cd /workspace/repo
git apply /tmp/model.patch

./run_tests.sh
```

退出码契约：

| exit code | 含义 |
| ---: | --- |
| `0` | 评测通过 |
| 非 `0` | 评测失败 |

注意：

- 脚本失败不一定是模型错，也可能是环境缺命令、依赖缺失或评测脚本自身错误。
- Evaluation Driver 应尽量输出结构化 report，而不是只留一段日志。
- Gold patch smoke 是验证评测环境的最小闭环。

## 轨迹与可观测性

一个 Harness 是否可维护，关键看失败时能不能定位。

推荐至少保存：

| 产物 | 用途 |
| --- | --- |
| `trajectory.json` | 完整 Agent 行为轨迹 |
| `messages.jsonl` | LLM 请求与响应，敏感字段脱敏 |
| `tool_calls.jsonl` | 工具调用、耗时、退出码 |
| `model.patch` | 候选代码变更 |
| `eval_stdout.txt` | 评测 stdout |
| `eval_stderr.txt` | 评测 stderr |
| `report.json` | 结构化评测结果 |
| `metadata.json` | 模型、参数、镜像、资源、版本 |

推荐记录的指标：

- Agent steps。
- LLM 调用次数。
- LLM 总耗时。
- 工具调用次数。
- shell 命令失败次数。
- patch 大小。
- Phase 1 耗时。
- Phase 2 耗时。
- 失败类型。

## 失败分桶

```mermaid
flowchart TD
    A["Task finished"] --> B{Runtime started?}
    B -->|no| B1["runtime_start_failed"]
    B -->|yes| C{LLM responded?}
    C -->|no| C1["llm_error"]
    C -->|yes| D{Tool layer healthy?}
    D -->|no| D1["tool_error"]
    D -->|yes| E{Candidate extracted?}
    E -->|no| E1["artifact_extraction_failed"]
    E -->|yes| F{Evaluation ran?}
    F -->|no| F1["evaluation_infra_failed"]
    F -->|yes| G{Evaluation passed?}
    G -->|yes| G1["resolved"]
    G -->|no| H{Environment issue?}
    H -->|yes| H1["data_or_runtime_issue"]
    H -->|no| H2["model_solution_incorrect"]
```

常见分桶：

| 分桶 | 例子 | 处理方式 |
| --- | --- | --- |
| `runtime_start_failed` | 镜像拉取失败、资源不足 | 修基础设施或资源配置 |
| `llm_error` | 超时、限流、Bad Gateway | 修模型服务或限流策略 |
| `tool_error` | 文件读取不返回内容、shell 卡住 | 修工具协议 |
| `artifact_extraction_failed` | patch 为空、diff 超时 | 修 Harness |
| `evaluation_infra_failed` | 评测脚本命令不存在 | 修数据或镜像 |
| `model_solution_incorrect` | 测试正常执行但失败 | 模型能力或提示问题 |
| `resolved` | 全部通过 | 记录成功样本 |

## 资源与超时策略

建议分层设置：

| 层级 | 示例 |
| --- | --- |
| 全局样本 timeout | 单个样本最多运行多久 |
| Agent loop timeout | Phase 1 可用时间 |
| 单工具 timeout | shell / browser / file operation 的最大时间 |
| Patch extraction timeout | Agent 结束后提取产物的时间 |
| Evaluation timeout | Phase 2 评测时间 |

重要经验：

- Patch extraction 需要保留独立预算。
- Evaluation timeout 不应无限大，否则批量任务会被少量坏样本拖住。
- 训练场景谨慎使用 retry；retry 可能掩盖系统错误并扭曲轮次统计。
- 资源 request 和 limit 要分开设计，避免调度压力和运行峰值互相污染。

## 最小实现接口

一个可复用 Harness 可以从这些接口开始：

```python
class Runtime:
    def exec(self, command: str, timeout: int) -> "CommandResult": ...
    def read_file(self, path: str) -> bytes: ...
    def write_file(self, path: str, content: bytes) -> None: ...
    def destroy(self) -> None: ...


class Agent:
    def run(self, task: "TaskSpec", runtime: Runtime) -> "Trajectory": ...


class ArtifactExtractor:
    def extract(self, runtime: Runtime, task: "TaskSpec") -> "Artifact": ...


class Evaluator:
    def evaluate(self, task: "TaskSpec", artifact: "Artifact") -> "EvalResult": ...
```

最小闭环：

```python
def run_case(task: TaskSpec, model_config: ModelConfig) -> EvalResult:
    phase1_runtime = runtime_factory.create(task.runtime)
    try:
        trajectory = agent.run(task, phase1_runtime)
        artifact = artifact_extractor.extract(phase1_runtime, task)
    finally:
        phase1_runtime.destroy()

    phase2_runtime = runtime_factory.create(task.runtime)
    try:
        result = evaluator.evaluate(task, artifact, phase2_runtime)
    finally:
        phase2_runtime.destroy()

    result.attach(trajectory=trajectory, artifact=artifact.metadata)
    return result
```

## 实现 Checklist

### 第一阶段：单样本跑通

- 定义 task spec。
- 启动 runtime。
- 让 Agent 能读取文件和执行命令。
- 能提取 patch 或 artifact。
- 能执行评测脚本。
- 能输出 reward。

### 第二阶段：可排障

- 保存 trajectory。
- 保存 LLM 请求和响应。
- 保存 tool calls。
- 保存 patch。
- 保存 Phase 2 stdout / stderr / report。
- 错误分桶。

### 第三阶段：批量运行

- 支持并发。
- 支持样本级 timeout。
- 支持失败样本重跑。
- 支持断点续跑。
- 支持结果汇总。

### 第四阶段：生产化

- 资源隔离。
- 镜像预热。
- 任务队列。
- 分布式调度。
- 日志和 artifact 上传。
- 成本和容量监控。

## Gold Patch Smoke

在代码类任务中，Gold Patch Smoke 非常重要。

目的：

- 证明 Phase 2 评测链路是对的。
- 证明镜像里有必要依赖。
- 证明评测脚本可以正确区分通过和失败。

流程：

```mermaid
flowchart LR
    G["Gold Patch"] --> C["Clean Runtime"]
    C --> A["Apply Gold Patch"]
    A --> E["Run Eval"]
    E --> R["Expect reward=1"]
```

如果 gold patch 都无法通过，说明不要急着分析模型，应该先修评测环境或数据。

## 设计原则

1. Harness 不替模型做题，只保证实验可执行、可复现、可评测。
2. Phase 1 和 Phase 2 隔离，避免脏环境污染 reward。
3. 数据契约尽量自包含。
4. 工具 observation 要可靠，模型看到的反馈决定后续行为。
5. 所有外部调用都要有 timeout。
6. patch / artifact extraction 要有独立预算。
7. 失败要能分桶，不要只给一个 `reward=0`。
8. 先做 gold patch smoke，再跑真实模型。
9. 先跑单样本，再跑小批量，最后跑全量。
10. retry 要谨慎，不能掩盖系统性问题。

## 推荐推进路径

```mermaid
flowchart TD
    A["Define task spec"] --> B["Run one gold patch"]
    B --> C["Run one model case"]
    C --> D["Run 5-case smoke"]
    D --> E["Run 16-case regression"]
    E --> F["Run full dataset"]
    F --> G["Analyze failures by bucket"]
    G --> H["Fix harness / data / runtime"]
    H --> D
```

这条路径的优点是：每一层都能回答一个具体问题。

| 阶段 | 回答的问题 |
| --- | --- |
| one gold patch | 评测环境是否可信 |
| one model case | Agent loop 是否闭环 |
| 5-case smoke | 多语言/多镜像是否有明显环境问题 |
| 16-case regression | 并发、日志、资源是否稳定 |
| full dataset | 真实效果和失败分布如何 |

## 结语

Agent Harness 的难点不在于把 LLM 接进来，而在于把一次“模型尝试”变成工程上可信的实验：

- 输入可追溯。
- 环境可复现。
- 工具可解释。
- 产物可提取。
- 评测可独立。
- 失败可分桶。

只要这几个原则成立，底层 runtime 可以替换，模型可以替换，任务类型也可以扩展。
这就是 Agent Harness 最值得复用的架构价值。
