# Agent Harness 工程中的 SWE-bench 评测对齐与 Sandbox 等价性验证

## 1. 背景与问题

最近在做 Agent Harness 工程时，一个典型场景是：

- 使用不同 Agent 跑 SWE-bench / Terminal-Bench 等评测集；
- 后续基于这个 Agent Harness 评测内部模型；
- 再进一步用于 RL 训练中的 trajectory 采集、reward 计算、Pass Rate 打标和失败 case 回流；
- 当前工程可能基于 OpenHands 改造，但底层不再使用 OpenHands 原生 Docker sandbox，而是对接公司内部的 sandbox 平台。

因此会遇到一个核心问题：

> 如果我基于 OpenHands 改造 Agent Harness，只是把底层 Docker sandbox 替换成内部 sandbox 平台，那么我如何证明这个 Agent Harness 工程本身是可信的？

一个自然的想法是：

> 使用一个公开模型，例如 GLM-5，在 SWE-bench Verified 的 500 个 case 上做评测。因为公开 OpenHands + Docker + SWE-bench Verified 已经有相对明确的榜单结果，所以改造后的工程也应该跑出接近的分数。

这个判断方向是正确的。

但工程上需要进一步细化：

- 不能只看总分是否接近；
- 还要看每个 case 的 pass/fail 矩阵是否接近；
- 还要看失败原因、轨迹行为、sandbox 日志、verifier 日志是否可解释；
- 还要区分是模型能力差异、Agent Loop 差异、prompt 差异，还是 sandbox / verifier / test runner 差异。

因此，这类工作本质上不是简单的“跑榜”，而是：

> Agent Harness Calibration / Evaluation Parity / Sandbox Equivalence Check

也就是评测框架校准、评测结果对齐、sandbox 等价性验证。

---

## 2. 先校正术语：Agent Harness，不是 Agent Hardness

这里的术语应该是 **Agent Harness**。

Harness 在工程里通常表示“测试夹具 / 执行框架 / 评测框架”。

在 Agent Benchmark / Agentic RL 场景中，Agent Harness 通常负责：

- 加载 benchmark dataset；
- 为每个 instance 创建 sandbox；
- 初始化 repo、依赖和测试环境；
- 启动 agent loop；
- 把模型输出转成工具调用；
- 执行 shell / file edit / browser / search 等工具；
- 记录 trajectory；
- 收集 patch；
- 调用 verifier；
- 产出 pass/fail / reward / metrics。

可以简单理解为：

```text
Benchmark Dataset
        |
        v
Agent Harness
        |
        +--> Agent Loop
        +--> Model Client
        +--> Tool Runtime
        +--> Sandbox Runtime
        +--> Verifier / Reward
        +--> Trajectory Collector
```

---

## 3. 你现在要证明的不是“模型能力”，而是“工程实现等价”

一个典型 SWE Agent 系统可以拆成四层：

```text
Model API / LLM Serving
        |
Agent Loop / Planner / Tool Use / File Edit / Shell Action
        |
Harness / Eval Runner / Dataset Loader / Result Collector
        |
Sandbox Runtime / Workspace / Git Repo / Test Runner / Verifier
```

如果你基于 OpenHands 改造，只是替换底层 sandbox，那么变化大概是：

```text
OpenHands 原始方式：
Agent Loop -> OpenHands Docker Sandbox -> SWE-bench repo/test/verifier

你们内部方式：
Agent Loop -> Internal Sandbox Platform -> SWE-bench repo/test/verifier
```

所以当前阶段最重要的目标不是证明：

```text
GLM-5 强不强
SWE-bench 准不准
内部模型能不能打榜
RL 能不能提升模型
```

而是证明：

```text
在 Agent Loop、prompt、model、采样参数、任务集、verifier、timeout、max step 基本一致的情况下，
把 sandbox 从 OpenHands Docker 换成内部 sandbox 后，最终 resolved 结果没有明显偏移。
```

这就是 **Harness parity**。

---

## 4. 为什么要用已有榜单模型做校准？

因为你需要一个外部参照系。

如果某个公开模型已经在公开 benchmark 上跑过，并且有公开结果，那么它可以作为你的工程校准基线。例如：

```text
GLM-5 + OpenHands + SWE-bench Verified
Qwen + OpenHands + SWE-bench Verified
Claude / GPT + SWE-bench Verified
DeepSeek / Kimi / MiniMax + SWE-bench family
```

用公开模型做校准的价值是：

1. **有已知结果可参考**
   - 公开 leaderboard 或模型 release note 中通常会声明 benchmark score。

2. **能区分模型问题和 harness 问题**
   - 如果公开组合已经有稳定结果，而你跑出来差很多，大概率是 harness / sandbox / verifier / prompt / 配置存在差异。

3. **方便做 regression test**
   - 后续每次修改 sandbox、tool schema、日志截断、timeout 策略，都可以重新跑一小批固定 case，观察是否破坏 baseline。

4. **为内部模型评测建立可信基线**
   - 只有 harness 本身可信，内部模型评测结果才可信。

但是要注意：

> 不能只说“某模型公开分数是 X，所以我的工程也必须跑到 X”。

更严谨的说法应该是：

```text
找到一个可复现 baseline：

- OpenHands commit
- benchmark commit
- dataset split
- instance_id 列表
- prompt 模板
- model endpoint
- temperature
- top_p
- max tokens
- max steps
- timeout
- Docker image
- verifier 版本

然后在这个 baseline 下，先跑 upstream OpenHands + Docker，
再跑 Internal Sandbox 版本，比较两者差异。
```

---

## 5. 不同 Agent / Harness 下，同一个模型的分数一定会有差异

这点非常重要。

同一个模型，在不同 Agent Harness 下的 SWE-bench 分数可能不同，原因包括：

- prompt 不同；
- system message 不同；
- tool schema 不同；
- shell observation 截断方式不同；
- 文件编辑工具语义不同；
- 最大步数不同；
- retry 策略不同；
- patch 提取逻辑不同；
- test runner 不同；
- sandbox 环境不同；
- timeout 不同；
- 模型采样参数不同；
- 模型服务后端不同；
- 是否使用多轮 rollout / review / critic / voting 不同。

因此，公开 leaderboard 上的分数不能脱离上下文理解。

正确比较方式应该是：

```text
同一个 benchmark
同一个 instance set
同一个 model endpoint
同一个 prompt
同一个 agent commit
同一个 tool schema
同一个 max step
同一个 timeout
同一个 verifier
不同 sandbox backend
```

这样才是在比较 sandbox 替换是否引入偏差。

---

## 6. 正确的 Agent Harness 开发与校准流程

### 6.1 Phase 0：明确工程边界

第一阶段只建议改一件事：

```text
只替换 sandbox backend，
不改 Agent Loop，
不改 prompt，
不改工具语义，
不改 verifier，
不改 dataset。
```

也就是说，先让内部 sandbox 尽量模拟 OpenHands Docker sandbox 的行为。

内部 sandbox 至少需要支持：

```text
create workspace
checkout repo
apply setup
run shell command
edit file
read file
list file
collect patch
run tests
return stdout/stderr/exit code
cleanup
```

不要一开始同时改很多东西。

如果你同时修改了 prompt、tool schema、sandbox、verifier、timeout，那么分数变化后无法定位原因。

---

### 6.2 Phase 1：Harness 基础能力单测

在跑 SWE-bench 之前，先验证 Agent Harness 的基础工具能力。

建议至少覆盖：

```text
shell exec test
file read test
file write test
file edit test
large output test
timeout test
exit code test
stdout/stderr capture test
working directory test
environment variable test
artifact collection test
cleanup test
```

这一步的目标是确认你的 internal sandbox backend 能满足 agent loop 对工具层的基本假设。

例如 shell 工具需要保证：

```text
输入：command + cwd + env + timeout
输出：stdout + stderr + exit_code + timeout_status + duration
```

文件工具需要保证：

```text
路径语义一致
换行符一致
权限错误可解释
大文件行为可控
文件不存在时返回明确错误
```

---

### 6.3 Phase 2：Sandbox verifier test

正式跑 agent 之前，先做非模型测试。

建议至少跑三类 baseline：

#### 1. Empty Patch Baseline

不修改代码，直接跑 verifier。

```text
checkout base_commit
不应用任何 patch
直接 run verifier
```

预期：

```text
大部分 case 应该失败。
```

如果很多 case 意外通过，需要检查：

- test_patch 是否应用正确；
- verifier 是否真的执行了；
- 测试命令是否跑完整；
- 结果解析是否错误。

#### 2. Gold Patch Baseline

应用 SWE-bench 自带 reference patch / gold patch，再跑 verifier。

```text
checkout base_commit
apply gold patch
run verifier
```

预期：

```text
绝大多数 case 应该通过。
```

如果 gold patch 不能稳定通过，说明：

- repo checkout 可能不对；
- base_commit 可能不对；
- dependency setup 可能不对；
- test command 可能不对；
- sandbox 环境可能不对；
- verifier 可能不对。

在这种情况下，继续跑 agent 没有意义。

#### 3. Known Bad Patch Baseline

应用一个明显错误的 patch。

预期：

```text
应该失败。
```

这个用于验证 verifier 不会产生 false positive。

---

### 6.4 Phase 3：跑 upstream OpenHands + Docker baseline

在改造后的 internal sandbox 之前，应该先在自己的环境里跑一版 upstream baseline。

例如：

```text
OpenHands upstream
+
OpenHands Docker sandbox
+
同一个模型
+
SWE-bench Verified subset
```

一开始不需要直接跑 500 个 case，可以分层：

```text
5 个 case：smoke test
20 ~ 50 个 case：开发验证集
100 个 case：稳定性验证
500 个 case：正式回归
```

这一步要保存完整产物：

```text
case_id -> pass/fail
case_id -> patch.diff
case_id -> trajectory.jsonl
case_id -> tool_calls.jsonl
case_id -> test.log
case_id -> sandbox.log
case_id -> model_io.jsonl
case_id -> token/cost/time
```

不要只保存总分。

总分太粗，无法排查问题。

---

### 6.5 Phase 4：只替换 sandbox，跑 internal sandbox 版本

然后保持其他变量不变，只替换：

```text
OpenHands Docker Runtime
```

为：

```text
Internal Sandbox Runtime
```

再跑同一批 case。

对比方式应该是 case-level 的：

```text
case_id | upstream_result | internal_result | diff_type
-------------------------------------------------------
A       | pass            | pass            | same_pass
B       | fail            | fail            | same_fail
C       | pass            | fail            | regression
D       | fail            | pass            | suspicious_gain
```

最需要关注的是：

```text
upstream pass, internal fail
```

这类是明确 regression candidate。

但也要关注：

```text
upstream fail, internal pass
```

这不一定是好事。它可能说明：

- internal sandbox 环境更宽松；
- 测试没跑完整；
- verifier 结果解析错误；
- 依赖版本不同；
- timeout 策略不同；
- workspace 被污染；
- 也可能是真的 agent 因环境差异走出了不同成功路径。

因此，suspicious gain 也需要排查。

---

### 6.6 Phase 5：Full 500 regression

当小样本对齐后，再跑 SWE-bench Verified 500 cases。

正式回归时需要记录：

```text
resolved_count
resolved_rate
case-level result matrix
regression_count
suspicious_gain_count
infra_error_rate
verifier_error_rate
avg_steps
avg_runtime
avg_tokens
avg_cost
patch_apply_success_rate
test_timeout_rate
flaky_case_rate
```

最终输出不应该只是：

```text
Internal Sandbox: 362/500
```

而应该是：

```text
OpenHands Docker baseline: 365/500
Internal Sandbox backend: 362/500
总分差异: -0.6 percentage point
same_pass: xxx
same_fail: xxx
regression: x
suspicious_gain: y
infra_error: z
主要差异原因: timeout / dependency / stdout truncation / file permission
```

---

### 6.7 Phase 6：Multi-model regression

一个模型跑通后，建议再引入多个模型做回归。

例如：

```text
GLM-5
Qwen
DeepSeek
Kimi
MiniMax
Claude / GPT 作为强模型参考
```

为什么需要 multi-model？

因为不同模型对环境差异的敏感度不同。

有些模型特别依赖 shell observation，有些模型更依赖文件编辑工具，有些模型更容易受 timeout 和长日志截断影响。

多模型回归可以帮助你发现：

```text
这是某个模型的随机波动，
还是 harness / sandbox 的系统性问题。
```

---

### 6.8 Phase 7：进入内部模型评测和 RL readiness

只有当 harness 校准通过后，才适合进入：

```text
内部模型评测
trajectory 采集
Pass Rate 打标
失败 case 回流
SFT 数据构造
RL 数据准入
reward 建模
训练闭环
```

因为 RL 训练依赖 reward，而 SWE 类任务中的 reward 很大程度来自 verifier。

链路通常是：

```text
agent trajectory -> patch -> test/verifier -> pass/fail -> reward
```

如果 harness 有 bug，那么模型学到的不是“如何修代码”，而是“如何适应 harness bug”。

---

## 7. “分数接近”应该怎么定义？

对于 SWE-bench Verified 这种 500 case 集合，不能要求每次完全一样。

原因包括：

```text
LLM 本身有随机性
模型服务可能有 backend 差异
temperature / top_p 会影响输出
工具观察内容可能略有不同
timeout 和执行速度会影响 agent 决策
网络、依赖安装、缓存状态会影响任务
```

可以先设一个经验阈值：

```text
总分差异 <= 2 ~ 3 个百分点：通常可以接受，但仍要看 case-level diff
总分差异 3 ~ 5 个百分点：需要重点排查
总分差异 > 5 个百分点：大概率存在 harness / sandbox / verifier / prompt / tool 行为差异
```

但比总分更重要的是 **paired diff**。

例如：

```text
Baseline: 365/500
Internal: 363/500
```

看起来只差 2 个 case，很好。

但如果实际是：

```text
baseline pass, internal fail: 45 个
baseline fail, internal pass: 43 个
```

这就很危险。

因为总分接近只是互相抵消出来的，说明两套系统行为差异很大。

更理想的结果是：

```text
baseline pass, internal fail: 很少
baseline fail, internal pass: 少量，并且可以解释
same_pass + same_fail 占绝大多数
```

所以最终要看：

```text
总分接近
+
per-instance 对齐
+
失败原因可解释
+
轨迹行为接近
+
verifier 稳定
+
sandbox 行为可复现
```

---

## 8. 只看 leaderboard 分数是不够的

公开 leaderboard 很有价值，但它主要用于外部比较。

内部做 Agent Harness 工程，必须额外记录这些信息：

```text
模型版本
模型服务端实现
采样参数
prompt 模板
agent commit
benchmark commit
dataset version
instance_id 列表
sandbox image digest
依赖安装方式
timeout
max iterations
max tokens
工具 schema
observation 截断策略
patch 提取逻辑
verifier 版本
```

否则下面这些结论都不严谨：

```text
GLM-5 官网是 77.8，我跑出来 75，所以我工程没问题。
GLM-5 官网是 77.8，我跑出来 70，所以我工程有问题。
GLM-5 官网是 77.8，我跑出来 80，所以我工程更好。
```

更严谨的结论应该是：

```text
在相同 OpenHands commit、相同 SWE-bench Verified 500 instances、相同模型 endpoint、
相同 prompt、相同采样参数、相同 timeout、相同 verifier 下，
Docker sandbox baseline 为 X，Internal sandbox 为 Y。
两者总分差异为 Z，case-level regression 为 N 个，
主要差异集中在依赖安装 / timeout / 文件权限 / test flakiness 等类别。
```

---

## 9. 替换 sandbox 后最容易导致分数漂移的地方

### 9.1 镜像和依赖环境不一致

SWE-bench 很依赖 repo 的历史环境。

不同的版本都可能导致测试结果不同：

```text
Python
pip
conda
Node.js
npm / pnpm / yarn
Java
Maven / Gradle
Rust
gcc / clang
系统包
OpenSSL
SQLite
locale
timezone
```

需要尽量对齐：

```text
base image
Python version
Node version
Java version
Rust version
系统包
pip index
网络访问策略
缓存策略
locale
timezone
ulimit
用户权限
工作目录
```

---

### 9.2 checkout / patch / test 顺序不一致

标准流程通常类似：

```text
clone repo
checkout base_commit
install dependencies
agent modifies files
extract patch
apply patch to clean repo
run test_patch / verifier
collect result
```

如果 internal sandbox 复用 workspace，或者 checkout 不是 clean state，很容易污染结果。

需要确保：

```text
每个 case 的 workspace 干净
base_commit 正确
patch 提取正确
测试在 clean repo 上执行
历史文件不会污染当前 case
```

---

### 9.3 timeout 行为不同

OpenHands Docker 和内部 sandbox 的 timeout 语义可能不一样。

需要明确：

```text
命令级 timeout
case 级 timeout
agent loop timeout
test timeout
idle timeout
sandbox lifetime timeout
CPU throttling
memory OOM 行为
kill signal 行为
超时后是否返回 partial output
```

同一个 case，在一个环境里可能只是慢，在另一个环境里可能直接被 kill。

---

### 9.4 stdout / stderr / exit code 采集不一致

Agent 很依赖 shell observation。

下面这些差异都会影响模型下一步行为：

```text
stdout 最大长度
stderr 是否合并
exit code 是否返回
命令超时时是否返回 partial output
ANSI control character 是否保留
长日志是从头截断还是从尾截断
是否保留换行
是否保留当前工作目录信息
```

对 coding agent 来说：

```text
observation 差异就是 prompt 差异。
```

---

### 9.5 文件编辑工具语义不一致

文件编辑工具的细节也会影响 agent 行为。

例如：

```text
replace 是否要求唯一匹配
换行符是否保留
文件不存在时是否自动创建
路径是否允许越界
权限错误如何返回
大文件是否截断
symlink 如何处理
二进制文件如何处理
```

这些差异都会改变 agent trajectory。

---

### 9.6 网络策略不一致

有些任务在安装依赖时需要网络，有些评测希望尽量 hermetic。

需要明确：

```text
是否允许出网
是否使用内部镜像源
是否缓存 pip/npm/maven
是否允许访问 GitHub
DNS 是否稳定
网络失败如何返回
是否有代理
是否有速率限制
```

网络差异会导致分数波动，也会影响可复现性。

---

### 9.7 用户权限和文件权限不同

例如：

```text
root vs non-root
workspace owner
umask
可执行权限
临时目录权限
home 目录位置
shell 默认用户
sudo 是否可用
```

这些细节会影响依赖安装、测试执行和 agent 文件操作。

---

### 9.8 资源规格不同

需要对齐：

```text
CPU 核数
内存大小
磁盘空间
磁盘 IO
进程数限制
文件描述符限制
网络带宽
```

某些 case 在资源较小环境中可能超时或 OOM。

---

## 10. 推荐的 Agent Harness 准入流程

可以把 Agent Harness 的准入设计成下面这样：

```text
Phase 0: Harness unit test
  - tool call contract test
  - shell exec test
  - file read/write/edit test
  - timeout test
  - artifact collection test

Phase 1: Sandbox verifier test
  - empty patch baseline
  - gold patch baseline
  - known bad patch baseline
  - test log parsing test

Phase 2: Upstream baseline
  - OpenHands + Docker + public model + SWE-bench small subset
  - 保存 case-level result matrix

Phase 3: Internal sandbox parity
  - OpenHands + Internal Sandbox + same model + same subset
  - 对比 per-instance pass/fail
  - 对比 trajectory / patch / test log

Phase 4: Full 500 regression
  - SWE-bench Verified 500 cases
  - 统计总分、case diff、失败分类、成本、耗时

Phase 5: Multi-model regression
  - GLM-5
  - Qwen / DeepSeek / Kimi 等开源或可调用模型
  - Claude / GPT 等强模型作为上界参考

Phase 6: Internal model evaluation
  - 接入内部模型
  - 固定 Harness 版本
  - 固定 benchmark manifest
  - 出内部模型榜单

Phase 7: RL readiness
  - trajectory schema 固化
  - reward / verifier 版本固化
  - pass rate label 准入
  - 失败 case 回流
  - 数据污染检查
```

---

## 11. 为什么 RL 训练前一定要先做 Harness 对齐？

RL 训练依赖 reward。

在 SWE 类任务中，reward 通常来自 verifier：

```text
agent trajectory
      |
      v
patch
      |
      v
test / verifier
      |
      v
pass / fail
      |
      v
reward
```

如果 harness 不稳定，会出现：

```text
verifier 没跑完整 -> false positive reward
timeout 太短 -> false negative reward
workspace 污染 -> reward 不稳定
测试依赖缺失 -> 大量无效失败
observation 截断异常 -> agent 行为异常
patch 提取错误 -> 明明修对了但判错
```

这会导致模型学到错误信号。

RL 阶段最怕的是 reward 不可信。

所以顺序应该是：

```text
先证明 eval harness 可信
再用它评测内部模型
再用它产生 trajectory
再做 pass rate 打标
再做 RL 数据准入
最后进入训练闭环
```

不要一上来就在不稳定 harness 上大规模 rollout。

否则后面的 trajectory、reward、pass rate、失败回流数据都会被污染。

---

## 12. 推荐沉淀 Benchmark Manifest

每一次正式评测都应该生成一个 manifest。

示例：

```yaml
benchmark:
  name: swe-bench-verified
  split: verified
  num_instances: 500
  instance_ids_file: swebench_verified_500.txt

agent:
  name: openhands-derived-agent
  agent_commit: xxx
  prompt_version: xxx
  tool_schema_version: xxx
  max_iterations: 100
  observation_truncation: tail_20000_chars

model:
  name: glm-5
  endpoint: internal-or-public
  temperature: 0.7
  top_p: 0.95
  max_new_tokens: 16384
  context_window: 200k

sandbox:
  backend: internal-sandbox
  version: xxx
  image_digest: sha256:xxx
  cpu: 4
  memory: 16Gi
  network: restricted
  timeout_per_command: 300s
  timeout_per_case: 3600s

verifier:
  version: xxx
  test_runner: swebench-harness
  log_parser_version: xxx

outputs:
  trajectory: true
  patch: true
  test_log: true
  model_io: true
  sandbox_log: true
```

这个 manifest 后续可以用于：

```text
模型版本治理
RL 数据准入
榜单评测对齐
失败 case 回流
消融实验
竞对模型评测
Pass Rate 打标
trajectory 数据质检
```

---

## 13. 推荐记录的核心指标

不要只看 pass rate。

建议至少记录：

### 13.1 结果类指标

```text
resolved_rate
resolved_count
unresolved_count
regression_count
suspicious_gain_count
same_pass_count
same_fail_count
```

### 13.2 Infra 类指标

```text
sandbox_create_success_rate
sandbox_create_latency
sandbox_command_error_rate
sandbox_timeout_rate
workspace_cleanup_success_rate
infra_error_rate
```

### 13.3 Verifier 类指标

```text
verifier_success_rate
verifier_error_rate
verifier_timeout_rate
patch_apply_success_rate
test_timeout_rate
flaky_case_rate
```

### 13.4 Agent 行为类指标

```text
avg_steps
avg_shell_calls
avg_file_edits
avg_read_file_calls
avg_runtime
avg_tokens
avg_cost
max_context_usage
observation_truncation_count
```

### 13.5 数据产物类指标

```text
trajectory_saved_rate
patch_saved_rate
test_log_saved_rate
model_io_saved_rate
sandbox_log_saved_rate
artifact_integrity_rate
```

---

## 14. 推荐看板形态

一个成熟的 Agent Harness 看板可以长这样：

```text
Model | Agent | Sandbox  | Benchmark | Resolved | Infra Error | Verifier Error | Avg Cost | Avg Time
GLM-5 | OH-X  | Docker   | Verified  | 365/500  | 0.4%        | 1.2%           | $x       | xx min
GLM-5 | OH-X  | Internal | Verified  | 362/500  | 0.6%        | 1.5%           | $x       | xx min
```

然后下面有 case-level diff：

```text
case_id                  upstream   internal   diff_type        reason
django__django-xxxxx     pass       fail       regression       timeout
sympy__sympy-yyyyy       fail       pass       suspicious_gain  dependency version
matplotlib__zzzzz        pass       pass       same_pass        -
```

还可以进一步按失败类型聚合：

```text
failure_reason             count
timeout                    12
dependency_install_error   8
patch_apply_error          5
verifier_parse_error       3
OOM                        2
network_error              2
unknown                    7
```

---

## 15. Case-level Diff 的重要性

只看总分会隐藏很多问题。

例如：

```text
Docker baseline:   365/500
Internal sandbox:  363/500
```

表面上只差 2 个 case。

但 case-level diff 可能是：

```text
same_pass: 320
same_fail: 95
Docker pass, Internal fail: 45
Docker fail, Internal pass: 43
```

这种情况说明系统差异很大，只是总分被抵消了。

更理想的情况是：

```text
same_pass: 360
same_fail: 130
Docker pass, Internal fail: 5
Docker fail, Internal pass: 5
```

这说明两套系统行为更接近。

因此，应重点分析：

```text
paired result matrix
per-case trajectory diff
patch diff
test log diff
sandbox log diff
model observation diff
```

---

## 16. Agent Harness 的工程产物建议

每个 case 建议保存如下目录结构：

```text
runs/
  2026-xx-xx-glm5-sweverified-internal/
    manifest.yaml
    summary.json
    resolved_matrix.json
    cases/
      django__django-xxxxx/
        result.json
        trajectory.jsonl
        model_io.jsonl
        tool_calls.jsonl
        patch.diff
        test.log
        sandbox.log
        verifier.log
        metadata.json
      sympy__sympy-yyyyy/
        result.json
        trajectory.jsonl
        model_io.jsonl
        tool_calls.jsonl
        patch.diff
        test.log
        sandbox.log
        verifier.log
        metadata.json
```

其中 `result.json` 可以类似：

```json
{
  "case_id": "django__django-xxxxx",
  "benchmark": "swe-bench-verified",
  "model": "glm-5",
  "agent": "openhands-derived-agent",
  "sandbox": "internal-sandbox",
  "resolved": true,
  "patch_apply_success": true,
  "verifier_status": "passed",
  "infra_error": false,
  "timeout": false,
  "duration_seconds": 1234,
  "steps": 58,
  "input_tokens": 123456,
  "output_tokens": 23456,
  "cost": 1.23
}
```

---

## 17. 推荐的阶段验收结论模板

后续你们内部做阶段验收时，可以使用类似模板：

```text
我们基于 OpenHands 改造了 Internal Sandbox backend，并在 SWE-bench Verified 500 instances 上做了 parity evaluation。

在相同模型、相同 prompt、相同采样参数、相同 benchmark、相同 verifier、相同 max step 和 timeout 配置下：

- OpenHands Docker baseline: X/500, resolved rate = A%
- Internal Sandbox backend: Y/500, resolved rate = B%
- 总分差异：C percentage points
- case-level regression: N
- suspicious gains: M
- infra error rate: P%
- verifier error rate: Q%

主要差异来自：
1. dependency install timeout
2. stdout truncation policy
3. sandbox CPU throttling
4. file permission difference

修复上述问题后，Internal Sandbox 与 Docker baseline 的 case-level 结果达到可接受一致性，可以进入内部模型评测和 RL rollout 数据采集阶段。
```

---

## 18. 一句话总结

你现在的方向是标准且必要的：

> 先用公开模型 + 公开 benchmark + 已知 agent scaffold 做 benchmark parity，把 OpenHands Docker baseline 和 Internal Sandbox 版本对齐；确认总分、case-level pass matrix、失败类型和轨迹行为都接近后，再把这个 Agent Harness 用于内部模型评测、trajectory 采集、Pass Rate 打标和 RL 训练。

不要只追求“总分接近”。

真正可信的是：

```text
总分接近
+
每题结果接近
+
失败原因可解释
+
verifier 稳定
+
sandbox 行为可复现
+
trajectory / reward 可追溯
```

这样你的 Agent Harness 才能从“能跑 benchmark 的脚本”，升级成“可以支撑内部模型评测和 RL 训练的数据生产系统”。

---

## 19. 后续建议继续深入的方向

基于当前阶段，下一步可以继续系统学习：

1. **OpenHands 内部架构**
   - Agent loop
   - Runtime abstraction
   - Docker sandbox
   - tool execution
   - trajectory format
   - evaluation runner

2. **SWE-bench Harness 内部机制**
   - dataset instance 如何加载
   - repo 如何 checkout
   - test_patch 如何应用
   - verifier 如何判断 resolved
   - logs 如何解析

3. **Agent Harness 工程设计**
   - dataset loader
   - sandbox manager
   - model client
   - tool registry
   - trajectory recorder
   - evaluator
   - dashboard

4. **RL 数据链路**
   - rollout
   - trajectory schema
   - reward schema
   - pass rate label
   - 数据准入
   - 失败 case 回流
   - 数据污染检查

5. **内部 Sandbox 平台适配**
   - workspace 生命周期
   - repo cache
   - image cache
   - network policy
   - file system isolation
   - timeout / resource control
   - artifact collection

