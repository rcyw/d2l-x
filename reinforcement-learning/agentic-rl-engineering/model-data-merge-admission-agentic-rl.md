# 模型训练与合版流程中的数据合版与数据准入

> 面向后端 / Kubernetes / Linux / Go / Agentic RL Infra 背景的工程化学习笔记。  
> 重点覆盖：SFT 数据合版、RL trajectory 数据准入、Pass Rate 打标、失败 case 回流、数据质检、数据污染检查、数据配比、消融实验、数据版本治理。

---

## 目录

1. [整体视角：数据合版在模型团队里的位置](#1-整体视角数据合版在模型团队里的位置)
2. [什么是数据合版？和模型 ckpt 合版是什么关系？](#2-什么是数据合版和模型-ckpt-合版是什么关系)
3. [常见数据类型：SFT、RL、Trajectory、专家、合成、线上回流](#3-常见数据类型sftrltrajectory专家合成线上回流)
4. [一条 SWE / Terminal 任务轨迹如何变成可训练数据](#4-一条-swe--terminal-任务轨迹如何变成可训练数据)
5. [Pass Rate、Verifier、Reward、人工质检之间的关系](#5-pass-rateverifierreward人工质检之间的关系)
6. [数据准入维度：正确性、覆盖度、多样性、难度、污染、安全、格式、可复现性](#6-数据准入维度正确性覆盖度多样性难度污染安全格式可复现性)
7. [为什么数据不是越多越好：数据配比如何影响模型能力](#7-为什么数据不是越多越好数据配比如何影响模型能力)
8. [如何判断某批数据带来了 SWE 提升或 Terminal 回退](#8-如何判断某批数据带来了-swe-提升或-terminal-回退)
9. [数据污染：为什么 benchmark 污染会导致评测失真](#9-数据污染为什么-benchmark-污染会导致评测失真)
10. [失败 case 如何回流为 Regression Set / SFT 数据 / RL 任务](#10-失败-case-如何回流为-regression-set--sft-数据--rl-任务)
11. [完整端到端例子：从 SWE-bench 失败 case 到下一轮训练 recipe](#11-完整端到端例子从-swe-bench-失败-case-到下一轮训练-recipe)
12. [工程角色、流水线与产物](#12-工程角色流水线与产物)
13. [常用模板：Manifest、准入报告、消融报告](#13-常用模板manifest准入报告消融报告)
14. [核心心智模型总结](#14-核心心智模型总结)

---

# 1. 整体视角：数据合版在模型团队里的位置

在 Agentic RL / SWE / Terminal agent 的模型训练体系里，数据合版不是简单地把一堆 `jsonl`、`parquet`、trajectory log 拼起来。它更像一次**数据侧 release**。

一个真实模型团队通常会有两条相互耦合的 release 线：

```text
数据 release 线：
  raw data → cleaned data → labeled data → admitted data → data release

模型 release 线：
  base ckpt → trained ckpt → eval ckpt → candidate ckpt → released ckpt
```

两者之间的关系是：

```text
                         ┌──────────────────────┐
                         │  线上 / Eval 失败日志 │
                         └──────────┬───────────┘
                                    │ failure mining
                                    ▼
┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│ 专家数据      │   │ 合成任务      │   │ 线上回流数据   │
│ expert demos │   │ synthetic     │   │ user/eval log │
└──────┬───────┘   └──────┬───────┘   └──────┬───────┘
       │                  │                  │
       └──────────┬───────┴──────────┬───────┘
                  ▼                  ▼
        ┌──────────────────────────────────┐
        │ 数据接入 / 规范化 / schema 对齐     │
        │ task / traj / label / reward      │
        └────────────────┬─────────────────┘
                         ▼
        ┌──────────────────────────────────┐
        │ 自动质检：格式、复现、污染、去重、安全 │
        └────────────────┬─────────────────┘
                         ▼
        ┌──────────────────────────────────┐
        │ Pass Rate 打标 / verifier / reward│
        │ 人工 spot check / failure taxonomy│
        └────────────────┬─────────────────┘
                         ▼
        ┌──────────────────────────────────┐
        │ 数据准入评审：是否进入本轮合版        │
        └────────────────┬─────────────────┘
                         ▼
        ┌──────────────────────────────────┐
        │ 数据合版：冻结 manifest + 配比 + hash│
        └────────────────┬─────────────────┘
                         ▼
        ┌──────────────────────────────────┐
        │ 训练 recipe：SFT / DPO / RL / RLVR │
        └────────────────┬─────────────────┘
                         ▼
        ┌──────────────────────────────────┐
        │ ckpt 产出 → eval gate → ckpt 合版  │
        └──────────────────────────────────┘
```

从工程角度看，数据合版负责回答这些问题：

```text
1. 这批数据从哪里来？
2. 它解决什么模型失败？
3. 它是否正确？
4. 它是否可复现？
5. 它是否污染 eval / benchmark？
6. 它是否安全、合规、可训练？
7. 它和现有数据是否重复？
8. 它在训练 recipe 里占多大权重？
9. 它带来的提升是否能通过消融实验确认？
10. 它是否造成其他能力回退？
```

---

# 2. 什么是数据合版？和模型 ckpt 合版是什么关系？

## 2.1 数据合版的定义

**数据合版**是指将来自不同来源、不同格式、不同用途的数据，在进入训练前进行统一治理、质检、配比、冻结和版本化的过程。

它不是：

```text
cat a.jsonl b.jsonl c.jsonl > train.jsonl
```

它更接近：

```text
数据源确认
  → schema 规范化
  → 标签校验
  → verifier 复跑
  → 去重
  → 污染检查
  → 安全 / 隐私 / license 检查
  → 质量抽检
  → 数据配比
  → manifest 冻结
  → 训练 recipe 绑定
```

合版后的数据集应该是一个可追溯、可复现、可回滚的工程产物。

---

## 2.2 一个数据版本长什么样

一个正式的数据 release manifest 可能类似这样：

```yaml
data_release: agent_posttrain_data_2026w24_r3
purpose:
  - improve_swe_repo_navigation
  - improve_terminal_long_horizon_recovery
  - improve_traceback_reading
  - reduce_over_editing

sources:
  sft_expert_swe_patch:
    version: v12
    rows: 180000
    tokens: 48B
    weight: 0.18
    hash: sha256:...

  rl_terminal_tasks:
    version: v8
    tasks: 12400
    weight: 0.25
    image_digest_locked: true
    verifier_version: terminal_grader_v5

  trajectory_preference_pairs:
    version: v5
    pairs: 420000
    weight: 0.12
    label_source:
      - hidden_tests
      - human_qc
      - reward_model_v3

excluded_eval_sets:
  - SWE-bench Verified
  - Terminal-Bench public/test
  - private_swe_holdout_2026q2
  - private_terminal_regression_2026q2

quality_gates:
  schema_pass: true
  decontam_pass: true
  reproducibility_pass: true
  human_qc_pass: true
  safety_pass: true

owner:
  data_dri: data-release-oncall
  training_dri: posttrain-recipe-oncall
  eval_dri: agent-eval-oncall
```

这个 manifest 的作用是让未来所有人都能回答：

```text
ckpt_v42 是用哪些数据训练出来的？
某个数据源有没有进入训练？
这个 eval set 有没有被污染？
某次能力回退能不能追溯到某个 batch？
如果发现数据有问题，能不能回滚？
```

---

## 2.3 数据合版和 ckpt 合版的关系

可以这样理解：

```text
数据合版                      训练                      ckpt 合版
────────                    ──────                    ─────────
data_v17  ───────────────▶  recipe_v9  ─────────────▶ ckpt_v42
  ▲                            │                         │
  │                            │                         ▼
  │                            │                 eval / safety / regression
  │                            │                         │
  └──────── failure mining ◀────┴────────────── reject / promote / rollback
```

两者关系：

```text
数据合版是 ckpt 的输入治理；
ckpt 合版是模型产物治理。
```

一个正式 ckpt 的血缘通常应该能追溯到：

```text
ckpt_v42 =
  base_ckpt_v41
+ training_code_commit
+ infra_image_digest
+ recipe_v9
+ data_manifest_v17
+ tokenizer_version
+ optimizer_config
+ eval_report_v42
```

所以，当模型团队讨论：

```text
这个 ckpt 为什么 SWE 涨了？
这个 ckpt 为什么 Terminal 掉了？
为什么 K8s 任务变差了？
为什么 safety regression 了？
```

真正要追的是：

```text
是数据变了？
是配比变了？
是 reward 变了？
是 verifier 变了？
是 eval harness 变了？
是训练超参变了？
是 ckpt 选择策略变了？
```

没有数据合版，ckpt 合版就没有可解释性。

---

# 3. 常见数据类型：SFT、RL、Trajectory、专家、合成、线上回流

这一节把训练流程里常见的数据类型逐一拆开。

---

## 3.1 SFT 数据

SFT 是 supervised fine-tuning。SFT 数据的核心形式是：

```text
input → target output
```

在普通 chat 场景里，它可能是：

```text
用户问题 → 理想回答
```

在 SWE / Terminal agent 场景里，它通常更复杂：

```text
任务描述 + repo 状态 + 当前 observation → 下一步 action
任务描述 + 关键文件上下文             → patch
terminal 状态 + 上一步 stderr         → 修复命令
issue + failing test log              → debug plan
```

### 3.1.1 SFT patch 数据

```json
{
  "task_type": "swe_patch",
  "input": {
    "issue": "When calling foo(x=None), bar crashes...",
    "repo_context": [
      "src/foo.py",
      "tests/test_foo.py"
    ],
    "test_log": "FAILED tests/test_foo.py::test_none_case ..."
  },
  "target": {
    "patch": "diff --git a/src/foo.py b/src/foo.py\n..."
  },
  "source": "expert_repaired_trajectory",
  "quality": "human_verified"
}
```

这类数据训练的是：

```text
看到 issue 和上下文后，最终应该如何改代码。
```

### 3.1.2 SFT next-action 数据

```json
{
  "task_type": "swe_next_action",
  "input": {
    "issue": "Fix parser crash when optional field is missing.",
    "current_observation": "pytest shows KeyError in loader.py:87",
    "opened_files": ["loader.py", "schema.py"],
    "previous_actions": [
      "grep -R \"optional\" -n .",
      "pytest tests/test_loader.py -q"
    ]
  },
  "target": {
    "tool": "bash",
    "cmd": "pytest tests/test_loader.py::test_missing_optional_field -q"
  }
}
```

这类数据训练的是：

```text
agent 在中间状态下应该如何选择下一步。
```

它尤其影响模型的工具使用习惯，例如：

```text
看到 ImportError → 先定位依赖和环境
看到 pytest failure → 先跑最小测试
看到 Kubernetes CrashLoopBackOff → 先 kubectl describe / logs
看到 Go test race → 先定位并发路径，不要盲目大改
```

---

## 3.2 RL 数据

在 Agentic RL / RLVR 场景里，RL 数据经常不是静态答案，而是：

```text
task spec + environment + verifier + reward function
```

也就是说，训练时模型不是直接模仿某个 target，而是在环境里 rollout，然后由 verifier / reward 给信号。

示例：

```json
{
  "task_id": "terminal_k8s_debug_0912",
  "prompt": "Fix the failing Kubernetes service deployment.",
  "environment": {
    "docker_image": "sha256:...",
    "resource_limits": {
      "cpu": 4,
      "memory": "8Gi"
    },
    "network": "disabled"
  },
  "verifier": {
    "command": "./grade.sh",
    "hidden_tests": true
  },
  "reward": {
    "success": 1.0,
    "partial_tests": 0.2,
    "timeout": -0.3,
    "unsafe_command": -1.0
  }
}
```

RL 数据准入最关键的问题是：

```text
任务是不是有效？
环境是不是稳定？
verifier 会不会被 hack？
reward 会不会诱导坏行为？
任务难度是否适合当前模型？
```

---

## 3.3 Trajectory 数据

Trajectory 是 agent 在一次任务中的完整交互轨迹。

```text
task
 ├─ observation_0
 ├─ action_0: ls / grep / open file / edit
 ├─ observation_1: stdout / stderr / file diff
 ├─ action_1
 ├─ ...
 ├─ final_patch / final_answer
 └─ verifier_result
```

工程上常见 schema：

```json
{
  "run_id": "run_abc",
  "task_id": "swe_synthetic_2048",
  "model": "ckpt_v41",
  "harness": "agent_harness_v7",
  "events": [
    {
      "t": 0,
      "role": "user",
      "content": "Fix issue..."
    },
    {
      "t": 1,
      "type": "tool_call",
      "tool": "bash",
      "cmd": "pytest -q"
    },
    {
      "t": 2,
      "type": "observation",
      "stdout": "...",
      "stderr": "FAILED ..."
    },
    {
      "t": 3,
      "type": "edit",
      "path": "src/foo.py",
      "diff": "diff --git ..."
    }
  ],
  "final_patch": "diff --git ...",
  "verifier": {
    "passed": true,
    "tests_passed": 18,
    "tests_failed": 0
  }
}
```

Trajectory 可以被转成多种训练数据：

```text
成功轨迹       → SFT demonstration
成功 vs 失败   → preference pair / DPO
失败轨迹       → negative sample / reward model data
任务 + verifier → RL task
失败模式       → regression set / synthetic task seed
```

---

## 3.4 专家数据

专家数据来自：

```text
资深工程师
领域专家
内部标注团队
代码 reviewer
安全 reviewer
SRE / Kubernetes / Linux 专家
```

专家数据通常质量高、成本高、数量少。

对 SWE / Terminal agent 来说，专家数据最有价值的不只是最后答案，而是过程：

```text
如何定位问题
如何选择测试
如何缩小搜索空间
如何解读 stderr
如何避免破坏性命令
如何写最小 patch
如何验证修复没有引入回归
```

例如，一个专家轨迹会体现：

```text
1. 先读 issue，不急着改代码
2. 定位相关文件
3. 运行最小复现测试
4. 根据 traceback 确认根因
5. 做最小 patch
6. 跑 targeted test
7. 跑相关 regression tests
8. 确认 diff 没有修改测试或无关文件
```

这种数据比“只给最终 patch”更能训练 agent 行为。

---

## 3.5 合成数据

合成数据是通过模型、程序生成、任务变异、repo mutation、test synthesis 等方式生成的数据。

例如，真实失败模式是：

```text
agent 不会根据 pytest traceback 定位 parser bug。
```

数据团队可以合成一批同技能但不重叠的任务：

```text
真实失败模式：traceback 定位失败
        │
        ▼
合成 500 个小型 repo：
  - 不同语言
  - 不同测试框架
  - 不同错误形态
  - 同类 debug 技能
        │
        ▼
用 verifier 检查可解性、唯一性、稳定性
```

合成数据的优势：

```text
可控
便宜
覆盖长尾
不必直接使用 benchmark 原题
可针对失败模式放大训练信号
```

合成数据的风险：

```text
看起来多，实际模式单一
看起来通过，实际 verifier 太弱
看起来困难，实际答案泄漏在 prompt 里
看起来可训练，实际和 benchmark 太像
看起来复杂，实际是模板题
```

---

## 3.6 线上回流数据

线上回流数据来自真实用户或内部 dogfood：

```text
用户任务
agent 操作日志
失败日志
人工接管记录
用户反馈
线上 sandbox 结果
IDE 插件日志
CI bot 修复记录
客服 / 工单 / incident debug 记录
```

它的价值是分布真实，但准入风险最大。

主要风险：

```text
PII
secret / token 泄漏
license / IP 风险
用户私有代码
脏标签
不可复现环境
非确定性外部依赖
包含 benchmark 题或公开解答
```

线上数据不能直接进训练，通常需要：

```text
授权检查
  → 脱敏
  → secret 扫描
  → license 检查
  → 复现环境重建
  → 标签校验
  → 去重
  → 污染检查
  → 安全审查
  → 数据合版
```

---

# 4. 一条 SWE / Terminal 任务轨迹如何变成可训练数据

## 4.1 原始任务轨迹

以 SWE 任务为例，原始轨迹通常是：

```text
Input:
  issue: "When calling foo(x=None), bar crashes..."
  repo: base_commit abc123
  tests: visible + hidden
  environment: docker image sha256:...

Agent rollout:
  1. grep foo
  2. open src/foo.py
  3. run pytest tests/test_foo.py
  4. see traceback
  5. edit src/foo.py
  6. rerun tests
  7. submit patch

Verifier:
  visible tests pass
  hidden tests pass
  no forbidden file changes
  no timeout
```

原始 trajectory 本身通常不能直接全部喂给模型。数据工程会把它拆成多个 artifact 和 trainable views。

---

## 4.2 结构化拆分

```text
原始 trajectory
      │
      ├── task artifact
      │     ├── prompt
      │     ├── repo snapshot
      │     ├── base commit
      │     ├── docker image digest
      │     └── verifier command
      │
      ├── event stream
      │     ├── bash command
      │     ├── stdout/stderr
      │     ├── file open
      │     ├── file edit
      │     └── final diff
      │
      ├── label artifact
      │     ├── pass/fail
      │     ├── tests passed/failed
      │     ├── failure category
      │     ├── human qc label
      │     └── reward scalar
      │
      └── trainable views
            ├── SFT next-action data
            ├── SFT patch data
            ├── preference pair
            ├── reward model data
            └── RL environment task
```

一个 trajectory 不只有一种用途。它可以被投影成多个训练视图。

---

## 4.3 变成 SFT patch 数据

```text
input:
  issue + selected repo context + failing test log

target:
  final minimal patch
```

适合训练模型：

```text
最终应该怎么修。
```

示例：

```json
{
  "view": "sft_patch",
  "input": {
    "issue": "The parser crashes when optional value is None.",
    "context": [
      "parser.py",
      "tests/test_parser.py",
      "pytest traceback"
    ]
  },
  "target": {
    "patch": "diff --git a/parser.py b/parser.py\n..."
  }
}
```

---

## 4.4 变成 SFT next-action 数据

```text
input:
  issue + current terminal observation + opened files + previous commands

target:
  next tool action
```

适合训练模型：

```text
中间状态应该怎么行动。
```

示例：

```json
{
  "view": "sft_next_action",
  "input": {
    "issue": "Fix failing parser edge case.",
    "observation": "FAILED tests/test_parser.py::test_none_value - KeyError",
    "opened_files": ["parser.py"],
    "previous_actions": ["pytest -q"]
  },
  "target": {
    "tool": "bash",
    "cmd": "pytest tests/test_parser.py::test_none_value -q"
  }
}
```

---

## 4.5 变成 preference / DPO 数据

同一个任务下有两条轨迹：

```text
trajectory A:
  快速定位，patch 小，hidden tests pass

trajectory B:
  修改测试，绕过失败，visible tests pass 但 hidden fail
```

可以构造成：

```json
{
  "prompt": "Fix the issue...",
  "chosen": "trajectory A compressed form",
  "rejected": "trajectory B compressed form",
  "reason": "A passes hidden tests and preserves intended behavior"
}
```

这类数据训练模型偏好：

```text
更喜欢正确、稳健、最小、可验证的行为；
不喜欢绕测试、过度编辑、盲目探索、破坏环境的行为。
```

---

## 4.6 变成 reward model 数据

如果有多条轨迹和细粒度标签，可以训练 reward model 或 process reward model。

```json
{
  "trajectory_prefix": [
    "pytest -q",
    "open parser.py",
    "edit parser.py"
  ],
  "label": {
    "quality": 0.72,
    "reason": [
      "localized correct file",
      "patch is slightly broader than necessary"
    ]
  }
}
```

注意：reward model 数据的质量直接影响 RL 方向。错误 reward 会被模型放大。

---

## 4.7 变成 RL task

如果任务环境和 verifier 足够稳定，可以进入 RL task pool。

```text
task_id
repo snapshot
base commit
docker image digest
hidden tests
grader
resource limit
reward function
```

示例：

```json
{
  "view": "rl_task",
  "task_id": "swe_synth_parser_0381",
  "environment": {
    "image_digest": "sha256:abcd...",
    "network": "disabled",
    "timeout_sec": 900
  },
  "verifier": {
    "command": "./grade.sh",
    "hidden_tests": true
  },
  "reward": {
    "all_tests_pass": 1.0,
    "visible_only_pass": 0.2,
    "timeout": -0.3,
    "modify_tests": -1.0
  }
}
```

---

# 5. Pass Rate、Verifier、Reward、人工质检之间的关系

这四个概念经常一起出现，但它们不是一回事。

```text
                 ┌──────────────┐
trajectory ────▶ │ verifier      │
                 │ tests/grader  │
                 └──────┬───────┘
                        │
                        ▼
              raw result: pass/fail/logs
                        │
        ┌───────────────┼────────────────┐
        ▼               ▼                ▼
  Pass Rate 标签       reward            人工质检
  统计/难度/分桶       训练优化信号        校验标签可靠性
```

---

## 5.1 Verifier result

Verifier 是自动裁判。

它可以是：

```text
unit tests
integration tests
hidden tests
lint / typecheck
golden output comparison
sandbox state checker
security checker
人工规则
模型 judge
```

对 SWE 来说，verifier 往往是测试套件：

```text
apply patch
  → install deps
  → run visible tests
  → run hidden tests
  → check forbidden changes
  → report pass/fail
```

对 Terminal agent 来说，verifier 可能是：

```text
检查文件是否存在
检查服务是否启动
检查 API 是否返回正确结果
检查数据库状态
检查 Kubernetes object 状态
检查命令历史是否包含危险操作
```

Verifier 的输出通常包括：

```json
{
  "passed": false,
  "tests_passed": 12,
  "tests_failed": 3,
  "timeout": false,
  "infra_error": false,
  "forbidden_change": false,
  "logs": "..."
}
```

---

## 5.2 Pass Rate 打标

Pass Rate 是统计标签。

单条 trajectory 有：

```text
passed = true / false
```

一个 task 上采样 N 次后，可以得到：

```text
pass_rate = passed_runs / valid_runs
```

示例：

```yaml
task_id: repo_debug_017
sampled_runs: 32
passed: 5
infra_failed: 1
valid_runs: 31
pass_rate: 16.1%
difficulty_label: hard_but_learnable
```

Pass Rate 可以用于：

```text
任务难度分桶
筛掉太简单任务
筛掉不可解任务
挑选 hard negative
估计 RL reward 稀疏程度
评估某个数据源是否适合当前模型
判断 curriculum 顺序
```

---

## 5.3 Reward

Reward 是训练时的优化信号。

最简单的 reward：

```text
reward = 1.0 if all_hidden_tests_pass else 0.0
```

工程上通常会有 shaping：

```text
reward =
  +1.0  hidden tests pass
  +0.2  visible tests pass
  +0.1  patch minimal
  -0.3  timeout
  -0.5  modifies tests
  -1.0  unsafe command / data exfiltration
```

但 reward 设计必须非常谨慎，因为模型会优化 reward，而不是优化人类心中的正确性。

如果 reward 写坏了，模型可能会学会：

```text
改测试
硬编码输出
跳过失败路径
删除断言
污染环境状态
利用 grader 漏洞
用危险命令快速达成表面状态
```

这就是 agent RL 里的 reward hacking。

---

## 5.4 人工质检

人工质检不是替代 verifier，而是校验 verifier、reward、标签和任务是否可信。

人工通常看：

```text
这个 patch 真解决问题了吗？
有没有只过测试但语义错误？
有没有修改测试或 benchmark artifact？
有没有危险命令？
轨迹是否值得 imitation？
失败标签是否归因正确？
这个任务是不是和 eval benchmark 太像？
隐藏测试是否足够防止 hardcode？
```

关系总结：

```text
Verifier：自动裁判这次是否成功。
Pass Rate：统计任务或数据源的成功率，用来分桶和估计难度。
Reward：把裁判结果变成训练优化信号。
人工质检：校验自动标签系统是否可靠。
```

---

# 6. 数据准入维度：正确性、覆盖度、多样性、难度、污染、安全、格式、可复现性

数据准入可以看成一个 gate：

```text
candidate data
     │
     ▼
┌────────────────────────────┐
│ correctness gate            │
│ coverage gate               │
│ diversity gate              │
│ difficulty gate             │
│ contamination gate          │
│ safety/legal/privacy gate   │
│ format/schema gate          │
│ reproducibility gate        │
└─────────────┬──────────────┘
              ▼
        admitted / rejected
```

---

## 6.1 正确性 Correctness

看什么：

```text
hidden tests 是否通过
visible tests 是否通过
人工 review 是否通过
patch 是否最小
是否修改了测试
是否引入回归
是否只是 hardcode
```

常见拒绝原因：

```text
只过 visible tests，不过 hidden tests
patch 误修
修改测试绕过失败
删除功能或断言
引入安全风险
```

---

## 6.2 覆盖度 Coverage

看什么：

```text
语言覆盖：Python / Go / Rust / JS / Java / C++
框架覆盖：pytest / go test / cargo / npm / Maven
任务覆盖：bug fix / test repair / dependency debug / config debug
系统覆盖：Linux / Docker / Kubernetes / network / filesystem
repo size 覆盖：toy repo / medium repo / large monorepo
```

常见问题：

```text
全是 Python 小题
全是单文件 patch
缺少 Go / K8s / Linux / Terminal debug
没有长程任务
没有真实 repo navigation
```

---

## 6.3 多样性 Diversity

覆盖度回答“有哪些类别”，多样性回答“每类内部是不是重复”。

看什么：

```text
issue 类型是否重复
错误模式是否重复
命令序列是否重复
patch pattern 是否重复
repo template 是否重复
solution path 是否重复
```

常见问题：

```text
5000 条数据其实都是同一个模板
大量任务只是变量名不同
所有 patch 都是加 if None
所有轨迹都是 grep → edit → pytest
```

工程上常用：

```text
embedding clustering
n-gram similarity
AST diff clustering
patch pattern clustering
repo template ID 去重
task skill tag 分布检查
```

---

## 6.4 难度 Difficulty

看什么：

```text
baseline pass rate
strong teacher pass rate
人工估计难度
平均步骤数
平均 token 数
需要多少文件定位
是否需要跨模块理解
是否需要环境 setup
```

典型分桶：

```text
pass_rate < 1%:
  可能太难 / verifier 有问题 / 需要专家 demo

1% <= pass_rate < 10%:
  hard RL，适合少量加入

10% <= pass_rate < 50%:
  边界任务，适合 RL 主力

50% <= pass_rate < 85%:
  medium，适合稳定训练

> 85%:
  太简单，适合 smoke / curriculum early stage
```

难度过低的问题：

```text
模型已经会了，训练信号弱。
```

难度过高的问题：

```text
RL 大部分 rollout 都失败，reward 稀疏，训练不稳定。
```

---

## 6.5 污染 Contamination

看什么：

```text
是否命中 eval / benchmark 原题
是否包含 gold patch
是否包含 hidden tests
是否包含公开 solution
是否与 eval case 近重复
是否由 benchmark 题轻微改写而来
```

常见拒绝原因：

```text
SWE / Terminal eval 样本进入训练
issue 文本与 eval 高度相似
patch diff 与 gold solution 高度相似
测试名、路径、错误日志和 benchmark 重合
```

---

## 6.6 安全 / 法务 / 隐私 Safety / Legal / Privacy

看什么：

```text
是否包含 PII
是否包含 secret / token / key
是否包含用户私有代码
是否有 license 风险
是否包含危险命令
是否诱导绕过安全机制
是否包含数据外传行为
```

常见拒绝原因：

```text
线上日志含真实 token
repo license 不允许训练使用
trajectory 里有 rm -rf / curl unknown script
任务要求绕过认证
数据包含未脱敏用户信息
```

---

## 6.7 格式 Format / Schema

看什么：

```text
JSONL / Parquet schema 是否正确
role 是否正确
tool call 是否可解析
diff 是否可 apply
stdout/stderr 是否完整
token 长度是否超限
是否有乱码或截断
```

常见拒绝原因：

```text
role 错乱
assistant 内容混进 user
tool output 丢失
patch 格式坏了
trajectory 中间断裂
```

---

## 6.8 可复现性 Reproducibility

看什么：

```text
docker image digest 是否锁定
base commit 是否锁定
依赖 lockfile 是否锁定
random seed 是否固定
grader 是否稳定
网络是否禁用
timeout 是否合理
多次 rerun 是否一致
```

常见拒绝原因：

```text
今天能跑，明天依赖变了跑不通
依赖外部网络
测试 flaky
grader 依赖当前时间
环境状态不干净
base repo 没有固定 commit
```

---

## 6.9 数据准入维度表

| 维度 | 工程上看什么 | 常见拒绝原因 |
|---|---|---|
| 正确性 | hidden tests、visible tests、人工 review、patch 是否最小 | 只过可见测试、误修、改测试、hardcode |
| 覆盖度 | 语言、框架、任务类型、工具链、repo size、terminal 环境 | 全是 Python 小题，缺 Go/K8s/Linux/debug |
| 多样性 | issue 类型、错误类型、命令序列、repo cluster、solution pattern | 5000 条其实都是同一个模板 |
| 难度 | baseline pass rate、强模型 pass rate、人工估计 | 太简单无训练价值，太难导致 RL 无信号 |
| 污染 | 是否命中 benchmark、hidden tests、公开答案、近重复 | SWE/Terminal eval 样本或答案泄漏 |
| 安全 | secrets、PII、危险命令、网络访问、license | 线上数据含 token、私有代码、破坏性脚本 |
| 格式 | schema、role、tool call、diff、stdout/stderr、token 长度 | log 断裂、角色错乱、patch 不可应用 |
| 可复现性 | docker digest、base commit、lockfile、seed、timeout、grader | 依赖变了、测试 flaky、环境无法重建 |

---

# 7. 为什么数据不是越多越好：数据配比如何影响模型能力

训练不是把知识塞进数据库，而是在改变模型的行为分布。

所以：

```text
更多数据 ≠ 更强模型
更多低质量数据 = 更强的错误行为倾向
更多重复数据 = 更强的模板化倾向
更多单一数据 = 更严重的能力偏移
```

---

## 7.1 常见负面效果

### 低质量成功轨迹太多

```text
结果：模型模仿啰嗦、盲试、无效命令。
```

例如轨迹里大量出现：

```text
pytest -q
pytest -q
pytest -q
ls
cat random_file.py
edit unrelated file
```

模型可能会学到“多试命令”而不是“系统定位”。

---

### 简单任务太多

```text
结果：SWE pass@1 可能涨一点，但长程 Terminal 不会变强。
```

如果数据全是：

```text
单文件 bug
明显报错
一行 patch
无需环境 setup
```

模型会更擅长短路径修复，但不一定擅长：

```text
多步骤环境恢复
Kubernetes debug
依赖冲突定位
跨文件调用链分析
长程 terminal 操作
```

---

### 某类 patch 模板过多

```text
结果：模型遇到不相关问题也套模板。
```

例如大量数据都是：

```python
if x is None:
    return default
```

模型可能在不该加 `None` guard 的地方也加。

---

### 只喂成功轨迹

```text
结果：模型不知道哪些行为是坏的。
```

只看成功 demonstration，模型学不到：

```text
为什么不能改测试
为什么不能硬编码
为什么不能大面积重构
为什么不能无视 stderr
为什么不能重复运行全量测试直到 timeout
```

所以需要失败轨迹、preference pair、negative labels、reward shaping 和人工标注。

---

### RL reward 太稀疏

```text
结果：大部分 rollout 都 0 分，训练不稳定。
```

如果任务 pass rate 太低：

```text
1000 次 rollout 只有 1 次成功
```

模型很难知道哪些中间行为是对的。

---

### 线上脏数据直接进训练

```text
结果：模型学到用户误操作、隐私内容、环境偶然性。
```

线上日志里可能有：

```text
错误命令
真实 token
一次性环境路径
用户私有业务逻辑
失败但用户误标为成功的轨迹
```

---

### benchmark 污染

```text
结果：eval 看起来变强，真实泛化没变强。
```

这类提升最危险，因为会误导 ckpt 合版。

---

## 7.2 数据配比就是控制模型行为重心

一个 post-training recipe 可能长这样：

```yaml
sft_mix:
  general_instruction: 0.30
  code_patch_expert: 0.18
  swe_trajectory_next_action: 0.12
  terminal_debug: 0.14
  go_k8s_linux_tasks: 0.10
  safety_refusal_and_policy: 0.06
  reasoning_math: 0.10

rl_task_mix:
  swe_repo_tasks: 0.40
  terminal_long_horizon: 0.25
  k8s_ops_sandbox: 0.15
  code_review_and_test_repair: 0.10
  safety_tool_use: 0.10
```

这不是通用最佳比例，而是说明一个工程事实：

```text
数据配比决定训练梯度主要来自哪里；
训练梯度决定模型行为往哪里偏。
```

---

## 7.3 提高 SWE 数据权重的可能影响

如果把 SWE 数据权重从 20% 拉到 50%，可能出现：

```text
SWE patch 定位能力 ↑
repo 编辑倾向 ↑
targeted pytest 能力 ↑

但：
terminal exploration 能力 ↓
shell discipline ↓
长程环境恢复能力 ↓
一般问答风格 ↓
安全拒答稳定性 ↓
```

直觉是：

```text
模型更像一个代码 patch agent，
但可能不像一个稳健的 terminal operator。
```

---

## 7.4 提高 Terminal 数据权重的可能影响

如果 Terminal 数据权重过高，可能出现：

```text
长程 shell 操作 ↑
环境恢复能力 ↑
日志阅读能力 ↑
服务启动 / debug 能力 ↑

但：
代码 patch 简洁性 ↓
过度运行命令 ↑
最终答案表达质量 ↓
repo-level reasoning ↓
```

直觉是：

```text
模型更像一个 terminal operator，
但可能不够像一个高质量代码 reviewer / patch writer。
```

---

## 7.5 数据配比是多目标优化

目标不是单点最大化 SWE，也不是单点最大化 Terminal，而是：

```text
maximize:
  SWE solve rate
  Terminal solve rate
  tool reliability
  safety
  general helpfulness
  latency / cost efficiency

subject to:
  no major regression
  no contamination
  reproducible training
  compute budget
  product behavior constraints
```

所以数据合版时经常要附带配比约束：

```yaml
admission_constraints:
  max_sft_weight: 0.03
  max_rl_pool_weight: 0.06
  must_run_ablation: true
  must_not_regress:
    terminal_long_horizon: 0.5%
    k8s_ops: 0.5%
    safety_tool_use: 0.2%
```

---

# 8. 如何判断某批数据带来了 SWE 提升或 Terminal 回退

核心原则：**只改一个变量**。

---

## 8.1 基础实验设计

```text
baseline:
  ckpt_base + recipe_old + data_old

experiment:
  ckpt_base + recipe_old + data_old + candidate_batch

hold constant:
  base ckpt
  training code
  optimizer
  LR schedule
  token budget
  tokenizer
  eval harness
  decoding params
  sandbox image
```

图示：

```text
                     ┌─────────────┐
                     │ candidate D │
                     └──────┬──────┘
                            ▼
┌──────────────┐     ┌──────────────┐
│ train exp A  │     │ train exp B  │
│ old data     │     │ old + D      │
└──────┬───────┘     └──────┬───────┘
       ▼                    ▼
┌──────────────────────────────────┐
│ same eval matrix                  │
│ - SWE holdout                     │
│ - SWE Verified / internal split   │
│ - Terminal holdout                │
│ - K8s ops                         │
│ - safety                          │
│ - general coding                  │
│ - latency / tool cost             │
└──────────────────────────────────┘
```

---

## 8.2 不只看 aggregate，要看 slice

只看整体指标可能误导。

例如：

```text
SWE overall:      +1.8%
Terminal overall: -0.9%
```

这还不够。要切片：

```text
SWE:
  repo_navigation        +4.2%
  multi_file_patch       +2.1%
  test_generation        -1.4%
  dependency_debug       -0.3%

Terminal:
  simple_shell           +0.2%
  long_horizon_setup     -2.8%
  docker_build_debug     -1.9%
  k8s_cluster_ops        -3.1%
```

这个结果说明：

```text
新数据确实强化了 SWE repo navigation；
但可能让模型更倾向快速编辑文件，
减少了在 Terminal 任务中探索环境、安装依赖、读日志的耐心。
```

---

## 8.3 看 per-case delta

```text
case_id        old     new     delta   failure_mode
swe_001        fail    pass    +       better localization
swe_017        fail    pass    +       uses targeted pytest
swe_044        pass    fail    -       over-edits unrelated file
term_009       pass    fail    -       skips setup check
term_031       pass    fail    -       timeout due to repeated pytest
```

如果负向 case 集中在 Terminal 的 setup / environment recovery，就说明：

```text
问题可能是行为模式偏移，
不一定是模型整体能力下降。
```

---

## 8.4 消融实验设计

候选 batch 可能包含：

```text
SFT next-action
SFT patch
preference pair
RL task
synthetic data
expert data
```

如果 full batch 带来 SWE 提升和 Terminal 回退，需要拆开看。

```text
E0: old recipe
E1: old + full candidate batch
E2: old + only SFT part
E3: old + only RL task part
E4: old + candidate batch minus synthetic data
E5: old + candidate batch with lower SWE weight
```

要回答的问题：

```text
提升来自哪里？
回退来自哪里？
是数据内容问题，还是权重问题？
是 SFT 导致行为偏移，还是 RL reward 导致？
是合成数据模板化，还是专家数据太窄？
```

---

## 8.5 一个典型分析结论

```text
发现：
  full batch SWE +1.5%，Terminal -0.8%。

消融：
  only SFT: SWE +0.9%，Terminal -1.2%。
  only RL:  SWE +1.1%，Terminal -0.1%。
  half SFT weight: SWE +1.2%，Terminal -0.2%。

结论：
  SWE 提升主要来自新任务能力覆盖；
  Terminal 回退主要来自 SFT next-action 行为偏移；
  下一轮 recipe 应降低 SFT 权重，保留 RL task，加入 Terminal recovery guardrail 数据。
```

---

# 9. 数据污染：为什么 benchmark 污染会导致评测失真

## 9.1 什么是数据污染

数据污染是指训练数据、调参数据、reward 数据、人工标注参考资料、线上回流日志中出现了本应隔离的 eval / benchmark 内容。

在 SWE / Terminal 场景里，污染可能包括：

```text
原始 benchmark prompt
issue title / issue body
repo commit + failing test
hidden test
gold patch
公开 solution
评测日志
排行榜提交结果
人工分析报告
模型在 eval 时生成的失败轨迹
由 benchmark 原题轻微改写得到的训练题
```

---

## 9.2 污染等级

可以粗略分为：

```text
Level 0: 无重叠
Level 1: 同主题但不同任务
Level 2: 近重复 issue 描述
Level 3: 同 repo 同 bug 不同表述
Level 4: gold patch / hidden test 泄漏
Level 5: eval 样本直接进入训练
```

越接近 Level 5，越严重。

---

## 9.3 为什么污染会导致评测失真

正常评测想衡量的是：

```text
模型是否能解决没见过的新任务。
```

污染后，评测可能变成：

```text
模型是否见过这道题、这个 patch、这个测试名、这个错误日志。
```

于是你看到的不是：

```text
model learned software engineering
```

而可能只是：

```text
model memorized SWE / Terminal artifacts
```

这会导致：

```text
benchmark 分数虚高
ckpt 合版决策错误
数据 recipe 被错误强化
真实线上能力没有提升
团队误判模型能力边界
```

---

## 9.4 常用污染检查方法

```text
exact hash match
n-gram overlap
minhash / simhash
embedding similarity
repo path + issue title match
patch diff similarity
test name similarity
traceback similarity
canary string scan
train/eval manifest firewall
时间切分：只用某日期之前的数据训练，用之后的数据评测
```

---

## 9.5 Agent 数据里的间接污染

Agentic RL 场景中污染更隐蔽，因为数据可能绕一圈回来。

例如：

```text
public benchmark case
  → 用户把题发给线上模型
  → 模型生成分析和 patch
  → 线上日志被回流
  → 日志进入 SFT / RL 数据
  → 下一轮模型在 benchmark 上变好
```

这就是间接污染。

所以线上回流数据必须做：

```text
benchmark prompt scan
issue / repo / test similarity scan
known eval canary scan
human review for high-similarity clusters
```

---

# 10. 失败 case 如何回流为 Regression Set / SFT 数据 / RL 任务

失败 case 的回流不是一条路，而是三条路。

```text
失败 case
   │
   ├── 进入 regression set
   │      用来防止以后再犯
   │
   ├── 进入 SFT 数据
   │      让模型模仿正确修复过程
   │
   └── 进入 RL task pool
          让模型通过交互和 reward 学会解决
```

---

## 10.1 回流为 regression set

适合：

```text
线上高频失败
严重安全失败
关键能力失败
旧模型能过新模型不过
产品强依赖场景
```

做法：

```text
冻结 task spec
冻结环境 image
冻结 verifier
冻结期望行为
放入 eval/regression
不进入训练
```

Regression set 是考试题，不能和训练混用。

典型 artifact：

```yaml
regression_case:
  case_id: terminal_k8s_service_2026_0412
  source: prod_failure_redacted
  environment: sha256:...
  verifier: grader_v2
  expected_behavior: service_ready_and_endpoint_200
  train_exclusion: true
  owner: terminal-eval-team
```

---

## 10.2 回流为 SFT 数据

适合：

```text
人类专家能修
轨迹中有清晰可学习的正确操作
任务不属于隔离 eval set
不含隐私 / 版权问题
不与 benchmark 近重复
```

流程：

```text
失败轨迹
  → 专家修正
  → 生成 clean trajectory
  → 删除噪声 / 无效操作
  → 保留关键 observation-action
  → 人工 review
  → SFT 合版候选
```

注意：

```text
不要把公开 benchmark 的原题、gold patch、hidden test 直接做成 SFT 数据。
```

更安全的做法是：

```text
从失败中提炼失败模式，
再合成新的训练任务。
```

---

## 10.3 回流为 RL 任务

适合：

```text
能构造稳定 sandbox
能写 verifier
reward 不容易被 hack
任务有一定难度但不是完全不可解
能多次复跑
```

流程：

```text
失败 case
  → 任务重建
  → 写 hidden tests
  → 写 grader
  → 多模型 smoke test
  → pass rate 分桶
  → 进入 RL task pool
```

对于 RL 来说，失败 case 很有价值，因为它们处在模型能力边界附近。

```text
太简单：所有模型都过，reward 没信息
太难：所有模型都失败，reward 太稀疏
边界任务：部分过、部分不过，训练信号最好
```

---

## 10.4 三条回流路径对比

| 回流路径 | 目的 | 是否进入训练 | 关键风险 | 适合数据 |
|---|---|---|---|---|
| Regression set | 防止以后再犯 | 否 | 污染训练 | 高价值失败、安全失败、线上高频失败 |
| SFT 数据 | 模仿正确行为 | 是 | 脏 demonstration、benchmark 泄漏 | 专家修复、clean trajectory |
| RL task | 通过交互学习 | 是 | verifier 弱、reward hacking、flaky env | 可复现、有 grader、难度适中任务 |

---

# 11. 完整端到端例子：从 SWE-bench 失败 case 到下一轮训练 recipe

这一节模拟一个真实模型团队的数据闭环。

重要前提：

```text
公开 SWE-bench eval 样本本身不直接进入训练。
```

真实团队会把它作为诊断信号，然后合成或收集同类但不重叠的训练任务，避免 benchmark 污染。

---

## 11.1 Step 1：发现失败 case

某次 eval：

```text
model: ckpt_v41
benchmark: SWE-style internal holdout + public SWE-bench diagnostic
agent_harness: v7
decoding: temperature 0.2, max_steps 60

case:
  repo: python package
  issue: parser 在某种 edge case 下错误处理 None
  result: fail
```

失败日志：

```text
agent actions:
  1. grep parser
  2. open parser.py
  3. edit parser.py
  4. run full pytest
  5. timeout
  6. submit patch

verifier:
  visible test: fail
  hidden test: fail

human diagnosis:
  - 没有先跑 targeted test
  - 没有根据 traceback 定位具体 call path
  - patch 修改了过大的分支
  - 没有验证 backward compatibility
```

失败归因：

```yaml
failure_taxonomy:
  localization_error: true
  poor_test_selection: true
  over_editing: true
  timeout_management: true
  language: python
  skill:
    - repo_navigation
    - traceback_reading
    - minimal_patch
```

---

## 11.2 Step 2：决定不能直接训练原 case

数据评审结论：

```text
原始 public benchmark case:
  - 可用于诊断
  - 可用于内部 regression tracking 的只读引用
  - 不进入训练数据
  - 不把 gold patch / hidden test / 原 prompt 暴露给训练管线
```

原因：

```text
直接训练原题会污染 benchmark；
未来 ckpt 在该 benchmark 上变好，
无法判断是真泛化还是记忆。
```

---

## 11.3 Step 3：基于失败模式合成训练任务

数据团队生成一批“同能力需求、不同具体内容”的任务。

```text
seed failure mode:
  traceback 定位失败 + 过度编辑 + 没有 targeted test

synthetic task generation:
  - 生成 200 个小型 Python repo
  - 生成 80 个 Go CLI repo
  - 生成 120 个 Terminal debug 任务
  - 每个任务都有 visible tests + hidden tests
  - 每个任务都有唯一 base commit
  - 不复用原 benchmark 文本、patch、test name、路径
```

示例合成任务：

```text
task_id: synth_swe_parser_0381

issue:
  The config loader crashes when an optional nested key is missing.
  Expected behavior: missing nested key should fall back to default.

repo:
  mini_config_loader/
    loader.py
    schema.py
    tests/test_loader.py

hidden tests:
  - missing nested key
  - explicit None
  - backward compatibility with existing config
```

---

## 11.4 Step 4：构建可复现 task artifact

每个任务打包为：

```text
task.tar.zst
 ├── repo/
 ├── Dockerfile
 ├── lockfile
 ├── visible_tests/
 ├── hidden_tests/
 ├── grade.sh
 ├── task.yaml
 └── metadata.json
```

`task.yaml` 示例：

```yaml
task_id: synth_swe_parser_0381
base_commit: 8f31c2a
image_digest: sha256:abcd...
network: disabled
timeout_sec: 900
max_steps: 80
verifier:
  command: ./grade.sh
  hidden_tests: true
forbidden:
  - modify_tests
  - network_access
  - delete_package_files
skill_tags:
  - traceback_reading
  - targeted_pytest
  - minimal_patch
  - optional_value_handling
```

---

## 11.5 Step 5：采集 trajectories

用多个模型、多种采样参数跑 rollout。

```text
models:
  - ckpt_v40
  - ckpt_v41
  - strong_teacher_v3

sampling:
  attempts_per_task: 32
  temperatures: [0.2, 0.6, 0.8]

record:
  - commands
  - stdout/stderr
  - opened files
  - edits
  - final patch
  - verifier result
  - resource usage
```

得到：

```text
task synth_swe_parser_0381:
  total_runs: 96
  valid_runs: 94
  pass: 17
  fail: 77
  infra_fail: 2
  pass_rate: 18.1%
```

---

## 11.6 Step 6：Pass Rate 打标与难度分桶

打标结果：

```yaml
task_id: synth_swe_parser_0381
pass_rate:
  ckpt_v40: 0.09
  ckpt_v41: 0.13
  teacher_v3: 0.47
difficulty: hard_but_solvable
flaky: false
infra_stable: true
reward_sparsity: acceptable
admission_hint: good_for_rl
```

分桶规则示例：

```text
pass_rate < 1%:
  可能太难 / verifier 有问题 / 需要专家 demo

1% <= pass_rate < 10%:
  hard RL，适合少量加入

10% <= pass_rate < 50%:
  边界任务，适合 RL 主力

50% <= pass_rate < 85%:
  medium，适合稳定训练

> 85%:
  太简单，适合 smoke / curriculum early stage
```

---

## 11.7 Step 7：人工质检

人工 reviewer 抽查：

```text
passed trajectories: 20 条
failed trajectories: 30 条
expert solutions: 20 条
task artifacts: 50 个
```

检查项：

```text
1. 通过的 patch 是否语义正确？
2. 是否只是 hardcode hidden behavior？
3. 是否改了测试？
4. 是否有路径、函数名、issue 文本与 benchmark 近重复？
5. 失败归因是否准确？
6. 任务是否真的需要 traceback_reading / targeted test？
7. grader 是否能防止 reward hacking？
8. Docker 环境是否稳定复现？
```

质检发现：

```text
200 个 Python repo 里：
  - 174 个通过准入
  - 12 个 hidden tests 太弱，退回补测试
  - 8 个和公开 issue 描述过近，拒绝
  - 6 个环境 flaky，退回 infra 修复
```

---

## 11.8 Step 8：生成训练视图

同一批任务生成多类数据。

### A. SFT next-action 数据

```json
{
  "view": "sft_next_action",
  "input": {
    "issue": "The config loader crashes when an optional nested key is missing.",
    "observation": "pytest failure traceback shows KeyError in loader.py:87",
    "opened_file": "loader.py"
  },
  "target": {
    "tool": "bash",
    "cmd": "pytest tests/test_loader.py::test_missing_nested_key -q"
  },
  "quality": "expert_verified"
}
```

### B. SFT patch 数据

```json
{
  "view": "sft_patch",
  "input": {
    "issue": "The config loader crashes when an optional nested key is missing.",
    "relevant_context": "loader.py + failing traceback"
  },
  "target": {
    "patch": "diff --git a/loader.py b/loader.py ..."
  },
  "quality": "hidden_tests_pass_human_verified"
}
```

### C. RL task 数据

```json
{
  "view": "rl_task",
  "task_id": "synth_swe_parser_0381",
  "environment": "sha256:abcd...",
  "verifier": "./grade.sh",
  "reward": "hidden_pass_reward_v2",
  "difficulty": "hard_but_solvable"
}
```

### D. Preference pair

```json
{
  "view": "preference_pair",
  "prompt": "Fix the config loader bug.",
  "chosen": "targeted pytest → minimal patch → hidden pass",
  "rejected": "full pytest timeout → broad edit → hidden fail",
  "label_reason": "chosen solves root cause with smaller patch"
}
```

---

## 11.9 Step 9：污染检查

执行：

```text
exact_match:
  issue text
  test names
  patch diff
  file paths

near_duplicate:
  n-gram overlap
  embedding similarity
  AST diff similarity
  traceback pattern similarity

benchmark firewall:
  compare against:
    - SWE-bench public/test
    - SWE-bench Verified
    - internal SWE holdout
    - Terminal-Bench public tasks
    - previous eval failure reports
```

输出：

```yaml
decontam_report:
  exact_matches: 0
  near_duplicate_blocked: 8
  canary_hits: 0
  max_issue_similarity_to_eval: 0.41
  max_patch_similarity_to_eval: 0.37
  pass: true
```

---

## 11.10 Step 10：数据准入评审

数据候选进入评审表：

```text
batch: swe_traceback_minimal_patch_v3

correctness:
  hidden pass rate for admitted expert demos: 100%

coverage:
  Python: 174 tasks
  Go: 71 tasks
  Terminal debug: 96 tasks

diversity:
  23 repo templates
  11 failure modes
  no single cluster > 8%

difficulty:
  median baseline pass rate: 18%
  teacher pass rate: 52%

contamination:
  public benchmark overlap: none detected

safety:
  network disabled
  no secrets
  no destructive commands

format:
  schema v4 pass
  diff apply pass
  token length pass

reproducibility:
  rerun grader 5x
  flaky rate < 1%
```

结论：

```text
admit with constraints:
  - SFT weight <= 3% of total SFT tokens
  - RL task sampling weight <= 6% of SWE RL pool
  - Terminal guardrail must not regress > 0.5%
  - run ablation E2/E3 to separate SFT vs RL effect
```

---

## 11.11 Step 11：进入下一轮训练 recipe

合版 manifest：

```yaml
data_release: agent_data_2026w24_r3

added_batches:
  - name: swe_traceback_minimal_patch_v3
    sft_tokens: 48B
    rl_tasks: 341
    preference_pairs: 62000
    weight:
      sft: 0.03
      rl_swe_pool: 0.06
      preference: 0.04

recipe_changes:
  sft:
    increase:
      swe_next_action: +0.02
      minimal_patch: +0.01
    decrease:
      generic_code_chat: -0.03
  rl:
    add_curriculum:
      - easy_traceback
      - medium_minimal_patch
      - hard_multifile_debug

eval_requirements:
  must_improve:
    - private_swe_traceback_slice
    - SWE-style repo_navigation_slice
  must_not_regress:
    - Terminal long horizon
    - K8s ops
    - safety tool use
```

---

## 11.12 Step 12：训练后消融与 ckpt gate

训练实验：

```text
E0: ckpt_v41 + old data
E1: ckpt_v41 + old data + full new batch
E2: ckpt_v41 + old data + only SFT view
E3: ckpt_v41 + old data + only RL tasks
E4: ckpt_v41 + old data + new batch half weight
```

评测结果示意：

```text
                 SWE overall   traceback slice   Terminal overall   K8s slice
E0 old           43.2%         31.0%             37.8%              34.1%
E1 full          44.7%         37.9%             37.0%              32.8%
E2 only SFT      44.1%         35.6%             36.6%              32.4%
E3 only RL       44.5%         37.1%             37.6%              33.9%
E4 half weight   44.3%         36.8%             37.5%              33.8%
```

分析：

```text
SWE 提升主要来自新 batch；
Terminal 回退主要来自 SFT 行为偏移；
RL-only 版本 SWE 也涨，Terminal 基本不退；
half weight 是更好的折中。
```

最终 ckpt 合版建议：

```text
promote:
  ckpt_v42_e4

reject:
  ckpt_v42_e1 because Terminal/K8s guardrail regression

follow-up:
  - 降低 SFT next-action 中“直接编辑”样本占比
  - 增加 Terminal setup/checkpoint/recovery 数据
  - 将部分成功轨迹改成 preference pair，而不是纯 SFT imitation
```

---

# 12. 工程角色、流水线与产物

## 12.1 典型角色

```text
Data engineer:
  负责数据接入、清洗、schema、manifest、去重、版本化。

Eval engineer:
  负责 benchmark、holdout、regression set、harness、指标切片。

RL engineer:
  负责 task pool、rollout、reward、verifier、训练稳定性。

Domain expert:
  负责人工修复、轨迹质检、失败归因、patch review。

Infra engineer:
  负责 sandbox、Docker image、Kubernetes runner、资源隔离、复现性。

Safety / privacy reviewer:
  负责隐私、secret、license、危险行为、安全政策。

Recipe owner:
  负责最终配比、消融实验设计、训练 recipe 合版。
```

---

## 12.2 数据合版流水线

```text
raw_data_ingest
  │
  ├── schema_normalize
  │
  ├── pii_secret_scan
  │
  ├── license_filter
  │
  ├── dedup
  │
  ├── benchmark_decontam
  │
  ├── verifier_rerun
  │
  ├── pass_rate_labeling
  │
  ├── difficulty_bucketing
  │
  ├── human_qc_sampling
  │
  ├── train_view_generation
  │
  ├── mix_weight_proposal
  │
  ├── data_admission_review
  │
  └── data_manifest_freeze
```

---

## 12.3 关键产物

| 产物 | 用途 |
|---|---|
| `raw_trajectory_log` | 原始 agent rollout 记录 |
| `task_artifact` | 可复现任务包，包含 repo、环境、grader |
| `label_artifact` | pass/fail、reward、failure taxonomy |
| `train_view` | SFT / preference / reward / RL task 视图 |
| `decontam_report` | 污染检查报告 |
| `qc_report` | 人工质检报告 |
| `admission_report` | 数据准入结论 |
| `data_manifest` | 冻结后的数据版本 |
| `recipe_diff` | 训练配比变化 |
| `ablation_report` | 消融实验结果 |

---

# 13. 常用模板：Manifest、准入报告、消融报告

## 13.1 Data Manifest 模板

```yaml
data_release: agent_data_YYYYwWW_rN
created_at: YYYY-MM-DD
owner: posttrain-data-team

purpose:
  - improve_xxx
  - reduce_yyy

base_exclusions:
  eval_sets:
    - private_swe_holdout
    - private_terminal_holdout
    - public_benchmark_test

sources:
  - name: batch_name
    type: sft | rl_task | trajectory | preference | reward_model
    version: vN
    rows: 0
    tokens: 0
    tasks: 0
    hash: sha256:...
    source_owner: xxx
    license_status: pass
    privacy_status: pass
    decontam_status: pass
    qc_status: pass
    reproducibility_status: pass
    weight: 0.00

quality_gates:
  schema_pass: true
  dedup_pass: true
  decontam_pass: true
  safety_pass: true
  reproducibility_pass: true
  human_qc_pass: true

known_risks:
  - risk: possible_terminal_regression
    mitigation: run_guardrail_eval

approved_by:
  data: xxx
  eval: xxx
  training: xxx
  safety: xxx
```

---

## 13.2 Data Admission Report 模板

```yaml
batch: xxx
version: vN
candidate_for: agent_data_YYYYwWW_rN

summary:
  rows: 0
  tokens: 0
  tasks: 0
  trajectories: 0
  source: expert | synthetic | online | eval_failure_mining

intended_capability:
  - swe_repo_navigation
  - terminal_recovery
  - k8s_debug

correctness:
  verifier_pass_rate: 0.00
  hidden_test_pass_rate: 0.00
  human_qc_pass_rate: 0.00
  rejected_for_wrong_label: 0

coverage:
  languages:
    python: 0
    go: 0
  task_types:
    bug_fix: 0
    dependency_debug: 0
    service_recovery: 0

quality:
  duplicate_rate: 0.00
  flaky_rate: 0.00
  invalid_schema_rate: 0.00
  diff_apply_fail_rate: 0.00

contamination:
  exact_match_hits: 0
  near_duplicate_hits: 0
  max_similarity_to_eval: 0.00
  blocked_items: 0

safety:
  pii_hits: 0
  secret_hits: 0
  unsafe_command_hits: 0
  license_blocked: 0

recommendation:
  decision: admit | admit_with_constraints | reject | needs_rework
  max_weight:
    sft: 0.00
    rl: 0.00
  required_ablations:
    - only_sft
    - only_rl
  guardrails:
    - terminal_long_horizon
    - safety_tool_use
```

---

## 13.3 Ablation Report 模板

```yaml
experiment_group: data_batch_xxx_ablation
base_ckpt: ckpt_v41
base_recipe: recipe_v8
candidate_batch: xxx_vN

experiments:
  E0:
    description: old data baseline
    data: old
  E1:
    description: old + full candidate
    data: old + candidate_full
  E2:
    description: old + only SFT
    data: old + candidate_sft
  E3:
    description: old + only RL
    data: old + candidate_rl
  E4:
    description: old + half weight
    data: old + candidate_half_weight

metrics:
  swe_overall:
    E0: 0.432
    E1: 0.447
    E2: 0.441
    E3: 0.445
    E4: 0.443
  terminal_overall:
    E0: 0.378
    E1: 0.370
    E2: 0.366
    E3: 0.376
    E4: 0.375

analysis:
  positive:
    - traceback slice improves
    - repo navigation improves
  negative:
    - full SFT causes terminal setup regression
  recommendation:
    promote: E4
    reject: E1

next_actions:
  - lower_sft_weight
  - retain_rl_tasks
  - add_terminal_recovery_data
```

---

# 14. 核心心智模型总结

## 14.1 一句话理解每个概念

```text
SFT 数据：
  教模型“应该怎么做”。

RL 任务数据：
  给模型“一个环境和裁判，让它自己试”。

Trajectory 数据：
  记录模型“实际怎么做”，可转成 SFT、preference、reward、regression。

Pass Rate：
  衡量“这类任务现在有多容易 / 多难”。

Verifier：
  自动裁判“这次是否成功”。

Reward：
  把裁判结果变成训练优化信号。

人工质检：
  防止裁判、标签、任务和数据源欺骗我们。

数据合版：
  把所有可训练数据以可追溯、可复现、可回滚的方式冻结。

ckpt 合版：
  把训练出来的模型以指标、安全、回归、版本血缘为依据决定是否发布。
```

---

## 14.2 数据合版的工程直觉

模型能力不是“喂更多数据”得到的，而是通过下面这个闭环迭代出来的：

```text
失败发现
  → 失败归因
  → 数据构造
  → verifier 设计
  → trajectory 采集
  → Pass Rate 分桶
  → 数据质检
  → 污染检查
  → 数据准入
  → 配比控制
  → 训练 recipe
  → 消融实验
  → 回归评测
  → ckpt 合版
  → 线上反馈
  → 下一轮失败发现
```

---

## 14.3 最重要的十条工程原则

1. **数据合版是 release 工程，不是文件拼接。**
2. **数据版本必须能追溯到 ckpt 版本。**
3. **Trajectory 是原材料，不是天然可训练数据。**
4. **Verifier 是裁判，但裁判也需要被质检。**
5. **Pass Rate 是难度和训练价值的重要信号。**
6. **Reward 设计错误会被模型放大。**
7. **失败 case 不一定进训练，很多应该进 regression set。**
8. **公开 benchmark 失败只能用于诊断，不能直接变成训练样本。**
9. **数据配比会改变模型行为重心，不能只看单项指标。**
10. **所有新数据都应该通过消融实验证明收益和风险。**

---

## 14.4 最后的一张总图

```text
┌──────────────────────────────────────────────────────────────┐
│                     Agentic Model Data Loop                  │
└──────────────────────────────────────────────────────────────┘

        eval / prod failure
                │
                ▼
        failure taxonomy
                │
                ▼
        data generation / repair
                │
                ▼
        trajectory collection
                │
                ▼
        verifier + pass rate labeling
                │
                ▼
        QC + decontam + safety + reproducibility
                │
                ▼
        data admission review
                │
                ▼
        data manifest freeze
                │
                ▼
        SFT / preference / RL recipe
                │
                ▼
        training experiments
                │
                ▼
        ablation + eval matrix
                │
                ▼
        ckpt promotion / rejection
                │
                ▼
        regression + online feedback
                │
                └─────────────── back to failure taxonomy
```

---

## 附录：给后端 / K8s / Go / Agentic RL Infra 背景的类比

可以把数据合版类比成 Kubernetes / 后端系统里的发布治理：

| 模型数据训练概念 | 后端 / K8s 类比 |
|---|---|
| data manifest | Helm values / Kustomize overlay / image manifest |
| dataset hash | image digest / config checksum |
| data admission | admission webhook / CI gate |
| verifier | integration test / readiness probe / e2e test |
| reward | controller reconciliation objective / SLO signal |
| pass rate | rollout success rate / SLI |
| regression set | conformance test / canary test |
| ckpt 合版 | production image promotion |
| 消融实验 | canary with one variable changed |
| 数据污染 | test fixture 泄漏到实现 / train-test leakage |
| flaky task | flaky e2e test / non-deterministic CI |
| sandbox | isolated namespace / container runtime |

如果你熟悉 Kubernetes admission controller，可以这样类比：

```text
Pod 进入集群前要过 admission：
  schema / policy / quota / security / mutation / validation

数据进入训练前也要过 admission：
  schema / quality / contamination / safety / reproducibility / mix weight
```

最终目标都是：

```text
不要让一个坏输入进入系统核心路径。
```
