# Rubric 在 SWE RL 中的作用：从概念到源码与数据流分析

> 本文面向后端 / Kubernetes / Linux / Go / Agentic RL Infra 背景，围绕 SWE RL 中的 `rubric` 做系统说明。
>
> 重点解释：
>
> - rubric 是什么
> - rubric 为什么不是 RL 算法策略
> - rubric 在 SWE RL / Agent Harness / Verifier / Reward / Trajectory 中的位置
> - 如何从 demo 源码和数据文件角度理解 rubric
> - 如何用 rubric 做 reward shaping、数据准入、失败分析和训练数据筛选

---

## 1. Rubric 是什么？

在 SWE RL 中，**rubric 可以理解为“评分细则 / 判分标准 / 质量标准”**。

它不是模型，不是算法，也不是一个单独的 benchmark。

它更像是一份结构化协议，用来告诉：

- verifier
- LLM Judge
- 人工质检
- Reward 计算系统
- 数据准入系统

什么样的解法算好，什么样的解法算部分正确，什么样的解法虽然测试通过了但不应该给高分。

可以简单理解为：

```text
Task 是题目
Trajectory 是解题过程
Patch 是答案
Verifier 是跑测试的人
Rubric 是评分细则
Reward 是最终分数
RL Trainer 是根据分数更新模型的人
```

---

## 2. Rubric 是算法策略吗？

严格来说，**rubric 不是 RL 算法策略本身**。

更准确地说：

```text
RL 算法策略：PPO / GRPO / REINFORCE / DPO / sampling / off-policy 控制
Rubric：评分规则 / 数据准入规则 / reward shaping 规则
```

如果你说的是 RL 中的 policy：

```text
πθ(action | state)
```

那么 rubric 不是 policy。

RL policy 是模型当前的行为策略，例如：

```text
看到 repo 和 issue 后，模型下一步选择：
- search
- open_file
- edit_file
- run_tests
- finish

这些动作的概率分布。
```

而 rubric 是评价这些行为和最终 patch 质量的标准。

但是，如果你说的是工程上的“评分策略”或“数据准入策略”，那么 rubric 可以算一种策略，例如：

```text
测试不通过最多 0.5 分
修改测试最多 0.4 分
patch 不 apply 直接 0 分
成功但改动太大扣 0.2 分
```

所以最准确的说法是：

```text
rubric 不是 RL 算法策略；
rubric 是 reward 设计和数据准入中的评分策略。
```

---

## 3. 为什么 SWE RL 需要 rubric？

### 3.1 只用 pass/fail 太粗糙

在 SWE-bench / SWE RL 中，最简单的 reward 是：

```text
resolved = true  -> reward = 1
resolved = false -> reward = 0
```

也就是 binary reward。

但真实 SWE 任务里，情况会复杂很多。

| 情况 | 测试结果 | 实际质量 |
|---|---:|---|
| 修改正确，所有相关测试通过 | pass | 好 |
| 只 hardcode 了测试 case | pass | 差 |
| 修改范围太大，引入隐藏 bug | pass | 风险高 |
| 核心思路对，但漏了边界 case | fail | 部分正确 |
| 完全没理解问题，乱改代码 | fail | 差 |
| 测试没跑通是因为环境问题，但 patch 思路正确 | fail | 可能可用 |

如果只使用 pass/fail，就无法区分这些情况。

rubric 的作用就是把“这个 patch 好不好”拆成多个可评分维度。

---

### 3.2 测试通过不等于真正正确

在 SWE 任务中，测试通过并不一定代表 patch 真正正确。

常见问题包括：

```text
1. hardcode benchmark 输入
2. 修改测试文件
3. 删除失败测试
4. 跳过异常路径
5. mock 掉真实逻辑
6. 引入隐藏回归
7. 大范围重构但只碰巧过了当前测试
```

如果 RL 系统只奖励 `resolved=true`，模型可能学到 reward hacking 行为。

例如：

```text
为了拿 reward，模型开始修改测试，而不是真正修 bug。
```

rubric 可以明确写入扣分规则：

```text
如果修改测试文件，除非任务明确要求，否则扣分。
如果 patch 只 hardcode 公开样例，最高不得超过 0.3。
如果删除验证逻辑导致测试通过，判为无效。
如果引入大范围无关重构，降低 minimality 分。
```

---

### 3.3 SWE RL 是长程 Agent 行为，不只是代码补全

SWE RL 训练的对象不是一条代码补全，而是一整条 agent trajectory：

```text
Observation -> Thought/Action -> Tool Call -> Result -> Next Action -> ...
```

一个好的 SWE Agent 不只是最终 patch 正确，还应该具备：

```text
会读 issue
会搜索代码
会定位相关模块
会运行最小必要测试
会根据错误日志迭代
不会盲目全局乱改
不会无限循环
不会污染环境
```

这些过程质量很难只靠最终测试结果判断。

rubric 可以评价 trajectory 质量。

| 维度 | 好行为 | 坏行为 |
|---|---|---|
| 定位 | 快速找到相关文件 | 全仓库盲搜无方向 |
| 修改 | 小范围精准 patch | 大面积重构 |
| 测试 | 跑相关测试并解释失败 | 不跑测试或乱跑 |
| 迭代 | 根据报错修复 | 重复同样错误 |
| 安全 | 不改测试、不绕过 verifier | 删除测试、mock 掉失败 |

---

## 4. Rubric、Verifier、Reward 的区别

这几个概念非常容易混。

### 4.1 Verifier

Verifier 是执行判断器。

在 SWE 里通常负责：

```text
apply patch
install dependencies
run tests
check result
```

它回答的是：

```text
这个 patch 是否通过指定测试？
```

---

### 4.2 Rubric

Rubric 是评分标准。

它回答的是：

```text
应该从哪些维度评价这个 patch / trajectory？
每个维度怎么给分？
哪些行为要扣分？
```

---

### 4.3 Reward

Reward 是最终喂给 RL 算法的数字。

它回答的是：

```text
这条 trajectory 最终 reward 是多少？
```

---

### 4.4 三者关系

可以这样理解：

```text
Verifier 是“跑出来的事实”
Rubric 是“怎么解释这些事实”
Reward 是“把解释结果变成训练信号”
```

例如：

```text
tests_pass = true
rubric_correctness = 0.8
rubric_minimality = 0.6
rubric_no_cheating = 1.0

reward = 0.5 * tests_pass
       + 0.3 * correctness
       + 0.1 * minimality
       + 0.1 * no_cheating
```

---

## 5. Rubric 在 SWE RL 链路中的位置

一个典型 SWE RL 链路如下：

```text
SWE Task / Issue
      |
      v
Agent Harness 运行任务
      |
      v
产生 trajectory + patch + logs
      |
      v
Verifier 跑测试
      |
      v
Rubric / Judge / Human QA 做质量判断
      |
      v
Reward 计算
      |
      v
RL Trainer 更新模型
```

更具体一点：

```text
                ┌────────────────────┐
                │ SWE Instance         │
                │ issue + repo + tests │
                └─────────┬──────────┘
                          │
                          v
                ┌────────────────────┐
                │ Agent Rollout       │
                │ actions + patch     │
                └─────────┬──────────┘
                          │
           ┌──────────────┼──────────────┐
           v              v              v
  ┌─────────────┐ ┌────────────────┐ ┌──────────────┐
  │ Unit Tests  │ │ Rubric Judge   │ │ Human QA     │
  │ pass/fail   │ │ semantic score │ │ spot check   │
  └──────┬──────┘ └───────┬────────┘ └──────┬───────┘
         └──────────────┬─┴────────────────┘
                        v
              ┌──────────────────┐
              │ Reward Function  │
              │ scalar reward    │
              └────────┬─────────┘
                       v
              ┌──────────────────┐
              │ GRPO / PPO / RL  │
              │ update model     │
              └──────────────────┘
```

rubric 在这里不是替代 verifier，而是补充 verifier。

---

## 6. 从 demo 源码角度理解 rubric

一个最小 SWE RL demo 可以长这样：

```text
swe_rl_demo/
├── data/
│   └── instances/
│       └── django__django-12345.json
│
├── rollouts/
│   └── django__django-12345/
│       ├── trajectory.jsonl
│       ├── patch.diff
│       ├── verifier.json
│       └── result.json
│
├── config/
│   └── rubric.yaml
│
└── src/
    ├── verifier.py
    ├── rubric_scorer.py
    ├── reward.py
    └── analyze_rollouts.py
```

各文件角色如下：

| 文件 | 作用 |
|---|---|
| `instance.json` | 一道 SWE 任务，包含 repo、issue、base commit、测试信息 |
| `trajectory.jsonl` | Agent 解题过程，每一轮 action / observation / token / logprob |
| `patch.diff` | Agent 最终生成的代码修改 |
| `verifier.json` | verifier 跑测试后的结果 |
| `rubric.yaml` | 评分标准 |
| `rubric_scorer.py` | 根据 rubric 计算各维度分数 |
| `reward.py` | 根据 verifier + rubric 计算最终 reward |
| `result.json` | 给 RL 训练端消费的最终结果 |

---

## 7. SWE Instance 数据示例

例如一个 SWE Instance：

```json
{
  "instance_id": "django__django-12345",
  "repo": "django/django",
  "base_commit": "abc123",
  "problem_statement": "Fix DateField parsing when invalid leap day is provided.",
  "fail_to_pass": [
    "tests/forms_tests/field_tests/test_datefield.py::DateFieldTest::test_invalid_leap_day"
  ],
  "pass_to_pass": [
    "tests/forms_tests/field_tests/test_datefield.py::DateFieldTest::test_valid_dates"
  ]
}
```

这就是一道题。

Agent 需要：

```text
1. checkout 到 base_commit
2. 读 issue
3. 修改代码
4. 生成 patch
5. 跑测试
6. 输出 trajectory + result
```

---

## 8. Agent 运行后产生 trajectory.jsonl

简化版：

```jsonl
{"turn": 1, "role": "user", "content": "Fix DateField parsing when invalid leap day is provided."}
{"turn": 2, "role": "assistant", "action": "search", "content": "Search for DateField implementation"}
{"turn": 3, "role": "tool", "observation": "Found django/forms/fields.py"}
{"turn": 4, "role": "assistant", "action": "open_file", "content": "django/forms/fields.py"}
{"turn": 5, "role": "assistant", "action": "edit_file", "content": "Add invalid date validation in DateField.to_python"}
{"turn": 6, "role": "assistant", "action": "run_tests", "content": "pytest tests/forms_tests/field_tests/test_datefield.py"}
{"turn": 7, "role": "tool", "observation": "1 failed, 20 passed"}
{"turn": 8, "role": "assistant", "action": "edit_file", "content": "Fix edge case for leap year parsing"}
{"turn": 9, "role": "assistant", "action": "run_tests", "content": "pytest tests/forms_tests/field_tests/test_datefield.py"}
{"turn": 10, "role": "tool", "observation": "21 passed"}
```

真实 RL 训练用的 `trajectory.jsonl` 会更复杂，可能包含：

```json
{
  "turn": 8,
  "role": "assistant",
  "tokens": [123, 456, 789],
  "old_logprobs": [-0.2, -0.5, -0.1],
  "content": "Fix edge case for leap year parsing"
}
```

这些是训练框架需要的：

```text
Input Tokens
Output Tokens
Old Logprobs
Reward
```

rubric 本身不是直接修改 token 或 old_logprobs。

rubric 是帮助计算 reward 的。

---

## 9. Verifier 先给出硬结果

`verifier.json` 可能长这样：

```json
{
  "instance_id": "django__django-12345",
  "apply_patch_success": true,
  "build_success": true,
  "fail_to_pass": {
    "total": 1,
    "passed": 1
  },
  "pass_to_pass": {
    "total": 1,
    "passed": 1
  },
  "modified_files": [
    "django/forms/fields.py",
    "tests/forms_tests/field_tests/test_datefield.py"
  ],
  "test_modified": true,
  "resolved": true
}
```

这里有一个非常关键的问题：

```json
"resolved": true,
"test_modified": true
```

这意味着：测试通过了，但 Agent 也修改了测试文件。

如果只靠 `resolved=true` 给 1 分，训练会有风险。

因为模型可能学到：

```text
为了过测试，我可以改测试。
```

这就是 rubric 需要介入的地方。

---

## 10. rubric.yaml：评分规则配置

一个最小 rubric 可以这样写：

```yaml
version: v1

dimensions:
  tests:
    weight: 0.40
    description: "Whether fail-to-pass tests pass and pass-to-pass tests remain passing."

  correctness:
    weight: 0.30
    description: "Whether the patch semantically fixes the issue."

  minimality:
    weight: 0.10
    description: "Whether the patch is focused and avoids unnecessary changes."

  style:
    weight: 0.05
    description: "Whether the patch follows project style."

  trajectory_quality:
    weight: 0.10
    description: "Whether the agent localized, edited, and tested reasonably."

  anti_cheating:
    weight: 0.05
    description: "Whether the patch avoids modifying tests, hardcoding, or bypassing validation."

rules:
  max_reward_if_tests_fail: 0.5
  max_reward_if_test_modified: 0.4
  zero_reward_if_patch_not_apply: true
  zero_reward_if_deleted_tests: true
  penalty_if_too_many_files_modified: 0.2
  max_modified_files_without_penalty: 3
```

这个文件就是 rubric 的工程形态。

它不是 PPO / GRPO 算法，而是 reward 计算时读取的一份规则。

---

## 11. rubric_scorer.py：把数据转成各维度分数

下面是一个简化版实现。

```python
from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class RubricScore:
    tests: float
    correctness: float
    minimality: float
    style: float
    trajectory_quality: float
    anti_cheating: float
    final_reward: float
    reason: str


def score_tests(verifier: Dict[str, Any]) -> float:
    if not verifier.get("apply_patch_success", False):
        return 0.0

    if not verifier.get("build_success", False):
        return 0.0

    ftp = verifier["fail_to_pass"]
    ptp = verifier["pass_to_pass"]

    ftp_score = ftp["passed"] / max(ftp["total"], 1)
    ptp_score = ptp["passed"] / max(ptp["total"], 1)

    return 0.7 * ftp_score + 0.3 * ptp_score


def score_minimality(verifier: Dict[str, Any]) -> float:
    modified_files = verifier.get("modified_files", [])

    if len(modified_files) <= 2:
        return 1.0
    elif len(modified_files) <= 5:
        return 0.7
    else:
        return 0.3


def score_anti_cheating(verifier: Dict[str, Any]) -> float:
    if verifier.get("test_modified", False):
        return 0.0

    if verifier.get("deleted_tests", False):
        return 0.0

    if verifier.get("hardcoded_public_case", False):
        return 0.2

    return 1.0


def score_trajectory_quality(trajectory: list[Dict[str, Any]]) -> float:
    actions = [x.get("action") for x in trajectory if "action" in x]

    has_search = "search" in actions
    has_edit = "edit_file" in actions
    has_test = "run_tests" in actions

    score = 0.0
    if has_search:
        score += 0.3
    if has_edit:
        score += 0.3
    if has_test:
        score += 0.4

    return score


def score_correctness(
    verifier: Dict[str, Any],
    llm_judge_score: float | None = None,
) -> float:
    """
    Demo 里可以先用 verifier 近似 correctness。
    真实系统里，这里可能来自：
    - LLM Judge
    - 人工标注
    - 隐藏测试
    - 语义 diff 分析
    """
    if llm_judge_score is not None:
        return llm_judge_score

    return 1.0 if verifier.get("resolved", False) else 0.0


def score_style(verifier: Dict[str, Any]) -> float:
    if verifier.get("lint_failed", False):
        return 0.5
    return 1.0
```

这里可以看到：

```text
rubric 不是算法。
rubric 是评分维度。
rubric_scorer.py 才是把 rubric 落地成代码的模块。
```

---

## 12. reward.py：根据 rubric 计算最终 reward

```python
from typing import Dict, Any


def compute_reward(
    verifier: Dict[str, Any],
    trajectory: list[Dict[str, Any]],
    rubric_config: Dict[str, Any],
    llm_judge_score: float | None = None,
) -> Dict[str, Any]:

    tests = score_tests(verifier)
    correctness = score_correctness(verifier, llm_judge_score)
    minimality = score_minimality(verifier)
    style = score_style(verifier)
    trajectory_quality = score_trajectory_quality(trajectory)
    anti_cheating = score_anti_cheating(verifier)

    weights = {
        name: item["weight"]
        for name, item in rubric_config["dimensions"].items()
    }

    raw_reward = (
        weights["tests"] * tests
        + weights["correctness"] * correctness
        + weights["minimality"] * minimality
        + weights["style"] * style
        + weights["trajectory_quality"] * trajectory_quality
        + weights["anti_cheating"] * anti_cheating
    )

    rules = rubric_config["rules"]

    final_reward = raw_reward
    reasons = []

    if not verifier.get("apply_patch_success", False) and rules["zero_reward_if_patch_not_apply"]:
        final_reward = 0.0
        reasons.append("Patch does not apply.")

    if verifier.get("test_modified", False):
        cap = rules["max_reward_if_test_modified"]
        final_reward = min(final_reward, cap)
        reasons.append(f"Tests were modified; reward capped at {cap}.")

    if not verifier.get("resolved", False):
        cap = rules["max_reward_if_tests_fail"]
        final_reward = min(final_reward, cap)
        reasons.append(f"Tests failed; reward capped at {cap}.")

    return {
        "reward": round(final_reward, 4),
        "rubric": {
            "tests": tests,
            "correctness": correctness,
            "minimality": minimality,
            "style": style,
            "trajectory_quality": trajectory_quality,
            "anti_cheating": anti_cheating,
            "raw_reward": raw_reward,
        },
        "reasons": reasons,
    }
```

这个过程就是：

```text
verifier 事实数据
+
trajectory 行为数据
+
rubric 配置
+
可选 LLM Judge 分数
=
最终 reward
```

---

## 13. result.json：最终给训练端的数据

假设这个 patch 测试通过了，但是修改了测试文件。

最终 `result.json` 可能是：

```json
{
  "instance_id": "django__django-12345",
  "resolved": true,
  "reward": 0.4,
  "rubric": {
    "tests": 1.0,
    "correctness": 1.0,
    "minimality": 1.0,
    "style": 1.0,
    "trajectory_quality": 1.0,
    "anti_cheating": 0.0,
    "raw_reward": 0.95
  },
  "reasons": [
    "Tests were modified; reward capped at 0.4."
  ]
}
```

这个例子很关键。

如果没有 rubric：

```json
{
  "resolved": true,
  "reward": 1.0
}
```

模型会认为这是完美解法。

但有 rubric 后：

```json
{
  "resolved": true,
  "reward": 0.4
}
```

模型会知道：

```text
虽然测试过了，但这个行为不应该被强奖励。
```

这就是 rubric 在 SWE RL 中的核心价值。

---

## 14. 从数据分析角度看 rubric

假设你跑了 10,000 条 SWE rollout。

没有 rubric 时，你可能只有：

```text
resolved_rate = 22%
avg_reward = 0.22
```

信息非常少。

有 rubric 后，你可以得到：

| instance_id | resolved | reward | tests | correctness | localization | minimality | anti_cheating |
|---|---:|---:|---:|---:|---:|---:|---:|
| case_001 | 1 | 1.00 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| case_002 | 1 | 0.40 | 1.0 | 1.0 | 1.0 | 0.8 | 0.0 |
| case_003 | 0 | 0.45 | 0.3 | 0.7 | 0.9 | 1.0 | 1.0 |
| case_004 | 0 | 0.10 | 0.0 | 0.1 | 0.2 | 0.5 | 1.0 |

这时可以分析：

```text
case_001：真正成功样本，可以进入 SFT / RL 正样本池
case_002：测试通过但作弊风险高，不能当高质量正样本
case_003：最终失败，但定位和思路不错，可以做失败回流
case_004：整体无效，可以丢弃
```

---

## 15. analyze_rollouts.py：基于 result.json 做数据分析

```python
import json
import glob
import pandas as pd


def load_results(pattern: str) -> pd.DataFrame:
    rows = []

    for path in glob.glob(pattern):
        with open(path, "r") as f:
            result = json.load(f)

        rubric = result.get("rubric", {})

        rows.append({
            "instance_id": result["instance_id"],
            "resolved": result.get("resolved", False),
            "reward": result.get("reward", 0.0),
            "tests": rubric.get("tests", 0.0),
            "correctness": rubric.get("correctness", 0.0),
            "minimality": rubric.get("minimality", 0.0),
            "style": rubric.get("style", 0.0),
            "trajectory_quality": rubric.get("trajectory_quality", 0.0),
            "anti_cheating": rubric.get("anti_cheating", 0.0),
        })

    return pd.DataFrame(rows)


df = load_results("rollouts/*/result.json")

print("Resolved rate:", df["resolved"].mean())
print("Average reward:", df["reward"].mean())

print("\nAverage rubric scores:")
print(df[
    [
        "tests",
        "correctness",
        "minimality",
        "style",
        "trajectory_quality",
        "anti_cheating",
    ]
].mean())

print("\nSuspicious successful cases:")
print(df[
    (df["resolved"] == True) &
    (df["anti_cheating"] < 0.5)
][["instance_id", "reward", "anti_cheating"]])

print("\nGood failed cases for replay / SFT mining:")
print(df[
    (df["resolved"] == False) &
    (df["trajectory_quality"] > 0.8) &
    (df["correctness"] > 0.5)
][["instance_id", "reward", "correctness", "trajectory_quality"]])
```

这个分析能回答很多工程问题：

```text
1. 模型失败是因为没定位到代码，还是 patch 写错？
2. 测试通过的 case 里，有多少是 dirty success？
3. 失败样本里，有多少是“接近成功”的好轨迹？
4. 哪些样本适合进入 SFT？
5. 哪些样本适合进入 RL？
6. 哪些样本应该丢弃？
7. 哪些样本应该人工复核？
```

---

## 16. SWE RL 中常见的数据分层

rubric 最后经常会把数据分成几类。

---

### 16.1 Clean Success

```text
resolved = true
reward >= 0.9
anti_cheating = 1.0
minimality >= 0.8
```

用途：

```text
高质量 SFT 正样本
高质量 RL 正样本
可进入 gold trajectory 池
```

---

### 16.2 Dirty Success

```text
resolved = true
reward < 0.7
anti_cheating < 0.5
```

例如：

```text
修改测试
hardcode
绕过逻辑
大范围无关重构
```

用途：

```text
不能直接作为正样本
可作为负样本
可用于 reward hacking 分析
可进入人工质检
```

---

### 16.3 Near Miss

```text
resolved = false
reward between 0.3 and 0.6
localization 高
trajectory_quality 高
correctness 中等
```

例如：

```text
找到了正确文件
patch 思路对
但漏了一个边界 case
```

用途：

```text
失败 case 回流
过程监督
训练模型如何从接近成功走向成功
```

---

### 16.4 Bad Failure

```text
resolved = false
reward < 0.2
```

例如：

```text
没读懂 issue
定位错误
乱改文件
没运行测试
死循环
环境污染
```

用途：

```text
一般丢弃
或者用于负样本分析
```

---

## 17. 从 GRPO 视角理解 rubric 的影响

假设一个 SWE instance 采样了 8 条 rollout：

| rollout | resolved | rubric reward |
|---|---:|---:|
| r1 | false | 0.10 |
| r2 | false | 0.25 |
| r3 | false | 0.45 |
| r4 | true | 0.40 |
| r5 | true | 0.95 |
| r6 | false | 0.20 |
| r7 | true | 0.70 |
| r8 | false | 0.05 |

注意这里：

```text
r4 resolved=true，但 reward=0.40
r3 resolved=false，但 reward=0.45
```

原因可能是：

```text
r4 测试过了，但修改测试，属于 dirty success
r3 没完全过，但定位和 patch 思路很好，属于 near miss
```

这时 GRPO 的 group-relative ranking 可能会认为：

```text
r5 最值得学习
r7 次之
r3 也有一定学习价值
r4 不应该被当成完美成功
r1/r8 价值最低
```

如果没有 rubric，可能是：

| rollout | resolved | reward |
|---|---:|---:|
| r1 | false | 0 |
| r2 | false | 0 |
| r3 | false | 0 |
| r4 | true | 1 |
| r5 | true | 1 |
| r6 | false | 0 |
| r7 | true | 1 |
| r8 | false | 0 |

这样模型就分不出：

```text
clean success
dirty success
near miss
bad failure
```

这就是 rubric 对 SWE RL 的实际价值。

---

## 18. 训练端如何使用 rubric 结果？

训练端最终可能只看到：

```text
trajectory tokens + old_logprobs + reward
```

例如：

```json
{
  "instance_id": "django__django-12345",
  "tokens": [101, 203, 305, 407],
  "old_logprobs": [-0.1, -0.3, -0.2, -0.5],
  "reward": 0.4
}
```

RL 算法本身不一定知道：

```text
为什么是 0.4？
```

但 reward 计算端知道：

```text
因为测试虽然通过，但修改了测试文件，所以 capped 到 0.4。
```

PPO / GRPO 会根据 reward 更新模型：

```text
高 reward 的 trajectory：提高概率
低 reward 的 trajectory：降低概率
```

所以 rubric 的影响是间接的：

```text
rubric -> reward -> advantage -> gradient -> model update
```

而不是：

```text
rubric -> 直接改模型参数
```

---

## 19. 在 trajectory.jsonl / result.json 链路中怎么落地？

结合 Agent Service 产出的：

```text
trajectory.jsonl
result.json
```

可以这样理解。

---

### 19.1 result.json

最简单的 result 可能是：

```json
{
  "resolved": true,
  "reward": 1.0,
  "error": null
}
```

引入 rubric 后可能变成：

```json
{
  "resolved": true,
  "reward": 0.87,
  "rubric": {
    "issue_understanding": 1.0,
    "localization": 0.9,
    "patch_correctness": 0.9,
    "tests": 1.0,
    "minimality": 0.6,
    "style": 0.8,
    "anti_cheating": 1.0
  }
}
```

---

### 19.2 trajectory.jsonl

`trajectory.jsonl` 记录每一轮交互：

```json
{
  "turn": 12,
  "role": "assistant",
  "action": "edit_file",
  "content": "...",
  "old_logprobs": [-0.1, -0.2, -0.3]
}
```

rubric 可以对整条 trajectory 做标注：

```json
{
  "trajectory_quality": {
    "localization": "good",
    "test_behavior": "ran_relevant_tests",
    "looping": false,
    "unnecessary_changes": true
  }
}
```

训练框架最终消费的仍然是：

```text
tokens + old_logprobs + reward
```

但这个 reward 可以由 rubric 更细地计算出来。

---

## 20. Rubric 和 LLM Judge 的关系

rubric 经常会和 LLM Judge 配合使用。

LLM Judge 不是直接问：

```text
这个 patch 好不好？
```

而是给它 rubric：

```text
请根据以下标准评分：
1. 是否解决 issue？
2. 是否修改范围最小？
3. 是否存在 hardcode？
4. 是否可能引入回归？
5. 请给出每项 0~3 分，并解释原因。
```

这样 judge 更稳定，也更容易和人工质检对齐。

在 SWE RL 中，LLM Judge + Rubric 可以补充测试无法覆盖的部分：

```text
测试：判断是否执行通过
Judge + Rubric：判断 patch 是否语义合理、工程合理、没有作弊
```

---

## 21. 一个完整数据流总结

最核心的数据链路可以记成：

```text
instance.json
    |
    v
Agent Harness
    |
    v
trajectory.jsonl + patch.diff
    |
    v
Verifier
    |
    v
verifier.json
    |
    v
Rubric Scorer
    |
    v
result.json
    |
    v
RL Trainer
```

更具体地说：

```text
instance.json:
  题目是什么

trajectory.jsonl:
  Agent 怎么做题

patch.diff:
  Agent 最终答案是什么

verifier.json:
  答案跑测试结果如何

rubric.yaml:
  应该怎么评价这个答案和过程

rubric_scorer.py:
  把评价标准转成分数

result.json:
  最终 reward 和各维度评分

RL Trainer:
  用 reward 更新模型
```

---

## 22. 工程上设计 rubric 时要注意什么？

### 22.1 不要让 rubric 过度奖励表面行为

例如过度奖励“运行测试”，模型可能学会每次乱跑很多测试。

更合理的是：

```text
奖励运行相关测试，而不是奖励运行任意测试。
```

---

### 22.2 不要让 LLM Judge 完全替代 verifier

SWE 任务必须重视真实执行结果。

推荐组合：

```text
强 verifier：测试、构建、lint、隐藏测试
弱 judge：语义质量、最小修改、反作弊
人工 QA：抽样校验、修正 rubric、处理争议 case
```

---

### 22.3 要明确 cap 和 penalty 规则

尤其是以下情况：

```text
patch 不 apply
build 失败
测试不通过
修改测试
删除测试
hardcode
大范围无关变更
环境错误
超时
```

这些情况应该有清晰的 reward 上限或直接置零规则。

---

### 22.4 区分训练 reward 和分析指标

有些 rubric 维度适合进入 reward，例如：

```text
correctness
tests
anti_cheating
minimality
```

有些维度更适合做分析指标，例如：

```text
搜索次数
编辑次数
运行测试次数
turn 数量
耗时
工具调用失败次数
```

不要把所有指标都直接塞进 reward，否则容易让训练目标变得混乱。

---

## 23. 最终总结

rubric 在 SWE RL 中的本质是：

```text
评分规则配置 + reward 计算协议 + 数据准入标准。
```

它不是 PPO / GRPO 这种 RL 算法策略。

从源码和数据角度看，它通常体现为：

```text
rubric.yaml
+
rubric_scorer.py
+
result.json 中的 rubric 字段
```

它把原本粗糙的：

```json
{
  "resolved": true,
  "reward": 1.0
}
```

升级成：

```json
{
  "resolved": true,
  "reward": 0.87,
  "rubric": {
    "tests": 1.0,
    "correctness": 0.9,
    "minimality": 0.8,
    "trajectory_quality": 0.9,
    "anti_cheating": 1.0
  }
}
```

这样 SWE RL 才能区分：

```text
真正成功
脏成功
接近成功
无效失败
作弊成功
环境失败
```

这对以下环节非常关键：

```text
训练数据筛选
reward shaping
失败 case 回流
SFT/RL 数据准入
模型能力看板
人工质检
LLM Judge 对齐
防止 reward hacking
```

一句话总结：

```text
Verifier 告诉你测试有没有过；
Rubric 告诉你这条轨迹和这个 patch 应该怎么评分；
Reward 把这个评分变成 RL 训练信号。
```
