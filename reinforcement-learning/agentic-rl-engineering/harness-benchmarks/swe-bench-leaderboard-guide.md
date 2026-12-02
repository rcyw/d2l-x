# SWE-bench 数据集、评测分数与 Leaderboard 查询指南

> 整理日期：2026-06-10  
> 适用背景：Agentic RL Infra / SWE Agent 评测 / 模型合版准入 / 竞品模型跑分对齐  
> 重点问题：SWE-bench Verified、SWE-bench Multilingual、SWE-Bench Pro 分别是什么；评测分数怎么算；leaderboard 去哪里看；新模型发布后如何查证跑分。

---

## 1. 一句话结论

SWE-bench 系列 benchmark 本质上是在测试一个模型或 Agent 系统能否解决真实 GitHub issue：给定一个仓库、一个 issue 描述、一个 base commit，Agent 需要在代码仓库中生成 patch，然后评测系统把 patch apply 回去，运行测试，判断这个 issue 是否被解决。

对 SWE-bench Verified / Multilingual / Pro 这类榜单，最核心指标通常是：

```text
Resolved Rate = resolved_cases / submitted_cases
```

如果完整跑 SWE-bench Verified：

```text
score = resolved / 500
```

例如：

```text
362 / 500 = 72.4%
```

但是要特别注意：SWE-bench 的公开分数通常不是“模型裸分”，而是：

```text
模型能力 × Agent 框架 × Prompt 策略 × 工具能力 × 上下文策略 × budget × sandbox/eval 稳定性
```

所以同一个模型，放在 mini-SWE-agent、OpenHands、SWE-agent、Claude Code、Codex CLI、Aider、自研 Agent Harness 中，分数可能明显不同。

---

## 2. SWE-bench 家族中几个常见数据集

### 2.1 SWE-bench Full

SWE-bench Full 是最原始、完整的 SWE-bench test split，主要来自 Python 开源仓库的真实 GitHub issue 与 PR。

| 项目 | 说明 |
|---|---|
| 任务类型 | 真实 GitHub issue resolving |
| 语言 | 主要是 Python |
| 官方页面口径 | Full 为 2294 instances |
| 适合用途 | 更完整的研究评测，但成本高、运行慢 |

官方入口：

- SWE-bench 官方 Leaderboards：<https://www.swebench.com/>
- SWE-bench GitHub：<https://github.com/swe-bench/SWE-bench>
- SWE-bench Evaluation Guide：<https://www.swebench.com/SWE-bench/guides/evaluation/>

---

### 2.2 SWE-bench Verified

SWE-bench Verified 是人工验证后的 SWE-bench 子集。它由 SWE-bench 团队与 OpenAI 合作推出，人工 annotator 会检查问题描述是否清晰、test patch 是否正确、任务是否可解。

| 项目 | 说明 |
|---|---|
| 数量 | 500 cases |
| 来源 | SWE-bench 的 human-filtered subset |
| 语言 | 主要是 Python |
| 重点 | 更可靠、争议更少、业界最常引用 |
| 常见指标 | `% Resolved` / `Resolved Rate` |

你之前的理解中：

```text
SWE-bench Verified 是 500 个 case
```

这个判断是对的。

官方入口：

- SWE-bench Verified Leaderboard：<https://www.swebench.com/verified.html>
- SWE-bench 官方总榜：<https://www.swebench.com/>
- OpenAI 介绍 SWE-bench Verified：<https://openai.com/index/introducing-swe-bench-verified/>
- SWE-bench FAQ：<https://www.swebench.com/SWE-bench/faq/>

---

### 2.3 SWE-bench Lite

SWE-bench Lite 是为了降低评测成本、方便快速迭代而精选出来的子集。

| 项目 | 说明 |
|---|---|
| 数量 | 300 cases |
| 来源 | SWE-bench Full 的 curated subset |
| 语言 | 主要是 Python |
| 适合用途 | 本地实验、快速 smoke test、agent 框架迭代 |

注意：

```text
300 个 case 更常对应 SWE-bench Lite，而不是 SWE-Bench Pro。
```

官方入口：

- SWE-bench Lite 页面：<https://www.swebench.com/lite.html>
- SWE-bench 官方总榜：<https://www.swebench.com/>

---

### 2.4 SWE-bench Multilingual

SWE-bench Multilingual 是 SWE-bench 官方家族中用于多语言代码仓库 issue resolving 的 benchmark。

| 项目 | 说明 |
|---|---|
| 数量 | 300 cases |
| 覆盖语言 | C、C++、Go、Java、JavaScript/TypeScript、PHP、Ruby、Rust 等 |
| 仓库数量 | 42 个仓库 |
| 适合用途 | 评估模型跨语言软件工程能力 |

你之前问：

```text
Multilingual 是不是 700 个？
```

这个要修正：SWE-bench 官方 Multilingual 不是 700，而是 300 个 curated tasks。

官方入口：

- SWE-bench Multilingual Leaderboard：<https://www.swebench.com/multilingual-leaderboard.html>
- SWE-bench 官方总榜：<https://www.swebench.com/>

补充区分：

| 名称 | 是否 SWE-bench 官方家族 | 数量/特点 |
|---|---:|---|
| SWE-bench Multilingual | 是 | 300 tasks，9 种语言左右，42 个仓库 |
| Multi-SWE-bench | 不是同一个东西 | 另一个 multilingual issue resolving benchmark，规模更大 |

Multi-SWE-bench 入口：

- Multi-SWE-bench 官网：<https://multi-swe-bench.github.io/>
- Multi-SWE-bench 论文：<https://arxiv.org/abs/2504.02605>

---

### 2.5 SWE-Bench Pro

SWE-Bench Pro 是 Scale Labs 推出的更难、更偏真实工业代码复杂度的 benchmark。它不是 SWE-bench 官方主站统一展示的普通子榜，而是主要在 Scale Labs 的 leaderboard 页面上看。

| 子集 | 数量 | 说明 |
|---|---:|---|
| Public Set | 731 | 公开榜单主入口，来自公开 copyleft 仓库 |
| Private Set | 276 | 来自 18 个私有/商业代码库，单独 private leaderboard |
| Held-out Set | 858 | 保留集，不公开发布榜单结果 |
| 总计 | 1865 | 41 个 professional repositories |

所以你之前问：

```text
SWE-Bench Pro 是不是 300 个？
```

这个要修正：不是 300。SWE-Bench Pro 总计 1865 个任务，其中 Public Set 是 731 个。

官方/主要入口：

- SWE-Bench Pro Public Leaderboard：<https://labs.scale.com/leaderboard/swe_bench_pro_public>
- SWE-Bench Pro Private Leaderboard：<https://labs.scale.com/leaderboard/swe_bench_pro_private>
- SWE-Bench Pro GitHub：<https://github.com/scaleapi/SWE-bench_Pro-os>
- SWE-Bench Pro Hugging Face：<https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro>

---

## 3. 数据集数量速查表

| Benchmark | 常用简称 | 数量 | 主要入口 | 备注 |
|---|---|---:|---|---|
| SWE-bench Full | Full | 2294 | SWE-bench 官方总榜 | 原始完整 test split |
| SWE-bench Verified | Verified | 500 | SWE-bench Verified Leaderboard | 最常被模型发布报告引用 |
| SWE-bench Lite | Lite | 300 | SWE-bench Lite 页面 | 低成本快速评测 |
| SWE-bench Multilingual | Multilingual | 300 | SWE-bench Multilingual Leaderboard | 多语言 curated tasks |
| SWE-bench Multimodal | Multimodal | 517 | SWE-bench 官方总榜 | 带视觉元素的 issue |
| SWE-Bench Pro Public | Pro Public | 731 | Scale Labs Public Leaderboard | 更难、更抗污染 |
| SWE-Bench Pro Private | Pro Private | 276 | Scale Labs Private Leaderboard | 私有商业代码库 |
| SWE-Bench Pro Held-out | Pro Held-out | 858 | 不公开榜单 | 用于 future/internal eval |
| SWE-Bench Pro Total | Pro Total | 1865 | Scale / GitHub / HF | 三个子集合计 |

---

## 4. Leaderboard 是什么？

Leaderboard 可以理解成“公开排行榜”。

它把不同模型或不同 Agent 系统在同一个 benchmark 上的结果放在一起比较。对 SWE-bench 这类任务，leaderboard 里通常会展示：

```text
model_name
agent / scaffold / harness
dataset / split
resolved %
resolved cases
submitted cases
cost
step limit
token budget
scaffold 是否公开
提交方
运行说明
```

比如 SWE-bench 官方 leaderboard 支持按这些维度筛选：

```text
Agent:
  mini-SWE-agent v2
  mini-SWE-agent v0-v2
  All OSS agents
  All agents

Models:
  All models
  Open source only
  Proprietary only

Compare:
  Resolved
  Resolved by repository
  Resolved by language
  Resolved vs cost
  Resolved vs step limit
  Cumulative cost distribution
  Cumulative step distribution
```

这说明它不是只比较一个数字，而是支持从模型、Agent、语言、仓库、成本、步数等多个维度看结果。

---

## 5. SWE-bench 分数到底怎么算？

SWE-bench 官方评测通常会统计这些指标：

| 指标 | 含义 |
|---|---|
| Total instances | 数据集中总实例数 |
| Instances submitted | 模型提交 patch 的实例数 |
| Instances completed | 成功完成评测流程的实例数 |
| Instances resolved | patch 成功修复 issue 的实例数 |
| Instances unresolved | 评测完成但 issue 没修好 |
| Empty patches | 模型返回空 patch |
| Errors | 评测过程出错 |
| Resolution rate | 成功解决的比例 |

核心公式：

```text
Resolution Rate = Instances Resolved / Instances Submitted
```

常见理解方式：

```text
完整跑 Verified:
  score = resolved / 500

完整跑 Multilingual:
  score = resolved / 300

完整跑 Pro Public:
  score = resolved / 731

只跑子集:
  score = resolved / submitted_instances
```

但是工程上要注意：

```text
apply patch 失败      -> 不算 resolved
空 patch              -> 不算 resolved
timeout               -> 通常不算 resolved
test failed           -> 不算 resolved
eval crash            -> 要看具体 leaderboard 如何处理
只跑了部分子集         -> 不能直接和完整榜单横比
排除了不兼容 case      -> 必须在报告中说明
多次 rollout 取最好值  -> 不能和单次 pass@1 直接比较
```

---

## 6. 为什么同一个模型在不同 Agent 框架下分数会不一样？

因为 SWE-bench 不是纯粹的代码补全 benchmark，而是一个真实软件工程任务 benchmark。模型需要：

```text
读 issue
理解需求
定位相关文件
查看代码
编辑代码
运行测试
根据失败日志继续修改
生成最终 patch
```

所以最终分数受很多因素影响：

```text
模型本身能力
Agent loop 设计
Prompt 设计
工具定义
文件搜索策略
代码编辑策略
测试运行策略
上下文裁剪策略
是否使用 RAG
是否有 reviewer
是否多 rollout
是否允许 retry
max steps
max tokens
temperature
sandbox 稳定性
eval harness 版本
```

可以抽象成：

```text
模型本身 = 大脑
Agent 框架 = 手脚 + 工具 + 工作流
SWE-bench harness = 考场 + 判卷器
最终分数 = 大脑能力 × 工具使用能力 × 工程流程稳定性 × 评测环境适配
```

因此：

```text
同一个模型 + 不同 agent harness => 分数可能不同
不同模型 + 同一个 agent harness => 更适合比较模型本身
不同模型 + 不同 agent harness => 比较的是系统能力，不是模型裸能力
```

---

## 7. mini-SWE-agent v2 / All agents 应该怎么看？

SWE-bench 官方 Verified leaderboard 中有一个很重要的设计：

```text
Agent dropdown
```

你可以选择：

```text
mini-SWE-agent v2
mini-SWE-agent v0-v2
All OSS agents
All agents
```

理解方式：

| 视角 | 适合看什么 | 注意点 |
|---|---|---|
| mini-SWE-agent v2 | 更接近“同一 harness 下比较模型” | 更适合看模型相对能力 |
| All OSS agents | 开源 agent 系统表现 | harness 差异会影响分数 |
| All agents | 所有系统，包括闭源/复杂系统 | 更像系统榜，不是模型裸分 |

所以如果你想回答：

```text
GLM / MiniMax / Qwen / DeepSeek / Claude / GPT 哪个模型更强？
```

建议优先看：

```text
同一个 Agent scaffold 下的结果
```

例如：

```text
同样都是 mini-SWE-agent v2
同样都是 OpenHands
同样都是 SWE-agent
同样都是 Claude Code CLI
```

否则你看到的差异可能来自 agent 框架，而不是模型本身。

---

## 8. 不同 leaderboard 去哪里看？

### 8.1 官方 SWE-bench Leaderboards

优先看这个页面：

- <https://www.swebench.com/>

它包含：

```text
SWE-bench Verified
SWE-bench Multilingual
SWE-bench Lite
SWE-bench Full
SWE-bench Multimodal
```

重点入口：

- Verified：<https://www.swebench.com/verified.html>
- Multilingual：<https://www.swebench.com/multilingual-leaderboard.html>
- Lite：<https://www.swebench.com/lite.html>
- Evaluation Guide：<https://www.swebench.com/SWE-bench/guides/evaluation/>
- FAQ：<https://www.swebench.com/SWE-bench/faq/>

---

### 8.2 SWE-Bench Pro Leaderboards

SWE-Bench Pro 主要看 Scale Labs：

- Public Leaderboard：<https://labs.scale.com/leaderboard/swe_bench_pro_public>
- Private Leaderboard：<https://labs.scale.com/leaderboard/swe_bench_pro_private>
- GitHub：<https://github.com/scaleapi/SWE-bench_Pro-os>
- Hugging Face：<https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro>

注意：

```text
SWE-Bench Pro 不等于 SWE-bench Verified
SWE-Bench Pro 不是 300 个 case
SWE-Bench Pro Public 是 731 个 case
SWE-Bench Pro 总计是 1865 个任务
```

---

### 8.3 第三方聚合/动态榜单

第三方站点适合快速看趋势，但要回源确认。

常见入口：

- Vals.ai SWE-bench：<https://www.vals.ai/benchmarks/swebench>
- SWE-bench Live：<https://swe-bench-live.github.io/>
- SWE-rebench：<https://swe-rebench.com/about>
- Artificial Analysis：<https://artificialanalysis.ai/>
- OpenCompass：<https://opencompass.org.cn/>

使用第三方榜单时要问：

```text
这个结果来自哪里？
是否官方提交？
是否完整数据集？
是否同一个 agent scaffold？
是否 pass@1？
是否多次运行取平均？
是否排除了某些 case？
是否使用了私有工具或隐藏 prompt？
```

---

## 9. 新模型发布后，一般在哪里看 SWE-bench 跑分？

对于 GLM、MiniMax、Qwen、DeepSeek、Kimi、Claude、Gemini、OpenAI 等新模型，通常按这个顺序查：

### 第一步：看模型厂商 release / blog / model card

新模型刚发布时，最快看到的分数一般来自厂商自己的：

```text
release blog
technical report
GitHub README
Hugging Face model card
API docs
model card
```

例如：

- MiniMax-M2 GitHub README：<https://github.com/MiniMax-AI/MiniMax-M2>
- MiniMax-M1 GitHub README：<https://github.com/MiniMax-AI/MiniMax-M1>
- GLM-5.1 NVIDIA Model Card：<https://build.nvidia.com/z-ai/glm-5.1>
- Z.ai 官网/文档入口：<https://z.ai/>

厂商 release 的优点是快，缺点是你必须检查 methodology。

尤其要看：

```text
dataset 是哪个？
是否完整 500 / 300 / 731？
agent scaffold 是什么？
是否使用 OpenHands / Agentless / Claude Code / mini-SWE-agent？
是否多次运行取平均？
是否使用 test-time scaling？
是否排除不可跑 case？
是否只报告 best run？
```

例如 MiniMax-M1 的 README 中说明，其 SWE-bench Verified 结果来自 Agentless scaffold，并且是在其基础设施可运行的 486 个 Verified tasks 子集上计算，而不是完整 500 个 case。因此横向比较时要单独标注。

MiniMax-M2 的 README 中也说明了不同 benchmark 使用的 scaffold，例如 SWE-bench Verified 使用 R2E-Gym/OpenHands 相关 scaffold，Multi-SWE-Bench 与 SWE-bench Multilingual 使用 Claude Code CLI 多次运行取平均。

---

### 第二步：看 SWE-bench 官方榜单是否收录

尤其是：

```text
SWE-bench Verified
SWE-bench Multilingual
SWE-bench Lite
```

入口：

- <https://www.swebench.com/>

如果模型进入官方榜单，需要进一步看：

```text
Agent 列是什么？
是否 open scaffold？
是否 mini-SWE-agent v2？
是否 All agents？
是否有 cost / step / repo breakdown？
```

---

### 第三步：看 SWE-Bench Pro 是否进入 Scale Labs 榜单

如果厂商声称 SWE-Bench Pro 成绩，优先查：

- <https://labs.scale.com/leaderboard/swe_bench_pro_public>
- <https://labs.scale.com/leaderboard/swe_bench_pro_private>

如果没有进入 Scale Labs 榜单，只在厂商 release 里出现，就要作为“厂商自报成绩”处理。

---

### 第四步：看第三方复测与社区 issue

如果你关注复现性，可以继续看：

```text
GitHub issues
社区复测
第三方 benchmark 站点
SWE-rebench / live benchmark
```

例如：

- MiniMax-M2 GitHub Issues：<https://github.com/MiniMax-AI/MiniMax-M2/issues>
- mini-SWE-agent Issues：<https://github.com/SWE-agent/mini-swe-agent/issues>
- SWE-rebench：<https://swe-rebench.com/about>

复现性非常重要。很多模型官方分数可能使用了特定 scaffold、特定 prompt、特定 max step、特定上下文长度、特定运行次数。你自己用另一个 agent 框架跑，分数不一致是正常的。

---

## 10. 如何记录一个模型的 SWE-bench 跑分？

不要只记录：

```text
GLM-5.1: xx%
MiniMax-M2: xx%
Qwen: xx%
DeepSeek: xx%
```

应该记录成结构化信息：

```yaml
model_name: MiniMax-M2
benchmark: SWE-bench Verified
dataset_size: 500
submitted_instances: 500
resolved_instances: 347
resolution_rate: 69.4%
source_type: vendor_report / official_leaderboard / internal_eval / third_party_eval
source_url: https://github.com/MiniMax-AI/MiniMax-M2
agent_scaffold: R2E-Gym + OpenHands
agent_version: unknown
prompt_version: unknown
max_steps: 100
context_length: 128k
temperature: unknown
rollout_count: 1
is_average_over_runs: false
excluded_cases: []
test_time_scaling: false
open_scaffold: partially
notes: "厂商 README 报告；需要与 SWE-bench 官方榜单口径区分。"
```

对于你们公司内部模型合版/准入，可以扩展成：

```yaml
model_name: internal-ckpt-2026-06-10
base_model: xxx
ckpt_type: RL / SFT / domain / release-candidate
benchmark: SWE-bench Verified
dataset_version: official-500
agent_harness: internal-agent-v0.8
sandbox_image_version: swebench-eval-xxx
submitted: 500
completed: 498
resolved: 310
resolution_rate_submitted: 62.0%
resolution_rate_total: 62.0%
avg_runtime_minutes: 18.5
avg_steps: 47
avg_cost_usd: 0.92
failure_breakdown:
  apply_patch_failed: 18
  test_failed: 126
  timeout: 22
  empty_patch: 6
  eval_error: 2
comparison_baseline:
  previous_ckpt: 58.4%
  improvement_abs: +3.6%
  improvement_rel: +6.16%
```

---

## 11. 公司内部看 SWE-bench 跑分时的推荐口径

建议分三层看：

```text
Dataset 层：
  Verified / Lite / Multilingual / Pro / 自建任务集

Model 层：
  GPT / Claude / Gemini / Qwen / DeepSeek / Kimi / MiniMax / GLM / 内部 ckpt

Agent Harness 层：
  mini-SWE-agent / OpenHands / SWE-agent / Claude Code / Codex CLI / 自研 harness
```

最终对齐评测结果时，至少记录：

```text
model_name
model_version
benchmark_name
dataset_split
dataset_size
submitted
completed
resolved
resolution_rate
agent_framework
agent_version
prompt_version
tool_config
max_steps
max_tokens / context_length
temperature
rollout_count
是否 pass@1
是否多次运行取平均
是否使用 test-time scaling
是否使用 reviewer
是否使用 RAG / retrieval
sandbox image version
eval harness version
cost
avg_runtime
failure_reason_distribution
source_url
```

这样才能回答：

```text
是模型变强了？
还是 agent harness 变强了？
还是 prompt 改了？
还是 sandbox/eval 更稳定了？
还是只是跑分口径不同？
```

---

## 12. 查询不同模型 SWE-bench 分数的实用流程

假设你要查一个新模型，例如：

```text
GLM-5.1
MiniMax-M2
Qwen3.x
DeepSeek-V3.x
Kimi-K2
Claude Opus/Sonnet
Gemini 2.5/3.x
GPT 系列
```

推荐流程：

```text
1. 搜索模型官方 release / blog / GitHub / Hugging Face
2. 找 benchmark table
3. 定位 SWE-bench Verified / SWE-bench Multilingual / SWE-Bench Pro
4. 复制分数前先看 footnote / methodology
5. 查 SWE-bench 官方榜单是否收录
6. 查 Scale Labs Pro 榜单是否收录
7. 查第三方复测或 GitHub issue
8. 把结果按统一 schema 记录
```

搜索关键词示例：

```text
<model name> SWE-bench Verified
<model name> SWE-bench Multilingual
<model name> SWE-Bench Pro
<model name> OpenHands SWE-bench
<model name> mini-SWE-agent SWE-bench
<model name> benchmark technical report
<model name> GitHub README SWE-bench
```

---

## 13. 常见误区

### 误区 1：把 SWE-bench Verified 分数当作模型裸分

不准确。它通常是模型 + agent harness 的系统表现。

更准确的说法：

```text
某模型在某 agent scaffold、某配置、某数据集上的 resolved rate。
```

---

### 误区 2：不同 agent 框架下的分数直接横比

不严谨。

例如：

```text
Model A + mini-SWE-agent = 60%
Model B + OpenHands + reviewer + multi-rollout = 70%
```

不能简单说 Model B 一定比 Model A 强，因为 B 的 agent 系统可能更复杂。

---

### 误区 3：只看 resolved rate，不看 submitted/completed

如果一个模型只提交了部分 case，或者排除了 eval 不兼容 case，分数口径就变了。

应该同时看：

```text
total
submitted
completed
resolved
errors
timeouts
empty patch
```

---

### 误区 4：把 SWE-bench Multilingual 和 Multi-SWE-bench 混为一谈

它们不是同一个 benchmark。

```text
SWE-bench Multilingual: SWE-bench 官方家族，300 tasks
Multi-SWE-bench: 另一个多语言 issue resolving benchmark，规模更大
```

---

### 误区 5：把 SWE-Bench Pro 当成 SWE-bench 官方普通子榜

SWE-Bench Pro 主要由 Scale Labs 维护和展示。

它的主要入口是：

```text
Scale Labs Public / Private leaderboard
```

不是 SWE-bench 官方主站的普通 Verified/Multilingual/Lite 页面。

---

## 14. 推荐给 Agentic RL Infra 的落地视角

如果你后续要做 Agentic RL Infra，建议把 SWE-bench 评测系统拆成这些模块：

```text
Dataset Loader
  读取 Hugging Face / 本地 JSONL / 自建任务集

Sandbox Runtime
  根据 instance 创建可复现环境

Agent Harness
  调用模型，执行 shell/file edit/search/test

Trajectory Recorder
  记录 action / observation / tool call / file diff / test logs

Verifier
  apply patch + run tests + 判断 fail-to-pass/pass-to-pass

Reward Builder
  resolved / partial progress / test pass / step cost / time cost

Leaderboard Reporter
  汇总 resolved rate、失败原因、成本、耗时、case matrix
```

你真正要做的不是“只跑一个分数”，而是构建一个可解释的评测链路：

```text
case -> sandbox -> agent rollout -> patch -> verifier -> reward -> report -> badcase 回流
```

这样 SWE-bench 不只是 benchmark，也可以变成：

```text
模型合版准入工具
RL trajectory 采集工具
失败 case 回流系统
agent harness 对比系统
模型/agent 消融实验平台
```

---

## 15. 关键链接汇总

### SWE-bench 官方

- 官方 Leaderboards：<https://www.swebench.com/>
- Verified：<https://www.swebench.com/verified.html>
- Multilingual：<https://www.swebench.com/multilingual-leaderboard.html>
- Lite：<https://www.swebench.com/lite.html>
- Evaluation Guide：<https://www.swebench.com/SWE-bench/guides/evaluation/>
- FAQ：<https://www.swebench.com/SWE-bench/faq/>
- GitHub：<https://github.com/swe-bench/SWE-bench>
- OpenAI Verified Report：<https://openai.com/index/introducing-swe-bench-verified/>

### SWE-Bench Pro / Scale Labs

- Public Leaderboard：<https://labs.scale.com/leaderboard/swe_bench_pro_public>
- Private Leaderboard：<https://labs.scale.com/leaderboard/swe_bench_pro_private>
- GitHub：<https://github.com/scaleapi/SWE-bench_Pro-os>
- Hugging Face：<https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro>

### MiniMax 示例

- MiniMax-M2 GitHub：<https://github.com/MiniMax-AI/MiniMax-M2>
- MiniMax-M1 GitHub：<https://github.com/MiniMax-AI/MiniMax-M1>
- MiniMax-M2 Issues：<https://github.com/MiniMax-AI/MiniMax-M2/issues>

### GLM / Z.ai 示例

- Z.ai：<https://z.ai/>
- GLM-5.1 NVIDIA Model Card：<https://build.nvidia.com/z-ai/glm-5.1>
- GLM-4.5 Blog：<https://z.ai/blog/glm-4.5>

### 第三方 / 动态榜单

- Vals.ai SWE-bench：<https://www.vals.ai/benchmarks/swebench>
- SWE-bench Live：<https://swe-bench-live.github.io/>
- SWE-rebench：<https://swe-rebench.com/about>
- Artificial Analysis：<https://artificialanalysis.ai/>
- OpenCompass：<https://opencompass.org.cn/>

### 相关多语言 benchmark

- Multi-SWE-bench 官网：<https://multi-swe-bench.github.io/>
- Multi-SWE-bench 论文：<https://arxiv.org/abs/2504.02605>

---

## 16. 最终记忆版

可以把这件事压缩成一句话：

```text
SWE-bench leaderboard 不是简单的模型排行榜，而是模型 + Agent Harness + Eval Harness 在真实仓库 issue resolving 任务上的系统排行榜。
```

查分数时优先级：

```text
Verified / Multilingual / Lite:
  先看 SWE-bench 官方 leaderboard

SWE-Bench Pro:
  先看 Scale Labs leaderboard

新模型刚发布:
  先看厂商 release，再等官方榜单或第三方复测

内部合版准入:
  统一 agent harness、统一数据集、统一 sandbox、统一记录 schema
```

最重要的评测记录原则：

```text
没有 agent scaffold / dataset size / submitted / resolved / config 的跑分，不能直接横向比较。
```
