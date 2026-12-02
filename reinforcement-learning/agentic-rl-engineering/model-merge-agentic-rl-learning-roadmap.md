# 模型合版与 Agentic RL 相关概念学习路线

> 目标：围绕模型合版、SFT/RL 数据、SWE/Terminal 评测、轨迹数据、榜单对齐、消融实验等概念，建立一套从训练到评测再到合版准入的整体认知。

## 1. 总体理解

你看到的这些概念不要孤立地背，它们本质上属于一条模型能力建设流水线：

```text
模型目标定义
  -> 数据建设
  -> SFT / RL 训练
  -> ckpt 产出
  -> 评测看板
  -> 榜单对齐与排查
  -> 消融实验
  -> 合版准入
  -> 发布或回流继续训练
```

如果放到 Agentic RL 方向里，可以进一步理解为：

```text
发现模型短板
  -> 构建任务 / benchmark / test case
  -> 采集 agent trajectory
  -> 数据质检 / 蒸馏 / 筛选
  -> SFT 或 RL 训练
  -> 产出新 ckpt
  -> SWE / Terminal 看板评测
  -> 和榜单及竞对模型对齐
  -> 决定是否进入合版
```

所以后续学习建议按照“流水线阶段”展开，而不是按照零散名词展开。

## 2. 第一阶段：模型版本与 ckpt 管理

这是所有概念的主干。

重点理解：

```text
base model
SFT ckpt
domain SFT ckpt
RL ckpt
merged ckpt
release candidate ckpt
online model version
```

核心问题：

1. 什么是 ckpt / checkpoint？
2. ckpt 和正式发布模型有什么区别？
3. 什么是模型分支、专项 ckpt、候选 ckpt、准入 ckpt？
4. 合版到底是在合什么？
5. 一个 ckpt 如何从训练产物变成发布候选？
6. 如果新 ckpt 某些榜单涨、某些榜单跌，如何决策？

可以这样理解：

```text
Base Model
  -> 通用 SFT ckpt
  -> 代码 SFT ckpt
  -> SWE SFT ckpt
  -> SWE RL ckpt
  -> Terminal RL ckpt
  -> 合版候选 ckpt
  -> 发布版本
```

这里的“合版”不只是权重合并，也包括：

```text
数据合版
训练 recipe 合版
能力专项合版
评测结果合版
ckpt 准入
发布准入
```

## 3. 第二阶段：SFT 数据体系

SFT 是 Supervised Fine-Tuning，监督微调。它通常是模型专项能力建设的基础阶段。

重点概念：

```text
instruction data
chat data
code data
expert data
synthetic data
distilled data
data mixture
data recipe
data ratio
data dedup
data filtering
data contamination
benchmark leakage
```

核心问题：

1. 什么样的数据可以进入 SFT？
2. 什么是 SFT 数据合版？
3. 什么是 SFT 数据准入？
4. 专家数据和合成数据有什么区别？
5. 为什么数据比例比数据总量更重要？
6. 为什么 benchmark 泄漏会导致虚高？
7. 为什么采购数据不能直接进入训练？

典型流程：

```text
数据来源收集
  -> 格式统一
  -> 去重
  -> 质量过滤
  -> 安全合规检查
  -> benchmark 污染检查
  -> 小规模训练验证
  -> 进入 SFT 数据合版
```

## 4. 第三阶段：Agent 轨迹数据

Agentic RL 中非常核心的一类数据是 trajectory，也就是 Agent 完成任务的全过程。

一个轨迹通常包含：

```text
instruction
observation
thought / plan
tool call
shell command
file read
file edit
test execution
error feedback
patch
final answer
verifier result
reward
```

重点概念：

```text
trajectory
rollout
trace
action
observation
tool call
patch
verifier
reward signal
trajectory distillation
trajectory quality control
```

核心问题：

1. 成功轨迹如何变成 SFT 数据？
2. 失败轨迹如何用于 RL？
3. 轨迹蒸馏和普通答案蒸馏有什么不同？
4. 什么样的轨迹应该保留？
5. 什么样的轨迹应该丢弃？
6. 如何检查轨迹是否存在泄漏、无效步骤、错误工具调用？

可以这样理解：

```text
强模型 / 专家 Agent 解题
  -> 记录完整 trajectory
  -> 清洗无效步骤
  -> 验证最终结果
  -> 压缩为高质量训练样本
  -> 用于 SFT / RL
```

轨迹数据的价值在于：它让模型学习“如何完成任务”，而不只是学习最终答案。

## 5. 第四阶段：SWE Benchmark 与评测链路

SWE 类任务主要评估模型的软件工程能力，比如真实仓库 bug 修复、issue 解决、patch 生成。

重点概念：

```text
SWE-bench
SWE-bench Verified
SWE-bench Multilingual
instance
repo
base_commit
problem_statement
patch
test_patch
verifier
resolved rate
pass rate
```

一个 SWE 任务大致是：

```text
给定 repo + base_commit + issue
  -> agent 在 sandbox 中阅读代码
  -> 修改代码
  -> 运行测试
  -> 生成 patch
  -> verifier 判断是否通过
```

核心问题：

1. SWE-bench 的一个 instance 由哪些字段组成？
2. agent harness 如何消费 SWE-bench 数据？
3. sandbox 如何准备仓库和依赖？
4. patch 如何应用？
5. test_patch 和 verifier 是什么关系？
6. Pass Rate 如何计算？
7. 为什么榜单结果难以复现？

这一阶段建议你结合 mini-SWE-agent、OpenHands、SWE-bench 官方工具做实践。

## 6. 第五阶段：Terminal Benchmark 与命令行任务

Terminal 类任务更关注模型在 shell 环境中的操作能力。

重点概念：

```text
Terminal-Bench
shell task
setup script
test script
oracle
expected output
timeout
flaky task
environment reproducibility
```

Terminal 任务可能包括：

```text
Linux 命令
文件处理
包管理
编译构建
日志分析
数据转换
Git 操作
Docker / Kubernetes 操作
CI 修复
脚本调试
```

核心问题：

1. Terminal 任务和 SWE 任务有什么区别？
2. 为什么 Terminal 能力是 Agent 的基础能力？
3. setup script、test script、oracle 分别是什么？
4. 如何判断一个 Terminal 任务是否可复现？
5. flaky task 如何识别和剔除？
6. Terminal 看板一般看哪些指标？

你有 Linux、Kubernetes、容器和 sandbox 背景，这块会很容易和已有知识连接起来。

## 7. 第六阶段：SWE RL / Terminal RL 适配

RL 适配的目标是把 SWE / Terminal 任务变成可以用于强化学习的环境。

重点概念：

```text
policy model
rollout
reward
outcome reward
process reward
verifier reward
PPO
GRPO
DPO
RFT
rejection sampling
self-improve
```

先从工程视角理解，不必一开始陷入公式：

```text
模型生成多条解法
  -> 在 sandbox 中执行
  -> verifier 判断成功或失败
  -> 产生 reward
  -> 训练框架用 reward 更新模型权重
  -> 产出新 ckpt
  -> 再次评测
```

SWE RL 适配通常需要：

```text
repo
base_commit
issue 描述
sandbox 环境
可执行 test
verifier
reward 规则
trajectory 记录
agent action space
```

核心问题：

1. SWE/Terminal 任务如何变成 RL 环境？
2. reward 从哪里来？
3. 只看最终 pass/fail 是否足够？
4. 成功轨迹和失败轨迹分别有什么用？
5. RL 训练和 SFT 训练的输入输出有什么不同？
6. 为什么 verifier 质量决定 RL 训练质量？

## 8. 第七阶段：评测看板、榜单对齐与排查

模型训练之后，最重要的是判断它到底有没有变好。

重点概念：

```text
eval dashboard
leaderboard
pass rate
resolved rate
regression
case-level analysis
failure taxonomy
baseline comparison
confidence interval
sampling variance
```

看板通常展示：

```text
整体 Pass Rate
分任务类型 Pass Rate
分难度 Pass Rate
分语言 / 框架 Pass Rate
失败 case 列表
失败原因分类
不同 ckpt 对比
竞对模型对比
```

榜单对齐要解决：

```text
官方榜单怎么算？
内部平台怎么算？
竞品结果是否可复现？
同一个模型为什么不同 harness 跑出来不一样？
失败是模型问题，还是评测链路问题？
```

常见排查方向：

```text
sandbox 环境不一致
依赖安装失败
timeout 设置不同
测试脚本不同
agent harness 不同
采样参数不同
上下文裁剪不同
verifier 有 bug
benchmark 数据本身有问题
```

核心问题：

1. 一个 ckpt 涨了 2%，是真的涨了吗？
2. 某个榜单掉了，是模型问题还是评测问题？
3. 为什么 Pass Rate 要看置信区间？
4. 为什么要做 case-level analysis？
5. 如何把失败 case 回流成训练数据？

## 9. 第八阶段：消融实验与能力归因

消融实验用于判断某个改动到底有没有用。

典型实验：

```text
A: Base + 通用 SFT
B: Base + 通用 SFT + SWE SFT
C: Base + 通用 SFT + SWE SFT + SWE RL
D: Base + 通用 SFT + SWE SFT + SWE RL + 轨迹蒸馏
```

如果 C 明显优于 B，可以说明 SWE RL 可能带来了收益。

也可以按数据来源消融：

```text
去掉专家数据
去掉采购数据
去掉合成数据
去掉低质量轨迹
去掉某类 Python issue
去掉某类 Terminal 任务
```

核心问题：

1. 如何证明一个训练改动真的有效？
2. 如何判断收益来自数据、训练 recipe 还是评测误差？
3. 为什么不能只看一个 benchmark？
4. 为什么专项能力提升可能导致通用能力下降？
5. 如何处理 SWE 涨、Terminal 跌、通用能力不变的情况？

## 10. 第九阶段：失败 case 回流与任务合成

这是模型能力持续提升的关键闭环。

重点概念：

```text
failure mining
weakness discovery
task synthesis
issue synthesis
test case generation
difficulty grading
data validation
curriculum learning
```

典型链路：

```text
榜单失败 case
  -> 失败原因归类
  -> 抽象缺陷知识点
  -> 合成相似任务
  -> 自动生成 test case
  -> 质量校验
  -> 进入 SFT / RL 数据池
  -> 新 ckpt 评测
```

例如模型在榜单上经常失败于：

```text
Python datetime 边界条件
Java 泛型类型推断
React 状态更新
SQL migration
依赖版本冲突
测试 mock 写错
```

就可以针对这些缺陷合成任务：

```text
合成 issue
合成 repo
合成 test case
合成参考修复
质检后加入训练集
```

核心问题：

1. 如何从失败 case 中抽象知识点？
2. 如何保证合成任务不是简单刷榜？
3. 如何生成高质量 test case？
4. 如何判断合成任务是否太简单或太难？
5. 如何防止训练数据污染评测集？

## 11. 推荐学习顺序

建议按下面顺序继续深入：

```text
1. ckpt / 合版 / 准入 / 模型版本治理
2. SFT 数据合版与数据治理
3. Agent 轨迹数据与蒸馏
4. SWE-bench 评测链路
5. Terminal-Bench 评测链路
6. SWE RL / Terminal RL 适配
7. 评测看板、榜单对齐与排查
8. 消融实验与能力归因
9. 失败 case 回流与任务合成
```

如果只选一个主题作为下一步，推荐先深入：

```text
ckpt、合版、准入、模型版本治理
```

原因是它是主干。理解它之后，SFT 数据合版、SWE RL 适配、评测看板、消融实验、同尺寸竞对模型评测都会有明确位置。

## 12. 一句话总结

这些概念共同构成了模型专项能力建设的闭环：

```text
用评测发现短板，
用数据和轨迹补齐短板，
用 SFT/RL 训练产生新 ckpt，
用看板和榜单验证收益，
用消融实验确认因果，
最后通过准入进入模型合版。
```

