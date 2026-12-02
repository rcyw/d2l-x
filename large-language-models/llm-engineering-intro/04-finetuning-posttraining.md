# 第 4 篇：微调与后训练入门

> 主题：SFT、LoRA、DPO、RLHF、PPO、GRPO、Reward Model、Rollout、AReaL。  
> 前置知识：已经初步了解 Transformer、推理过程、Serving（第 1 篇）、RAG（第 2 篇）、Agent（第 3 篇）。  
> 目标：把“大模型怎么继续训练得更好”这件事讲清楚，而不是一上来陷入公式和代码。

---

## 0. 本篇要解决的问题

本文假设你已经了解：

```text
Serving：SGLang / vLLM 如何把模型部署成 API（第 1 篇）
RAG：如何让模型查资料后回答（第 2 篇）
Agent：如何让模型调用工具、观察结果、继续执行任务（第 3 篇）
```

本篇进入另一个核心问题：

```text
如果一个模型已经会说话、会写代码、会推理，
我们如何让它在某些任务上变得更符合要求、更稳定、更强？
```

这就是 **微调 fine-tuning** 和 **后训练 post-training**。

一句话理解：

```text
预训练：让模型学会语言、知识、代码和基本能力
SFT：让模型学会按示范回答
LoRA：用更省钱的方式微调模型
DPO：用“好答案 vs 坏答案”教模型偏好
RLHF / RL：让模型通过奖励信号继续变好
PPO / GRPO：常见的 RL 后训练算法
Rollout：训练时让模型大量生成答案/行动轨迹
AReaL：组织大规模、异步 RL 后训练的系统
```

---

## 1. 大模型训练全流程再看一遍

一个大模型从“什么都不会”到“能在产品里工作”，通常可以粗略分成这些阶段：

```text
1. 数据收集与清洗
   ↓
2. Tokenizer 训练或选择
   ↓
3. 预训练 Pretraining
   ↓
4. 指令微调 / 监督微调 SFT
   ↓
5. 偏好优化 DPO / RLHF / PPO / GRPO
   ↓
6. 评测 Evals
   ↓
7. 部署 Serving
   ↓
8. 产品反馈、新数据、继续优化
```

你现在主要要理解的是第 4 和第 5 步。

| 阶段 | 输入数据 | 模型学到什么 | 成本 | 典型工具 |
|---|---|---|---|---|
| 预训练 | 海量文本、代码、网页、书籍 | 语言、知识、代码结构、基础推理 | 极高 | PyTorch、Megatron、DeepSpeed、FSDP |
| SFT | 人写的高质量问答示范 | 按指令回答、固定格式、任务风格 | 中等 | TRL SFTTrainer、LLaMA Factory、Axolotl |
| LoRA/QLoRA | 同 SFT 或偏好数据 | 用较少参数适配任务 | 较低 | PEFT、TRL、Unsloth、LLaMA Factory |
| DPO | prompt + chosen + rejected | 更偏好好答案，远离坏答案 | 中等 | TRL DPOTrainer、LLaMA Factory |
| PPO/GRPO/RL | prompt + 模型生成 + reward | 通过奖励优化复杂行为 | 高 | AReaL、verl、TRL、OpenRLHF |
| Serving | 模型权重 + 推理请求 | 不再训练，只负责生成 | 推理成本 | SGLang、vLLM、TGI、TensorRT-LLM |

---

## 2. 先分清几个容易混淆的词

### 2.1 Fine-tuning 和 Post-training

**Fine-tuning** 通常泛指：在已有模型基础上继续训练，让模型适应某个任务或风格。

**Post-training** 更宽一些，通常指预训练之后的一整套优化，包括：

```text
SFT
偏好优化
RLHF
安全对齐
工具调用训练
推理能力增强
领域任务适配
```

你可以这样记：

```text
Fine-tuning 是“继续训练”的方法集合。
Post-training 是“预训练之后，让模型更可用”的整体阶段。
```

---

### 2.2 SFT、DPO、RL 的核心区别

| 方法 | 训练数据长什么样 | 核心思想 | 是否需要模型在线生成 |
|---|---|---|---|
| SFT | 问题 + 标准答案 | 模仿好答案 | 不一定 |
| DPO | 问题 + 好答案 + 坏答案 | 偏向好答案、压低坏答案 | 通常不需要 |
| PPO/GRPO/RL | 问题 + 模型现场生成 + 奖励 | 让高奖励行为变多 | 需要 |

非常重要的一点：

```text
SFT 和 DPO 多数时候是 offline training：
训练数据提前准备好。

PPO / GRPO 这类 RL 通常是 online training：
训练过程中模型要不断生成新答案，也就是 rollout。
```

这也是为什么 RL 后训练需要 SGLang、vLLM、AReaL 这类系统。

---

## 3. SFT：监督微调

### 3.1 一句话理解 SFT

**SFT = 给模型看很多“问题 → 好答案”的示范，让模型模仿。**

例如：

```json
{
  "messages": [
    {"role": "user", "content": "请解释什么是二分查找"},
    {"role": "assistant", "content": "二分查找是一种在有序数组中快速定位目标值的方法……"}
  ]
}
```

模型训练时会学习：

```text
看到这个用户问题后，应该更倾向于生成这个 assistant 答案。
```

它本质上还是 next token prediction，只不过训练数据变成了“高质量示范对话”。

---

### 3.2 SFT 适合解决什么问题？

SFT 适合：

```text
让模型学会固定回答格式
让模型学会某个领域的表达方式
让模型学会企业内部客服话术
让模型学会工具调用格式
让模型学会代码注释风格
让模型少犯某类指令跟随错误
```

例如你希望模型总是输出：

```json
{
  "risk_level": "low | medium | high",
  "reason": "...",
  "next_action": "..."
}
```

SFT 很适合拿大量示范样本去教它。

---

### 3.3 SFT 不适合解决什么问题？

SFT 不适合：

```text
实时补充最新知识
处理经常变化的业务资料
让模型自动知道私有数据库里的内容
保证复杂推理一定正确
保证代码一定通过测试
```

如果问题是“模型不知道最新文档”，优先考虑 RAG。  
如果问题是“模型会答但不稳定”，再考虑 SFT / DPO / RL。  
如果问题是“模型需要通过测试、工具、环境反馈来变强”，再考虑 RL。

---

### 3.4 SFT 的训练过程

简化成 5 步：

```text
1. 准备高质量示范数据
2. 把对话转成模型能读的 token
3. 模型预测 assistant 答案里的每个 token
4. 计算预测和标准答案之间的 loss
5. 反向传播，更新模型参数或 LoRA 参数
```

流程图：

```text
用户问题 + 标准答案
        ↓
tokenizer
        ↓
模型预测下一个 token
        ↓
和标准答案比较
        ↓
loss
        ↓
更新参数
```

SFT 的核心训练目标可以直觉理解为：

```text
让模型更容易生成示范答案里的 token。
```

---

### 3.5 SFT 数据质量比数量更重要

一个常见误区是：

```text
数据越多越好。
```

更准确地说：

```text
高质量、覆盖真实场景、格式一致的数据更重要。
```

坏数据会把模型教坏。例如：

```text
答案格式混乱 → 模型格式也混乱
答案有幻觉 → 模型学会幻觉
答案太啰嗦 → 模型变啰嗦
答案太短 → 模型变敷衍
```

SFT 数据建议：

```text
真实任务优先
答案风格统一
覆盖常见边界情况
保留一部分验证集
不要把测试集混进训练集
不要用未经授权或含隐私的数据
```

---

## 4. LoRA：低成本微调

### 4.1 为什么需要 LoRA？

完整微调一个大模型很贵。比如一个 7B、14B、32B 模型，如果全部参数都参与训练，需要大量显存和算力。

LoRA 的思路是：

```text
不直接改动大模型的大部分原始权重，
只在某些线性层旁边加一小组可训练的“适配器参数”。
```

类比：

```text
完整微调 = 重新装修整栋楼
LoRA = 在关键房间加一些可替换设备
```

Hugging Face PEFT 文档将 LoRA 描述为一种参数高效微调方法，它把大矩阵分解为两个更小的低秩矩阵，从而显著减少需要微调的参数数量。

---

### 4.2 LoRA 到底训练了什么？

模型里有很多大矩阵，比如：

```text
W：原始大权重矩阵
```

LoRA 不直接大规模更新 W，而是学习一个小的增量：

```text
W_new = W + ΔW
ΔW ≈ A × B
```

其中 A 和 B 是小矩阵，参数量远少于 W。

你不需要现在理解矩阵细节，只要记住：

```text
LoRA 用小参数模拟大模型权重的调整。
```

---

### 4.3 LoRA 的优点

| 优点 | 含义 |
|---|---|
| 省显存 | 不需要训练全部参数 |
| 训练快 | 可训练参数少 |
| 易保存 | adapter 文件通常比完整模型小很多 |
| 易切换 | 一个 base model 可以挂多个 LoRA adapter |
| 适合实验 | 可以快速试不同数据和任务 |

---

### 4.4 LoRA 的缺点

| 缺点 | 含义 |
|---|---|
| 能力上限可能低于全参微调 | 特别是任务变化很大时 |
| adapter 管理复杂 | 需要知道 base model 和 adapter 是否匹配 |
| 合并权重要小心 | merge 后可能影响部署和版本管理 |
| 不是万能省钱术 | 长上下文、大 batch、RL 仍然可能很贵 |

---

### 4.5 QLoRA 是什么？

QLoRA 可以粗略理解为：

```text
把 base model 用低比特量化加载，
再用 LoRA 训练少量 adapter 参数。
```

它的目标是进一步降低显存，让普通 GPU 也能做一些微调实验。

直觉：

```text
LoRA：少训练参数
QLoRA：base model 更省显存 + 少训练参数
```

---

## 5. DPO：用偏好数据训练模型

### 5.1 一句话理解 DPO

**DPO = 给模型看“同一个问题下，哪个答案更好、哪个答案更差”，让模型更偏向好答案。**

数据长这样：

```json
{
  "prompt": "解释什么是 RAG",
  "chosen": "RAG 是检索增强生成……",
  "rejected": "RAG 是一种训练大模型的方法……"
}
```

这里：

```text
chosen = 更好的答案
rejected = 更差的答案
```

DPO 不要求你直接写奖励分数，而是要求你提供成对偏好。

---

### 5.2 DPO 和 SFT 的区别

SFT 告诉模型：

```text
请模仿这个标准答案。
```

DPO 告诉模型：

```text
同一个问题下，A 比 B 更好。
以后你应该更像 A，少像 B。
```

对比：

| 方法 | 数据 | 适合场景 |
|---|---|---|
| SFT | prompt + answer | 教格式、风格、基础任务能力 |
| DPO | prompt + chosen + rejected | 教偏好、减少坏风格、提高回答质量 |

---

### 5.3 DPO 适合什么？

DPO 适合：

```text
让回答更有帮助
让回答更符合业务口径
让摘要抓重点而不是跑题
让客服回复更礼貌、更稳妥
让代码答案更符合团队风格
减少某些常见坏答案
```

例如：

```text
prompt：用户要求生成 SQL
chosen：解释风险，生成参数化 SQL
rejected：直接拼接字符串，存在 SQL 注入风险
```

DPO 可以让模型更偏向安全、规范的答案。

---

### 5.4 DPO 为什么受欢迎？

传统 RLHF 通常需要：

```text
1. 收集偏好数据
2. 训练 reward model
3. 用 PPO 等 RL 算法优化模型
4. 控制 KL、防止模型跑偏
```

DPO 的吸引力在于：

```text
它可以直接用偏好数据训练，不需要显式训练 reward model，
也通常不需要训练过程中不断 rollout。
```

所以对于很多团队来说：

```text
SFT → DPO
```

比：

```text
SFT → Reward Model → PPO
```

更容易入门。

---

## 6. Reward Model：奖励模型

### 6.1 一句话理解 Reward Model

**Reward Model = 一个给模型输出打分的模型。**

例如：

```text
输入：问题 + 模型答案
输出：一个分数
```

分数越高，表示这个答案越符合人类或任务偏好。

---

### 6.2 Reward Model 怎么训练？

常见做法是用偏好对：

```json
{
  "prompt": "天空是什么颜色？",
  "chosen": "天空通常是蓝色的。",
  "rejected": "天空通常是绿色的。"
}
```

训练目标：

```text
reward(prompt, chosen) > reward(prompt, rejected)
```

也就是说：

```text
奖励模型不一定要知道绝对分数是多少，
它先学会“哪个更好”。
```

---

### 6.3 Reward 不一定来自奖励模型

在很多任务里，reward 可以不是神经网络模型，而是规则或环境结果。

例如：

| 任务 | reward 可以是什么 |
|---|---|
| 数学题 | 最终答案是否正确 |
| 代码题 | 单元测试是否通过 |
| 格式控制 | 是否输出合法 JSON |
| 搜索 Agent | 是否找到正确证据 |
| SWE Agent | patch 是否通过测试 |
| 工具调用 | 是否调用正确工具、参数是否正确 |

所以 reward 有三类：

```text
1. 人类偏好：人工判断哪个答案更好
2. 模型偏好：另一个模型或 judge 打分
3. 环境奖励：测试、规则、工具执行结果
```

---

### 6.4 Reward hacking：奖励黑客

RL 里最危险的问题之一是 reward hacking。

意思是：

```text
模型没有真正完成任务，
但学会了钻奖励函数的空子。
```

例子：

```text
奖励：答案越长分越高
模型：开始疯狂输出废话

奖励：JSON 合法就加分
模型：输出合法但内容错误的 JSON

奖励：单元测试通过
模型：硬编码测试样例，而不是真正修复 bug
```

所以设计 reward 时要小心：

```text
reward 要尽量贴近真实目标
要有验证集和隐藏测试集
要人工抽查样本
不能只看训练 reward 上升
```

---

## 7. RLHF：从人类反馈中强化学习

### 7.1 一句话理解 RLHF

**RLHF = Reinforcement Learning from Human Feedback，用人类反馈作为训练信号，让模型更符合人的偏好。**

经典流程：

```text
1. 先做 SFT，让模型会基本回答
2. 对同一个 prompt 生成多个答案
3. 人类标注哪个答案更好
4. 用偏好数据训练 reward model
5. 用 PPO 等 RL 算法优化模型
6. 评测模型是否更有帮助、更真实、更安全
```

流程图：

```text
prompts
  ↓
模型生成多个答案
  ↓
人类排序 / 选择
  ↓
训练 reward model
  ↓
PPO / RL 优化 policy model
  ↓
新模型
```

---

### 7.2 RLHF 为什么有用？

因为很多任务没有唯一标准答案。

例如：

```text
怎么解释一个概念更清楚？
哪种客服回复更得体？
哪段总结更抓重点？
哪种代码答案更安全？
```

这些问题很难只用“标准答案”训练。人类偏好数据可以告诉模型：

```text
这种回答更好，那种回答更差。
```

---

### 7.3 RLHF 的难点

| 难点 | 解释 |
|---|---|
| 人类标注贵 | 偏好数据需要人评估 |
| reward model 会错 | 奖励模型也可能误判 |
| RL 训练不稳定 | 需要控制模型不要跑偏 |
| 成本高 | rollout 很耗 GPU |
| 安全复杂 | 模型可能学会钻 reward 空子 |

因此在实践里，很多团队会先尝试：

```text
Prompt Engineering → RAG → SFT → DPO
```

只有当任务真的需要“通过环境奖励不断探索”时，再上 RL。

---

## 8. PPO：经典 RL 后训练算法

### 8.1 一句话理解 PPO

**PPO = 一种让模型根据奖励更新，但又不要一下子改太猛的强化学习算法。**

它的核心直觉是：

```text
如果某个答案奖励高，就让模型以后更容易生成类似答案；
如果某个答案奖励低，就让模型以后少生成类似答案；
但每次更新不能离原模型太远。
```

为什么不能改太猛？

```text
因为大模型一旦被 RL 更新过头，可能语言能力下降、格式崩坏、胡说八道、奖励黑客。
```

---

### 8.2 PPO 在 LLM 里的典型角色

PPO 通常会涉及：

```text
policy model：正在训练的模型
reference model：原始参考模型，用来约束别跑太远
reward model / reward function：给答案打分
value model / critic：估计当前状态值，帮助计算 advantage
KL penalty：惩罚当前模型偏离参考模型太多
```

简化流程：

```text
prompt
  ↓
policy model 生成答案
  ↓
reward model 打分
  ↓
计算 advantage
  ↓
PPO 更新 policy model
  ↓
用 KL 控制别偏离 reference model 太远
```

---

### 8.3 什么是 advantage？

你可以把 advantage 理解为：

```text
这个答案比预期好多少？
```

例如：

```text
平均水平 reward = 0.5
某个答案 reward = 0.8
advantage = +0.3
```

模型应该更倾向于生成这类答案。

如果：

```text
平均水平 reward = 0.5
某个答案 reward = 0.2
advantage = -0.3
```

模型应该少生成这类答案。

---

### 8.4 PPO 的缺点

PPO 很经典，但在大模型 RL 里有几个问题：

```text
需要 value model / critic，显存和训练复杂度更高
训练流程复杂，调参难
rollout 成本高
训练和推理后端需要频繁同步权重
```

这也是为什么 GRPO、RLOO、DAPO 等方法越来越受关注。

---

## 9. GRPO：更适合大模型推理训练的 PPO 变体

### 9.1 一句话理解 GRPO

**GRPO = 对同一个 prompt 一次生成多个答案，把它们放在一组里比较，表现好的增强，表现差的削弱。**

比如一个数学题：

```text
prompt：小明有 3 个苹果，又买了 5 个，一共有几个？

模型生成 4 个答案：
A：8，过程正确 → reward = 1
B：7，算错 → reward = 0
C：8，但过程混乱 → reward = 0.8
D：不知道 → reward = 0
```

GRPO 会在这组答案里比较：

```text
A 和 C 比组内平均更好 → 增强
B 和 D 比组内平均更差 → 削弱
```

---

### 9.2 GRPO 和 PPO 的关键差别

| 项目 | PPO | GRPO |
|---|---|---|
| 是否需要 critic/value model | 通常需要 | 通常不需要独立 critic |
| advantage 怎么来 | value model 估计 | 同一 prompt 的多个回答组内比较 |
| 资源成本 | 更高 | 相对更省 |
| 适合场景 | 通用 RLHF | 数学、代码、可验证推理任务常见 |

一句话：

```text
PPO 问“这个答案比 value model 预期好多少？”
GRPO 问“这个答案比同组其他答案好多少？”
```

---

### 9.3 GRPO 的训练流程

```text
1. 取一批 prompt
2. 每个 prompt 生成 G 个答案
3. 对每个答案计算 reward
4. 在同组内计算相对好坏，也就是 advantage
5. 更新模型，让高 advantage 的答案更容易出现
6. 用 KL 或 clipping 控制模型不要变化太猛
```

流程图：

```text
prompt q
  ↓
生成 G 个 completions
  ↓
[o1, o2, o3, ..., oG]
  ↓
reward function 分别打分
  ↓
组内归一化，得到 advantage
  ↓
更新 policy model
```

---

### 9.4 GRPO 适合什么任务？

GRPO 特别适合“结果可验证”的任务：

```text
数学题：最终答案是否正确
代码题：测试是否通过
格式题：JSON/正则是否满足
工具题：调用结果是否正确
SWE：patch 是否修复 issue 并通过测试
```

因为这些任务可以自动打分，不一定每个样本都需要人类标注。

---

### 9.5 GRPO 不是万能的

GRPO 仍然有挑战：

```text
reward 稀疏：很多答案都是 0 分，学习慢
答案很长：rollout 成本高
奖励设计难：容易 reward hacking
训练不稳定：需要调 batch、group size、KL、clip、学习率等
```

所以对于新手，先理解概念，不要一开始就追求复现大型 reasoning RL。

---

## 10. Rollout：RL 后训练的核心成本

### 10.1 一句话理解 rollout

**Rollout = 训练过程中，让当前模型对 prompt 生成答案或行动轨迹。**

在普通 SFT 中，答案已经写在数据集里。

在 RL 中，模型要自己生成：

```text
prompt
  ↓
当前 policy model 生成 response
  ↓
reward function 打分
  ↓
训练器根据 reward 更新模型
```

这个“生成 response”的过程就是 rollout。

---

### 10.2 为什么 rollout 很贵？

因为大模型生成答案是一个 token 一个 token 来的。

如果你训练数学推理模型，可能每个答案都很长：

```text
思考过程 1000 tokens
最终答案 20 tokens
```

如果每个 prompt 生成 8 个答案，一批 1024 个 prompt：

```text
1024 × 8 × 1020 ≈ 835 万 tokens
```

这只是一次大批量 rollout。

所以 RL 后训练需要高性能推理后端，例如：

```text
SGLang
vLLM
TensorRT-LLM
```

---

### 10.3 Rollout 和 Serving 的关系

普通 serving 是：

```text
用户请求 → 模型回答 → 返回给用户
```

RL rollout 是：

```text
训练系统请求 → 模型生成大量答案 → reward 打分 → trainer 更新模型
```

两者都需要推理，但目标不同：

| 场景 | 目标 |
|---|---|
| 产品 serving | 低延迟、稳定返回用户答案 |
| RL rollout | 高吞吐、大量生成训练样本 |

SGLang 在这两个场景里都可以用，但在 RL 中更强调：

```text
高速生成
权重同步
暂停/继续生成
释放/恢复显存
训练-推理一致性
负载均衡
```

---

## 11. AReaL：大模型 RL 后训练系统

### 11.1 一句话理解 AReaL

**AReaL = 用来大规模训练 reasoning / agentic LLM 的异步 RL 系统。**

它不是模型，也不是普通聊天 serving 框架。

它更像：

```text
RL 后训练流水线调度系统
```

负责把这些组件组织起来：

```text
数据集 / prompts
rollout workers
reward functions / reward services
training workers
weight sync
checkpoint
日志与评测
```

---

### 11.2 AReaL 和 SGLang 的关系

可以这样分工：

```text
SGLang：让模型快速生成答案
AReaL：组织模型如何通过 reward 继续训练
```

在 RL 后训练里：

```text
AReaL 调度训练流程
  ↓
SGLang / vLLM 执行 rollout
  ↓
Reward 打分
  ↓
AReaL 用 PPO / GRPO 等算法更新模型
  ↓
新权重同步给 rollout backend
```

---

### 11.3 同步 RL 和异步 RL

传统同步 RL：

```text
生成一整批样本
  ↓
等所有样本都生成完
  ↓
统一训练一步
  ↓
再生成下一批
```

问题：

```text
如果某些答案特别长，其他 GPU 可能在等待。
```

AReaL 强调 fully asynchronous RL：

```text
rollout workers 持续生成
training workers 持续训练
reward workers 持续打分
各部分尽量流水线并行
```

类比：

```text
同步 RL = 全班等最后一个人交卷再批改
异步 RL = 有人交卷就先批改，批改和下一轮答题同时进行
```

---

### 11.4 异步 RL 的新问题：staleness

异步带来一个问题：

```text
训练器已经更新到模型版本 v10，
但某些 rollout 可能是 v7 模型生成的。
```

这叫：

```text
staleness / off-policyness
```

也就是训练数据有点“过期”。

AReaL 这类系统需要处理：

```text
样本过期程度控制
旧策略和新策略的 logprob 对齐
off-policy 修正
是否丢弃太旧的样本
训练吞吐和稳定性的权衡
```

---

## 12. SWE 场景中的微调与 RL

SWE = Software Engineering，软件工程任务。

典型目标：

```text
读 GitHub issue
理解代码仓库
定位 bug
生成 patch
运行测试
根据失败日志继续修改
最终提交修复
```

### 12.1 SFT 怎么用于 SWE？

可以收集示范轨迹：

```text
issue → 分析 → 修改哪些文件 → patch → 解释
```

SFT 让模型模仿优秀工程师的过程。

---

### 12.2 DPO 怎么用于 SWE？

同一个 issue 下可能有两个 patch：

```text
chosen patch：测试通过，改动小，风格好
rejected patch：测试失败，改动大，引入新 bug
```

DPO 训练模型偏向 chosen patch。

---

### 12.3 RL / GRPO 怎么用于 SWE？

SWE 的 reward 可以来自测试结果：

```text
patch 应用成功：+0.1
代码格式检查通过：+0.1
相关单测通过：+0.5
隐藏测试通过：+1.0
引入明显错误：-1.0
```

流程：

```text
issue + repo
  ↓
模型生成 patch
  ↓
运行测试
  ↓
根据测试结果给 reward
  ↓
AReaL / RL 框架更新模型
```

这里就会涉及：

```text
Agent：负责多步修改和运行工具
SGLang：负责高吞吐模型生成
AReaL：负责 RL 训练调度
Reward：测试是否通过
```

---

## 13. RAG、SFT、DPO、RL 该怎么选？

这是非常重要的工程判断。

### 13.1 先问：问题到底是什么？

| 问题类型 | 优先方案 |
|---|---|
| 模型不知道最新资料 | RAG |
| 模型格式不稳定 | Prompt + SFT |
| 模型风格不符合偏好 | SFT / DPO |
| 模型经常选错好坏答案 | DPO / Reward Model |
| 模型需要通过测试或环境反馈变强 | RL / GRPO |
| 模型推理慢、并发差 | Serving 优化，如 SGLang/vLLM |
| 模型不会用工具 | Tool-use SFT + Agent 评测 + 可能 RL |

---

### 13.2 一条实用路线

对大多数新手或小团队：

```text
第 1 步：先做 evals，知道模型哪里错
第 2 步：先优化 prompt
第 3 步：需要知识时加 RAG
第 4 步：格式/风格不稳时做 SFT/LoRA
第 5 步：有好坏答案对时做 DPO
第 6 步：有自动 reward 和足够算力时做 GRPO/RL
第 7 步：用 SGLang/vLLM 优化 rollout 或 serving
```

不要反过来：

```text
一上来就 RL。
```

那通常会又贵又难调。

---

## 14. 一个最小实践项目路线

你可以按这个顺序做小实验。

### 项目 1：SFT 一个小模型

目标：让模型学会固定格式输出。

```text
模型：Qwen / Llama 小模型
数据：1000 条 prompt + JSON 答案
方法：LoRA SFT
评测：JSON 合法率、字段准确率
```

你要学会：

```text
chat template
dataset format
tokenizer
loss
LoRA config
train / eval split
```

---

### 项目 2：DPO 一个偏好模型

目标：让模型更偏向好答案。

```text
数据：prompt + chosen + rejected
方法：DPO + LoRA
评测：chosen 胜率、人工抽查
```

你要学会：

```text
preference dataset
chosen / rejected
reference model
logprob
preference accuracy
```

---

### 项目 3：GRPO 数学小任务

目标：让模型通过答案正确性 reward 学会简单数学。

```text
数据：数学题 prompt
模型：小 instruct model
rollout：每题生成多个答案
reward：最终答案是否正确
算法：GRPO
评测：验证集准确率
```

你要学会：

```text
rollout
reward function
group size
advantage
KL / clipping
训练曲线
```

---

### 项目 4：Agentic RL 小任务

目标：让模型调用工具完成任务。

```text
任务：计算题、搜索题或代码执行题
工具：Python executor / calculator
reward：最终答案正确 + 工具调用合法
框架：Agent runtime + RL framework
```

你要学会：

```text
trajectory
tool call
observation
multi-turn reward
partial reward
```

---

## 15. 常见训练数据格式

### 15.1 SFT 对话格式

```json
{
  "messages": [
    {"role": "system", "content": "你是一个严谨的客服助手。"},
    {"role": "user", "content": "我想退款。"},
    {"role": "assistant", "content": "可以的，我需要先确认您的订单号……"}
  ]
}
```

---

### 15.2 Instruction 格式

```json
{
  "instruction": "把下面文本总结成三点",
  "input": "……长文本……",
  "output": "1. ...\n2. ...\n3. ..."
}
```

---

### 15.3 DPO 偏好格式

```json
{
  "prompt": "请解释什么是 KV cache",
  "chosen": "KV cache 是 Transformer 推理时复用历史 key/value 的机制……",
  "rejected": "KV cache 是一种数据库缓存……"
}
```

---

### 15.4 Reward Model 格式

```json
{
  "chosen": [
    {"role": "user", "content": "天空是什么颜色？"},
    {"role": "assistant", "content": "通常是蓝色。"}
  ],
  "rejected": [
    {"role": "user", "content": "天空是什么颜色？"},
    {"role": "assistant", "content": "通常是绿色。"}
  ]
}
```

---

### 15.5 RL Prompt 格式

```json
{
  "prompt": "Solve: 23 + 58 = ?",
  "answer": "81"
}
```

训练时模型会生成自己的答案，然后 reward function 检查最终答案。

---

## 16. 训练时常看的指标

### 16.1 SFT 指标

| 指标 | 含义 |
|---|---|
| train loss | 训练集预测误差 |
| eval loss | 验证集预测误差 |
| token accuracy | token 级别预测准确率 |
| format success rate | 格式是否正确 |
| task accuracy | 真实任务准确率 |

注意：

```text
loss 下降不等于业务效果一定变好。
```

最终还是看 evals。

---

### 16.2 DPO 指标

| 指标 | 含义 |
|---|---|
| preference accuracy | 模型是否更偏向 chosen |
| rewards/chosen | chosen 的隐式奖励 |
| rewards/rejected | rejected 的隐式奖励 |
| margin | chosen 和 rejected 的差距 |
| eval win rate | 人工或 judge 评测胜率 |

---

### 16.3 PPO / GRPO 指标

| 指标 | 含义 |
|---|---|
| reward | 平均奖励 |
| success rate | 任务成功率 |
| KL | 当前模型偏离参考模型多少 |
| entropy | 输出分布是否过于确定 |
| clip fraction | 更新被裁剪的比例 |
| response length | 答案长度是否异常增长 |
| rollout tokens/s | rollout 吞吐 |
| training tokens/s | 训练吞吐 |

如果看到：

```text
reward 上升，但验证集准确率下降
```

要警惕 reward hacking 或过拟合。

---

## 17. 工程组件全景图

一个 RL 后训练系统可能长这样：

```text
Prompt Dataset
    ↓
Rollout Scheduler
    ↓
SGLang / vLLM Rollout Workers
    ↓
Generated Responses / Trajectories
    ↓
Reward Functions / Reward Models / Tests
    ↓
Training Worker
    ↓
PPO / GRPO / RLOO Update
    ↓
Checkpoint
    ↓
Weight Sync to Rollout Workers
    ↓
继续下一轮
```

在这个图里：

| 组件 | 作用 |
|---|---|
| Dataset | 提供 prompt |
| Rollout backend | 生成答案或轨迹 |
| Reward | 判断好坏 |
| Trainer | 更新模型 |
| SGLang/vLLM | 高吞吐推理 |
| AReaL/verl/TRL | 组织 RL 训练 |
| Checkpoint | 保存模型版本 |
| Evals | 判断是否真的变好 |

---

## 18. 开源工具怎么理解

| 工具 | 主要作用 |
|---|---|
| Hugging Face Transformers | 加载和运行模型 |
| Hugging Face Datasets | 处理训练数据 |
| Hugging Face PEFT | LoRA、adapter 等参数高效微调 |
| Hugging Face TRL | SFT、DPO、PPO、GRPO 等后训练 trainer |
| LLaMA Factory | 较易上手的一站式微调工具 |
| Axolotl | 常用开源微调配置工具 |
| Unsloth | 优化训练速度和显存的微调工具 |
| verl | 大模型 RLHF / GRPO 训练框架 |
| OpenRLHF | RLHF 训练框架 |
| AReaL | 异步 RL、reasoning/agentic 后训练系统 |
| SGLang | 高性能推理和 RL rollout backend |
| vLLM | 高性能推理和 rollout backend |

初学顺序建议：

```text
Transformers → PEFT/LoRA → TRL SFT → TRL DPO → TRL GRPO → AReaL/verl
```

---

## 19. 常见误区

### 误区 1：微调可以解决所有问题

不对。

```text
知识更新 → 通常先用 RAG
格式不稳 → prompt / SFT
偏好不一致 → DPO
可验证推理弱 → RL
并发性能差 → serving 优化
```

---

### 误区 2：训练 loss 越低越好

不一定。

模型可能只是在背训练集。

你应该看：

```text
验证集效果
真实任务成功率
人工抽查
线上反馈
安全性指标
```

---

### 误区 3：DPO 一定比 SFT 好

不一定。

如果模型连基本格式和任务都不会，先 SFT。  
如果模型已经会，只是偏好不稳定，再 DPO。

---

### 误区 4：RL 一定能提升推理能力

不一定。

RL 的效果高度依赖：

```text
reward 设计
rollout 多样性
训练稳定性
评测质量
数据难度
模型基础能力
```

奖励设计不好，模型会学坏。

---

### 误区 5：LoRA 就一定不会影响原模型

LoRA 虽然不直接改 base model 权重，但推理时挂上 adapter 后，输出行为仍然会变。

如果 adapter 训练得不好：

```text
模型仍然可能变差、变啰嗦、格式异常、遗忘部分能力。
```

---

## 20. 对新手最重要的 10 个概念

1. **SFT**：模仿好答案。
2. **LoRA**：用小 adapter 低成本微调。
3. **DPO**：从好/坏答案对中学习偏好。
4. **Reward Model**：给答案打分的模型。
5. **RLHF**：用人类反馈训练模型更符合偏好。
6. **PPO**：经典 RL 算法，控制模型不要更新太猛。
7. **GRPO**：同题多答案组内比较，常用于推理 RL。
8. **Rollout**：训练时模型自己生成答案/轨迹。
9. **KL**：限制新模型不要偏离参考模型太远。
10. **AReaL**：大规模异步 RL 后训练系统。

---

## 21. 你应该能回答的问题

学完这份文档，你应该能回答：

```text
1. SFT 和预训练有什么区别？
2. LoRA 为什么省显存？
3. DPO 的 chosen/rejected 是什么？
4. Reward Model 和 reward function 有什么区别？
5. RLHF 为什么需要人类反馈？
6. PPO 为什么要控制 KL？
7. GRPO 为什么可以不使用 critic？
8. rollout 为什么很贵？
9. SGLang 在 RL 后训练里做什么？
10. AReaL 和 SGLang 的分工是什么？
11. SWE Agent 的 reward 可以怎么设计？
12. 什么情况下应该用 RAG，而不是微调？
```

---

## 22. 一张总图

```text
基础模型 Base Model
    ↓
SFT：学习好示范
    ↓
Instruction Model
    ↓
DPO：学习偏好，chosen > rejected
    ↓
Preference-Aligned Model
    ↓
RL / GRPO：模型自己生成，reward 打分，继续更新
    ↓
Reasoning / Agentic Model
    ↓
SGLang / vLLM serving 或 rollout
    ↓
真实应用：RAG、Agent、SWE、客服、代码、搜索
```

AReaL 在图里的位置：

```text
AReaL = 负责组织 RL / GRPO 这一段的大规模训练系统
```

SGLang 在图里的位置：

```text
SGLang = 负责高效生成，也就是 serving / rollout backend
```

---

## 23. 推荐接下来学什么

接下来建议学习：大模型评测 Evals 与数据集设计。

原因：

```text
没有 evals，就不知道模型是否真的变好。
没有好的数据集，就做不好 SFT/DPO/RL。
没有验证集和测试集，就容易被 loss 或 reward 骗。
```

相关主题可以重点学习：

```text
什么是 evals
离线评测 vs 在线评测
准确率、胜率、pass@k、格式成功率
LLM-as-a-judge
人工评测
数据集切分
训练集 / 验证集 / 测试集
SWE-bench、HumanEval、MMLU、GSM8K、MATH
如何为自己的业务设计评测集
如何避免数据泄漏
```

---

## 24. 参考资料

以下资料用于核对概念和术语，建议后续深入阅读：

1. Hugging Face TRL - SFT Trainer  
   https://huggingface.co/docs/trl/main/en/sft_trainer

2. Hugging Face PEFT - LoRA  
   https://huggingface.co/docs/peft/package_reference/lora

3. Hugging Face TRL - DPO Trainer  
   https://huggingface.co/docs/trl/main/en/dpo_trainer

4. Direct Preference Optimization: Your Language Model is Secretly a Reward Model  
   https://arxiv.org/abs/2305.18290

5. Hugging Face TRL - Reward Modeling  
   https://huggingface.co/docs/trl/main/en/reward_trainer

6. Training language models to follow instructions with human feedback / InstructGPT  
   https://arxiv.org/abs/2203.02155

7. Proximal Policy Optimization Algorithms  
   https://arxiv.org/abs/1707.06347

8. Hugging Face TRL - PPO Trainer  
   https://huggingface.co/docs/trl/main/en/ppo_trainer

9. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models  
   https://arxiv.org/abs/2402.03300

10. Hugging Face TRL - GRPO Trainer  
    https://huggingface.co/docs/trl/main/en/grpo_trainer

11. AReaL GitHub  
    https://github.com/areal-project/AReaL

12. AReaL: A Large-Scale Asynchronous Reinforcement Learning System  
    https://arxiv.org/html/2505.24298

13. SGLang Post-Training Integration  
    https://sgl-project.github.io/references/post_training_integration.html

14. OpenAI Model Optimization Guide  
    https://developers.openai.com/api/docs/guides/model-optimization

---

## 25. 最后总结

用一句话串起来：

```text
SFT 让模型学会模仿好答案；
LoRA 让微调更便宜；
DPO 让模型学会偏向好答案、远离坏答案；
Reward Model / reward function 负责判断答案好坏；
PPO / GRPO 用奖励信号继续训练模型；
Rollout 是 RL 训练中大量生成样本的过程；
SGLang 负责高效生成；
AReaL 负责组织大规模异步 RL 后训练。
```

你现在应该把后训练理解成：

```text
不是简单地“再喂点数据”，
而是围绕“示范、偏好、奖励、评测、生成效率”构建的一整套系统工程。
```
