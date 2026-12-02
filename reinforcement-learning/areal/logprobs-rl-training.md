# Logprob 训练信号设计解析

目标：从 Agentic RL 训练信号设计问题出发，解释 `logprobs` 是什么、为什么 PPO/GRPO 类训练必须区分 old/proximal/current logprob，以及当前 AReaL 如何从推理服务采集 `logprobs` 并用于 reward、advantage 和 actor loss。

这篇文档回答的是：一个 Agentic RL 框架为什么不能只记录最终回答和 reward，而必须记录“当时模型以多大概率生成了这些 token”，并在 actor 更新时用 logprob ratio 约束策略变化。

本文基于我们目前放在 `external/areal` 的本地实现整理。由于 `external/` 是本项目忽略目录，下面使用源码路径说明位置，不把这些路径当成可长期稳定的仓库链接。

相关基础公式可以配合阅读：[常用数学公式展开与例子](../../math/formula-expansions/README.md)。

## 1. 核心结论

1. `logprobs` 是模型对“已经实际生成出来的 token”给出的对数概率。
2. rollout 阶段采集的 `logprobs` 通常表示行为策略的概率记录，也就是训练里常说的 `old_logp` 或 `log_p_behave`。
3. AReaL 当前 PPO actor loss 的比值分母不总是 `old_logp`，而是 `proximal_logprobs`。在普通 on-policy 且不重算 logprob 时，`proximal_logprobs` 才等同于 rollout 的 `old_logp`。
4. prompt 区域的 `logprobs = 0.0` 是占位值，需要和 `loss_mask = 0` 一起理解，不代表模型真的给出概率 1。
5. agent harness 不需要自己计算 logprobs。只要请求走 AReaL 的 OpenAI 兼容链路，底层 SGLang 推理服务会返回 token logprob，AReaL 会写入 `InteractionCache` 并导出为训练张量。

## 2. 先建立直觉

先把 RL 训练想成一个“做题、批改、订正”的过程。

1. 模型在 rollout 阶段做题。
   每生成一个 token，就像在一道填空题里填了一个答案。

2. `logprobs` 是当时的信心记录。
   它记录模型在填这个答案时有多倾向这个答案。这个记录要当场留下，因为训练时模型参数可能已经变了，不能事后再假装“当时就是这么想的”。

3. `reward` 是批改结果。
   环境、规则或 reward model 告诉我们这次回答整体好不好。

4. `advantage` 是订正建议。
   它不是简单说“这道题得了几分”，而是说“这个 token 对最终结果的贡献比预期更好还是更差”。

5. PPO ratio 是订正幅度。
   训练时会问：当前模型现在对同一个 token 的偏好，比 rollout 当时或 proximal policy 高了多少？如果高太多或低太多，就要限制一下，避免一次订正改得过猛。

因此可以先记住一条主线：

```text
生成时留下 logprobs -> 批改得到 reward -> 算出 advantage -> 用 PPO 控制概率怎么改
```

再对应到 AReaL 里的名字：

| 直觉问题 | AReaL 里的信号 |
|---|---|
| 当时模型有多想生成这个 token？ | rollout `logprobs` / `old_logp` |
| 现在训练中的模型有多想生成它？ | actor forward 得到的 `logprobs` |
| 用哪个策略作为本次更新的比较基准？ | `prox_logp` / `proximal_logprobs` |
| 这个 token 最终应该鼓励还是抑制？ | `advantages` |
| 更新幅度是否太大？ | PPO ratio 和 clip |

下面的公式都在解释同一件事：**不要只看回答好不好，还要看模型当时是以多大的概率做出这个回答，以及现在想把这个概率改多少。**

## 3. Logprob 是什么

LLM 每一步会根据当前上下文输出 logits：

$$
z_t \in \mathbb{R}^{V}
$$

这里 $V$ 是词表大小，$z_t$ 可以理解为模型在第 $t$ 个位置对所有候选 token 打出的“未归一化分数”。分数越高，经过 softmax 后得到的概率通常越大。

经过 softmax 后，某个候选 token 的概率为：

$$
p_\theta(y_t = i \mid x_{<t}) =
\frac{\exp(z_{t,i})}{\sum_{j=1}^{V} \exp(z_{t,j})}
$$

这个式子里：

| 符号 | 含义 |
|---|---|
| $\theta$ | 当前模型参数 |
| $x_{<t}$ | 第 $t$ 步之前的上下文 token |
| $y_t$ | 第 $t$ 步实际生成或被训练的 token |
| $z_{t,i}$ | 第 $t$ 步第 $i$ 个候选 token 的 logit |
| $p_\theta(y_t=i \mid x_{<t})$ | 当前模型在上下文下选择 token $i$ 的概率 |

如果模型最终采样或选择的 token 是 $y_t$，那么该位置记录的 logprob 是：

$$
\log p_\theta(y_t \mid x_{<t})
$$

也就是说，训练数据里的 `logprobs[t]` 不是全词表分布，而是“实际 token 在当时策略下的对数概率”。如果某个 token 的概率是 $0.8$，它的 logprob 大约是 $\log 0.8 \approx -0.223$；如果概率是 $0.01$，logprob 大约是 $\log 0.01 \approx -4.605$。所以 logprob 越接近 $0$，通常代表模型越倾向这个 token；越负，代表模型越不倾向。

使用 logprob 的好处是数值稳定，并且序列概率连乘可以变成求和：

$$
\log p_\theta(y_{1:T} \mid x)
=
\sum_{t=1}^{T} \log p_\theta(y_t \mid x, y_{<t})
$$

这一步来自对乘法取对数：

$$
\log \prod_{t=1}^{T} a_t
=
\sum_{t=1}^{T} \log a_t
$$

直觉上，序列生成是一连串 token 决策。直接乘概率时，很多小数相乘会越来越接近 $0$，计算上容易下溢；改成 logprob 求和后，既稳定，也更方便和 loss、KL、importance ratio 放在一起计算。

PPO/GRPO 中的重要性采样比值也可以通过 logprob 差值计算：

$$
\rho_t =
\exp(\log p_{\theta}(y_t \mid x_{<t}) -
\log p_{\text{base}}(y_t \mid x_{<t}))
$$

这里的 `base` 在不同配置下可能是 old policy，也可能是 proximal policy。

这个式子等价于概率比值：

$$
\rho_t =
\frac{p_\theta(y_t \mid x_{<t})}
{p_{\text{base}}(y_t \mid x_{<t})}
$$

因为 $\log a - \log b = \log \frac{a}{b}$，所以：

$$
\exp(\log a - \log b)
=
\exp \left(\log \frac{a}{b}\right)
=
\frac{a}{b}
$$

直觉上，$\rho_t$ 衡量“当前策略相比基准策略，有多想生成同一个 token”。如果 $\rho_t > 1$，说明当前策略提高了这个 token 的概率；如果 $\rho_t < 1$，说明当前策略降低了它的概率。

## 4. AReaL 的采集链路

当前 AReaL 的 agentic/OpenAI API 链路大致是：

```mermaid
sequenceDiagram
    autonumber
    participant Agent as "Agent / Workflow"
    participant Client as "ArealOpenAI client"
    participant Engine as "Remote inference engine"
    participant SGLang as "SGLang"
    participant Cache as "InteractionCache"

    Agent->>Client: "chat.completions / responses"
    Client->>Engine: "agenerate(ModelRequest)"
    Engine->>SGLang: "/generate with return_logprob=true"
    SGLang-->>Engine: "output_token_logprobs"
    Engine-->>Client: "ModelResponse(output_tokens, output_logprobs)"
    Client->>Cache: "save InteractionWithTokenLogpReward"
```

关键源码位置：

| 阶段 | 当前源码 |
|---|---|
| 构造 SGLang 请求 | `external/areal/areal/engine/sglang_remote.py` |
| 解析 `output_token_logprobs` | `external/areal/areal/engine/sglang_remote.py` |
| 聚合 `ModelResponse.output_logprobs` | `external/areal/areal/infra/remote_inf_engine.py` |
| OpenAI 兼容客户端与 cache 写入 | `external/areal/areal/experimental/openai/client.py` |
| Interaction cache 导出 | `external/areal/areal/experimental/openai/cache.py` |
| interaction 转训练张量 | `external/areal/areal/experimental/openai/types.py` |

在 `SGLangBackend.build_generation_request` 中，请求会设置：

```python
"return_logprob": True
```

随后 `parse_generation_response` 从 `meta_info["output_token_logprobs"]` 中取出生成 token 与对应 logprob，最终放入：

```python
ModelResponse.output_tokens
ModelResponse.output_logprobs
ModelResponse.output_versions
```

## 5. 全景数据流

如果只看单个函数，很容易分不清 `output_logprobs`、`logprobs`、`old_logp`、`prox_logp` 分别处在哪一层。下面这张图按“数据如何变形”串起主流程：

```mermaid
flowchart TD
    A["Agent / Workflow<br/>发起 OpenAI 兼容请求"] --> B["ArealOpenAI client<br/>构造 ModelRequest"]
    B --> C["RemoteInfEngine.agenerate<br/>调用推理后端"]
    C --> D["SGLang /generate<br/>return_logprob = true"]
    D --> E["meta_info.output_token_logprobs<br/>生成 token 的 logprob"]
    E --> F["ModelResponse<br/>output_tokens / output_logprobs / output_versions"]
    F --> G["InteractionCache<br/>保存 interaction + reward"]
    G --> H["export_interactions<br/>individual 或 concat"]
    H --> I["to_tensor_dict<br/>input_ids / loss_mask / logprobs / rewards"]
    I --> J["concat_padded_tensors<br/>合并为 rollout batch"]
    J --> K["RLTrainer<br/>计算 ref_logp / prox_logp"]
    K --> L["PPOActor.compute_advantages<br/>shift logprobs -> old_logp"]
    L --> M["KL reward / advantages / returns"]
    M --> N["PPOActor.ppo_update<br/>actor forward 得到 current logprobs"]
    N --> O["ppo_actor_loss_fn<br/>ratio = exp(current - proximal)"]
```

这张图里有三次重要的“换名”：

| 阶段 | 名字 | 直觉 |
|---|---|---|
| 推理返回 | `output_logprobs` | 只对应 response token 的 logprob |
| 训练样本 | `logprobs` | prompt 占位值 + response logprob，和 `input_ids` 同长 |
| advantage/loss | `old_logp` / `prox_logp` / current `logprobs` | 对齐后用于 KL、ratio 和 actor loss |

可以把它理解成一次接力：推理后端只负责告诉 AReaL“这些 token 当时各有多大概率”；OpenAI/cache 层负责把它和 interaction、reward 绑在一起；训练层再把它对齐成 PPO 能用的 old/prox/current 三组概率。

## 6. 源码阅读入口

后续读源码时，可以按下面顺序进入，而不是一开始就从训练 loss 往回追：

| 阅读顺序 | 文件 | 重点看什么 |
|---|---|---|
| 1 | `external/areal/areal/engine/sglang_remote.py` | `return_logprob=True` 如何发给 SGLang，以及如何解析 `output_token_logprobs` |
| 2 | `external/areal/areal/infra/remote_inf_engine.py` | `agenerate()` 如何聚合 `output_tokens/output_logprobs/output_versions` 到 `ModelResponse` |
| 3 | `external/areal/areal/experimental/openai/client.py` | OpenAI 兼容接口如何调用 engine，并把 `ModelResponse` 写回 interaction |
| 4 | `external/areal/areal/experimental/openai/cache.py` | `InteractionCache.export_interactions()` 如何导出 `individual/concat` 轨迹 |
| 5 | `external/areal/areal/experimental/openai/types.py` | `to_tensor_dict()` 如何构造 `input_ids/loss_mask/logprobs/rewards` |
| 6 | `external/areal/areal/utils/data.py` | `concat_padded_tensors()` 如何把多条 interaction 合并成 batch |
| 7 | `external/areal/areal/trainer/rl_trainer.py` | rollout batch 进入训练前如何计算 `ref_logp` 和 `prox_logp` |
| 8 | `external/areal/areal/trainer/ppo/actor.py` | `compute_advantages()` 如何把 `logprobs` shift 成 `old_logp`，以及 `ppo_update()` 如何调用 loss |
| 9 | `external/areal/areal/utils/functional/functional.py` | `ppo_actor_loss_fn()` 如何计算 ratio、clip 和最终 policy loss |

这条路径对应的是“从数据产生到 loss 消费”。如果只想快速定位 logprob 在哪里变成训练信号，重点看第 5、8、9 三个入口。

## 7. 从 Interaction 到 Tensor

`InteractionWithTokenLogpReward.to_tensor_dict()` 当前返回这些字段：

| 字段 | 含义 |
|---|---|
| `input_ids` | prompt + response 的完整 token 序列 |
| `loss_mask` | 哪些位置参与 actor loss |
| `logprobs` | prompt 占位 logprob + response logprob |
| `versions` | prompt 为 `-1`，response 对应生成时的模型版本 |
| `attention_mask` | 有效 token mask |
| `rewards` | 当前 interaction 的最终 reward |

普通单轮场景可以理解为：

```text
tokens:    [prompt_0, prompt_1, answer_0, answer_1]
logprobs: [0.0,      0.0,      lp_0,     lp_1]
loss_mask:[0,        0,        1,        1]
versions: [-1,       -1,       v,        v]
```

`prompt_mask`、`original_rewards`、`seqlen`、`task_ids` 不属于当前 `to_tensor_dict()` 的返回字段。有效长度由 `attention_mask` 推出，样本拼接由 `concat_padded_tensors` 负责。

多轮 agentic 场景里，`chat_template_type == "concat"` 且存在 parent 时，子 interaction 会继承 parent 的 `logprobs/loss_mask/versions`，再追加新 prompt 区域的占位值和本轮输出的 logprob。

## 8. InteractionCache 的导出样式

当前 `InteractionCache.export_interactions(style)` 支持两种样式：

| style | 行为 |
|---|---|
| `individual` | 导出所有完整 interaction |
| `concat` | 构造父子 interaction 树，只返回叶子节点 |

`concat` 要求 interaction 的 `chat_template_type == "concat"`。当前源码中没有 `concat_longest` 或 `conversation` 这两个导出样式。

导出后，如果 interaction 都有 tensor data，AReaL 会调用 `concat_padded_tensors([v.to_tensor_dict() ...])` 把多条 interaction padding 后合并为一个 batch。

## 9. 训练阶段如何对齐 Logprobs

自回归训练比较的是“同一个 token 在不同策略下的概率”。因此 rollout 的 `logprobs`、当前 actor 前向得到的 `logprobs`、reference/proximal logprobs 都必须对齐到同一批 response token。

对齐的核心原因是：模型在位置 $t$ 的 hidden state 预测的是下一个 token。写成公式就是：

$$
\text{position } t
\quad \rightarrow \quad
\log p(x_{t+1} \mid x_{\le t})
$$

所以数组里看起来同样是第 $t$ 个位置，`input_ids`、`loss_mask`、`logprobs` 的语义可能需要向左或向右错一位才能表示同一个“预测下一个 token”的事件。AReaL 这里用 `torch.roll(..., -1)` 把 response token 的 logprob 移到对应的训练位置，再用 `loss_mask` 屏蔽不该参与 loss 的位置。

当前 `PPOActor._compute_advantages()` 的关键逻辑是：

```python
loss_mask = torch.roll(loss_mask, shifts=-1, dims=-1)

if not use_decoupled_loss and recompute_logprob:
    old_logp = data["logprobs"] = data["prox_logp"]
else:
    old_logp = torch.roll(data["logprobs"], shifts=-1, dims=-1)
    if not use_decoupled_loss:
        data["prox_logp"] = old_logp
```

这表示：

1. 原始 `to_tensor_dict()` 里的 `loss_mask/logprobs` 和完整 token 序列同长。
2. 进入 advantage 计算时，AReaL 会通过 `torch.roll(..., -1)` 做 next-token 对齐。
3. 普通不重算 logprob 的 on-policy 路径中，`old_logp` 和 `prox_logp` 都来自 rollout 推理服务记录的 logprob。
4. 如果 `recompute_logprob=True`，当前实现会用重算得到的 `prox_logp` 覆盖 inference 阶段采集的 `logprobs`。

所以这里不要简单理解成“始终 pack 成 `seqlen - 1` 的 `packed_logprobs`”。当前代码更直接地用 shift + mask 对齐，padding/合并由数据工具处理。

## 10. Reward 与 KL

AReaL 在 `PPOActor._compute_advantages()` 中先处理最终 reward：

```python
reward_score = (data["rewards"] + reward_bias) * reward_scaling
reward_score = torch.clip(reward_score, -reward_clip, reward_clip)
```

这里的 `reward_bias` 和 `reward_scaling` 是线性变换：

$$
R' = (R + b) \cdot s
$$

其中 $R$ 是环境或规则给出的原始 reward，$b$ 对应 `reward_bias`，$s$ 对应 `reward_scaling`。随后 `clip` 把 reward 限制在固定范围内，避免极端 reward 让 advantage 过大，进而让 actor 更新过猛。

然后用行为/old logprob 与 reference logprob 计算 KL 惩罚：

$$
r^{\text{KL}}_t =
-\beta \cdot \text{KLApprox}(\text{old\_logp}_t, \text{ref\_logp}_t)
$$

默认 `KLEstimator("k1")` 时，近似项就是：

$$
\text{old\_logp}_t - \text{ref\_logp}_t
$$

把两步合在一起看，默认 k1 估计下：

$$
r^{\text{KL}}_t
=
-\beta(\text{old\_logp}_t - \text{ref\_logp}_t)
$$

如果 rollout 策略相比 reference 更偏向某个 token，也就是 $\text{old\_logp}_t > \text{ref\_logp}_t$，KL 惩罚项为负，会降低这个 token 的总 reward。这个设计是在提醒 actor：不要为了任务 reward 过度偏离 reference model。反过来，如果两者很接近，KL 惩罚就小，训练主要由任务 reward 驱动。

因此 sparse 任务 reward 会被加到最后一个有效 response token 附近，而 KL reward 分布在参与训练的 token 上。之后再结合 value/GAE 得到 `advantages` 和 `returns`。

`advantage` 可以理解为“这个动作比当前预期好多少”：

$$
A_t = \text{return}_t - V(x_{\le t})
$$

如果 $A_t > 0$，说明这个 token 后续带来的结果比 value 预测更好，actor 应该提高它的概率；如果 $A_t < 0$，说明结果低于预期，actor 应该降低它的概率。

## 11. Actor Loss 中的三个 Logp

当前 `grpo_loss_fn()` 会从输入中取：

| 名称 | 来源 | 作用 |
|---|---|---|
| `old_logp` | `input_data["logprobs"]` | rollout/behavior policy 记录，或在重算配置下被覆盖 |
| `prox_logp` | `input_data["prox_logp"]` 或近似方法 | PPO ratio 的分母 |
| `logprobs` | actor 当前训练前向 | PPO ratio 的分子 |

标准 PPO 分支调用 `ppo_actor_loss_fn()`，其中 token 级 ratio 是：

$$
\rho_t =
\exp(\text{logprobs}_t - \text{proximal\_logprobs}_t)
$$

这里的三个量可以对应成更直观的写法：

$$
\text{logprobs}_t = \log \pi_\theta(y_t \mid x_{<t})
$$

$$
\text{proximal\_logprobs}_t = \log \pi_{\text{prox}}(y_t \mid x_{<t})
$$

因此：

$$
\rho_t =
\frac{\pi_\theta(y_t \mid x_{<t})}
{\pi_{\text{prox}}(y_t \mid x_{<t})}
$$

PPO 的核心不是单纯让高 reward token 概率无限增大，而是把策略变化限制在一个区间里。简化写法是：

$$
L_t =
\min
\left(
\rho_t A_t,
\text{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A_t
\right)
$$

代码里做梯度下降，所以实现通常会取负号变成 loss。这个 clip 的直觉是：如果当前策略已经比 proximal policy 更激进地提高了某个 token 的概率，就不要继续让这一步更新过大；如果降低概率太多，也同样要截断。

如果 `importance_sampling_level == "sequence"`，则会先计算每个 token 的 `logprobs - proximal_logprobs`，再按序列做几何平均，这更接近 GSPO 风格的序列级比值。

`old_logp` 并没有消失。它仍会用于：

1. KL reward 中和 `ref_logp` 比较。
2. decoupled/off-policy 场景下表示 behavior policy。
3. rejection sampling 中计算 `proximal_logprobs - old_logprobs` 的行为策略偏移。
4. 部分统计指标，例如当前训练策略和 rollout 策略的差异。

## 12. 一个最小例子

假设 prompt 长度为 3，模型生成 3 个 token：

```text
input_ids:
[10, 11, 12, 21, 22, 23]

output_logprobs:
[-0.30, -1.20, -0.05]
```

`to_tensor_dict()` 后可理解为：

```text
logprobs:
[0.00, 0.00, 0.00, -0.30, -1.20, -0.05]

loss_mask:
[0,    0,    0,     1,     1,     1]
```

进入 `compute_advantages()` 后会 shift：

```text
old_logp:
[0.00, 0.00, -0.30, -1.20, -0.05, 0.00]

loss_mask:
[0,    0,     1,     1,     1,    0]
```

真正参与 actor loss 的位置仍由 `loss_mask = 1` 决定。最后一个位置被 mask 掉，所以 roll 产生的末尾占位不会参与训练。

再看一个单 token 的数字例子。假设某个 response token 在 rollout 时的概率是 $0.60$，训练时当前 actor 对同一个 token 的概率变成 $0.72$。如果当前配置里 `proximal_logp` 等同于 rollout 的 `old_logp`，那么：

$$
\rho =
\frac{0.72}{0.60}
=
1.2
$$

这表示当前 actor 比 rollout 当时更想生成这个 token，大约提高了 $20\%$ 的相对概率。

如果这个 token 的 advantage 是正数，例如 $A_t > 0$，这次提高方向是对的，因为它对应的行为比预期更好。PPO 会允许它提高，但不会无限提高。假设 $\epsilon = 0.2$，clip 区间就是：

$$
[1-\epsilon, 1+\epsilon] = [0.8, 1.2]
$$

此时 $\rho = 1.2$ 正好到上界。继续把概率推得更高，PPO clipped objective 就不会继续给更多收益。直觉上，这相当于说：“这个答案可以更常出现，但这一步先别改太猛。”

如果 advantage 是负数，例如 $A_t < 0$，含义就反过来：这个 token 对结果低于预期，训练会倾向于降低它的概率。同样，clip 会限制降低幅度，避免模型因为一批样本就剧烈偏移。

## 13. 常见误区

1. `logprobs = 0.0` 不一定代表模型自信。prompt 或 mask 区域经常用 `0.0` 占位。
2. 在我们目前实现里，PPO 分支使用 `exp(current_logp - proximal_logp)`，只有部分配置下 `proximal_logp` 会等同于 rollout 的 `old_logp`。
3. `old_logp` 不一定永远是 inference 后端原样返回的值。开启 `recompute_logprob` 时，当前实现可能用 `prox_logp` 覆盖它。
4. `InteractionCache.export_interactions()` 当前只支持 `individual` 和 `concat`。
5. agent harness 不负责计算 logprob，它负责通过 AReaL 注入的 OpenAI 兼容入口发请求。

## 14. 一句话心智模型

`logprobs` 是 rollout 现场留下的概率记录。AReaL 先把它和 token、mask、reward 一起缓存成 interaction，再在训练阶段把它对齐为 behavior/proximal/reference/current policy 之间可比较的 token 级信号：

$$
\text{policy change}
=
\text{current\_logp}
-
\text{proximal\_logp}
$$

最终再结合 reward 与 advantage 决定哪些 response token 的生成概率应该上升，哪些应该下降。
