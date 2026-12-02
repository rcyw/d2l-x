# Agent Workflow 与 Interaction 采集设计解析

目标：从 AReaL 的用户接入入口出发，理解一个普通 agent harness 如何被包装成可训练的 rollout workflow，OpenAI-compatible 调用如何被采集为 interaction，reward 如何绑定到模型输出，以及这些 interaction 最终如何变成 actor engine 可以消费的 trajectory tensor。

本文基于本地 `external/areal` 源码整理。`external/` 是本仓库忽略目录，下面的源码路径用于本地阅读定位，不作为稳定的仓库链接。

## 1. Agent 接入层要解决什么问题

Agentic RL 的使用者真正想写的通常不是分布式训练代码，而是任务逻辑：

```text
读取一条任务
调用模型、工具或环境
判断结果好不好
返回 reward
```

但是 RL 训练需要的不只是最终 reward。actor 更新还需要 token、logprob、loss mask、版本号、attention mask、prompt/response 边界等训练信号。

所以 AReaL 的 agent 接入层要解决这些问题：

| 设计问题 | 为什么需要框架处理 |
|---|---|
| 用户如何写 agent | 希望继续使用普通 OpenAI SDK / agent SDK，而不是改写底层推理协议 |
| 模型调用如何被采集 | 每次 chat completion 都要留下 token、logprob、version 和输出消息 |
| reward 如何绑定 | reward 来自用户业务逻辑，但必须挂到具体 completion / response 上 |
| 多轮交互如何表示 | 一个 episode 可能包含多次模型调用，需要 parent-child 或逐条 interaction |
| trajectory 如何张量化 | actor engine 需要 `input_ids`、`loss_mask`、`logprobs`、`versions` 等字段 |
| 异步 rollout 如何接入 | agent episode 要被 rollout engine 并发执行，并被 staleness manager 接受或拒绝 |

一句话：

```text
agent harness 负责业务和 reward；
AReaL proxy / interaction 层负责把模型调用变成可训练 trajectory。
```

## 2. AReaL 的设计答案

AReaL 支持两类 workflow 入口：

| 入口形态 | 用户实现什么 | AReaL 做什么 | 适合场景 |
|---|---|---|---|
| `RolloutWorkflow` | 直接实现 `arun_episode(engine, data)` 并返回 trajectory | 提供 inference engine、rollout 调度、格式检查和 batch 拼接 | 用户愿意直接使用 AReaL inference engine |
| agent harness | 实现 `async run(data, **extra_kwargs)` 并返回 reward | 自动包装成 `OpenAIProxyWorkflow`，采集 interaction | 用户希望写普通 OpenAI-compatible agent |

当前 GSM8K GRPO 示例走的是第二条路径：

```text
MathAgent.run()
  -> AsyncOpenAI.chat.completions.create(...)
  -> AReaL OpenAI proxy
  -> rollout inference backend
  -> InteractionCache
  -> reward binding
  -> InteractionWithTokenLogpReward
  -> tensor trajectory
```

这条路径的关键设计是：**用户的 agent 不需要自己计算 logprob，也不需要自己拼训练 tensor。**

用户只要保证模型调用走 AReaL 注入的 OpenAI-compatible `base_url`，并把 reward 返回给 AReaL，后面的采集和张量化由框架完成。

## 3. 推荐阅读位置

| 入口 | 本地路径 | 读什么 |
|---|---|---|
| workflow 抽象 | `external/areal/areal/api/workflow_api.py` | `RolloutWorkflow` 与已废弃的 `AgentWorkflow` 契约 |
| GSM8K agent | `external/areal/areal/workflow/openai/math_agent.py` | `MathAgent.run()` 如何调用 OpenAI SDK 并返回 reward |
| GSM8K 训练入口 | `external/areal/examples/math/gsm8k_rl.py` | `PPOTrainer.train(workflow=..., workflow_kwargs=...)` |
| GSM8K 配置 | `external/areal/examples/math/gsm8k_grpo.yaml` | `rollout.agent.mode/export_style/turn_discount` |
| proxy workflow | `external/areal/areal/experimental/openai/proxy/workflow.py` | `OpenAIProxyWorkflow` 如何运行 agent、绑定 reward、导出 interaction |
| proxy session client | `external/areal/areal/experimental/openai/proxy/client_session.py` | session start/end、set reward、export interactions |
| proxy server helpers | `external/areal/areal/experimental/openai/proxy/server.py` | interaction 序列化、反序列化和 session export |
| interaction cache | `external/areal/areal/experimental/openai/cache.py` | `InteractionCache` 如何管理 reward、parent、export style |
| interaction 数据结构 | `external/areal/areal/experimental/openai/types.py` | `InteractionWithTokenLogpReward.to_tensor_dict()` |
| workflow executor | `external/areal/areal/infra/workflow_executor.py` | workflow 返回值如何被检查、转换、接受或拒绝 |
| workflow 包装 | `external/areal/areal/infra/remote_inf_engine.py` | agent-like workflow 如何被包装成 `OpenAIProxyWorkflow` |
| trainer 入口判断 | `external/areal/areal/trainer/rl_trainer.py` | `PPOTrainer` 如何判断是否需要启动 proxy |

## 4. 从 GSM8K 入口看用户写了什么

`examples/math/gsm8k_rl.py` 的训练入口很薄：

```python
with PPOTrainer(
    config,
    train_dataset=train_dataset,
    valid_dataset=valid_dataset,
) as trainer:
    trainer.train(
        workflow="areal.workflow.openai.math_agent.MathAgent",
        workflow_kwargs=workflow_kwargs,
        eval_workflow="areal.workflow.openai.math_agent.MathAgent",
        eval_workflow_kwargs=eval_workflow_kwargs,
    )
```

这里传入的 `workflow` 不是 `RolloutWorkflow` 子类，而是一个普通 agent class 的 import path。

`workflow_kwargs` 来自 generation config：

```python
workflow_kwargs = dict(
    temperature=config.gconfig.temperature,
    top_p=config.gconfig.top_p,
    max_tokens=config.gconfig.max_tokens,
    max_completion_tokens=config.gconfig.max_new_tokens,
)
```

这说明 GSM8K 例子里，用户侧只准备三件事：

| 用户准备 | 作用 |
|---|---|
| dataset | 给 agent 提供 `messages` 和 `answer` |
| agent class | 执行模型调用并计算 reward |
| workflow kwargs | 控制 temperature、top_p、max tokens 等生成参数 |

分布式 rollout、proxy session、token logprob、trajectory tensor、actor update 都不在用户 agent 里实现。

## 5. Agent Harness 的最小契约

AReaL 当前不再要求用户继承 `AgentWorkflow`。`AgentWorkflow` 在源码里已经标记为 deprecated，新的要求更简单：

```python
class MyAgent:
    async def run(self, data: dict, **extra_kwargs) -> float | dict[str, float]:
        ...
```

`extra_kwargs` 由 AReaL 注入，常见字段包括：

| 字段 | 含义 |
|---|---|
| `base_url` | AReaL OpenAI-compatible proxy 地址 |
| `api_key` | 当前 rollout session 的 API key |
| `http_client` | AReaL 提供的异步 HTTP client |

在 `inline` 和 `online` 模式下，这些值通常通过 `extra_kwargs` 注入；在 `subproc` 模式下，AReaL 会通过 `OPENAI_BASE_URL`、`OPENAI_API_KEY` 等环境变量传给子进程。所以一个健壮的 agent 通常会同时支持 `extra_kwargs` 和环境变量 fallback。

GSM8K 的 `MathAgent.run()` 形态如下：

```python
async def run(self, data: dict, **extra_kwargs):
    http_client = extra_kwargs.get("http_client", None)
    base_url = extra_kwargs.get("base_url", None) or os.getenv("OPENAI_BASE_URL")
    api_key = extra_kwargs.get("api_key", None) or os.getenv("OPENAI_API_KEY")
    client = AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        http_client=http_client,
        max_retries=0,
    )
    comp = await client.chat.completions.create(
        messages=data["messages"],
        model="default",
        **self.kwargs,
    )

    return await self._reward_fn(
        completions=comp.choices[0].message.content,
        answer=data["answer"],
    )
```

这个函数里最重要的不是 reward 公式，而是 `AsyncOpenAI(base_url=base_url, api_key=api_key)`。训练时，`base_url` 指向 AReaL proxy，因此 `chat.completions.create()` 实际不会去普通 OpenAI 服务，而是进入 AReaL 管控的 rollout inference backend。

## 6. Agent 返回值语义

`OpenAIProxyWorkflow` 支持两种 reward 返回值：

| 返回值 | 语义 | 典型场景 |
|---|---|---|
| `float` | 把 reward 设置到最近一次 interaction | 单轮问答、最后一次回答计分 |
| `dict[str, float]` | 按 completion / response id 设置 reward | 多轮 agent，每次模型调用都有独立 reward |

单轮 GSM8K 返回一个 `float`：

```text
completion content + gold answer -> math_reward_fn -> 0.0 or 1.0
```

多轮 `MultiTurnMathAgent` 返回 `dict`：

```python
rewards[response.id] = reward
```

这表示 reward 可以精确绑定到某次模型输出，而不是只能绑到整个 episode。

## 7. `RolloutWorkflow` 路径和 Agent Harness 路径

先看底层抽象：

```python
class RolloutWorkflow(ABC):
    async def arun_episode(
        self,
        engine: InferenceEngine,
        data: dict[str, Any],
    ) -> dict[str, Any] | None | dict[str, InteractionWithTokenLogpReward]:
        ...
```

`arun_episode()` 可以返回三类结果：

| 返回值 | 含义 |
|---|---|
| `None` | 这条 trajectory 被拒绝，不进入训练 |
| `dict[str, torch.Tensor]` | 用户已经直接构造好 tensor trajectory |
| `dict[str, InteractionWithTokenLogpReward]` | AReaL 后续会把 interaction 转为 tensor |

agent harness 不是直接实现这个接口。AReaL 会把它包成 `OpenAIProxyWorkflow`，再由 `OpenAIProxyWorkflow.arun_episode()` 返回 `dict[str, InteractionWithTokenLogpReward]`。

可以这样理解：

```text
用户写的 agent.run()
  只负责执行 episode 业务逻辑和 reward

AReaL 包装后的 OpenAIProxyWorkflow.arun_episode()
  负责 session、proxy、interaction export、trajectory 返回
```

## 8. PPOTrainer 如何判断是否需要 proxy

`PPOTrainer.train()` 会先判断传入的 workflow 是不是 `RolloutWorkflow`。

如果是 `RolloutWorkflow`，说明用户已经直接对接 AReaL inference engine，不需要 OpenAI proxy。

如果不是 `RolloutWorkflow`，例如 GSM8K 传入的是：

```text
areal.workflow.openai.math_agent.MathAgent
```

那么 `PPOTrainer` 会认为这是 agent-like workflow，需要启动 proxy workers：

```text
PPOTrainer.train()
  -> _requires_proxy_workflow(workflow)
  -> _ensure_proxy_started()
  -> rollout.start_proxy()
```

如果 `rollout.agent.mode == online`，还会启动 proxy gateway，用于外部在线 agent session。

这一步的设计意义是：**agent harness 路径需要一个 OpenAI-compatible 服务入口，让用户代码的 SDK 调用可以被 AReaL 接住。**

## 9. RemoteInfEngine 如何包装 agent

rollout engine 在真正执行任务前，会解析 workflow。

`RemoteInfEngine._resolve_workflow()` 处理几种情况：

| 输入 workflow | 处理方式 |
|---|---|
| `RolloutWorkflow` instance | 直接使用 |
| `RolloutWorkflow` class | 用 `workflow_kwargs` 实例化 |
| import path 指向 `RolloutWorkflow` | import 后实例化或使用 |
| import path 指向普通 agent class | 实例化 agent，再包成 `OpenAIProxyWorkflow` |
| 普通 agent instance | 直接包成 `OpenAIProxyWorkflow` |
| `None` | online mode，由外部 session 驱动 |

包装逻辑大致是：

```text
agent_cfg = rollout.agent

OpenAIProxyWorkflow(
  mode=agent_cfg.mode,
  agent=agent,
  proxy_addr=proxy_addr,
  admin_api_key=agent_cfg.admin_api_key,
  discount=agent_cfg.turn_discount,
  export_style=agent_cfg.export_style,
)
```

所以 `rollout.agent` 配置不是业务逻辑配置，而是 agent 如何被 AReaL 运行和导出的系统配置。

## 10. `rollout.agent` 配置如何影响流程

GSM8K GRPO 配置：

```yaml
rollout:
  backend: "sglang:d4p1t1"
  max_concurrent_rollouts: 256
  max_head_offpolicyness: 2
  agent:
    mode: inline
    export_style: individual
    turn_discount: 1.0
```

关键字段：

| 字段 | 作用 |
|---|---|
| `mode: inline` | agent 在 rollout worker 进程内执行，AReaL 直接注入 `base_url/api_key/http_client` |
| `mode: subproc` | agent 在子进程池中执行，通过环境变量拿到 proxy 地址和 API key |
| `mode: online` | 外部用户 session 通过 proxy gateway 进入，训练等待完成 session |
| `export_style: individual` | 每次 completion / response 独立导出为一个 interaction |
| `export_style: concat` | 按 parent-child conversation tree 导出叶子节点 |
| `turn_discount` | 多轮 interaction reward 反向传播的折扣因子 |

当前 proxy worker 路径还有两个实现边界：它只支持 single-controller 模式；`RayScheduler` 路径下源码会直接报 `NotImplementedError`。所以如果 agent harness 需要 OpenAI proxy，优先用 local / Slurm single-controller 路径理解和调试。

对于初学者，先抓住 `inline + individual + turn_discount=1.0` 就够了。

这表示：

```text
agent 在 rollout worker 内执行
每次模型调用都作为独立训练 interaction 导出
多轮 reward 不做额外衰减
```

## 11. OpenAIProxyWorkflow 的一次 episode

`OpenAIProxyWorkflow.arun_episode()` 是 agent harness 进入 AReaL 训练数据流的核心。

普通 `inline / subproc` 模式大致分为五步：

```text
1. grant capacity
2. start proxy session
3. run user agent with session api_key
4. bind reward to interaction
5. end session and export interactions
```

对应的 sequence：

```mermaid
sequenceDiagram
    autonumber
    participant WE as "WorkflowExecutor"
    participant W as "OpenAIProxyWorkflow"
    participant PC as "OpenAIProxyClient"
    participant AG as "Agent Harness"
    participant PX as "OpenAI Proxy"
    participant IE as "SGLang/vLLM Backend"

    WE->>W: arun_episode(engine, data)
    W->>PX: grant_capacity()
    W->>PC: start_session(task_id)
    PC-->>W: session_id + session_api_key
    W->>AG: run(data, base_url, api_key, http_client)
    AG->>PX: chat.completions.create(...)
    PX->>IE: generate / score
    IE-->>PX: tokens + logprobs + versions
    PX-->>AG: OpenAI-compatible response
    AG-->>W: reward or reward map
    W->>PC: set_last_reward(reward) or set_reward(id, reward)
    PC->>PX: set reward in session cache
    W->>PC: end_session()
    PC->>PX: mark session finished
    W->>PC: export_interactions(discount, style)
    PC->>PX: export session interactions
    PX-->>PC: serialized interactions
    PC-->>W: InteractionWithTokenLogpReward dict
    W-->>WE: interactions
```

注意这里有两个不同的“返回”：

| 返回方向 | 返回什么 |
|---|---|
| proxy 返回给 agent | OpenAI-compatible completion / response |
| workflow 返回给 AReaL | `InteractionWithTokenLogpReward` 字典 |

用户看到的是普通 completion；训练系统拿到的是带 token、logprob、reward 的 interaction。

## 12. Session 为什么重要

OpenAI proxy 需要区分许多并发 rollout episode。AReaL 用 session 隔离它们。

`OpenAIProxyClient` 负责：

| 方法 | 作用 |
|---|---|
| `__aenter__()` | 调用 start session，拿到 `session_id` 和 session-scoped API key |
| `set_reward(id, reward)` | 给指定 completion / response 设置 reward |
| `set_last_reward(reward)` | 给最近一次 interaction 设置 reward |
| `__aexit__()` | 调用 end session，标记本次 agent episode 结束 |
| `export_interactions(discount, style)` | 从 proxy server 导出本 session 的 interactions |

session-scoped API key 的作用是：agent 的 OpenAI SDK 请求可以被 proxy server 归属到正确 session。

```text
同一个 proxy server
  session A api_key -> episode A 的 InteractionCache
  session B api_key -> episode B 的 InteractionCache
```

没有 session 隔离，多并发 rollout 时，不同题目的 completion 和 reward 就可能混在一起。

## 13. InteractionCache 记录什么

`InteractionCache` 是一个有序字典：

```text
interaction_id -> InteractionWithTokenLogpReward
```

它记录每次 completion / response 的输入、输出、模型响应和 reward，并负责几件关键事情：

| 能力 | 作用 |
|---|---|
| insertion order | 保留多轮模型调用顺序 |
| `set_reward()` | 给指定 interaction 绑定 reward |
| `set_last_reward()` | 给最近 interaction 绑定 reward |
| `apply_reward_discount()` | 从后往前传播多轮 reward |
| parent-child matching | 根据 message prefix 找父子 interaction |
| `export_interactions()` | 按 `individual` 或 `concat` 风格导出 |

parent-child 关系主要用于多轮 conversation。

例如：

```text
interaction 1:
  messages = [user question]
  output = [assistant answer 1]

interaction 2:
  messages = [user question, assistant answer 1, user correction]
  output = [assistant answer 2]
```

如果第二次请求的 messages 以前一次的 `messages + output` 为前缀，AReaL 就可以把 interaction 1 识别为 interaction 2 的 parent。

## 14. `individual` 与 `concat` 导出风格

`InteractionCache.export_interactions(style=...)` 支持两种主要风格。

### 14.1 `individual`

`individual` 会导出所有完整 interaction：

```text
interaction 1 -> training item
interaction 2 -> training item
interaction 3 -> training item
```

这适合：

| 场景 | 原因 |
|---|---|
| 单轮 RLVR | 每道题通常只有一次模型回答 |
| 多轮每步都可打分 | 每次模型输出都有自己的 reward |
| 想保持 interaction 粒度 | actor 可以逐条消费模型调用 |

GSM8K GRPO 默认使用：

```yaml
export_style: individual
```

### 14.2 `concat`

`concat` 会构造 conversation tree，只导出叶子节点：

```text
root interaction
  -> child interaction
    -> leaf interaction
```

最终训练时只用 leaf，但 `to_tensor_dict()` 可能通过 parent 链把上下文拼接起来。

这适合希望把多轮对话看成一条长 trajectory 的场景。

需要注意：源码里要求 `chat_template_type == "concat"` 才允许 `concat` style，因为不同 tokenizer 的 chat template 可能插入或删除特殊 token，导致 parent-child token 对齐不可靠。

## 15. Reward 如何绑定到 Interaction

reward 绑定发生在 agent 执行完成之后。

如果 agent 返回 `float`：

```text
OpenAIProxyWorkflow
  -> proxy_client.set_last_reward(reward)
  -> InteractionCache.set_last_reward(reward)
```

如果 agent 返回 `dict[str, float]`：

```text
OpenAIProxyWorkflow
  -> for completion_id, reward in rewards.items()
       proxy_client.set_reward(completion_id, reward)
  -> InteractionCache.set_reward(completion_id, reward)
```

这解释了为什么多轮 agent 里最好保存 response id：

```python
response = await client.chat.completions.create(...)
rewards[response.id] = reward
```

这样 reward 可以准确挂到那一次模型输出上。

## 16. InteractionWithTokenLogpReward 的数据模型

`InteractionWithTokenLogpReward` 是 AReaL 把 OpenAI response 和 RL 训练信号接起来的核心结构。

关键字段：

| 字段 | 含义 |
|---|---|
| `model_response` | AReaL 内部模型响应，包含 input/output tokens、logprobs、versions |
| `reward` | 用户业务逻辑返回并绑定到该 interaction 的 reward |
| `parent` | 多轮 conversation 中的父 interaction |
| `messages` | chat completion 的输入 messages |
| `output_message_list` | completion / response 产生的 assistant/tool 输出消息 |
| `completion` | OpenAI chat completion 对象 |
| `response` | OpenAI responses API 对象 |
| `_cache` | 已经张量化或反序列化后的 tensor dict 缓存 |

它的定位不是“用户可见的 response”，而是训练系统内部的桥：

```text
OpenAI completion
  + model token/logprob/version
  + reward
  + parent relationship
  -> InteractionWithTokenLogpReward
```

## 17. Interaction 如何变成 Tensor

`InteractionWithTokenLogpReward.to_tensor_dict()` 会把一次 interaction 转成 actor engine 可消费的训练字段：

| 字段 | 来源 | 含义 |
|---|---|---|
| `input_ids` | `input_tokens + output_tokens` | prompt 与 response 拼接后的 token 序列 |
| `loss_mask` | prompt 为 0，response 为 1 | 只在模型输出 token 上训练 |
| `logprobs` | prompt 占位 0，response 使用 `output_logprobs` | rollout 时行为策略对输出 token 的 logprob |
| `versions` | prompt 为 -1，response 使用 `output_versions` | token 来自哪个 actor 权重版本 |
| `attention_mask` | 全 1 | 有效 token mask |
| `rewards` | interaction reward | 该 interaction 的标量 reward |

普通单轮情况下：

```text
seq = input_tokens + output_tokens
logprobs = [0.0] * input_len + output_logprobs
loss_mask = [0] * input_len + [1] * output_len
versions = [-1] * input_len + output_versions
```

这里 prompt 的 `logprobs = 0.0` 只是占位值，真正是否参与训练由 `loss_mask = 0` 控制。

## 18. 多轮 concat 下的 parent 链

如果 `chat_template_type == "concat"` 且 interaction 有 parent，`to_tensor_dict()` 会先取 parent 的 tensor dict，再拼接当前 response 的 token 信号。

概念上是：

```text
parent logprobs / loss_mask / versions
  + child 新增 prompt 部分占位
  + child output logprobs / loss_mask / versions
```

这样多轮对话可以形成一条更长的训练序列。

但是这也要求用户在多轮 messages 中正确追加前一次 assistant message。源码里如果发现 parent messages 是 prefix，但 `parent.messages + parent.output` 不是严格 prefix，会记录 warning，并提示要把 completion 的 message dump 追加回 messages。

对初学者而言，可以先使用 `individual`，等理解 interaction 和 token 对齐后，再研究 `concat`。

## 19. WorkflowExecutor 如何消费返回值

`WorkflowExecutor` 是 rollout worker 内实际执行 workflow episode 的组件。

它调用：

```text
traj = await pending_task.workflow.arun_episode(
    inference_engine,
    pending_task.data,
)
```

然后处理三类结果：

| workflow 返回 | WorkflowExecutor 行为 |
|---|---|
| `None` | 标记为 rejected，不进入训练 |
| `dict[str, torch.Tensor]` | 检查格式，直接作为 trajectory |
| `dict[str, InteractionWithTokenLogpReward]` | 如果有 tensor data，则调 `to_tensor_dict()` 并 `concat_padded_tensors()`；如果是外部 API 的 string-only interaction，则退化为 `concat_string_interactions()` |

对于 agent proxy 路径，常见流程是：

```text
OpenAIProxyWorkflow 返回 interactions
WorkflowExecutor 检查每个 value 是 InteractionWithTokenLogpReward
如果都有 tensor data:
  [v.to_tensor_dict() for v in traj.values()]
  -> concat_padded_tensors(...)
  -> rollout_batch
如果没有 tensor data:
  concat_string_interactions(traj)
  -> request/response/reward 字符串轨迹
```

因此 `InteractionWithTokenLogpReward` 不是 actor 最终直接消费的格式，它会在 workflow executor 这里被批量拼接成 padded tensor batch。

## 20. 全链路数据流

```mermaid
flowchart TD
    Data["dataset item"] --> Agent["agent.run(data, **extra_kwargs)"]
    Agent --> SDK["AsyncOpenAI chat.completions.create"]
    SDK --> Proxy["AReaL OpenAI proxy session"]
    Proxy --> Backend["SGLang / vLLM rollout backend"]
    Backend --> MR["ModelResponse: tokens, logprobs, versions"]
    Proxy --> Cache["InteractionCache"]
    MR --> Cache
    Agent --> Reward["float reward or id->reward dict"]
    Reward --> Bind["set_last_reward or set_reward"]
    Bind --> Cache
    Cache --> Export["export_interactions(style, discount)"]
    Export --> IWR["InteractionWithTokenLogpReward"]
    IWR --> Tensor["to_tensor_dict"]
    Tensor --> Batch["concat_padded_tensors"]
    Batch --> Actor["actor compute_logp / advantages / update"]
```

这张图里，agent 只直接参与两件事：

```text
发起模型调用
返回 reward
```

其他训练字段都由 AReaL 在 proxy、interaction 和 workflow executor 层补齐。

## 21. End-to-end Sequence

把 agent 接入放回一次训练 step：

```mermaid
sequenceDiagram
    autonumber
    participant T as "PPOTrainer"
    participant A as "Actor TrainController"
    participant R as "RolloutController"
    participant E as "WorkflowExecutor"
    participant W as "OpenAIProxyWorkflow"
    participant PC as "OpenAIProxyClient"
    participant AG as "Agent Harness"
    participant P as "OpenAI Proxy"
    participant B as "SGLang/vLLM"
    participant AC as "Actor Engine"

    T->>A: prepare_batch(dataloader, workflow)
    A->>R: delegate rollout prepare_batch
    R->>E: submit rollout task
    E->>W: arun_episode(engine, data)
    W->>AG: run(data, base_url, api_key)
    AG->>P: chat.completions.create(...)
    P->>B: generate
    B-->>P: output tokens + logprobs + versions
    P-->>AG: completion
    AG-->>W: reward
    W->>PC: set reward
    PC->>P: set reward in session cache
    W->>PC: end session and export
    PC->>P: export interactions
    P-->>PC: interactions
    PC-->>W: interactions
    W-->>E: InteractionWithTokenLogpReward dict
    E->>E: to_tensor_dict + concat_padded_tensors
    E-->>R: rollout trajectory
    R-->>A: rollout_batch
    A-->>T: rollout_batch
    T->>A: compute_logp / compute_advantages / ppo_update
    A->>AC: forward / backward / optimizer step
```

## 22. 用户代码和 AReaL 的职责边界

| 事情 | 用户 agent | AReaL |
|---|---|---|
| 读取任务字段 | 负责 | 提供 dataset item |
| 调用模型 | 负责调用 SDK | 提供 proxy `base_url` 和后端服务 |
| 调用工具或环境 | 负责 | 不限制实现方式 |
| 计算 reward | 负责 | 接收并绑定到 interaction |
| 记录 token | 不负责 | proxy / backend 负责 |
| 记录 logprob | 不负责 | inference backend 返回，interaction 保存 |
| 构造 loss mask | 不负责 | `to_tensor_dict()` 负责 |
| 记录版本号 | 不负责 | rollout backend / model response 负责 |
| 拼 padded batch | 不负责 | `WorkflowExecutor` 负责 |
| actor 更新 | 不负责 | actor engine 负责 |

这个边界很重要：AReaL 不是让用户写一个“会训练的 agent”，而是让用户写一个“会完成任务并返回 reward 的 agent”，训练系统自动围绕它采集轨迹。

## 23. 常见接入模式

### 23.1 单轮 RLVR

适合 GSM8K、数学题、代码题、规则验证任务。

```text
输入题目
模型生成一次答案
reward function 验证答案
返回 float reward
```

推荐配置：

```yaml
rollout:
  agent:
    mode: inline
    export_style: individual
    turn_discount: 1.0
```

### 23.2 多轮自我修正

适合需要多次尝试的任务。

```text
模型回答
reward 不通过
追加反馈消息
模型再次回答
直到成功或达到 max_turns
```

agent 可以返回：

```text
{response_id_1: reward_1, response_id_2: reward_2, ...}
```

这样每一轮模型输出都有独立 reward。

### 23.3 工具调用 agent

适合 calculator、browser、代码执行器、环境交互任务。

用户 agent 可以用任意 agent SDK 或工具框架，只要最终的模型调用走 AReaL 注入的 OpenAI-compatible client。

`MathToolAgent` 就是这种形态：它使用 OpenAI Agents SDK 和 function tools，但 model provider 底层仍然使用 AReaL 注入的 OpenAI client。

## 24. 容易混淆的几个对象

| 名称 | 是什么 | 不是 |
|---|---|---|
| agent harness | 用户业务逻辑，通常实现 `run()` | 不是训练引擎 |
| `RolloutWorkflow` | AReaL 标准 rollout episode 接口 | 不是必须由用户继承 |
| `OpenAIProxyWorkflow` | 把 agent harness 包装成 `RolloutWorkflow` | 不是用户主要编写对象 |
| OpenAI proxy | OpenAI-compatible HTTP 服务 | 不是普通外部 OpenAI API |
| `InteractionCache` | session 内 completion/response 记录 | 不是最终训练 batch |
| `InteractionWithTokenLogpReward` | interaction + token/logprob/reward 的中间结构 | 不是 PPO loss |
| `WorkflowExecutor` | 并发执行 episode 并转换 trajectory | 不是 actor update |

## 25. 设计取舍

### 25.1 为什么不要求用户继承 `AgentWorkflow`

源码里 `AgentWorkflow` 已经 deprecated。AReaL 现在接受任何有兼容 `async run(data, **extra_kwargs)` 的对象。

这样可以降低接入成本：

```text
普通 Python class
普通 OpenAI SDK
普通 reward function
```

框架通过 runtime 判断 workflow 是否是 `RolloutWorkflow`，不是的话就按 agent-like workflow 处理。

### 25.2 为什么要用 OpenAI-compatible proxy

OpenAI SDK 已经是很多 agent 框架的事实接口。AReaL 选择兼容这个接口，可以让用户少改代码。

proxy 的作用不是简单转发，而是训练语义增强：

```text
普通 completion request
  -> generate
  -> capture tokens/logprobs/versions
  -> cache interaction
  -> return OpenAI-compatible response
```

这让 agent 看起来在正常调用模型，但训练系统已经拿到了必要信号。

### 25.3 为什么 reward 在 agent 结束后绑定

很多任务的 reward 只有在完整 episode 后才能知道。

例如：

```text
多轮尝试后最后成功
工具调用后环境状态改变
代码执行后单元测试通过
```

所以 AReaL 不要求模型调用当场带 reward，而是在 agent 返回后，用 `set_last_reward()` 或 `set_reward(id, reward)` 绑定到 interaction。

### 25.4 为什么 interaction 不是直接 tensor

interaction 既要保留训练信号，也要保留 OpenAI API 层的信息：

```text
messages / output messages / completion id / parent relation
```

如果太早转成 tensor，多轮 parent-child、reward 绑定、debug 和 export style 都会变得困难。

所以 AReaL 先保留 interaction，再在 workflow executor 中统一张量化。

## 26. 源码阅读建议

建议按 agent 接入链路读源码：

1. `external/areal/examples/math/gsm8k_rl.py`
2. `external/areal/areal/workflow/openai/math_agent.py`
3. `external/areal/areal/trainer/rl_trainer.py` 的 `_requires_proxy_workflow()` 和 `_ensure_proxy_started()`
4. `external/areal/areal/infra/remote_inf_engine.py` 的 `_resolve_workflow()`
5. `external/areal/areal/experimental/openai/proxy/workflow.py`
6. `external/areal/areal/experimental/openai/cache.py`
7. `external/areal/areal/experimental/openai/types.py`
8. `external/areal/areal/infra/workflow_executor.py` 中 interaction 转 tensor 的逻辑

## 27. 和系列文档的关系

| 文档 | 关注点 |
|---|---|
| `architecture-overview.md` | Agentic RL 框架整体如何分层 |
| `agent-workflow-and-interaction.md` | 用户 agent 如何接入，并如何被采集成 trajectory |
| `trajectory-data-model.md` | interaction 导出后，训练 batch 字段如何演化 |
| `reward-and-advantage.md` | reward 如何变成 token-level advantages |
| `ppo-trainer.md` | 训练闭环由谁编排，rollout/update/sync 如何串起来 |
| `rollout-engine.md` | agent episode 如何被异步生产和送入推理后端 |
| `actor-engine.md` | reward/advantage 如何真正更新策略模型 |
| `scheduler.md` | worker、engine、资源和远程调用如何被管理 |
| `logprobs-rl-training.md` | PPO/GRPO 为什么离不开 logprob 信号 |

把这篇放进全局链路里：

```text
dataset item
  -> agent harness
  -> OpenAI-compatible proxy
  -> InteractionCache
  -> InteractionWithTokenLogpReward
  -> tensor trajectory
  -> PPOTrainer / actor engine
```

如果说 `rollout-engine.md` 讲的是“轨迹生产系统”，那这篇讲的就是“用户业务代码如何进入轨迹生产系统，并被转换成 RL 可训练信号”。
