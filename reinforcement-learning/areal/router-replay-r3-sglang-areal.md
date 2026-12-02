# SGLang + AReaL 训练吞吐低与 Router Replay / R3 配置问题详解

> 适用背景：你正在使用 **SGLang** 作为 rollout / inference backend，使用 **AReaL** 做异步 RL 训练；训练过程中发现推理速度慢、吞吐不高，算法同学判断可能和 **router replay / R3** 配置有关。本文从工程视角循序渐进解释：R3 是什么、为什么需要它、为什么它可能拖慢端到端吞吐，以及应该如何定位和优化。

---

## 目录

1. 问题背景：为什么 RL 训练里“推理慢”不一定只是 decode 慢
2. 先澄清：这里的 router 不是网络路由器
3. MoE 模型里的 router 是什么
4. SGLang 和 AReaL 在 RL 训练链路中的角色
5. 为什么 MoE RL 会出现 routing mismatch
6. Router Replay / R3 是什么
7. R2、R3、record / replay 的关系
8. R3 为什么可能导致吞吐下降
9. 慢点到底可能出现在什么地方
10. 如何判断是不是 R3 配置导致
11. 建议观察的指标与排查表
12. 可以如何优化
13. 和算法 / Infra 同学对齐时可以问的问题
14. 工程视角总结
15. 参考资料与论文引用

---

## 1. 问题背景：为什么 RL 训练里“推理慢”不一定只是 decode 慢

在大模型 RL 训练里，大家经常会把系统表现简化成一句话：

```text
推理速度慢，吞吐不高。
```

但在 **SGLang + AReaL** 这种系统里，吞吐通常不是单一推理服务决定的，而是一个端到端 pipeline 决定的：

```text
Dataset / Prompt
    |
    v
Rollout / Generation
    |
    v
Reward / Verifier
    |
    v
Logprob Recompute
    |
    v
PPO / GRPO / RL Update
    |
    v
Weight Sync / New Policy
    |
    v
Next Rollout
```

所以“推理慢”可能有几种不同含义：

1. **SGLang decode 本身慢**：tokens/s 低，prefill / decode kernel 利用率低。
2. **rollout worker 被反压**：SGLang 本身能生成，但 AReaL 下游消费慢，导致上游队列满。
3. **数据传输慢**：每条 trajectory 附带的数据太大，导致 CPU、Ray/object store、网络、IPC 成为瓶颈。
4. **training side 慢**：compute logprob、actor update、expert replay、weight sync 慢，进而让 rollout 停顿。
5. **配置牺牲吞吐换稳定性**：例如 MoE 模型开启 router replay / R3，训练更稳定，但端到端开销增大。

因此，遇到这类问题时，不能只看 SGLang 的原始 tokens/s，还要拆分整个训练 step 的耗时。

---

## 2. 先澄清：这里的 router 不是网络路由器

你听到的 **router replay / R3** 里的 router，通常不是：

```text
HTTP router
RPC router
负载均衡 router
Kubernetes Service router
网络包转发 router
```

而是 **MoE 模型中的 expert router**。

如果你们训练的是 Dense 模型，那么通常不存在 MoE router replay 这个问题。R3 主要是为 **MoE 模型的 RL 训练稳定性** 服务的。

典型相关模型包括：

```text
DeepSeek-MoE / DeepSeek-V3 / DeepSeek-R1 系列
Qwen-MoE / Qwen3-MoE 系列
Mixtral / Mixtral-like MoE
GLM-MoE 或内部 MoE 模型
其他自研 MoE 大模型
```

如果你们训练的是普通 Dense Qwen / LLaMA / GLM dense 模型，但配置里打开了 router replay，就需要优先确认是不是配置误开。

---

## 3. MoE 模型里的 router 是什么

### 3.1 Dense 模型的 FFN 路径

普通 Dense Transformer 中，每个 token 在 FFN 层通常都会走同一套参数：

```text
token
  |
  v
Attention
  |
  v
FFN dense layer
  |
  v
output
```

所有 token 都经过同一个 FFN 模块。

### 3.2 MoE 模型的 expert 路径

MoE，Mixture of Experts，会把 FFN 替换成多个 expert，并用 router 决定每个 token 走哪些 expert：

```text
                   +---------- expert 0
                   |
                   +---------- expert 1
token -> router ---+---------- expert 2
                   |
                   +---------- expert 3
                   |
                   +---------- ...
```

通常是 top-k routing，例如 top-2：

```text
token_1 -> expert 3,  expert 17
token_2 -> expert 9,  expert 22
token_3 -> expert 3,  expert 41
```

MoE 的好处是：

```text
模型总参数量很大
但每个 token 实际只激活一部分 expert
因此可以提升模型容量，同时控制每 token 计算量
```

MoE 的代价是：

```text
每个 token 的计算路径是动态的
routing 行为会影响 logprob、梯度、负载均衡、通信模式
训练系统复杂度明显高于 Dense 模型
```

---

## 4. SGLang 和 AReaL 在 RL 训练链路中的角色

### 4.1 SGLang 的角色

在这类训练系统里，SGLang 通常作为 **高吞吐推理 / rollout engine**：

```text
输入 prompt
  -> SGLang prefill
  -> SGLang decode
  -> 生成 response tokens
  -> 返回 token / logprob / metadata
```

如果是 Agentic RL / Code RL / Reasoning RL，还可能包含：

```text
长上下文
长输出
多轮交互
工具调用
环境 observation
verifier / reward
```

### 4.2 AReaL 的角色

AReaL 是一个面向大语言模型推理任务的异步 RL 系统。它的核心思想是把 **rollout generation** 和 **training update** 解耦：

```text
Rollout workers 持续生成样本
Training workers 收集到 batch 后持续更新模型
二者不必严格同步等待
```

直观对比：

```text
同步 RL：
  generate batch -> wait all finish -> train -> sync -> next batch

异步 RL：
  rollout 持续生产
  training 持续消费
  中间通过 queue / replay buffer / scheduler 解耦
```

AReaL 论文强调，很多同步 LLM RL 系统会因为生成阶段等待最长输出、训练和生成互相等待而导致 GPU 利用率低；AReaL 通过完全异步化提高 GPU 利用率和训练效率。

### 4.3 两者组合后的链路

可以把 SGLang + AReaL 简化成：

```text
                    +----------------+
                    |    Dataset     |
                    +----------------+
                            |
                            v
                    +----------------+
                    | AReaL Rollout  |
                    |    Worker      |
                    +----------------+
                            |
                            v
                    +----------------+
                    |    SGLang      |
                    | Inference/Roll |
                    +----------------+
                            |
                            v
                    +----------------+
                    | Trajectory /   |
                    | Replay Buffer  |
                    +----------------+
                            |
                            v
                    +----------------+
                    | AReaL Training |
                    |    Worker      |
                    +----------------+
                            |
                            v
                    +----------------+
                    | Policy Update  |
                    +----------------+
```

开启 R3 后，中间的 trajectory 不再只是 tokens / logprobs / rewards，还会附带 routing 信息。

---

## 5. 为什么 MoE RL 会出现 routing mismatch

### 5.1 RL 训练中的 old policy / new policy

以 PPO / GRPO 一类 RL 方法为例，训练中通常会涉及：

```text
old_logprob：rollout 阶段行为策略生成 token 时的概率
new_logprob：训练阶段当前策略重新计算这些 token 的概率
ratio = exp(new_logprob - old_logprob)
```

这个 ratio 对训练非常关键。

理想情况下，`old_logprob` 和 `new_logprob` 的差异应该主要来自：

```text
模型参数更新
策略变化
数值精度或并行差异
```

### 5.2 MoE 多了一个差异来源：expert routing

MoE 模型里，同一个 token 的 forward 路径可能不一致：

```text
rollout 阶段：
  token_i -> expert 3, expert 17

training recompute 阶段：
  token_i -> expert 9, expert 17
```

此时 `old_logprob` 和 `new_logprob` 的差异就不只是策略更新导致的，还混入了：

```text
这个 token 实际走了不同 expert
```

这会导致几个问题：

1. **logprob 对不上**
2. **importance ratio 异常**
3. **KL 波动变大**
4. **reward 曲线不稳定**
5. **训练 loss 抖动**
6. **严重时训练 collapse**

### 5.3 为什么 rollout 和 training 会 routing 不一致

原因可能包括：

```text
1. rollout engine 和 training engine 不同
   例如 rollout 用 SGLang，training 用 Megatron / FSDP / 自研训练栈

2. 并行策略不同
   inference 侧和 training 侧 TP / EP / PP / DP 设置不同

3. kernel 或实现不同
   router top-k、capacity、load balancing、DeepEP 等实现细节可能不同

4. 权重版本不同
   异步 RL 中 rollout 使用的 policy 可能比 training 当前 policy 滞后

5. 非确定性
   即使输入一样，某些 routing 实现也可能在重复 forward 中产生不同 expert selection

6. 数值精度差异
   bf16 / fp16 / fp8 / quantization / fused kernel 都可能影响边界 token 的 top-k expert 选择
```

R3 论文关注的核心问题就是：**MoE 的 routing inconsistency 会放大训练和推理之间的 policy mismatch，从而影响 RL 稳定性。**

---

## 6. Router Replay / R3 是什么

### 6.1 一句话解释

**R3 = Rollout Routing Replay。**

一句话理解：

> rollout 生成时，把每个 token 在 MoE 层选择了哪些 expert 记录下来；训练侧 recompute / update 时，不再让 router 自由重新选择，而是 replay rollout 阶段的 routing 决策。

### 6.2 不开 R3 的流程

```text
Rollout / SGLang:
  token -> router -> expert ids A -> output -> old_logprob

Training / Recompute:
  token -> router -> expert ids B -> output -> new_logprob

问题：
  expert ids A 可能不等于 expert ids B
```

### 6.3 开启 R3 的流程

```text
Rollout / SGLang:
  token -> router -> expert ids A -> output -> old_logprob
  save expert ids A / routing distribution

Training / Recompute:
  token -> replay expert ids A -> output -> new_logprob

Training / Update:
  token -> replay expert ids A -> backward / update
```

这样做的目标是：

```text
让 rollout 阶段和 training 阶段走同样的 expert 路径
降低 training-inference routing discrepancy
降低 policy KL divergence 的异常波动
提升 MoE RL 稳定性
```

### 6.4 R3 的本质

R3 本质上是一种 **行为路径对齐机制**：

```text
不是只对齐 token
不是只对齐 old_logprob
而是连 token 在 MoE 中走过的 expert path 也一起对齐
```

这对 MoE RL 很重要，因为对于 MoE 来说：

```text
同一个 token + 同一份权重
如果 expert path 不同
最终 logits / logprob 也可能不同
```

---

## 7. R2、R3、record / replay 的关系

不同框架里命名可能不同。以 verl 公开配置为例，`router_replay.mode` 支持：

```yaml
router_replay:
  mode: disabled  # disabled / R2 / R3
  record_file: null
  replay_file: null
```

可以这样理解：

```text
disabled：
  不记录、不 replay routing。

record：
  记录 routing decisions，常用于 debug 或离线分析。

replay：
  从已记录文件或 buffer 中加载 routing decisions，并在训练中 replay。

R2 / R3：
  不同 routing replay 策略，具体语义以框架实现为准。
```

R3 的关键区别是：

```text
记录来源更靠近 rollout / inference engine
目标是对齐 rollout 阶段和 training 阶段的 routing 行为
```

也就是说，它解决的是：

```text
SGLang rollout 看到的 routing
和 training engine recompute/update 看到的 routing
不一致的问题
```

---

## 8. R3 为什么可能导致吞吐下降

### 8.1 先说结论

R3 是为了稳定性设计的，但在实际工程系统中，它可能让端到端吞吐下降。

主要原因是：

```text
原来一条 rollout 样本只需要携带 tokens / masks / logprobs / rewards
开启 R3 后，还要携带每个 token 在每个 MoE layer 的 routing 信息
```

这会显著放大数据量。

### 8.2 原来 trajectory 里有什么

不开 R3 时，一条训练样本通常包含：

```text
prompt_tokens
response_tokens
attention_mask
position_ids
old_logprobs
reward / advantage
loss_mask
metadata
```

如果是 agentic / code / terminal 任务，还可能包含：

```text
observation
action
工具调用结果
verifier result
sandbox trace
```

### 8.3 开启 R3 后额外有什么

开启 R3 后，还可能包含：

```text
routing expert ids
routing weights
routing distribution
MoE layer index
token-level routing metadata
```

其形状可能近似为：

```text
routing_info shape ≈ [batch, seq_len, num_moe_layers, top_k]
```

具体字段取决于实现：

```text
有的实现只保存 expert id
有的实现保存 expert id + gate weight
有的实现保存更完整的 routing distribution
有的实现为了 debug 保存额外中间信息
```

### 8.4 数据量估算

假设：

```text
batch_size = 16
rollout_n = 8
seq_len = 8192
num_moe_layers = 64
top_k = 2
```

routing entry 数量约为：

```text
16 * 8 * 8192 * 64 * 2 = 134,217,728 entries
```

如果每个 expert id 使用：

```text
uint8  -> 约 128 MB 级别
uint16 -> 约 256 MB 级别
int32  -> 约 512 MB 级别
```

这还没有算：

```text
routing weights
padding / alignment
tensor metadata
Python object overhead
Ray object store overhead
GPU -> CPU 拷贝
CPU -> GPU 拷贝
跨节点网络传输
序列化 / 反序列化
```

所以实际开销可能远大于裸 tensor 大小。

### 8.5 长推理任务会特别明显

对于 SWE / Terminal / Code / Agentic RL 任务，输出通常比较长：

```text
max_response_length = 4096 / 8192 / 16384
rollout_n = 4 / 8 / 16
多轮 tool calling
长 trajectory
```

R3 的额外成本大致和下面这些变量线性相关：

```text
batch_size
rollout_n
seq_len
num_moe_layers
top_k
routing info dtype
是否保存 routing weights / logits
```

因此长链路任务里，R3 很容易把系统瓶颈从 GPU decode 转移到：

```text
数据传输
buffer 存储
logprob recompute
actor update
queue backlog
CPU / object store
```

---

## 9. 慢点到底可能出现在什么地方

开启 R3 后，端到端链路变成：

```text
Dataset
  |
  v
AReaL Rollout Worker
  |
  v
SGLang Inference Engine
  |
  | 生成 tokens
  | 记录 routed experts / routing info
  v
AReaL Queue / Replay Buffer
  |
  | 传输更大的 batch
  v
Training Worker
  |
  | recompute logprob with replayed routing
  | PPO/GRPO update with replayed routing
  v
Weight Sync
```

### 9.1 SGLang 侧变慢

可能原因：

```text
1. 需要返回 routed experts
2. 额外收集 router 输出
3. tokenizer manager / scheduler / detokenizer manager 之间多了数据处理
4. routing metadata 影响 batching / scheduling
5. DeepEP / expert parallel / overlap scheduler 兼容路径不够优化
```

SGLang 的 R3 roadmap 中明确提到：

```text
Enable return routed experts
Compatible with DeepEP
Remove unnecessary encode/decode between tokenizer manager / scheduler / detokenizer manager
Use compact format, e.g. uint8 / uint16 for experts
Enable overlap scheduler
```

这些 roadmap 项本身说明，R3 的工程优化点集中在：

```text
expert 信息返回
routing 数据格式
manager 间传输
scheduler 兼容
DeepEP / overlap 调度
```

### 9.2 AReaL 数据流变慢

AReaL 的异步优势来自 producer-consumer 解耦：

```text
rollout workers 生产样本
training workers 消费样本
```

但开启 R3 后，单条样本变大，可能导致：

```text
queue 堵塞
object store 压力变大
CPU 内存占用升高
序列化 / 反序列化变慢
跨节点网络传输变慢
GPU/CPU 拷贝变多
```

这时你看到的现象可能是：

```text
SGLang 理论 tokens/s 不差
但整体 samples/s 很低
rollout worker 经常等待
training worker 消费不过来
queue backlog 增长
```

### 9.3 training 侧 recompute logprob 变慢

训练侧不再只是普通 forward，而是：

```text
读取 routing info
应用 replayed routing
计算 new_logprob
保持和 rollout expert path 对齐
```

可能影响：

```text
sequence packing
dynamic batching
fused MoE kernel
expert parallel communication
overlap communication / computation
activation memory
```

### 9.4 actor update 变慢

如果 update 阶段也 replay routing，那么 backward 过程也可能受到影响：

```text
需要把每个 token 的 expert path 固定住
需要对指定 expert 做 forward/backward
expert load 可能不均衡
某些 kernel 不再走最优路径
```

### 9.5 异步 pipeline 被反压

最终表现可能是：

```text
training worker 慢
  -> queue 消费慢
  -> queue 满
  -> rollout worker 停
  -> SGLang 空转或等待
  -> 表面看起来像推理吞吐低
```

这类问题一定要用 stage timing 分解，否则容易误判为“推理引擎不行”。

---

## 10. 如何判断是不是 R3 配置导致

建议做几个 A/B 实验。

### 10.1 A/B 1：关闭 R3，其他配置不变

目标：确认 R3 是否是主要性能变量。

```text
router_replay.mode = disabled
```

观察：

```text
rollout tokens/s
samples/s
training step time
compute_log_prob time
actor_update time
queue wait time
GPU util
CPU memory
object store memory
network bandwidth
```

如果关闭后吞吐显著恢复，就可以基本确认 R3 是主要瓶颈之一。

注意：

```text
关闭 R3 只是性能定位实验
不能直接说明最终训练应该关 R3
因为 MoE RL 可能因此变得不稳定
```

### 10.2 A/B 2：缩短 max_response_length

R3 额外开销和 seq_len 强相关。

例如：

```text
8192 -> 4096 -> 2048
```

如果 response length 下降后吞吐大幅恢复，说明 routing tensor 体积是核心瓶颈。

### 10.3 A/B 3：降低 rollout_n

例如：

```text
rollout_n = 8 -> 4 -> 2
```

如果吞吐近似线性改善，说明每 prompt 多采样带来的 routing metadata 放大非常明显。

### 10.4 A/B 4：只记录 expert id，不记录 routing weights

如果你们实现允许配置：

```text
只保存 expert_id
不保存 routing weight / logits / full distribution
```

可以做对比。

如果只保存 expert_id 后吞吐明显改善，说明瓶颈在 routing metadata size。

### 10.5 A/B 5：检查 dtype

确认 routing expert id 使用的 dtype：

```text
uint8   适合 experts <= 256
uint16  适合 experts <= 65535
int32   更通用，但数据量更大
int64   通常不适合大规模传输
```

SGLang roadmap 里也提到尝试使用更紧凑格式，例如 experts <= 256 时用 uint8，其他场景用 uint16。

### 10.6 A/B 6：定位慢在 rollout 还是 training

拆分 stage timing：

```text
generation_time
reward_time
compute_log_prob_time
ref_log_prob_time
actor_update_time
data_transfer_time
weight_sync_time
queue_wait_time
```

如果：

```text
generation_time 低
compute_log_prob_time 高
```

说明瓶颈主要在 training recompute。

如果：

```text
generation_time 低
data_transfer_time / queue_wait 高
```

说明瓶颈主要在数据流 / buffer / object store。

如果：

```text
generation_time 本身高
```

才更像是 SGLang 侧返回 routed experts、调度或 kernel 路径导致慢。

---

## 11. 建议观察的指标与排查表

### 11.1 总体指标

| 指标 | 解释 | 关注点 |
|---|---|---|
| rollout tokens/s | rollout 生成 token 吞吐 | 是否是 SGLang decode 慢 |
| samples/s | 每秒完成样本数 | 对 RL 更直接 |
| training step time | 单个训练 step 耗时 | 是否 update 慢 |
| end-to-end throughput | 完整 RL pipeline 吞吐 | 最终指标 |
| GPU utilization | GPU 利用率 | rollout / training 哪边空转 |
| GPU memory | 显存使用 | R3 是否增加 activation / metadata 压力 |
| CPU memory | CPU 内存 | queue / object store 是否膨胀 |
| network bandwidth | 节点间通信 | routing metadata 是否跨节点传输过大 |

### 11.2 分阶段 timing

| 阶段 | 可能瓶颈 | R3 影响 |
|---|---|---|
| prefill | 长 prompt / KV cache | 通常间接影响 |
| decode | kernel / batching / scheduler | 返回 routing info 可能影响 |
| return metadata | routed experts 返回 | 直接影响 |
| reward / verifier | sandbox / external service | 与 R3 无关或弱相关 |
| data transfer | queue / Ray / IPC / network | 强相关 |
| compute_log_prob | replay routing forward | 强相关 |
| actor_update | replay routing backward | 强相关 |
| weight_sync | checkpoint / 参数同步 | 间接影响 |
| queue_wait | producer-consumer 不平衡 | 强相关 |

### 11.3 routing tensor size 表

建议实际打印：

```text
routing_info.shape
routing_info.dtype
routing_info.numel()
routing_info.nbytes
per_sample_routing_bytes
per_batch_routing_bytes
```

示例：

```python
numel = batch_size * seq_len * num_moe_layers * top_k
nbytes = numel * bytes_per_entry
```

如果保存 routing weights：

```python
expert_id_bytes = batch_size * seq_len * num_moe_layers * top_k * id_bytes
weight_bytes    = batch_size * seq_len * num_moe_layers * top_k * weight_bytes
```

然后再乘以：

```text
rollout_n
并行 worker 数
队列缓存深度
```

就能估算 replay buffer 压力。

---

## 12. 可以如何优化

### 12.1 先不要盲目关 R3

R3 的目标是稳定 MoE RL。直接关闭可能让吞吐变好，但训练可能：

```text
KL spike
loss 抖动
reward 上不去
PPO ratio 异常
训练 collapse
```

因此建议：

```text
先用 A/B 定位性能瓶颈
再决定是关、降级、压缩、局部启用，还是优化实现
```

### 12.2 优化 routing metadata 大小

优先级很高：

```text
1. expert id 用 uint8 / uint16，而不是 int32 / int64
2. 只保存必要 expert id，不保存 full logits
3. 如果算法允许，不保存 routing weight
4. 对 padding token 不保存 routing
5. 对 prompt 部分和 response 部分分开考虑
6. 压缩长序列中的 routing 信息
```

### 12.3 优化 sequence length 和 rollout_n

如果任务允许：

```text
max_response_length 降低
rollout_n 降低
batch_size 调整
prompt packing 策略调整
```

对于 SWE / Terminal / Agent 任务，长输出会非常放大 R3 成本，所以要特别关注：

```text
max_turns
max_response_length
max_tool_output_length
trajectory truncation
```

### 12.4 优化 AReaL producer-consumer 配比

AReaL 异步系统需要平衡：

```text
rollout workers
training workers
reward workers
queue depth
staleness bound
```

如果 R3 让 training side 变慢，就可能需要：

```text
增加 training 资源
减少 rollout 生产速度
调整 queue 深度
控制 off-policy staleness
调整 workload balance
```

### 12.5 优化数据传输路径

排查：

```text
routing info 是否 GPU -> CPU -> object store -> CPU -> GPU
是否跨节点传输
是否重复序列化
是否可以 zero-copy
是否可以放在 shared memory
是否可以和 tokens 分离传输
是否可以延迟加载 replay metadata
```

### 12.6 优化 SGLang 路径

结合 SGLang roadmap，重点关注：

```text
returned_routed_experts 是否开启
是否有不必要 encode/decode
是否使用 compact dtype
是否兼容 DeepEP
是否启用 overlap scheduler
是否影响 batching
是否影响 PD disaggregation
```

### 12.7 从算法侧考虑替代或改进

如果 R3 成本过高，可以和算法同学讨论：

```text
1. 是否必须全量 R3
2. 是否只对部分 MoE layer replay
3. 是否只对 response tokens replay
4. 是否只在不稳定阶段开启 R3
5. 是否使用更轻量的 R2 / record 策略
6. 是否使用后续改进方法，例如 PR2 类思路
```

PR2，Predictive Routing Replay，是 2026 年出现的后续工作，试图解决普通 routing replay 带来的 router staleness 问题。它说明 R3 不是终点，后面还有围绕 MoE RL routing consistency / staleness 的持续研究。

---

## 13. 和算法 / Infra 同学对齐时可以问的问题

你可以直接拿下面这组问题去开会。

### 13.1 模型侧

```text
1. 我们当前训练的是 MoE 模型还是 Dense 模型？
2. num_experts 是多少？top_k 是多少？
3. 有多少个 MoE layer？
4. expert parallel / tensor parallel / data parallel 配置是什么？
5. rollout engine 和 training engine 的 MoE 实现是否完全一致？
```

### 13.2 R3 配置侧

```text
1. 当前 router replay mode 是 disabled、R2、R3，还是自研模式？
2. R3 记录的是 expert id，还是 expert id + routing weight？
3. 是否记录 full routing distribution / logits？
4. routing info 的 dtype 是什么？
5. 是否对 prompt tokens 也记录 routing？
6. 是否对 padding tokens 也记录 routing？
7. replay 是在 recompute logprob 阶段启用，还是 actor update 阶段也启用？
```

### 13.3 系统链路侧

```text
1. routing info 是怎么从 SGLang 返回给 AReaL 的？
2. 是否经过 GPU -> CPU 拷贝？
3. 是否进入 Ray object store / shared queue？
4. 是否跨节点传输？
5. 每个 batch routing tensor 的实际大小是多少？
6. queue backlog 是否明显增长？
7. rollout worker 是否经常等待下游？
8. training worker 是否吃满？
```

### 13.4 性能指标侧

```text
1. R3 disabled / R2 / R3 三种模式下的 samples/s 分别是多少？
2. compute_log_prob time 是否显著增加？
3. actor_update time 是否显著增加？
4. data_transfer time 是否显著增加？
5. GPU util 是 rollout 侧低，还是 training 侧低？
6. CPU memory / object store 是否增长？
7. 网络带宽是否接近瓶颈？
```

### 13.5 稳定性指标侧

```text
1. 关闭 R3 后 KL 是否 spike？
2. ratio 是否出现极端值？
3. reward 是否震荡或 collapse？
4. loss 是否明显不稳定？
5. 有没有对比过 R3 对最终 pass rate / reward 的收益？
```

---

## 14. 工程视角总结

### 14.1 最核心的一句话

**R3 是为了让 MoE 模型在 rollout 和 training 阶段走一致的 expert routing path，从而稳定 RL 训练；但它会让每条 trajectory 附带大量 routing metadata，可能导致数据传输、queue、logprob recompute、actor update 成为瓶颈。**

### 14.2 不开 R3

```text
优点：
  数据轻
  吞吐高
  系统链路简单

缺点：
  MoE routing 不一致
  old_logprob / new_logprob 可能对不上
  KL / ratio 可能异常
  训练可能不稳定甚至 collapse
```

### 14.3 开启 R3

```text
优点：
  rollout 和 training routing 对齐
  MoE RL 更稳定
  ratio / KL 更可信
  降低训练 collapse 风险

缺点：
  每条样本多出 routing metadata
  长序列 / 多 rollout / 多 MoE layer 下数据量巨大
  可能拖慢 SGLang 返回、AReaL 队列、logprob recompute 和 actor update
  可能降低端到端吞吐
```

### 14.4 你现在应该怎么判断

优先看两张表：

```text
1. stage timing 表
   generation / transfer / compute_log_prob / actor_update / queue_wait

2. routing tensor size 表
   shape / dtype / nbytes / per batch bytes / queue depth
```

只要拆开这两张表，基本就能判断：

```text
是 SGLang decode 慢
还是 R3 metadata 返回慢
还是 AReaL queue / data transfer 慢
还是 training recompute / update 慢
```

### 14.5 推荐排查顺序

```text
1. 确认是否 MoE 模型
2. 确认 router_replay mode 是否为 R3
3. 打印 routing_info shape / dtype / nbytes
4. 拆 stage timing
5. 做 disabled / R2 / R3 A/B
6. 做 max_response_length A/B
7. 做 rollout_n A/B
8. 检查 expert id dtype 是否过大
9. 检查是否保存了不必要 routing weights / full distribution
10. 再决定是优化实现、压缩数据、调整 pipeline，还是阶段性关闭 / 降级 R3
```

---

## 15. 参考资料与论文引用

> 注：以下链接是围绕本文主题的核心来源，建议优先阅读 R3 论文、SGLang R3 roadmap、AReaL 论文和 AReaL 仓库说明。

### 15.1 R3 / Router Replay 相关论文

1. **Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers**  
   Wenhan Ma, Hailin Zhang, Liang Zhao, Yifan Song, Yudong Wang, Zhifang Sui, Fuli Luo.  
   arXiv:2510.11370, 2025.  
   URL: https://arxiv.org/abs/2510.11370  
   主题：提出 **Rollout Routing Replay，R3**，通过记录 inference / rollout 阶段的 routing distributions，并在 training 阶段 replay，用于降低 MoE RL 中训练与推理的 routing mismatch 和 policy KL divergence。

2. **OpenReview: Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers**  
   URL: https://openreview.net/forum?id=6LORvHYkV3  
   主题：R3 论文的 OpenReview 页面，可用于查看论文摘要、版本和讨论信息。

3. **PR2: Predictive Routing Replay for MoE-Based LLM Reinforcement Learning**  
   Daize Dong, Junlin Chen, Haolong Jia, Jiang Liu, Jiawei Wu, Huanwei Di, Jialian Wu, Zhengzhong Liu, Zicheng Liu, Emad Barsoum, Dimitris N. Metaxas, Hongyi Wang.  
   arXiv:2606.00395, 2026.  
   URL: https://arxiv.org/abs/2606.00395  
   主题：R3 / routing replay 后续改进方向之一，关注 router drift、router staleness，以及 predictive routing replay。

### 15.2 SGLang 相关

4. **SGLang GitHub Issue: [Feature] [RL] Rollout routing replay (R3) Roadmap #16379**  
   URL: https://github.com/sgl-project/sglang/issues/16379  
   主题：SGLang 对 R3 的工程 roadmap，包括 returned routed experts、DeepEP 兼容、减少 tokenizer manager / scheduler / detokenizer manager 之间不必要 encode/decode、compact expert id 格式、overlap scheduler 等。

5. **SGLang GitHub Issue: Does SGLang plan to support router information retrieval from MoE models for routing replay in RL training? #12075**  
   URL: https://github.com/sgl-project/sglang/issues/12075  
   主题：讨论 SGLang 是否支持从 MoE 模型中取回 router information，用于 RL 训练中的 routing replay。

### 15.3 AReaL 相关

6. **AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning**  
   Wei Fu, Jiaxuan Gao, Xujie Shen, Chen Zhu, Zhiyu Mei, Chuyi He, Shusheng Xu, Guo Wei, Jun Mei, Jiashu Wang, Tongkai Yang, Binhang Yuan, Yi Wu.  
   arXiv:2505.24298, 2025.  
   URL: https://arxiv.org/abs/2505.24298  
   主题：提出 AReaL 异步 RL 训练系统，将 rollout generation 和 training update 解耦，以提高大模型 reasoning RL 的训练效率。

7. **AReaL GitHub Repository**  
   URL: https://github.com/areal-project/AReaL  
   主题：AReaL 官方仓库，说明其定位为面向 LLM-based agent applications 的 RL infrastructure，支持异步 RL、agentic RL、SGLang / vLLM backend 等。

8. **AReaL Project / Inclusion AI Blog**  
   URL: https://www.inclusion-ai.org/blog/areal/  
   主题：AReaL 的项目介绍与技术背景。

### 15.4 verl / Router Replay 配置参考

9. **verl router_replay configuration**  
   URL: https://github.com/verl-project/verl/blob/main/verl/trainer/config/ref/ref.yaml  
   主题：公开配置中可以看到 `router_replay.mode` 支持 `disabled / R2 / R3`，并说明这是面向 MoE models 的 router replay configuration。

10. **verl Issue: Does verl have plans to support routing replay? #3762**  
    URL: https://github.com/verl-project/verl/issues/3762  
    主题：讨论 verl 是否支持 routing replay，以及 RLVR / MoE 训练中 routing mismatch 相关稳定性问题。

### 15.5 相关概念补充

11. **Mixture of Experts / MoE 基础概念**  
    建议阅读方向：
    - Switch Transformer
    - GShard
    - Mixtral 技术报告
    - DeepSeek-MoE / DeepSeek-V3 技术报告
    - Qwen-MoE / Qwen3-MoE 模型说明

12. **RL for LLMs 基础算法**  
    建议阅读方向：
    - PPO
    - GRPO
    - DAPO
    - GSPO
    - REINFORCE++
    - RLVR / verifier-based reward

13. **系统侧建议阅读方向**
    - SGLang inference engine 架构
    - vLLM / SGLang continuous batching
    - Expert Parallel / DeepEP
    - Megatron-LM MoE training
    - Ray object store / distributed queue 性能
    - GPU/CPU tensor transfer profiling

---

## 附录 A：最小排查模板

你可以把下面这段发给同事，用于统一排查口径。

```text
当前怀疑 R3 / router replay 导致 SGLang + AReaL 训练吞吐下降。请帮忙确认：

1. 当前模型是否为 MoE？num_experts / top_k / num_moe_layers 分别是多少？
2. 当前 router replay mode 是 disabled、R2、R3，还是自研模式？
3. R3 记录的是 expert id，还是 expert id + routing weight / logits？
4. routing tensor 的 shape、dtype、nbytes 分别是多少？
5. routing info 是否经过 GPU -> CPU -> object store -> GPU？是否跨节点？
6. disabled / R2 / R3 三种模式下，rollout tokens/s、samples/s、step time 分别是多少？
7. stage timing 里 generation、data_transfer、compute_log_prob、actor_update、queue_wait 哪个最慢？
8. 降低 max_response_length 和 rollout_n 后，吞吐是否线性恢复？
9. 关闭 R3 后，KL、ratio、reward、loss 是否明显不稳定？
10. 是否可以压缩 expert id dtype，或只保存 response tokens 的 routing info？
```

---

## 附录 B：一句话版解释

如果需要快速给别人解释，可以这么说：

> R3 是 MoE RL 里的 routing replay 机制。它会在 SGLang rollout 时记录每个 token 经过哪些 expert，然后在 AReaL training / logprob recompute 阶段 replay 同样的 expert 路径，避免 rollout 和 training routing 不一致导致 KL / ratio 异常和训练 collapse。但代价是每条 trajectory 会额外携带大量 routing metadata，尤其在长序列、多 rollout、多 MoE layer 的场景下，会显著增加数据传输、queue、compute_log_prob 和 actor_update 开销，所以可能导致端到端吞吐下降。
