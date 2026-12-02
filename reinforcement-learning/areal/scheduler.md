# Scheduler 控制面与资源调度设计解析

目标：从分布式 Agentic RL 的控制面设计问题出发，理解 AReaL 里的 scheduler 是什么、它和 `PPOTrainer` / controller / engine 的关系，以及 `local`、`ray`、`slurm` 三种实现分别负责什么。

本文基于本地 `external/areal` 源码整理。`external/` 是本仓库忽略目录，下面的源码路径用于本地阅读定位，不作为稳定的仓库链接。

## 1. 控制面要解决什么问题

Agentic RL 的训练不是单进程脚本。一个实验里可能同时存在 actor、rollout、ref、critic、teacher、data service、proxy 等角色；每个角色可能有多个 worker；每个 worker 内又可能创建一个或多个 engine。

因此框架需要一个控制面回答这些问题：

| 设计问题 | 为什么需要 scheduler |
|---|---|
| worker 如何创建 | local 子进程、Ray actor、Slurm job 的启动方式完全不同 |
| 资源如何放置 | 每个角色需要不同 GPU/CPU/内存/端口，还可能 colocation |
| engine 如何创建 | controller 需要在远端 worker 内动态实例化 FSDP actor、rollout engine 等 |
| 方法如何远程调用 | `compute_logp()`、`ppo_update()`、`submit()` 等都要跨进程调用 |
| 多角色如何复用位置 | ref、critic、proxy 可能要和 actor/rollout 放在同一节点或同一 GPU 附近 |
| 运行模式如何兼容 | 单机调试、Ray 集群、Slurm 集群要共享同一 controller 逻辑 |
| 生命周期如何收束 | 训练结束或异常时要清理 worker、forked process、placement group 或 Slurm job |

所以 scheduler 是 AReaL 的控制面抽象：它不关心 RL loss，也不关心推理细节，而是负责“角色如何落到真实进程和资源上”。

## 2. AReaL 的控制面答案

AReaL 里的 scheduler 是 single-controller 模式下的资源与 worker 生命周期管理层。

它不是学习率 scheduler，也不是 RL 算法本身。它负责：

1. 根据角色配置创建 worker。
2. 为 worker 分配 GPU、CPU、内存、端口和环境变量。
3. 在远端 worker 上动态创建 engine。
4. 提供 `call_engine()` / `async_call_engine()`，让 controller 调用远端 engine 方法。
5. 支持 actor、rollout、ref、critic、proxy 等角色的 separation / colocation。
6. 在训练结束或异常时清理 worker。

一句话：

```text
PPOTrainer 编排训练闭环；
controller 调用某个角色；
scheduler 创建 worker 并负责远程 RPC；
engine 在 worker 内真正执行训练或推理。
```

从设计上看，AReaL 把控制面拆成三层：

| 层次 | 代表对象 | 解决的问题 |
|---|---|---|
| controller | `TrainController` / `RolloutController` | 以角色为单位组织训练或 rollout 调用 |
| scheduler API | `Scheduler` | 提供统一的 worker、engine、RPC 抽象 |
| scheduler backend | `LocalScheduler` / `RayScheduler` / `SlurmScheduler` | 适配具体运行环境 |

这样 controller 不需要知道自己运行在本机、Ray 还是 Slurm；它只需要通过 scheduler 创建 worker、创建 engine、调用 engine 方法。

## 3. 推荐阅读位置

| 入口 | 本地路径 | 读什么 |
|---|---|---|
| scheduler 接口 | `external/areal/areal/api/scheduler_api.py` | `Scheduler` 抽象类、`Job`、`Worker` |
| local 实现 | `external/areal/areal/infra/scheduler/local.py` | 本机子进程、HTTP RPC、端口和 GPU 分配 |
| ray 实现 | `external/areal/areal/infra/scheduler/ray.py` | Ray actor、placement group、Ray RPC |
| slurm 实现 | `external/areal/areal/infra/scheduler/slurm.py` | sbatch/srun、集群节点、日志和 name resolve |
| train controller | `external/areal/areal/infra/controller/train_controller.py` | actor/ref/critic worker 如何通过 scheduler 创建 |
| rollout controller | `external/areal/areal/infra/controller/rollout_controller.py` | rollout worker 和 proxy worker 如何通过 scheduler 创建 |
| trainer 入口 | `external/areal/areal/trainer/rl_trainer.py` | `_init_scheduler()`、`_create_train_engine()`、`_init_rollout()` |
| 配置定义 | `external/areal/areal/api/cli_args.py` | `SchedulerConfig`、`SchedulingSpec`、`SchedulingStrategy` |
| GSM8K 配置 | `external/areal/examples/math/gsm8k_grpo.yaml` | `scheduler`、`scheduling_spec`、`scheduling_strategy` 示例 |

## 4. scheduler 处在什么位置

把 AReaL 的几个层次拆开：

| 层次 | 代表对象 | 作用 |
|---|---|---|
| 训练总控 | `PPOTrainer` | 初始化各角色，推进 train loop |
| 角色控制器 | `TrainController` / `RolloutController` | 按 actor、ref、critic、rollout 角色组织远程调用 |
| 调度器 | `LocalScheduler` / `RayScheduler` / `SlurmScheduler` | 创建 worker，创建 engine，提供 RPC |
| worker | `actor/0`、`rollout/1` 等 | 实际运行 RPC server 或 Ray actor 的进程 |
| engine | `FSDPPPOActor`、`RemoteSGLangEngine` 等 | 在 worker 内执行训练或推理 |

可以先记住这张图：

```mermaid
flowchart TD
    Trainer["PPOTrainer"] --> ActorCtrl["Actor TrainController"]
    Trainer --> RolloutCtrl["RolloutController"]
    ActorCtrl --> Scheduler["Scheduler API"]
    RolloutCtrl --> Scheduler

    Scheduler --> W1["worker: actor/0"]
    Scheduler --> W2["worker: actor/1"]
    Scheduler --> W3["worker: rollout/0"]

    W1 --> E1["engine: FSDPPPOActor"]
    W2 --> E2["engine: FSDPPPOActor"]
    W3 --> E3["engine: RemoteSGLangEngine or RemotevLLMEngine"]

    ActorCtrl -.->|"call_engine / async_call_engine"| E1
    RolloutCtrl -.->|"submit / wait / compute_logp"| E3
```

scheduler 只负责“把调用送到正确 worker 上的正确 engine”。真正的模型加载、forward、backward、生成、打分都在 engine 里。

## 5. `Scheduler` 抽象接口

`Scheduler` 抽象类定义了 AReaL controller 依赖的最小能力：

| 方法 | 作用 |
|---|---|
| `create_workers(job)` | 创建某个 role 的 worker 组 |
| `get_workers(role)` | 等待 worker ready，并返回 `Worker` 列表 |
| `delete_workers(role)` | 停止并清理 worker |
| `fork_workers(role, target_role)` | 从目标角色 fork 新 worker，常用于 proxy |
| `create_engine(worker_id, engine, engine_name, ...)` | 在某个 worker 上动态创建 engine 实例 |
| `set_worker_env(worker_id, env)` | 创建 engine 前设置分布式环境变量 |
| `call_engine(worker_id, method, engine_name, ...)` | 同步调用远端 engine 方法 |
| `async_call_engine(worker_id, method, engine_name, ...)` | 异步调用远端 engine 方法 |

`Job` 描述一组 worker：

```text
Job(
  role="actor",
  replicas=world_size,
  tasks=[SchedulingSpec(...)]
  scheduling_strategy=SchedulingStrategy(...)
)
```

`Worker` 是 scheduler 返回给 controller 的 worker 描述：

```text
Worker(
  id="actor/0",
  ip="...",
  worker_ports=[...],
  engine_ports=[...]
)
```

## 6. 配置入口：`scheduler.type`

GSM8K GRPO 配置中有：

```yaml
scheduler:
  type: null
```

这容易让人困惑。这里要区分两种运行形态：

| 形态 | 直觉 | scheduler 角色 |
|---|---|---|
| SPMD / launcher 模式 | 外部 launcher 拉起多进程 | `scheduler.type` 可为 `null`，worker 生命周期由 launcher 处理 |
| single-controller 模式 | 一个 trainer/controller 进程拉起所有 worker | 需要 `scheduler.type=local` / `ray` / `slurm` |

`PPOTrainer._init_scheduler()` 的分支很直接：

```text
local -> LocalScheduler
ray   -> RayScheduler
slurm -> SlurmScheduler
else  -> NotImplementedError
```

如果要走 single-controller，一般在运行时覆盖：

```bash
python3 examples/math/gsm8k_rl.py \
  --config examples/math/gsm8k_grpo.yaml \
  scheduler.type=local
```

如果直接运行 trainer 且 `is_single_controller()` 为真，`PPOTrainer.__init__()` 会调用 `_init_scheduler()`；这时 `scheduler.type=null` 会进入 `NotImplementedError`，所以必须显式指定 `local`、`ray` 或 `slurm`。

AReaL 里 `is_single_controller()` 通过环境变量判断：

```text
not AREAL_SPMD_MODE
```

所以“是否 single-controller”和“配置里是否出现 scheduler 字段”不是一回事。真正影响代码路径的是运行模式和 `scheduler.type`。

## 7. 角色资源：`scheduling_spec`

每个角色可以带自己的 `scheduling_spec`。GSM8K 的 actor 配置：

```yaml
actor:
  backend: "fsdp:d4p1t1"
  scheduling_spec:
    - task_type: worker
      port_count: 2
      gpu: 1
      mem: 32
      cmd: python3 -m areal.infra.rpc.rpc_server
      env_vars: {}
```

`SchedulingSpec` 主要字段：

| 字段 | 含义 |
|---|---|
| `cpu` | 每个 worker 需要的 CPU 核数 |
| `gpu` | 每个 worker 需要的 GPU 数 |
| `mem` | 每个 worker 需要的内存 GB |
| `port_count` | worker 暴露多少端口 |
| `cmd` | worker 启动命令，默认是 AReaL RPC server |
| `env_vars` | 注入到 worker 的环境变量 |
| `image` | Slurm/container 场景使用的镜像 |
| `srun_additional_args` | Slurm 场景的 srun 参数 |
| `nodelist` / `exclude` | Slurm 节点选择 |
| `ray_placement_strategy` | Ray placement group 策略 |

rollout 在这个例子里复用 actor 的 spec：

```yaml
rollout:
  scheduling_spec: ${actor.scheduling_spec}
```

但 rollout controller 会根据 TP/PP 实例大小调整资源。例如 `sglang:d4p1t1` 的 `instance_size = tp_size * pp_size = 1`；如果是 `t2p1`，一个 rollout engine instance 就需要更多 GPU。

## 8. 放置策略：separation 和 colocation

`SchedulingStrategy` 有两个核心模式：

| 模式 | 配置 | 直觉 |
|---|---|---|
| separation | `type: separation` | 新角色创建独立 worker |
| colocation | `type: colocation, target: actor` | 新角色和目标角色放在同一批 worker / GPU 上 |

GSM8K 的 ref 使用 colocation：

```yaml
ref:
  backend: ${actor.backend}
  scheduling_strategy:
    type: colocation
    target: actor
  scheduling_spec: ${actor.scheduling_spec}
```

这表示 ref engine 尽量和 actor 复用位置。`SchedulingStrategy.fork` 默认是 `true`：

```text
fork=True: 在目标 worker 所在节点/GPU 上 fork 新进程
fork=False: 复用目标 worker 进程，在同一 worker 内创建多个 engine
```

实际行为还会受 scheduler 实现影响。local/ray/slurm 都实现了 colocation/fork，但底层承载方式不同。

## 9. TrainController 如何使用 scheduler

以 actor engine 为例，`TrainController.initialize()` 大致做这些事：

```text
1. 根据 actor allocation 计算 world_size
2. 构造 Job(role="actor", replicas=world_size, tasks=scheduling_spec)
3. scheduler.create_workers(job)
4. scheduler.get_workers("actor")
5. 从 rank0 worker 端口确定 MASTER_ADDR / MASTER_PORT
6. scheduler.set_worker_env(... RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT ...)
7. scheduler.create_engine(... engine="areal.engine.fsdp_engine.FSDPPPOActor")
8. scheduler.async_call_engine(... method="create_process_group")
9. scheduler.async_call_engine(... method="initialize")
```

时序图：

```mermaid
sequenceDiagram
    participant Trainer as "PPOTrainer"
    participant Ctrl as "Actor TrainController"
    participant S as "Scheduler"
    participant W as "actor workers"
    participant E as "FSDPPPOActor engine"

    Trainer->>Ctrl: initialize(role='actor')
    Ctrl->>S: create_workers(Job(role='actor'))
    S-->>Ctrl: worker ids
    Ctrl->>S: get_workers('actor')
    S-->>Ctrl: Worker list
    Ctrl->>S: set_worker_env(RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT)
    Ctrl->>S: create_engine(worker, FSDPPPOActor, engine_name='actor/rank')
    S->>W: /create_engine or Ray actor call
    W-->>S: engine created
    Ctrl->>S: async_call_engine('create_process_group')
    S->>E: create_process_group(...)
    Ctrl->>S: async_call_engine('initialize')
    S->>E: load model / optimizer
```

这说明 controller 并不直接 import 远端进程里的 engine 对象，而是把 engine class import path 发给 worker，由 worker 动态创建。

## 10. RolloutController 如何使用 scheduler

rollout 和 actor 类似，但它创建的是 inference engine：

```text
1. 解析 rollout backend，例如 sglang:d4p1t1
2. 计算 dp_size 和 instance_size
3. 构造 Job(role="rollout", replicas=dp_size)
4. scheduler.create_workers(job)
5. scheduler.create_engine(... RemoteSGLangEngine / RemotevLLMEngine)
6. scheduler.async_call_engine(... initialize)
7. 后续通过 async_call_engine 调用 submit / wait_for_task / compute_logp
```

如果启用 OpenAI proxy workflow，还会通过 scheduler fork proxy worker：

```text
RolloutController.start_proxy()
  -> scheduler.fork_workers(role="proxy", target_role="rollout", command=proxy_rollout_server)
  -> scheduler.create_engine(proxy worker, proxy engine)
```

rollout 调用路径：

```mermaid
sequenceDiagram
    participant RC as "RolloutController"
    participant S as "Scheduler"
    participant RW as "rollout worker"
    participant RE as "RemoteInfEngine"
    participant Server as "SGLang/vLLM server"

    RC->>S: create_workers(Job(role='rollout'))
    RC->>S: create_engine(RemoteSGLangEngine or RemotevLLMEngine)
    RC->>S: async_call_engine('initialize')
    S->>RE: initialize(addr or launch server)
    RE->>Server: health check
    RC->>S: async_call_engine('submit', data, workflow)
    S->>RE: submit(...)
    RE-->>S: task_id
    RC->>S: async_call_engine('wait_for_task')
    S->>RE: wait_for_task(task_id)
    RE-->>RC: trajectory
```

## 11. 三种 scheduler 实现对比

| 实现 | 适合场景 | worker 承载 | RPC 方式 | 资源管理重点 |
|---|---|---|---|---|
| `LocalScheduler` | 单机调试、单节点实验 | 本机 subprocess | HTTP `/create_engine`、`/call` | GPU round-robin、端口分配、日志文件 |
| `RayScheduler` | Ray 集群或 Ray placement group | Ray actor | Ray remote call | placement group、Ray runtime env、actor health |
| `SlurmScheduler` | HPC / Slurm 集群 | sbatch/srun job | HTTP RPC + name resolve | 节点、容器、srun 参数、共享日志 |

同一个 controller 不需要关心这些差异，因为它只依赖 `Scheduler` 抽象接口。

```mermaid
flowchart LR
    C["Train/Rollout Controller"] --> API["Scheduler API"]
    API --> L["LocalScheduler"]
    API --> R["RayScheduler"]
    API --> S["SlurmScheduler"]

    L --> LP["subprocess RPC servers"]
    R --> RA["Ray actors"]
    S --> SJ["Slurm jobs"]

    LP --> E["engine methods"]
    RA --> E
    SJ --> E
```

## 12. LocalScheduler 的主线

`LocalScheduler` 用本机进程模拟一组分布式 worker。

主线：

```text
create_workers()
  -> 准备 SchedulingSpec
  -> 分配 GPU
  -> 分配 worker_ports / engine_ports
  -> 启动 python -m areal.infra.rpc.rpc_server
  -> 等待 health check
```

创建 engine 时：

```text
create_engine()
  -> POST http://worker_ip:worker_port/create_engine
  -> payload: engine import path + engine_name + init kwargs
```

调用 engine 时：

```text
call_engine()
  -> POST http://worker_ip:worker_port/call
  -> payload: method + engine_name + serialized args/kwargs
  -> retry with exponential backoff
```

LocalScheduler 最适合看源码和做单机实验，因为进程、端口、日志都在本机。

## 13. RayScheduler 的主线

`RayScheduler` 把 worker 实现成 Ray actor。

主线：

```text
create_workers()
  -> 根据 SchedulingSpec 创建 placement group
  -> 启动 RayRPCServer actor
  -> 记录 Worker(id, ip, worker_ports)
```

创建和调用 engine 时：

```text
create_engine()
  -> wi.actor.create_engine.remote(...)

call_engine()
  -> wi.actor.call.remote(...)
  -> ray.get(...)
```

RayScheduler 的重点不是 HTTP 端口，而是 Ray placement group 和 actor 生命周期。它适合已有 Ray 集群或希望用 Ray 管理资源的场景。

需要注意：当前源码里 OpenAI proxy workers 对 RayScheduler 有限制，`PPOTrainer` 中会对某些 proxy 路径直接抛 `NotImplementedError`。

## 14. SlurmScheduler 的主线

`SlurmScheduler` 面向 HPC 集群。

主线：

```text
create_workers()
  -> 根据 SchedulingSpec 生成 sbatch 脚本
  -> sbatch 提交 job
  -> worker 通过 name_resolve 注册地址
  -> get_workers() 等待 worker ready
```

Slurm 特有字段包括：

| 字段 | 作用 |
|---|---|
| `image` | apptainer / container 镜像 |
| `mount` | 容器挂载路径 |
| `srun_additional_args` | 传给 srun 的参数 |
| `additional_bash_cmds` | 启动前额外 bash 命令 |
| `nodelist` / `exclude` | 指定或排除节点 |

SlurmScheduler 对共享路径要求更高，因为日志、name resolve、checkpoint、权重文件通常要在多节点之间可见。

## 15. engine_name 为什么重要

scheduler 的 `create_engine()` 有两个标识：

```text
worker_id: worker 进程是谁，例如 actor/0
engine_name: worker 内的 engine 实例名，例如 actor/0、ref/0
```

在 separation 模式下，一个 worker 通常只有一个 engine，二者看起来一样。

在 colocation 模式下，一个 worker 可能承载多个 engine：

```text
worker actor/0
  engine actor/0
  engine ref/0
```

所以 controller 后续调用时必须带上 `engine_name`：

```text
scheduler.async_call_engine(
  worker_id="actor/0",
  engine_name="ref/0",
  method="compute_logp",
)
```

这也是 AReaL 可以把 ref、critic、teacher 或 rollout proxy 放到已有 worker 附近的基础。

## 16. scheduler 和权重同步

scheduler 不直接实现权重同步算法，但它提供权重同步需要的远程调用通道。

例如 actor 更新后，controller 会调用 actor engine 的 `update_weights()`，actor engine 再根据配置把权重同步给 rollout engine：

```mermaid
sequenceDiagram
    participant T as PPOTrainer
    participant C as Actor TrainController
    participant S as Scheduler
    participant A as Actor Engine
    participant R as Rollout Engine

    T->>C: request weight update
    C->>S: call actor update weights
    S->>A: update weights with metadata
    A->>R: transfer weights by disk or XCCL
    R-->>A: update complete
    A-->>S: return update stats
    S-->>C: return result
```

因此 scheduler 是控制面 RPC；权重传输本身可能走 disk、XCCL、NCCL 或 backend-specific endpoint。

## 17. 关键设计取舍

### 17.1 为什么 controller 不直接管理进程

`PPOTrainer` 和 controller 的职责是训练语义：创建 actor、rollout、ref、critic，并调用它们的方法。如果让 controller 直接管理 subprocess、Ray actor、Slurm job，会把训练逻辑和运行环境强绑定。

AReaL 用 scheduler 把这层隔离出来：

```text
controller: 我要 role=actor 的 worker，并在上面创建 FSDPPPOActor
scheduler: 我负责用 local/ray/slurm 把这件事落到真实资源上
```

这样同一套 `TrainController` / `RolloutController` 可以复用在不同集群环境中。

### 17.2 为什么要有 `Worker` 和 `engine` 两层

worker 是进程或 actor，engine 是进程内的业务对象。

```text
worker actor/0
  engine actor/0
  engine ref/0
```

这层区分让 AReaL 可以做 colocation：多个角色可以靠近部署，甚至复用同一 worker 进程或同一节点/GPU 附近的位置。没有 `engine_name`，controller 就无法准确调用同一 worker 内的不同 engine。

### 17.3 为什么 scheduler API 要同时支持 sync 和 async 调用

训练里有些调用天然是同步控制动作，例如创建 worker、创建 engine、删除 worker；也有大量调用适合并发发给多个 worker，例如：

```text
create_process_group()
initialize()
compute_logp()
ppo_update()
rollout submit / wait_for_task
```

`call_engine()` 和 `async_call_engine()` 同时存在，是为了让 controller 在保持统一接口的同时，能对多 worker 调用做并发调度。

### 17.4 为什么 colocation 还要有 fork

colocation 只是表达“放在目标角色附近”，但有两种实现：

| 模式 | 直觉 | 取舍 |
|---|---|---|
| `fork=True` | 在同位置 fork 新进程 | 进程隔离更好，但多一个进程 |
| `fork=False` | 复用目标 worker 进程 | 更轻量，但多个 engine 共享同一进程 |

proxy worker 常用 fork，因为它是独立服务；ref/critic 这类角色则可能根据配置选择复用或 fork。

## 18. 和系列文档的关系

| 文档 | 关注点 |
|---|---|
| `architecture-overview.md` | Agentic RL 框架整体如何分层 |
| `agent-workflow-and-interaction.md` | 用户 agent 如何接入，并如何被采集成 trajectory |
| `trajectory-data-model.md` | trajectory / rollout batch / adv batch 字段如何演化 |
| `reward-and-advantage.md` | reward 如何变成 token-level advantages |
| `ppo-trainer.md` | 训练闭环由谁编排，rollout/update/sync 如何串起来 |
| `rollout-engine.md` | agent episode 如何变成可训练 trajectory |
| `actor-engine.md` | reward/advantage 如何真正更新策略模型 |
| `scheduler.md` | worker、engine、资源和远程调用如何被管理 |
| `logprobs-rl-training.md` | PPO/GRPO 为什么离不开 logprob 信号 |

把它们串起来：

```text
PPOTrainer 决定要哪些角色
controller 以角色为单位组织调用
scheduler 创建 worker 并暴露 RPC
engine 在 worker 内执行训练或推理
rollout 生产 trajectory，actor 消费 trajectory 并更新 policy
logprob / reward / advantage 把采样行为变成可优化信号
```
