# 本地搭建 Agentic RL Infra 开发环境：Mac 本地跑全链路与 GPU 租用策略

> 主题：如何用 MacBook Pro / Mac mini 验证 Agentic RL Infra 的工程闭环，以及什么时候需要租 GPU 验证 SGLang / vLLM / AReaL / verl / OpenRLHF 训练闭环。  
> 背景：已经理解 Agent Harness、Sandbox、Trajectory、Reward、SGLang、AReaL、RL Framework 的基本概念，希望搭建一套可逐步演进的开发测试环境。

---

## 目录

1. [核心结论](#1-核心结论)
2. [本地 Mac 能验证什么，不能验证什么](#2-本地-mac-能验证什么不能验证什么)
3. [为什么验证工程链路不一定需要 GPU](#3-为什么验证工程链路不一定需要-gpu)
4. [MacBook Pro M4 48GB 适合承担的角色](#4-macbook-pro-m4-48gb-适合承担的角色)
5. [多台 Mac mini + MacBook Pro 是否适合做训练集群](#5-多台-mac-mini--macbook-pro-是否适合做训练集群)
6. [本地可以使用哪些模型推理方案](#6-本地可以使用哪些模型推理方案)
7. [什么时候需要租 GPU](#7-什么时候需要租-gpu)
8. [SGLang / vLLM / Ollama / MLX / llama.cpp 如何选](#8-sglang--vllm--ollama--mlx--llamacpp-如何选)
9. [AReaL / verl / OpenRLHF / TRL / Unsloth / Axolotl 如何选](#9-areal--verl--openrlhf--trl--unsloth--axolotl-如何选)
10. [推荐的阶段路线](#10-推荐的阶段路线)
11. [本地开发环境推荐架构](#11-本地开发环境推荐架构)
12. [云 GPU 验证训练闭环推荐架构](#12-云-gpu-验证训练闭环推荐架构)
13. [Go 平台抽象建议](#13-go-平台抽象建议)
14. [配置示例](#14-配置示例)
15. [最终建议](#15-最终建议)

---

# 1. 核心结论

当前阶段最合理的判断是：

> **MacBook Pro M4 / 48GB 内存足够用来跑 Agentic RL Infra 的工程流程；真正涉及模型训练、SGLang/vLLM 高吞吐 serving、AReaL/verl/OpenRLHF 训练闭环时，再租 GPU 更合理。**

你现在本地重点验证的是：

```text
Task / Dataset
  ↓
Agent Harness
  ↓
Sandbox
  ↓
Agent 调 LLM API
  ↓
Trajectory 采集
  ↓
Patch / Artifact
  ↓
Verifier
  ↓
Reward
```

这条链路的核心是 **平台工程能力**，不是模型训练能力。

因此：

```text
本地 Mac：
  用来开发 Agentic RL Infra 控制面、Agent Harness、Sandbox、Trajectory、Verifier、Reward。

云 GPU：
  用来验证开源模型 serving、SFT/RL 训练、checkpoint 更新、SGLang/vLLM 重新部署。
```

一句话：

> **Mac 适合帮你把 Agentic RL Infra 的“工程链路”做出来；GPU 适合帮你把“模型权重更新”真正跑起来。**

---

# 2. 本地 Mac 能验证什么，不能验证什么

## 2.1 Mac 能验证的内容

MacBook Pro M4 48GB 很适合验证：

```text
1. Task / Dataset 加载
2. Agent Harness 编排
3. Sandbox 创建和销毁
4. Agent Adapter 适配
5. Agent 调用 LLM API
6. shell / file edit / test runner 执行
7. trajectory.jsonl 采集
8. stdout / stderr / patch.diff / artifact 收集
9. verifier 执行
10. reward 计算
11. Run / Trial / Episode 元数据记录
12. 本地小模型推理
13. 云 API 模型接入
14. OpenAI-compatible ModelProvider 抽象
15. 本地端到端小规模任务回放
```

也就是完整验证：

```text
Task -> Agent -> Sandbox -> Trajectory -> Reward -> Artifact
```

---

## 2.2 Mac 不适合主力验证的内容

Mac 不适合作为主力验证：

```text
1. SGLang / vLLM 大规模高吞吐 serving
2. AReaL / verl / OpenRLHF 多卡 RL 训练
3. 7B / 14B / 32B 级模型大规模 rollout inference
4. 多机多卡 NCCL 训练
5. 长时间高并发 RL rollout + training 闭环
6. 大规模 checkpoint 训练和同步
```

主要原因：

```text
主流 LLM 训练生态高度围绕 Linux + CUDA + NVIDIA GPU
大量训练框架依赖 PyTorch CUDA / NCCL / DeepSpeed / FSDP / Megatron / Ray
Mac 多机不能天然聚合成一个标准 LLM 训练集群
Apple Silicon 适合本地推理和小规模实验，但不等同于数据中心 GPU 训练环境
```

---

# 3. 为什么验证工程链路不一定需要 GPU

Agentic RL Infra 可以拆成两类能力。

## 3.1 工程环境能力

包括：

```text
创建 Sandbox
启动 Agent
注入任务
执行 shell
编辑文件
运行测试
采集轨迹
保存 artifact
计算 reward
管理 Run / Trial
```

这些能力主要依赖：

```text
Docker / OrbStack / Colima / Lima
Go 后端
文件系统
进程管理
数据库
对象存储
日志系统
任务调度
```

不依赖本地 GPU。

---

## 3.2 模型训练能力

包括：

```text
部署大模型
高吞吐推理
返回 logprob
SFT / LoRA / RL 训练
更新模型权重
保存 checkpoint
重新部署 checkpoint
多卡并行训练
```

这些能力才强依赖 GPU。

所以当前阶段可以分开：

```text
本地先验证工程闭环
GPU 后续验证模型闭环
```

---

# 4. MacBook Pro M4 48GB 适合承担的角色

你的 MacBook Pro M4 48GB 可以作为：

```text
Agentic RL Infra Dev Machine
```

适合承担：

```text
1. Go 后端控制面开发
2. Agent Harness 开发
3. Sandbox Adapter 开发
4. Docker / OrbStack / Colima / Lima 本地 Sandbox
5. mini-SWE-agent / SWE-agent / 自研 simple agent 运行
6. 小规模 SWE / Terminal 类任务执行
7. trajectory.jsonl 采集和调试
8. patch.diff / artifact 生成
9. verifier 运行
10. reward 计算
11. Ollama / MLX / llama.cpp 小模型本地推理
12. 本地 Postgres / MinIO / ClickHouse / Redis
13. CLI / UI 开发
14. 后续远程连接云 GPU
```

不建议把它定位为：

```text
LLM Training Machine
```

---

# 5. 多台 Mac mini + MacBook Pro 是否适合做训练集群

## 5.1 可以做什么

多台 Mac mini + MacBook Pro 可以组成一个很好的开发实验环境：

```text
MacBook Pro：
  日常开发
  IDE / 终端 / 调试
  远程连接云 GPU

Mac mini：
  家里常驻控制面
  Go API Server
  Postgres / MinIO / ClickHouse
  Agent Harness Worker
  本地 CI / Task Runner
  小模型推理节点
  Dashboard / Observability
```

适合承担：

```text
control-plane
metadata plane
observability plane
developer workstation
lightweight rollout worker
```

---

## 5.2 不建议做什么

不建议把多台 Mac mini 当作主力训练集群：

```text
不建议用它替代 NVIDIA GPU 训练集群
不建议期望多台 Mac mini 聚合成高效 LLM RL 训练平台
不建议在上面作为 AReaL / verl / OpenRLHF 的主力训练环境
```

原因：

```text
主流训练框架主要围绕 CUDA / NVIDIA / Linux
多机训练依赖 NCCL / GPU 通信
Mac 生态更适合本地推理与轻量 fine-tuning
不是主流分布式 LLM RL 训练环境
```

更合理的组合是：

```text
MacBook Pro：
  日常开发、远程连接、调试

Mac mini：
  家里常驻服务、控制面、NAS 旁边的实验平台

云 GPU：
  SGLang / vLLM / AReaL / verl / OpenRLHF 实验

未来可选 Linux GPU 工作站：
  长期训练和推理实验
```

---

# 6. 本地可以使用哪些模型推理方案

本地验证时，目标不是追求模型效果，而是验证：

```text
Agent 是否能调模型
模型输出能否被 action parser 解析
Sandbox 是否能执行 action
Observation 是否能回传
Trajectory 是否能完整记录
Reward 是否能计算
```

因此可以用轻量方案。

---

## 6.1 Ollama

适合：

```text
Mac 本地快速启动模型
提供类 OpenAI API 的本地服务
跑 Qwen / Llama / DeepSeek Coder 等量化模型
快速验证 Agent -> Model API -> Action
```

优点：

```text
安装简单
模型管理方便
本地调试体验好
```

限制：

```text
不是大规模 RL rollout serving 后端
不适合作为多 GPU 高吞吐推理服务
```

---

## 6.2 llama.cpp

适合：

```text
本地 GGUF 量化模型推理
CPU / Metal 后端推理
轻量部署
可嵌入实验
```

优点：

```text
轻
跨平台
本地推理友好
```

限制：

```text
不适合复杂 RL serving / 高并发 rollout
```

---

## 6.3 MLX / mlx-lm

适合：

```text
Apple Silicon 原生推理
Apple Silicon 上小规模 fine-tuning
Mac 本地 LLM 实验
```

优点：

```text
对 Apple Silicon 友好
可做本地推理和轻量训练实验
```

限制：

```text
生态和主流 CUDA RL 训练框架不完全一致
不适合作为最终 Agentic RL 多卡训练主线
```

---

## 6.4 LM Studio

适合：

```text
图形化本地模型调试
快速启动 OpenAI-compatible local server
验证 Agent 调用模型接口
```

优点：

```text
上手简单
适合调试
```

限制：

```text
不适合自动化大规模训练闭环
```

---

## 6.5 云 API

本地开发阶段也可以先用：

```text
OpenAI API
Claude API
Gemini API
DeepSeek API
Kimi API
其他兼容 OpenAI API 的服务
```

优点：

```text
模型能力强
不需要本地 GPU
方便验证 Agent Harness / Sandbox / Reward
```

限制：

```text
不能验证自训练模型
不能直接更新权重
成本和速率受 API 限制
```

---

# 7. 什么时候需要租 GPU

当你开始做下面这些事情时，就应该租 GPU：

```text
1. 部署 SGLang / vLLM 跑 7B+ 开源模型
2. 需要高并发 rollout
3. 需要返回 logprobs
4. 需要做 LoRA / QLoRA / SFT
5. 需要接 AReaL / verl / OpenRLHF
6. 需要训练产生 checkpoint
7. 需要 checkpoint 重新部署到 SGLang 后复测
```

也就是验证这条链路时再租：

```text
checkpoint-v1
  ↓
SGLang / vLLM serving
  ↓
Agent Harness rollout
  ↓
trajectory + reward
  ↓
RL Framework 训练
  ↓
checkpoint-v2
  ↓
重新部署 / 同步到 SGLang
```

---

## 7.1 云 GPU 的优势

先租云 GPU，而不是一开始买机器，优势是：

```text
成本更灵活
硬件选择更多
可以按需选择 4090 / L40S / A100 / H100
不需要维护驱动、电源、散热、噪音
可以快速尝试不同训练框架
适合探索阶段
```

---

## 7.2 什么情况下才考虑买 GPU 机器

当满足这些条件，再考虑本地 Linux GPU 工作站：

```text
你会长期反复跑训练实验
云 GPU 成本已经明显超过硬件折旧
你需要稳定可控的本地环境
你能接受 Linux / NVIDIA 驱动 / 散热 / 噪音 / 功耗 / 维护
```

如果买，优先考虑：

```text
Linux 工作站
NVIDIA GPU
大显存
足够内存
高速 NVMe
```

示例：

```text
入门验证：
  1 x RTX 4090 24GB / RTX 5090 32GB

更舒服：
  1 x RTX 6000 Ada 48GB
  1 x L40S 48GB

训练更强：
  1 x A100 80GB
  2-4 x 48GB/80GB GPU
```

如果目标是严肃做 7B / 14B Agentic RL，显存比算力更关键。

---

# 8. SGLang / vLLM / Ollama / MLX / llama.cpp 如何选

应该把推理服务抽象成可替换的 ModelProvider。

---

## 8.1 SGLang

适合：

```text
Agent rollout serving
高并发推理
结构化输出
OpenAI-compatible API
RL rollout backend
logprob
训练后 checkpoint serving
```

适合后续研究：

```text
Agentic RL
structured generation
rollout serving
训练-serving 对齐
```

---

## 8.2 vLLM

vLLM 是业界非常热门的 inference backend。

适合：

```text
通用 LLM serving
OpenAI-compatible API
高吞吐 inference
Ray / RLHF 框架集成
大规模服务化部署
```

如果想选“业界默认安全牌”：

```text
vLLM 是非常稳的选择
```

如果想偏 agentic / structured generation / RL rollout：

```text
SGLang 很值得研究
```

---

## 8.3 Ollama / llama.cpp / MLX

适合：

```text
Mac 本地开发
小模型验证
低成本测试 Agent Harness
不做真实大规模训练
```

不适合：

```text
大规模 RL rollout serving
多 GPU 高吞吐训练闭环
```

---

## 8.4 推荐推理选型

阶段化推荐：

```text
本地 MVP：
  Ollama / llama.cpp / MLX / 云 API

云 GPU serving：
  vLLM 优先作为通用方案
  SGLang 作为 Agentic RL / structured generation 重点研究方案

长期平台：
  同时适配 OpenAI-compatible endpoint
  让 vLLM / SGLang / Ollama 都作为 provider
```

---

# 9. AReaL / verl / OpenRLHF / TRL / Unsloth / Axolotl 如何选

## 9.1 AReaL

适合研究：

```text
Agentic RL
异步 rollout
agent framework 接入
reasoning / code 任务
rollout 和 training 解耦
```

如果重点是：

```text
Sandbox + Agent Harness + Agentic RL
```

AReaL 很值得深入。

---

## 9.2 verl

verl 是一个非常值得优先评估的通用 post-training / RL 框架。

适合：

```text
PPO / GRPO 等 post-training
RLHF / RLAIF / reasoning RL
和 vLLM / SGLang 集成
生产级 RL 训练探索
```

如果想选业界更通用、更容易找到案例的路线：

```text
verl + vLLM / SGLang
```

---

## 9.3 OpenRLHF

适合：

```text
Ray + vLLM + RLHF / PPO / REINFORCE++ 路线
传统 RLHF / post-training 起步
较成熟训练 pipeline
```

---

## 9.4 TRL / Unsloth / Axolotl

更适合：

```text
SFT
DPO
LoRA / QLoRA
小规模 fine-tuning
单机实验
成功 trajectory 转 SFT
```

建议在 RL 之前先做：

```text
成功 trajectory -> SFT 数据
训练 tool-use / action format 更稳定的模型
```

---

## 9.5 推荐训练框架路线

推荐顺序：

```text
第一阶段：
  暂时不训练，只导出 SFT 数据

第二阶段：
  TRL / Unsloth / Axolotl 做 SFT / LoRA / QLoRA

第三阶段：
  verl 做通用 RL / GRPO / PPO 实验

第四阶段：
  AReaL 做异步 Agentic RL 深入

备选路线：
  OpenRLHF 做 Ray + vLLM + RLHF 实验
```

---

# 10. 推荐的阶段路线

## 阶段 1：Mac 本地跑通工程闭环

环境：

```text
MacBook Pro M4 48GB
Docker / OrbStack / Colima / Lima
Go 后端
mini-SWE-agent / simple agent
Ollama / MLX / llama.cpp / 云 API
Postgres / MinIO 可选
```

目标：

```text
Task -> Agent -> Sandbox -> Trajectory -> Reward -> Artifact
```

验证：

```text
能稳定跑 10~100 个 task
能生成完整 artifact
能复现失败
能统一不同 Agent Adapter
能保存 trajectory.jsonl
能计算 reward
```

---

## 阶段 2：Mac 控制面 + 云 GPU 推理

环境：

```text
MacBook Pro：
  控制面 / 开发 / 调度

云 GPU：
  SGLang / vLLM serving 开源模型
```

目标：

```text
Agent Harness 不再调 Claude/GPT
改为调你自己的开源模型 endpoint
```

验证：

```text
OpenAI-compatible API 接入
logprob 接入
多并发 rollout
模型版本切换
checkpoint serving
```

---

## 阶段 3：成功 trajectory 转 SFT 数据

目标：

```text
先不直接做 RL
把成功 trajectory 转成 SFT 数据
训练模型更稳定输出 action format
```

原因：

```text
开源模型一开始可能不能稳定遵守 tool call / action 格式
直接 RL 成本高、信号稀疏、调试困难
先 SFT 可以提升基础行为稳定性
```

---

## 阶段 4：云 GPU 验证训练闭环

环境：

```text
云 GPU：
  SGLang / vLLM
  AReaL / verl / OpenRLHF
  Qwen / DeepSeek / Llama Coder 小模型
```

目标：

```text
rollout -> reward -> train -> checkpoint -> redeploy -> eval
```

完整闭环：

```text
checkpoint-v1
  ↓
SGLang / vLLM serving
  ↓
Agent Harness rollout
  ↓
trajectory + reward
  ↓
RL Framework 训练
  ↓
checkpoint-v2
  ↓
重新部署 / 同步到 SGLang / vLLM
  ↓
重新评测
```

---

# 11. 本地开发环境推荐架构

## 11.1 单机 MacBook Pro MVP

```mermaid
flowchart TD
    A[CLI / UI] --> B[Go API Server]
    B --> C[Agent Harness]
    C --> D[Sandbox Adapter]
    D --> E[Docker / OrbStack / Colima Sandbox]
    C --> F[ModelProvider]
    F --> G[Ollama / MLX / llama.cpp / Cloud API]
    C --> H[Trajectory Recorder]
    C --> I[Verifier]
    H --> J[Local Files / MinIO]
    I --> K[Reward Result]
    B --> L[Postgres / SQLite]
```

---

## 11.2 本地目录建议

```text
agenticx/
├── cmd/
│   └── agenticx/
│       └── main.go
├── internal/
│   ├── api/
│   ├── harness/
│   ├── agent/
│   │   ├── adapter.go
│   │   ├── mini_swe.go
│   │   ├── openhands.go
│   │   └── simple_agent.go
│   ├── sandbox/
│   │   ├── sandbox.go
│   │   ├── docker.go
│   │   └── kubernetes.go
│   ├── model/
│   │   ├── provider.go
│   │   ├── openai_compatible.go
│   │   ├── ollama.go
│   │   └── mock.go
│   ├── trajectory/
│   │   ├── recorder.go
│   │   ├── event.go
│   │   └── processor.go
│   ├── verifier/
│   │   ├── verifier.go
│   │   └── shell.go
│   ├── reward/
│   └── artifact/
├── configs/
│   ├── local-mini-swe.yaml
│   └── local-simple-agent.yaml
├── runs/
│   └── run-001/
│       ├── task.json
│       ├── trajectory.jsonl
│       ├── stdout.log
│       ├── stderr.log
│       ├── patch.diff
│       └── reward.json
└── docs/
```

---

## 11.3 本地最小技术栈

```text
语言：
  Go

Sandbox：
  Docker / OrbStack / Colima / Lima

Agent：
  simple-agent
  mini-SWE-agent

Model：
  cloud API
  Ollama
  MLX
  llama.cpp

Storage：
  local filesystem
  SQLite / Postgres
  MinIO 可选

Observability：
  stdout / jsonl
  OpenTelemetry 可选
```

---

# 12. 云 GPU 验证训练闭环推荐架构

```mermaid
flowchart TD
    A[MacBook Pro Dev Machine] --> B[Go Control Plane]
    B --> C[Rollout API]
    C --> D[Agent Harness Worker]
    D --> E[Sandbox Cluster / Docker / K8s]
    D --> F[SGLang / vLLM on Cloud GPU]
    D --> G[Trajectory Store]
    D --> H[Verifier Worker]
    H --> I[Reward]
    G --> J[RL Framework: verl / AReaL / OpenRLHF]
    I --> J
    J --> K[New Checkpoint]
    K --> L[Model Registry / Object Storage]
    L --> M[Deploy New Checkpoint to SGLang / vLLM]
    M --> F
```

推荐云 GPU 阶段：

```text
单卡验证：
  1 x RTX 4090 / RTX 5090 / L40S / A100

小规模多卡：
  4 x L40S / A100
  8 x A100 / H100

真实大规模：
  多节点 H100 / H200 / B200 级别
```

第一阶段只建议从小模型开始：

```text
1.5B
3B
7B
```

---

# 13. Go 平台抽象建议

## 13.1 ModelProvider 抽象

不要把平台绑定到 SGLang / vLLM / Ollama。

```go
type ModelProvider interface {
    Chat(ctx context.Context, req ChatRequest) (*ChatResponse, error)
    Complete(ctx context.Context, req CompleteRequest) (*CompleteResponse, error)
    LogProbs(ctx context.Context, req LogProbRequest) (*LogProbResponse, error)
}
```

所有模型后端尽量统一为：

```text
OpenAI-compatible endpoint
```

这样可以同时适配：

```text
SGLang
vLLM
Ollama
LM Studio
云 API
Mock Model
```

---

## 13.2 SandboxProvider 抽象

```go
type SandboxProvider interface {
    Create(ctx context.Context, req CreateSandboxRequest) (Sandbox, error)
}
```

```go
type Sandbox interface {
    Exec(ctx context.Context, cmd ExecRequest) (*ExecResult, error)
    WriteFile(ctx context.Context, path string, content []byte) error
    ReadFile(ctx context.Context, path string) ([]byte, error)
    Diff(ctx context.Context) (*Patch, error)
    Destroy(ctx context.Context) error
}
```

本地阶段：

```text
docker
local process
```

后续阶段：

```text
kubernetes
firecracker
remote workspace
daytona
```

---

## 13.3 Rollout API 抽象

```go
type RolloutService interface {
    Run(ctx context.Context, req RolloutRequest) (*RolloutResult, error)
}
```

```go
type RolloutRequest struct {
    Task      TaskSpec
    Agent     AgentSpec
    Model     ModelSpec
    Sandbox   SandboxSpec
    Verifier  VerifierSpec
    Limits    LimitsSpec
}
```

```go
type RolloutResult struct {
    RunID         string
    Status        string
    Reward        float64
    TrajectoryURI string
    PatchURI      string
    Metrics       RolloutMetrics
}
```

---

## 13.4 Trajectory 版本化

每条 trajectory 应记录：

```text
policy_version
checkpoint_id
model_name
tokenizer_version
prompt_template_version
agent_version
sandbox_image
task_version
verifier_version
sampling_params
```

这样后续接 RL 框架时，可以知道：

```text
这条 trajectory 是哪个模型版本产生的
用的什么 prompt 模板
用的什么 agent 版本
用的什么 sandbox 镜像
reward 是哪个 verifier 算出来的
```

---

# 14. 配置示例

## 14.1 本地使用 Ollama / OpenAI-compatible Provider

```yaml
apiVersion: agenticx.dev/v1
kind: AgentRun
metadata:
  name: local-mini-swe-demo

spec:
  task:
    type: terminal
    instruction: |
      Fix the failing test in the repository.
    repo: https://github.com/example/demo-repo.git
    baseCommit: main

  agent:
    type: simple-agent
    maxTurns: 20

  model:
    provider: openai-compatible
    baseUrl: http://localhost:11434/v1
    name: qwen2.5-coder:7b
    temperature: 0.2
    topP: 0.95

  sandbox:
    type: docker
    image: ubuntu:22.04
    workspace: /workspace
    cpu: "4"
    memory: "8Gi"
    timeoutSeconds: 1800

  recorder:
    trajectoryFormat: jsonl
    captureStdout: true
    captureStderr: true
    captureFilesystemDiff: true

  verifier:
    type: shell
    command:
      - bash
      - -lc
      - go test ./...

  reward:
    type: pass_fail
    success: 1.0
    failure: 0.0
```

---

## 14.2 本地使用云 API

```yaml
apiVersion: agenticx.dev/v1
kind: AgentRun
metadata:
  name: cloud-model-local-sandbox-demo

spec:
  task:
    type: swe
    benchmark: custom
    instruction: |
      Fix the issue described in problem_statement.md.
    repo: https://github.com/example/demo-repo.git
    baseCommit: abc123

  agent:
    type: mini-swe-agent
    maxTurns: 50

  model:
    provider: openai-compatible
    baseUrl: https://api.example.com/v1
    name: strong-coding-model
    temperature: 0.7
    topP: 0.95

  sandbox:
    type: docker
    image: python:3.11
    workspace: /workspace
    timeoutSeconds: 1800

  verifier:
    type: shell
    command:
      - bash
      - -lc
      - pytest tests/

  reward:
    type: pass_fail
```

---

## 14.3 云 GPU 使用 SGLang / vLLM

```yaml
apiVersion: agenticx.dev/v1
kind: AgentRun
metadata:
  name: gpu-open-model-rollout-demo

spec:
  task:
    benchmark: swe-bench
    instanceId: django__django-12345

  agent:
    type: mini-swe-agent
    maxTurns: 50

  model:
    provider: openai-compatible
    baseUrl: http://sglang-qwen-v1.default.svc.cluster.local/v1
    name: qwen-coder-7b-checkpoint-v1
    temperature: 0.7
    topP: 0.95
    logprobs: true

  sandbox:
    type: kubernetes
    image: agenticx/swe-sandbox:py311
    workspace: /workspace
    cpu: "4"
    memory: "8Gi"
    timeoutSeconds: 1800

  recorder:
    trajectoryFormat: jsonl
    captureLogprobs: true
    captureFilesystemDiff: true

  verifier:
    type: swe-bench
    cleanRoom: true
    timeoutSeconds: 1200

  reward:
    type: pass_fail
    success: 1.0
    failure: 0.0
```

---

## 14.4 RLExperiment 示例

```yaml
apiVersion: agenticx.dev/v1
kind: RLExperiment
metadata:
  name: qwen-coder-swe-rl-v1

spec:
  dataset:
    type: swe-bench
    split: train
    maxTasks: 10000

  rollout:
    parallelism: 256

    agent:
      type: mini-swe-agent
      maxTurns: 50

    model:
      provider: openai-compatible
      baseUrl: http://sglang-router.default.svc.cluster.local/v1
      name: qwen-coder-7b-rl-latest
      temperature: 0.7
      topP: 0.95
      logprobs: true

    sandbox:
      type: kubernetes
      image: agenticx/swe-sandbox:py311
      cpu: "4"
      memory: "8Gi"
      timeoutSeconds: 1800

  verifier:
    type: swe-bench
    cleanRoom: true
    timeoutSeconds: 1200

  reward:
    type: pass_fail
    success: 1.0
    failure: 0.0

  training:
    framework: verl
    algorithm: grpo
    baseModel: Qwen/Qwen2.5-Coder-7B
    referenceModel: Qwen/Qwen2.5-Coder-7B
    checkpointEvery: 100
    maxIterations: 1000

  storage:
    trajectoryStore: s3://agenticx/trajectories/
    artifactStore: s3://agenticx/artifacts/
    checkpointStore: s3://agenticx/checkpoints/
```

---

# 15. 最终建议

当前最优路径：

```text
不要急着买 GPU 机器
不要把 Mac mini 堆成训练集群
先用 Mac 搭建 Agentic Infra 控制面
用云 API 或本地小模型验证 Agent Harness
再租云 GPU 验证 SGLang / vLLM
最后再接 AReaL / verl / OpenRLHF 做小规模 RL
```

推荐组合：

```text
本地：
  MacBook Pro M4 48GB 足够

本地模型：
  Ollama / MLX / llama.cpp 做接口验证

训练 GPU：
  先不买，后续租

未来如果长期训练：
  再考虑 Linux + NVIDIA GPU 工作站
```

推理选型：

```text
本地开发：
  Ollama / MLX / llama.cpp / 云 API

云 GPU 推理：
  vLLM 作为通用安全牌
  SGLang 作为 Agentic RL / structured generation 重点研究

平台抽象：
  统一 OpenAI-compatible ModelProvider
```

训练选型：

```text
第一阶段：
  暂时不训练，只导出 trajectory / SFT 数据

第二阶段：
  TRL / Unsloth / Axolotl 做 SFT / LoRA / QLoRA

第三阶段：
  verl 做通用 RL / GRPO / PPO 实验

第四阶段：
  AReaL 做异步 Agentic RL 深入

备选：
  OpenRLHF 做 Ray + vLLM + RLHF 路线
```

最终一句话：

> **现在用 MBP M4 48GB 把 Agent Harness / Sandbox / Trajectory / Reward 全链路做扎实；GPU 只在你要验证 SGLang/vLLM serving 和 AReaL/verl/OpenRLHF 训练更新 checkpoint 时租。**
