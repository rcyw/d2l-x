# Agent Harness 基础设施模式：沙箱编排、模型路由与 Agent 适配

> 本文是 `agent-harness-architecture-patterns.md` 的姊妹篇。
> 前者聚焦 Harness 的逻辑模型（二阶段闭环、数据契约、Git 协议层），
> 本文聚焦 Harness 的基础设施实现：如何编排远程沙箱、如何让沙箱内 Agent 安全访问
> LLM API、如何适配不同 Agent CLI、如何暴露 HTTP 服务。

## 核心问题

当 Harness 从本地 Docker 容器扩展到远程沙箱集群时，需要额外回答：

1. 沙箱在哪里创建？如何管理生命周期？
2. 沙箱内的 Agent 如何安全调用外部 LLM API？
3. 如何适配不同的 Agent 实现（Claude Code、Codex、自研 Agent）？
4. 如何把试验编排暴露为可编程 API？
5. 如何标准化结果产出和上传？

## 总体分层

```mermaid
flowchart TB
    subgraph entry [入口层]
        CLI["CLI (本地/CI)"]
        API["HTTP API (服务化)"]
    end

    subgraph orchestration [编排层]
        Trial["Trial 生命周期管理"]
        Config["Config 解析与组装"]
    end

    subgraph plugin [插件层]
        EnvPlugin["Environment 插件"]
        AgentPlugin["Agent 插件"]
        ProxyPlugin["Model Proxy"]
    end

    subgraph infra [基础设施层]
        Sandbox["远程沙箱 (Daytona/Modal/E2B/...)"]
        ImageBuild["镜像构建服务"]
        ObjectStore["对象存储"]
        LLMUpstream["上游 LLM API"]
    end

    CLI --> Trial
    API --> Trial
    Trial --> Config
    Config --> EnvPlugin
    Config --> AgentPlugin
    Trial --> EnvPlugin
    Trial --> AgentPlugin
    AgentPlugin --> ProxyPlugin
    EnvPlugin --> Sandbox
    EnvPlugin --> ImageBuild
    ProxyPlugin --> LLMUpstream
    Trial --> ObjectStore
```

关键设计原则：

- 编排层不绑定具体沙箱实现。
- Agent 插件不关心沙箱如何创建，只通过 Environment 接口交互。
- 模型路由对 Agent CLI 透明——Agent 以为在直连 LLM API。

## 沙箱编排

### Environment 接口

无论底层沙箱是 Daytona Workspace、Modal Sandbox、E2B Sandbox 还是自建 K8s Pod，
上层编排只依赖统一接口：

```python
class BaseEnvironment:
    async def start(self, config: EnvironmentConfig) -> None: ...
    async def exec(self, command: str, cwd: str = None,
                   env: dict = None, timeout: int = 300) -> ExecResult: ...
    async def upload_file(self, local_path: str, remote_path: str) -> None: ...
    async def download_file(self, remote_path: str, local_path: str) -> None: ...
    async def is_alive(self) -> bool: ...
    async def destroy(self) -> None: ...
```

### 沙箱生命周期

```mermaid
stateDiagram-v2
    [*] --> Resolving: start()
    Resolving --> ImageReady: resolve_image()
    ImageReady --> Creating: sandbox.create()
    Creating --> Running: sandbox ready
    Running --> Running: keepalive heartbeat
    Running --> FileSync: upload task files
    FileSync --> AgentReady: prepare runtime dirs
    AgentReady --> Running: agent execution
    Running --> Destroying: destroy()
    Destroying --> [*]

    Running --> Failed: consecutive heartbeat failures
    Failed --> Destroying: cleanup
```

### 镜像解析策略

任务镜像的来源通常有优先级：

```mermaid
flowchart TD
    A["任务配置中指定 docker_image?"] -->|yes| B["使用指定镜像"]
    A -->|no| C["任务目录中存在 Dockerfile?"]
    C -->|yes| D["通过镜像构建服务 build + push"]
    C -->|no| E["使用集群默认镜像"]
    D --> B
```

关键细节：

- 镜像解析应在沙箱创建前完成，避免创建后发现镜像不存在。
- 构建服务（如 BuildKit）应支持缓存和并发，大规模评测时避免重复构建。
- 镜像 tag 建议绑定任务 hash，保证可复现。

### Keepalive 机制

远程沙箱通常有 TTL（Time To Live）机制。如果 Harness 进程崩溃，沙箱会自动回收。
但正常运行时需要定期续约：

```python
async def _keepalive_loop(self, interval: int = 300, max_failures: int = 3):
    failures = 0
    while True:
        await asyncio.sleep(interval)
        try:
            result = await self.exec("true", timeout=30)
            if result.exit_code == 0:
                failures = 0
            else:
                failures += 1
        except Exception:
            failures += 1

        if failures >= max_failures:
            raise SandboxUnhealthyError(
                f"Sandbox unhealthy after {failures} consecutive failures"
            )
```

设计要点：

- Keepalive 间隔要小于沙箱 TTL。
- 连续失败阈值不宜过小（网络抖动）也不宜过大（尽早发现问题）。
- 续约失败时应主动清理并标记试验为基础设施失败。

### 文件传输优化

批量评测中，文件传输可能成为瓶颈。优化手段：

| 策略 | 适用场景 |
| --- | --- |
| MD5 去重 | 避免重复上传已存在文件 |
| 分块传输 | 大文件拆分为固定大小 chunk |
| 压缩传输 | tar.gz 打包后整体传输 |
| 镜像内置 | 把代码预装进镜像，跳过运行时传输 |
| Manifest 对比 | 只传输变化的文件 |

典型实现思路：

```python
async def upload_directory(self, local_dir: str, remote_dir: str):
    manifest = self._compute_local_manifest(local_dir)
    remote_manifest = await self._get_remote_manifest(remote_dir)

    files_to_upload = [
        f for f in manifest
        if f.md5 != remote_manifest.get(f.path, {}).get("md5")
    ]

    for batch in chunk(files_to_upload, size=50):
        await asyncio.gather(*[
            self._upload_single(f, remote_dir) for f in batch
        ])
```

### 不同沙箱后端的对接

| 后端 | create | exec | file I/O | destroy |
| --- | --- | --- | --- | --- |
| Daytona | `POST /workspaces` | WebSocket exec | `PUT/GET /files` | `DELETE /workspaces/{id}` |
| Modal | `Sandbox.create()` | `sandbox.exec()` | volume mount | `sandbox.terminate()` |
| E2B | `Sandbox()` | `sandbox.process.start()` | `sandbox.filesystem.*` | `sandbox.kill()` |
| 自建 K8s | `kubectl run` / CRD | `kubectl exec` | `kubectl cp` | `kubectl delete pod` |
| 本地 Docker | `docker run` | `docker exec` | `docker cp` | `docker rm -f` |

适配层只需实现 `BaseEnvironment` 接口，编排层无需感知底层差异。

## 模型代理与 Reverse Tunnel

### 问题

沙箱通常有网络隔离——不允许直接访问外部 LLM API。即使允许，也存在：

- API Key 不应暴露在沙箱内。
- 需要统一路由和负载均衡。
- 需要捕获请求/响应用于 trajectory 和计费。
- 不同 Agent 使用不同 API 格式（Anthropic / OpenAI）。

### 解决方案：Host Proxy + Reverse Tunnel

```mermaid
sequenceDiagram
    participant Agent as Agent CLI (沙箱内)
    participant Tunnel as Reverse Tunnel
    participant Proxy as Model Proxy (Host)
    participant Router as 路由层
    participant LLM as 上游 LLM API

    Agent->>Tunnel: HTTP 请求 (127.0.0.1:8766)
    Tunnel->>Proxy: 转发到 Host
    Proxy->>Proxy: 记录请求 (capture)
    Proxy->>Router: 路由决策
    Router->>LLM: 转发请求
    LLM-->>Router: 响应 (streaming)
    Router-->>Proxy: 响应
    Proxy->>Proxy: 记录响应 (capture)
    Proxy-->>Tunnel: 返回响应
    Tunnel-->>Agent: HTTP 响应
```

### 架构拆解

```mermaid
flowchart LR
    subgraph sandbox [沙箱内]
        AgentCLI["Agent CLI"]
        EnvVar["ANTHROPIC_BASE_URL=\nhttp://127.0.0.1:8766/v1"]
    end

    subgraph tunnel [Tunnel 层]
        TunnelEndpoint["localhost:8766 (沙箱端)"]
        TunnelHost["localhost:PORT (Host 端)"]
    end

    subgraph host [Host 进程]
        ProxyServer["Model Proxy Server"]
        Capture["Capture Adapter"]
        RouteConfig["Route Config"]
    end

    subgraph upstream [上游]
        OctoGW["内部网关"]
        DirectAPI["Direct LLM API"]
    end

    AgentCLI --> EnvVar
    EnvVar --> TunnelEndpoint
    TunnelEndpoint --> TunnelHost
    TunnelHost --> ProxyServer
    ProxyServer --> Capture
    ProxyServer --> RouteConfig
    RouteConfig --> OctoGW
    RouteConfig --> DirectAPI
```

### 关键实现细节

**1. 环境变量注入**

Agent CLI 不知道自己在被代理。通过改写标准环境变量实现透明代理：

```python
def get_proxy_env_vars(tunnel_port: int = 8766) -> dict:
    base_url = f"http://127.0.0.1:{tunnel_port}"
    return {
        "ANTHROPIC_BASE_URL": f"{base_url}/anthropic/v1",
        "OPENAI_BASE_URL": f"{base_url}/openai/v1",
        "OPENAI_API_KEY": "proxy-managed",
        "ANTHROPIC_API_KEY": "proxy-managed",
    }
```

**2. Tunnel 建立**

Tunnel 将沙箱内的 localhost 端口映射到 Host 进程。实现方式取决于沙箱后端：

| 后端 | Tunnel 实现 |
| --- | --- |
| SSH-based sandbox | SSH remote port forwarding (`-R`) |
| gRPC sandbox SDK | SDK 内置 port-forward |
| Daytona | Workspace port-forward API |
| Modal | Volume + sidecar 或 network namespace |
| E2B | `sandbox.open_port()` |

**3. Capture Adapter**

代理层拦截所有请求/响应，用于：

- 生成 ATIF 标准 trajectory（包含 tool definitions）
- 统计 token 用量和成本
- 审计和合规日志
- 限流和熔断

```python
class CaptureAdapter:
    def __init__(self):
        self.messages: list[dict] = []

    async def on_request(self, request: dict) -> dict:
        self.messages.append({"role": "request", "content": request, "ts": now()})
        return request

    async def on_response(self, response: dict) -> dict:
        self.messages.append({"role": "response", "content": response, "ts": now()})
        return response

    def to_trajectory(self) -> list[dict]:
        """Convert captured messages to ATIF trajectory format."""
        ...
```

**4. 路由策略**

```python
class ModelRoute:
    """Route model requests to different backends."""

    def resolve(self, model: str, route: str) -> UpstreamConfig:
        if route == "gateway":
            return UpstreamConfig(base_url=GATEWAY_URL, auth=gateway_token())
        elif route == "direct":
            return UpstreamConfig(base_url=provider_url(model), auth=api_key(model))
        else:
            raise UnknownRouteError(route)
```

### 为什么不直接在沙箱内配 API Key？

| 考量 | 直接配 Key | Proxy + Tunnel |
| --- | --- | --- |
| 安全性 | Key 暴露在沙箱，Agent 可读取 | Key 仅在 Host，沙箱不可见 |
| 统一路由 | 每个沙箱独立配置 | Host 集中管理 |
| Trajectory 捕获 | 需要在沙箱内实现 | Proxy 层天然拦截 |
| 限流/计费 | 分散在各沙箱 | 集中在 Proxy |
| Agent 兼容性 | 需要 Agent 支持自定义 base_url | 对 Agent 完全透明 |
| 网络隔离 | 需要开放外网出口 | 只需 Tunnel 端口 |

## Agent 适配器模式

### 问题

不同 Agent CLI 有不同的：

- 安装方式（npm、pip、二进制）
- 启动命令和参数
- 环境变量要求
- 任务输入格式
- Trajectory 输出格式

### 适配器接口

```python
class BaseInstalledAgent:
    async def install(self, environment: BaseEnvironment) -> None:
        """Install agent CLI in sandbox."""
        ...

    async def run(self, instruction: str, environment: BaseEnvironment,
                  context: AgentContext) -> None:
        """Run agent with task instruction."""
        ...

    def get_trajectory(self) -> list[dict]:
        """Return captured trajectory in standard format."""
        ...
```

### Mixin 组合模式

不同沙箱后端有共性的运行时准备逻辑（代理启动、tunnel 配置、包镜像等），
适合通过 Mixin 复用：

```mermaid
classDiagram
    class BaseInstalledAgent {
        <<abstract>>
        +install(env)
        +run(instruction, env, ctx)
        +get_trajectory()
    }

    class SandboxRuntimeMixin {
        +start_model_proxy()
        +setup_reverse_tunnel()
        +configure_package_mirrors()
        +inject_env_vars()
        +patch_trajectory_from_capture()
    }

    class ClaudeCodeAdapter {
        +install(env)
        +run(instruction, env, ctx)
    }

    class CodexAdapter {
        +install(env)
        +run(instruction, env, ctx)
    }

    class CustomAgent {
        +install(env)
        +run(instruction, env, ctx)
    }

    BaseInstalledAgent <|-- ClaudeCodeAdapter
    BaseInstalledAgent <|-- CodexAdapter
    BaseInstalledAgent <|-- CustomAgent
    SandboxRuntimeMixin <|-- ClaudeCodeAdapter
    SandboxRuntimeMixin <|-- CodexAdapter
    SandboxRuntimeMixin <|-- CustomAgent
```

### 适配器实现骨架

```python
class ClaudeCodeAdapter(SandboxRuntimeMixin, BaseInstalledAgent):

    async def install(self, environment: BaseEnvironment) -> None:
        # Try preinstalled first
        result = await environment.exec("which claude", timeout=10)
        if result.exit_code == 0:
            return

        # Install via npm
        await environment.exec(
            "npm install -g @anthropic-ai/claude-code",
            timeout=120
        )

    async def run(self, instruction: str, environment: BaseEnvironment,
                  context: AgentContext) -> None:
        env_vars = await self._get_proxy_env_vars(environment)

        await environment.exec(
            f'claude --print "{instruction}"',
            env=env_vars,
            timeout=context.max_runtime_seconds,
        )
```

### Agent 注册表

CLI 或 API 通过注册表查找适配器：

```python
AGENT_REGISTRY = {
    "claude-code": AgentSpec(
        import_path="adapters.claude_code:ClaudeCodeAdapter",
        provider="anthropic",
    ),
    "codex": AgentSpec(
        import_path="adapters.codex:CodexAdapter",
        provider="openai",
    ),
    "custom-agent": AgentSpec(
        import_path="adapters.custom:CustomAgent",
        provider="custom",
    ),
}
```

## HTTP 服务层

### 为什么需要 HTTP API？

CLI 适合本地开发和 CI，但生产环境需要：

- 并发控制和队列管理
- 实时进度反馈（SSE）
- 统一的结果收集和上传
- 健康检查和可观测性
- 与调度系统集成

### API 设计

```mermaid
sequenceDiagram
    participant Client as 调度系统
    participant API as Harness API
    participant Engine as 执行引擎
    participant Trial as Trial 生命周期

    Client->>API: POST /execute (任务配置)
    API-->>Client: SSE stream 开始
    API->>Engine: 创建执行
    API-->>Client: event: accepted

    Engine->>Trial: 准备环境
    API-->>Client: event: preparing

    Trial->>Trial: 创建沙箱 + 安装 Agent
    API-->>Client: event: setup

    Trial->>Trial: Agent 执行
    API-->>Client: event: running

    Trial->>Trial: 验证
    API-->>Client: event: verifying

    Trial->>Trial: 收集结果
    API-->>Client: event: collecting

    Engine->>API: 上传产出物
    API-->>Client: event: uploading

    API-->>Client: event: completed (result_url)
```

### SSE 事件协议

```mermaid
flowchart LR
    A[accepted] --> B[preparing]
    B --> C[setup]
    C --> D[running]
    D --> E[verifying]
    E --> F[collecting]
    F --> G[uploading]
    G --> H[completed]
    D --> X[failed]
    E --> X
    F --> X
    G --> X
```

每个事件携带结构化 payload：

```json
{
  "phase": "running",
  "elapsed_seconds": 45,
  "agent_steps": 12,
  "metadata": {}
}
```

终态事件：

```json
{
  "phase": "completed",
  "result_url": "oss://bucket/path/result.json",
  "verifier_result": {"reward": 1.0, "tests_passed": 5, "tests_total": 5},
  "metrics": {"input_tokens": 12000, "output_tokens": 3400, "cost_usd": 0.08}
}
```

### 并发控制

```python
class ConcurrencyLimiter:
    def __init__(self, max_concurrent: int = 128):
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._active = 0

    async def acquire(self) -> bool:
        if self._active >= self._semaphore._value:
            return False
        await self._semaphore.acquire()
        self._active += 1
        return True

    def release(self):
        self._active -= 1
        self._semaphore.release()
```

超出并发限制时返回 503，让调度层负责重试和排队。

### 执行模式

| 模式 | 说明 | 适用场景 |
| --- | --- | --- |
| SDK (in-process) | 在 API 进程内直接调用 Trial | 低延迟，简单部署 |
| Subprocess | Shell out 到 CLI | 隔离性好，适合重量级任务 |
| Worker Queue | 发送到后台 Worker | 大规模批量，解耦 API 和执行 |
| Demo/Mock | 本地模拟 | 开发和测试 |

## 结果标准化与上传

### 标准产出目录

无论通过 CLI 还是 API 执行，最终产出应归一化为统一布局：

```
output/
├── config.json             # 试验配置快照
├── result.json             # 最终结果（最后写入，作为完成标记）
├── agent/
│   ├── trajectory.json     # ATIF 标准 Agent 轨迹
│   └── messages.jsonl      # 原始 LLM 对话
├── verifier/
│   ├── reward.txt          # 验证分数
│   ├── stdout.txt          # 验证 stdout
│   └── stderr.txt          # 验证 stderr
├── artifacts/
│   ├── model.patch         # 候选代码变更
│   └── ...                 # 其他产出物
└── metadata.json           # 运行环境信息
```

### 上传策略

关键原则：`result.json` 最后上传，作为"试验已完成"的原子标记。

```mermaid
sequenceDiagram
    participant Engine as 执行引擎
    participant Layout as 布局构建器
    participant Store as 对象存储

    Engine->>Layout: build_layout(trial_output)
    Layout->>Store: upload config.json
    Layout->>Store: upload agent/trajectory.json
    Layout->>Store: upload verifier/*
    Layout->>Store: upload artifacts/*
    Layout->>Store: upload metadata.json
    Layout->>Store: upload result.json (最后)
    Store-->>Engine: output_url
```

下游消费者只需检查 `result.json` 是否存在即可判断试验是否完成。
避免了部分上传导致的中间状态消费。

## Trajectory 捕获

### 数据来源

Agent trajectory 的数据来源通常有两个：

1. **Agent CLI 原生输出**：部分 Agent 自己输出 trajectory（如 SWE-Agent 的 `traj.json`）
2. **Proxy 捕获**：从 Model Proxy 拦截的请求/响应中重建

### 从 Proxy 捕获重建 Trajectory

```mermaid
flowchart TD
    A["Proxy 捕获 request/response 对"] --> B["解析 messages 和 tool_calls"]
    B --> C["匹配 tool_use 和 tool_result"]
    C --> D["补充 tool definitions"]
    D --> E["标准化为 ATIF 格式"]
    E --> F["写入 trajectory.json"]
```

优势：

- 无需 Agent 适配——任何 Agent 只要发 HTTP 请求就能被捕获。
- 统一格式——不同 Agent 的输出归一化为同一 schema。
- 完整性——即使 Agent 崩溃，已发送的请求仍然被记录。

### ATIF Trajectory 结构示例

```json
[
  {
    "role": "user",
    "content": "Task instruction...",
    "timestamp": "2025-01-01T00:00:00Z"
  },
  {
    "role": "assistant",
    "content": "Let me look at the code...",
    "tool_calls": [
      {
        "id": "call_001",
        "type": "function",
        "function": {
          "name": "bash",
          "arguments": "{\"command\": \"find . -name '*.py' | head -20\"}"
        }
      }
    ],
    "timestamp": "2025-01-01T00:00:01Z"
  },
  {
    "role": "tool",
    "tool_call_id": "call_001",
    "content": "./src/main.py\n./src/utils.py\n...",
    "timestamp": "2025-01-01T00:00:02Z"
  }
]
```

## 生产部署考量

### 部署架构

```mermaid
flowchart TB
    subgraph lb [负载均衡]
        LB["Nginx / Gateway"]
    end

    subgraph svc [服务实例]
        API1["Harness API #1"]
        API2["Harness API #2"]
        APIx["Harness API #N"]
    end

    subgraph infra [基础设施]
        SandboxPool["沙箱资源池"]
        Registry["镜像仓库"]
        OSS["对象存储"]
        Config["配置中心"]
    end

    LB --> API1
    LB --> API2
    LB --> APIx
    API1 --> SandboxPool
    API2 --> SandboxPool
    APIx --> SandboxPool
    SandboxPool --> Registry
    API1 --> OSS
    API2 --> OSS
    APIx --> OSS
    API1 --> Config
```

### 关键运维指标

| 指标 | 含义 | 告警阈值参考 |
| --- | --- | --- |
| 并发试验数 | 当前活跃执行 | > 80% 最大并发 |
| 沙箱创建延迟 | 环境启动耗时 | p99 > 60s |
| 沙箱创建失败率 | 资源不足或后端异常 | > 5% |
| Proxy 请求延迟 | Model Proxy 转发耗时 | p99 > 30s |
| 试验完成率 | 成功完成 / 总提交 | < 90% |
| 平均试验耗时 | 端到端时间 | 根据任务类型设定 |

### 优雅关闭

服务关闭时需要等待活跃试验完成或安全中断：

```python
async def graceful_shutdown(timeout: int = 300):
    # Stop accepting new requests
    server.stop_accepting()

    # Wait for active trials to complete
    try:
        await asyncio.wait_for(
            wait_all_trials_complete(),
            timeout=timeout
        )
    except asyncio.TimeoutError:
        # Force cleanup remaining sandboxes
        await force_destroy_all_sandboxes()
```

## 设计原则总结

1. **接口与实现分离**：编排层只依赖 `BaseEnvironment` 和 `BaseInstalledAgent`，
   不绑定具体沙箱或 Agent CLI。

2. **模型访问透明化**：Agent 不知道自己被代理，通过环境变量 + Tunnel 实现无感代理。

3. **安全默认**：API Key 不进沙箱，网络默认隔离，只开放 Tunnel 端口。

4. **生命周期显式管理**：Keepalive 保证沙箱存活，失败检测保证及时清理。

5. **适配器 + Mixin**：Agent 差异封装在适配器中，公共逻辑通过 Mixin 复用。

6. **结果原子性**：`result.json` 最后写入，下游只看它判断是否完成。

7. **Proxy 即观测**：模型代理层天然提供 trajectory 捕获、计费、审计能力。

8. **渐进式扩展**：CLI 先跑通 → HTTP API 服务化 → 并发控制 → 分布式调度。

## 与沙箱平台的对接参考

| 平台 | 定位 | 对接要点 |
| --- | --- | --- |
| Daytona | 开发环境即服务 | REST API 管理 Workspace，内置 Git 集成 |
| Modal | Serverless 计算 | Python SDK，按秒计费，Volume 持久化 |
| E2B | AI Agent 沙箱 | 专为 Agent 设计，内置文件系统和进程 API |
| Fly.io Machines | 轻量 MicroVM | REST API，亚秒启动，适合短任务 |
| 自建 K8s | 完全可控 | CRD + Operator，适合大规模和特殊隔离需求 |

无论选择哪个平台，核心是实现 `BaseEnvironment` 的 5 个方法：
`start`、`exec`、`upload_file`、`download_file`、`destroy`。
其余差异封装在适配层内部。

## 实现 Checklist

### 第一阶段：单后端跑通

- [ ] 实现一个 `BaseEnvironment` 适配（推荐从 Docker 或 E2B 开始）
- [ ] 实现一个 Agent 适配器
- [ ] Host 侧 Model Proxy 能代理请求
- [ ] Tunnel 能让沙箱内 Agent 访问 Proxy
- [ ] 端到端跑通一个任务

### 第二阶段：可运维

- [ ] Keepalive 和超时清理
- [ ] Trajectory 从 Proxy 捕获
- [ ] 结果标准化上传
- [ ] 错误分桶和日志

### 第三阶段：服务化

- [ ] HTTP API + SSE
- [ ] 并发控制
- [ ] 健康检查
- [ ] 优雅关闭

### 第四阶段：多后端

- [ ] 第二个 Environment 适配（如从 Docker 到 Daytona/Modal）
- [ ] 第二个 Agent 适配器
- [ ] 多路由策略
- [ ] 按任务类型选择后端
