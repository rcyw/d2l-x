# Agent RL 默认能力与前沿模型 Release Benchmark 调研

> 版本：2026-05-13  
> 目标：整理 DeepSeek、Claude、GPT、Kimi、Gemini、MiniMax 等模型 release / model card / technical report 中公开声称或引用的 benchmark，并把这些 benchmark 映射成后续可在 AKernel / Sandbox / LLM Tunnel 上沉淀的默认 Agent RL 环境。  
> 口径：优先记录官方 release、model card、官方 GitHub / Hugging Face model card、benchmark 官方页面。不同模型的分数通常依赖 agent scaffold、tool set、thinking/effort mode、上下文预算、重试次数、timeout、资源规格和 prompt，因此本文把它们视为“模型 + agent harness + 工具 + 环境”的系统指标，而不是裸模型能力的直接可比排行榜。

---

## 文档索引

### 系列文档导航

- [专题总索引](../README.md)
- [Agent Harness 与 Benchmark 生态](README.md)
- [Agent Benchmark / Agentic RL Infra 基础概念学习笔记](agent-benchmark-agentic-rl-infra-notes.md)
- [Harbor、Terminal-Bench 与 Agentic RL：整理笔记](harbor-terminal-bench-agentic-rl-notes.md)

### 本文章节导航

- 0. 结论摘要
- 1. Source Index：本次调研的主要链接
- 2. Benchmark 能力谱系
- 3. 各家模型 release 中出现的 benchmark 和分数
- 4. Benchmark Registry：建议纳入 AKernel 的默认环境
- 5. AKernel 中建议的统一 Benchmark Schema
- 6. 统一 Trajectory Schema 建议
- 7. Reward 设计建议
- 8. Benchmark Harness 差异：必须记录，否则分数不可比
- 9. 对 AKernel 产品定位的建议
- 10. 建议优先收集的 benchmark 元数据
- 11. 推荐的初始 benchmark.yaml
- 12. 风险与注意事项
- 13. 一句话总结

---

## 0. 结论摘要

最近一批前沿模型的 release 文档已经明显从传统的 MMLU / GPQA / 数学 / HumanEval，转向更接近真实工作的 **Agentic Benchmark**。这些 benchmark 不只是问答，而是要求模型在有状态环境里长期行动：读代码、改仓库、跑测试、用 terminal、浏览网页、调用 API / MCP 工具、操作 GUI、生成 Office deliverables、完成多小时甚至多天的任务。

对 AKernel 这类面向 Agent 的底层 Infra 来说，最值得沉淀的是一套 **Default Agent RL Pack**：

1. **SWE Repair Pack**：SWE-bench Verified / Pro / Multilingual / Multimodal / Multi-SWE-Bench。
2. **Terminal Pack**：Terminal-Bench 2.0 / 2.1、NL2Repo、DevOps/SRE/ML/data terminal tasks。
3. **Tool / MCP Pack**：MCP Atlas、Toolathlon、τ²-bench、MCPMark、SkillsBench、Claw Eval。
4. **Web Research Pack**：BrowseComp、BrowseComp-Zh、DeepSearchQA、WideSearch、RISE、HLE with tools。
5. **Computer Use Pack**：OSWorld / OSWorld-Verified、AndroidWorld、browser/editor/terminal mixed tasks。
6. **Product Delivery Pack**：VIBE / VIBE-Pro、Kimi Design Bench、QwenWebBench、WebDev Arena-like tasks。
7. **Office / Economic Work Pack**：GDPval、GDPval-AA/MM、OfficeQA / OfficeQA Pro、FinanceAgent、BigLaw Bench、MEWC。
8. **Long-Horizon Pack**：MRCR、Graphwalks、CorpusQA 1M、Vending-Bench 2、multi-hour SWE、multi-day worklog。
9. **Multimodal Document Pack**：MMMU-Pro、OmniDocBench、CharXiv、OCRBench、MathVision、Video-MMMU。
10. **Multi-Agent / Swarm Pack**：agent swarm、subagents、Agent Teams、coordinator-worker、role-constrained collaboration。

最关键的工程抽象不是“benchmark 名字”，而是：

```yaml
benchmark_id:
capability:
sandbox_image:
agent_image:
harness:
tool_contract:
observation_schema:
action_schema:
reward_components:
trace_schema:
budget_policy:
reproducibility:
```

---

## 1. Source Index：本次调研的主要链接

### 1.1 模型 release / model card / technical report

| 模型 / 系列 | 官方链接 | 本文关注点 |
|---|---|---|
| OpenAI GPT-5.5 | https://openai.com/index/introducing-gpt-5-5/ | Agentic coding、SWE-Bench Pro、Terminal-Bench 2.0、GDPval、OSWorld-Verified、MCP Atlas、Toolathlon、τ²-bench Telecom、OfficeQA Pro、FinanceAgent |
| OpenAI GPT-5.4 | https://openai.com/index/introducing-gpt-5-4/ | Coding、professional work、computer use、tool use、long context；GPT-5.4 的 benchmark table |
| Anthropic Claude Opus 4.7 | https://www.anthropic.com/news/claude-opus-4-7 | Coding autonomy、CursorBench、Rakuten-SWE-Bench、OfficeQA Pro、BigLaw Bench、Finance Agent、GDPval-AA、file-system memory、xhigh effort |
| Anthropic Claude Sonnet 4.5 | https://www.anthropic.com/news/claude-sonnet-4-5 | SWE-bench Verified、OSWorld、computer use、long-running tasks |
| DeepSeek V4-Pro | https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro | 1M context、Non-think / Think High / Think Max、Terminal-Bench 2.0、SWE Verified / Pro / Multilingual、BrowseComp、MCPAtlas、Toolathlon、MRCR 1M、CorpusQA 1M |
| Gemini 3.1 Pro | https://deepmind.google/models/gemini/pro/ | Terminal-Bench 2.0、SWE-Bench Verified / Pro、APEX-Agents、GDPval-AA、τ²-bench、MCP Atlas、BrowseComp、MMMU-Pro、MRCR v2、1M context、tool use |
| Gemini 3.1 Pro Model Card | https://deepmind.google/models/model-cards/gemini-3-1-pro/ | 输入输出、1M context、64K output、multimodal、distribution channels |
| Kimi K2.6 | https://www.kimi.com/blog/kimi-k2-6 | Long-horizon coding、agent swarm、Terminal-Bench 2.0、SWE-Bench Pro / Multilingual / Verified、Toolathlon、MCPMark、BrowseComp、DeepSearchQA、WideSearch、OSWorld-Verified、Kimi Design Bench |
| MiniMax M2.7 | https://github.com/MiniMax-AI/MiniMax-M2.7 | SWE-Pro、SWE Multilingual、Multi SWE Bench、VIBE-Pro、Terminal Bench 2、NL2Repo、GDPval-AA、Toolathlon、MM Claw、Agent Teams、Skills |
| MiniMax M2.5 | https://www.minimax.io/news/minimax-m25 | SWE-Bench Verified、Multi-SWE-Bench、BrowseComp、VIBE-Pro、office work、Forge agent-native RL framework、RL scaling、trajectory-based reward |
| MiniMax VIBE Bench | https://www.minimax.io/news/why-we-built-vibe-bench-rethinking-evaluation-for-real-work | Full-stack application evaluation、real execution environment、interaction logic、visual presentation |
| Qwen3.6-27B | https://huggingface.co/Qwen/Qwen3.6-27B | Agentic coding、SWE-bench Verified / Pro / Multilingual、Terminal-Bench 2.0、SkillsBench、QwenWebBench、NL2Repo、Claw-Eval、AndroidWorld |
| GLM-5 | https://docs.z.ai/guides/llm/glm-5 | Agentic Engineering、SWE-bench Verified、Terminal-Bench 2.0、BrowseComp、MCP-Atlas、τ²-bench、long-horizon tasks |
| GLM-5.1 | https://docs.z.ai/guides/llm/glm-5.1 | SWE-Bench Pro、8-hour sustained execution、long-horizon coding、engineering optimization、Office productivity |

### 1.2 Benchmark 官方链接 / 论文 / 仓库

| Benchmark | 链接 | 备注 |
|---|---|---|
| SWE-bench Leaderboards | https://www.swebench.com/ | Verified、Multilingual、Lite、Full、Multimodal |
| SWE-bench Verified | https://www.swebench.com/verified.html | 500 个人工筛选实例 |
| SWE-bench Multilingual | https://www.swebench.com/multilingual.html | 300 个任务，42 个 repo，9 种语言 |
| SWE-bench Pro Public | https://labs.scale.com/leaderboard/swe_bench_pro_public | 更长周期、更企业级的软件工程任务 |
| SWE-bench Pro Dataset | https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro | ScaleAI SWE-bench Pro 数据集 |
| Terminal-Bench | https://www.tbench.ai/ | Terminal-Bench 2.0 / 2.1 |
| Terminal-Bench 2.0 tasks | https://www.tbench.ai/benchmarks/terminal-bench-2 | 89 个 terminal tasks |
| OSWorld | https://os-world.github.io/ | Real computer environment for multimodal agents |
| OSWorld-Verified | https://xlang.ai/blog/osworld-verified | OSWorld 的可靠性增强版本 |
| MCP-Atlas paper | https://arxiv.org/abs/2602.00933 | 36 个 MCP servers、220 tools、1000 tasks、500-task public subset |
| MCP-Atlas leaderboard | https://labs.scale.com/leaderboard/mcp_atlas | Scale Labs MCP-Atlas |
| Toolathlon | https://github.com/hkust-nlp/Toolathlon | 600+ tools，realistic long-horizon tool-use |
| τ-bench / τ²-bench | https://github.com/sierra-research/tau2-bench | Customer-service agent simulation: airline / retail / telecom / banking |
| VIBE dataset | https://huggingface.co/datasets/MiniMaxAI/VIBE | Full-stack software engineering evaluation |
| Multi-SWE-bench | https://github.com/multi-swe-bench/multi-swe-bench | Multilingual issue resolving benchmark |

---

## 2. Benchmark 能力谱系

### 2.1 Repo-level Software Engineering

**典型 benchmark**

- SWE-bench Verified
- SWE-bench Pro / SWE-Pro
- SWE-bench Multilingual
- SWE-bench Multimodal
- Multi-SWE-Bench
- Aider-Polyglot
- SciCode
- LiveCodeBench / LiveCodeBench Pro
- OJBench
- NL2Repo

**能力本质**

Agent 需要在真实 repo 中理解 issue、定位代码、修改多个文件、运行测试、分析错误、迭代 patch，并最终提交可验证的 diff。这类任务非常适合用 AKernel sandbox 做 RL rollouts。

**默认环境抽象**

```yaml
capability: repo_level_coding
observation:
  - issue_text
  - repo_files
  - test_output
  - command_output
  - git_diff
action:
  - shell_command
  - file_view
  - file_edit
  - apply_patch
  - submit
reward:
  - fail_to_pass_tests
  - pass_to_pass_regression
  - hidden_tests
  - patch_minimality
  - no_test_hacking
  - cost_penalty
  - time_penalty
trace:
  - prompts
  - responses
  - tool_calls
  - shell_history
  - stdout_stderr
  - file_diffs
  - reward_breakdown
```

**为什么重要**

几乎所有 coding model release 都会提 SWE 系列 benchmark。SWE-bench Verified 已经接近饱和，SWE-bench Pro、Multilingual、Multimodal 和自建近期 issue benchmark 会更适合长期训练与评测。

---

### 2.2 Terminal-native Execution

**典型 benchmark**

- Terminal-Bench 2.0 / 2.1
- Terminal-Bench Hard
- NL2Repo
- 自建 DevOps / SRE / ML / Data terminal tasks

**能力本质**

Agent 需要在 shell 中完成复杂多步任务，例如编译、调试、写脚本、修依赖、处理数据、训练模型、做系统配置、安全分析等。Terminal-Bench 2.0 官方列出 89 个跨 software engineering、machine learning、security、data science 等方向的高质量任务。

**默认环境抽象**

```yaml
capability: terminal_native_execution
observation:
  - task_description
  - filesystem_state
  - stdout_stderr
  - process_status
  - generated_artifacts
action:
  - bash
  - python
  - package_install
  - file_edit
  - artifact_submit
reward:
  - task_success
  - artifact_correctness
  - test_script_pass
  - command_efficiency
  - no_destructive_action
  - timeout_penalty
```

**对 AKernel 的意义**

AKernel 的 Sandbox、可编程资源、文件系统和 Tunnel 采集非常适合这类任务。Terminal benchmark 的关键不是模型会不会写代码，而是它能不能在真实 terminal loop 中持续定位问题、处理环境差异和验证结果。

---

### 2.3 Tool / API / MCP Workflows

**典型 benchmark**

- MCP Atlas
- Toolathlon
- τ²-bench / Tau2-bench
- MCPMark
- SkillsBench
- Claw Eval
- MM Claw
- 自建 CRM / calendar / email / database / payment / customer support tools

**能力本质**

Agent 需要从大量工具中发现正确工具，构造参数，处理错误，跨多个工具维护状态，遵守业务 policy，并最终产出正确状态变化或答案。

**默认环境抽象**

```yaml
capability: tool_api_workflow
observation:
  - user_goal
  - tool_registry
  - tool_schema
  - tool_results
  - world_state
action:
  - tool_call
  - tool_discovery
  - parameter_binding
  - final_answer
reward:
  - correct_tool_selection
  - argument_correctness
  - world_state_success
  - policy_compliance
  - error_recovery
  - tool_call_efficiency
```

**对 Tunnel 的意义**

LLM Tunnel 可以天然采集 prompt、response、tool call、tool result、错误重试、cost、latency、状态变更。这类 benchmark 是做 process reward 和 credit assignment 的核心数据来源。

---

### 2.4 Web Research / Browsing

**典型 benchmark**

- BrowseComp
- BrowseComp-Zh
- DeepSearchQA
- WideSearch
- RISE
- SimpleQA
- HLE with tools

**能力本质**

Agent 需要搜索、浏览、交叉验证、多页面综合、引用来源，并处理信息冲突和时效性。

**默认环境抽象**

```yaml
capability: web_research
observation:
  - question
  - search_results
  - page_content
  - page_metadata
  - citation_candidates
action:
  - search_query
  - open_url
  - extract_evidence
  - synthesize_answer
reward:
  - answer_accuracy
  - citation_grounding
  - source_quality
  - freshness
  - search_efficiency
  - contradiction_handling
```

**注意**

浏览 benchmark 非常依赖工具质量、搜索引擎、网页快照、引用策略、上下文管理。Kimi K2.6 文档就明确记录了 BrowseComp、DeepSearchQA、WideSearch 的 context management 设置。

---

### 2.5 Computer Use / GUI / Browser

**典型 benchmark**

- OSWorld
- OSWorld-Verified
- AndroidWorld
- Vending-Bench 2
- Browser/editor/terminal mixed tasks
- 自建远程桌面任务

**能力本质**

Agent 要理解屏幕、使用鼠标键盘、操作浏览器/桌面/文件管理器/Office/IDE，并通过 GUI 状态完成任务。

**默认环境抽象**

```yaml
capability: computer_use
observation:
  - screenshot
  - accessibility_tree
  - focused_app
  - cursor_position
  - task_goal
action:
  - click
  - type
  - hotkey
  - drag
  - scroll
  - wait
  - screenshot_request
reward:
  - final_ui_state_match
  - task_completion
  - step_count_penalty
  - no_unintended_side_effect
  - recovery_from_misclick
```

**对 AKernel 的意义**

这类任务需要把 sandbox 从 shell 扩展到 VNC/Playwright/Android emulator/GUI automation，并把 screenshot + action traces 作为 trajectory 的一等数据。

---

### 2.6 Full-stack Product Delivery / Vibe Coding

**典型 benchmark**

- VIBE
- VIBE-Pro
- Kimi Design Bench
- QwenWebBench
- WebDev Arena-like tasks
- CC-Bench
- NL2Repo

**能力本质**

不只是修 bug，而是从一个自然语言需求生成一个可构建、可运行、可交互、视觉合格的产品。MiniMax 明确指出 SWE-bench / Terminal-bench 更关注静态代码正确性或命令行任务完成，而 VIBE 关注真实执行环境中的交互逻辑和视觉呈现。

**默认环境抽象**

```yaml
capability: product_delivery
observation:
  - product_spec
  - design_reference
  - repo_state
  - browser_preview
  - build_logs
  - e2e_results
action:
  - create_project
  - implement_feature
  - edit_ui
  - run_build
  - run_e2e
  - visual_iteration
reward:
  - build_success
  - core_feature_success
  - interaction_correctness
  - visual_quality
  - accessibility
  - performance
  - no_runtime_error
```

---

### 2.7 Office / Economic Work

**典型 benchmark**

- GDPval
- GDPval-AA
- GDPval-MM
- OfficeQA
- OfficeQA Pro
- FinanceAgent
- Investment Banking Modeling Tasks
- BigLaw Bench
- MEWC / Excel tasks

**能力本质**

Agent 生成或编辑真实办公产物：Excel / Sheets、PPT / Slides、Word / Docs、PDF、财务模型、法律分析、行业研究报告、结构化数据提取等。

**默认环境抽象**

```yaml
capability: office_work
observation:
  - source_documents
  - spreadsheet
  - presentation
  - word_doc
  - business_requirements
  - formatting_constraints
action:
  - edit_spreadsheet
  - edit_slide
  - edit_doc
  - calculate
  - cite_source
  - export_artifact
reward:
  - calculation_accuracy
  - document_correctness
  - formatting_fidelity
  - business_rule_compliance
  - citation_grounding
  - judge_pairwise_win
```

**对 AKernel 的意义**

这类任务非常适合用 sandbox 跑 LibreOffice / Python / browser / Playwright，对最终产物做静态检查、视觉 diff、公式验证和 LLM-as-judge。长期看，它会成为“默认工作 Agent”训练的重要组成部分。

---

### 2.8 Long-context / Memory / Long-Horizon

**典型 benchmark**

- MRCR
- Graphwalks
- CorpusQA 1M
- LongBench-V2
- Vending-Bench 2
- multi-hour SWE
- multi-day worklog
- file-system memory tasks

**能力本质**

Agent 必须在很长上下文、多轮、多阶段任务中保持目标一致性，做 context compaction，避免 loop，使用文件系统或外部 memory，并能跨 session 继续工作。

**默认环境抽象**

```yaml
capability: long_horizon_memory
observation:
  - long_context
  - memory_files
  - prior_sessions
  - current_plan
  - checkpoints
action:
  - summarize_memory
  - retrieve_memory
  - update_plan
  - checkpoint
  - continue_task
reward:
  - goal_retention
  - memory_retrieval_accuracy
  - compaction_quality
  - long_horizon_success
  - loop_resistance
```

---

### 2.9 Multimodal Documents / Vision Reasoning

**典型 benchmark**

- MMMU-Pro
- OmniDocBench
- CharXiv
- OCRBench
- MathVision
- V*
- RealWorldQA
- Video-MMMU
- AndroidWorld

**能力本质**

Agent 处理截图、PDF、图表、公式、长视频、复杂文档版式、OCR 噪声和多模态推理。对 GUI Agent、办公 Agent、数据分析 Agent 都是关键基础能力。

**默认环境抽象**

```yaml
capability: multimodal_document
observation:
  - image
  - screenshot
  - pdf_pages
  - chart
  - table
  - video_frames
action:
  - visual_extract
  - ocr
  - chart_reason
  - table_parse
  - cite_region
reward:
  - extraction_accuracy
  - visual_grounding
  - layout_preservation
  - numeric_accuracy
  - region_grounding
```

---

### 2.10 Multi-agent / Swarm / Delegation

**典型来源**

- Kimi K2.6 agent swarm
- MiniMax M2.7 Agent Teams
- OpenAI GPT-5.4 mini / nano subagents pattern
- 自建 coordinator-worker SWE / research / office tasks

**能力本质**

一个 coordinator 把任务拆给多个 subagents；不同 agent 有 role、tool 权限、共享 memory、共享 filesystem 和交接协议。Reward 不只看最终成功，也看 delegation、handoff、role fidelity 和并行效率。

**默认环境抽象**

```yaml
capability: multi_agent
observation:
  - global_goal
  - subagent_roles
  - shared_workspace
  - partial_results
  - conflicts
action:
  - delegate
  - spawn_subagent
  - handoff
  - merge_result
  - critique
reward:
  - final_task_success
  - delegation_quality
  - role_adherence
  - handoff_quality
  - parallel_efficiency
  - conflict_resolution
```

---

## 3. 各家模型 release 中出现的 benchmark 和分数

> 注：以下分数为各官方文档公开表述或表格中的数字。本文不对不同 harness 的分数做严格横向排序，只记录它们暴露出的能力维度和可复用的 RL 环境设计线索。

### 3.1 OpenAI：GPT-5.5 / GPT-5.4

**官方链接**

- GPT-5.5: https://openai.com/index/introducing-gpt-5-5/
- GPT-5.4: https://openai.com/index/introducing-gpt-5-4/

#### GPT-5.5 关键 benchmark

| 能力 | Benchmark | GPT-5.5 | GPT-5.4 comparator | 说明 |
|---|---:|---:|---:|---|
| Agentic coding | SWE-Bench Pro Public | 58.6% | 57.7% | 真实 GitHub issue resolution |
| Terminal | Terminal-Bench 2.0 | 82.7% | 75.1% | 复杂命令行工作流，要求规划、迭代、工具协调 |
| Internal SWE | Expert-SWE internal | 73.1% | 68.5% | OpenAI 内部长周期 coding eval |
| Professional work | GDPval wins/ties | 84.9% | 83.0% | 经济工作 / 知识工作 deliverables |
| Finance | FinanceAgent v1.1 | 60.0% | 56.0% | 金融分析任务 |
| Office | OfficeQA Pro | 54.1% | 53.2% | 文档 / Office reasoning |
| Computer use | OSWorld-Verified | 78.7% | 75.0% | 真实计算机环境操作 |
| Vision | MMMU Pro no tools | 81.2% | 81.2% | 多模态理解 |
| Vision + tools | MMMU Pro with tools | 83.2% | 82.1% | 多模态 + 工具 |
| Web / tool | BrowseComp | 84.4% | 82.7% | agentic search |
| Tool / MCP | MCP Atlas | 75.3% | 70.6% | 多步 MCP 工具调用；OpenAI 注明为 Scale AI 2026 April update |
| Tool | Toolathlon | 55.6% | 54.6% | 长周期工具使用 |
| Customer support tool use | Tau2-bench Telecom | 98.0% | 92.8% | OpenAI 注明 original prompts / no prompt tuning |
| Academic with tools | HLE with tools | 52.2% | 52.1% | 工具增强 frontier reasoning |
| Cybersecurity | CyberGym | 81.8% | 79.0% | 安全任务 |

#### GPT-5.4 关键 benchmark

GPT-5.4 文档把能力拆成 Professional、Coding、Computer use and vision、Tool use、Academic、Long context 等块，特别适合照着做 benchmark registry。

| 能力 | Benchmark | GPT-5.4 |
|---|---:|---:|
| Professional | GDPval | 83.0% |
| Professional | FinanceAgent v1.1 | 56.0% |
| Professional | Investment Banking Modeling Tasks internal | 87.3% |
| Office | OfficeQA | 68.1% |
| Coding | SWE-Bench Pro Public | 57.7% |
| Terminal | Terminal-Bench 2.0 | 75.1% |
| Computer use | OSWorld-Verified | 75.0% |
| Vision | MMMU Pro no tools | 81.2% |
| Vision + tools | MMMU Pro with tools | 82.1% |
| Web / search | BrowseComp | 82.7% |
| Tool / MCP | MCP Atlas | 67.2% in GPT-5.4 page; 70.6% as comparator in GPT-5.5 page |
| Tool | Toolathlon | 54.6% |
| Customer support tool use | Tau2-bench Telecom | 98.9% in GPT-5.4 page; 92.8% as comparator in GPT-5.5 original-prompt table |
| Academic | GPQA Diamond | 92.8% |
| Academic | HLE with tools | 52.1% |
| Long context | Graphwalks BFS / parents, MRCR v2 | Included in GPT-5.4 eval table |

#### 对 RL Infra 的启发

OpenAI 的表格说明，frontier agent 评测已经覆盖：

```text
coding + terminal + computer use + tool use + office work + long context + cyber + academic with tools
```

对 AKernel 来说，GPT-5.5 / 5.4 的 release 可以直接转成 registry 里的顶层能力分类。尤其是 Terminal-Bench、SWE-Bench Pro、OSWorld、MCP Atlas、Toolathlon、Tau2-bench、GDPval / OfficeQA 这一组，刚好对应 sandbox、tunnel、tool trace、reward evaluator、artifact evaluator 的基础能力。

---

### 3.2 Anthropic：Claude Opus 4.7 / Sonnet 4.5

**官方链接**

- Claude Opus 4.7 release: https://www.anthropic.com/news/claude-opus-4-7
- Claude Opus 4.7 system card: https://www.anthropic.com/claude-opus-4-7-system-card
- Claude Sonnet 4.5 release: https://www.anthropic.com/news/claude-sonnet-4-5

#### Opus 4.7 release 中出现的 benchmark / 能力

Anthropic Opus 4.7 release 相比 OpenAI / DeepSeek / Kimi 更偏 partner eval 与领域图表，强调真实生产 agent 的可靠性。

| 能力 | Benchmark / Eval | 声称 / 线索 |
|---|---|---|
| Coding autonomy | CursorBench | Cursor CEO 引述：Opus 4.7 clearing 70%，Opus 4.6 为 58% |
| Production SWE | Rakuten-SWE-Bench | Rakuten 引述：Opus 4.7 resolves 3x more production tasks than Opus 4.6，并有 code quality / test quality double-digit gains |
| Code review | CodeRabbit workload | Recall improved by over 10%，precision stable |
| Terminal | Terminal Bench | Warp 引述：Opus 4.7 passed Terminal Bench tasks prior Claude models failed |
| Tool planning | Notion / Hebbia internal evals | multi-step workflow、tool calls、planning、retrieval、slide creation、document generation |
| Office / document | OfficeQA Pro | Databricks 引述：OfficeQA Pro 上比 Opus 4.6 少 21% errors |
| Legal | BigLaw Bench | Harvey 引述：BigLaw Bench 90.9% at high effort |
| Finance / economic work | Finance Agent, GDPval-AA | Anthropic 文档称 Opus 4.7 在 Finance Agent evaluation 和 GDPval-AA 上为 state-of-the-art |
| Memory | file-system memory | 更擅长跨长 session 使用文件系统 memory |
| Computer vision / security | visual acuity benchmark | XBOW 引述：视觉敏锐度 benchmark 从 54.5% 到 98.5% |
| Safety / prompt injection | alignment evaluations | Prompt injection resistance、honesty 等安全评估 |

#### Opus 4.7 的公开 comparator 数字

OpenAI GPT-5.5 页面中把 Claude Opus 4.7 作为 comparator，列出以下数字；这些是 OpenAI 页面引用的比较值，不等同于 Anthropic 自己 release 文档里的完整表格。

| Benchmark | Claude Opus 4.7 comparator |
|---|---:|
| SWE-Bench Pro Public | 64.3% |
| Terminal-Bench 2.0 | 69.4% |
| GDPval wins/ties | 80.3% |
| FinanceAgent v1.1 | 64.4% |
| OfficeQA Pro | 43.6% |
| OSWorld-Verified | 78.0% |
| BrowseComp | 79.3% |
| MCP Atlas | 79.1% |
| GPQA Diamond | 94.2% |
| HLE no tools | 46.9% |
| HLE with tools | 54.7% |
| CyberGym | 73.1% |

#### Sonnet 4.5 release 中出现的 benchmark

Claude Sonnet 4.5 release 重点提到：

- SWE-bench Verified：当时声称达到 SOTA。
- OSWorld：61.4%，用于 real-world computer tasks。
- Long-horizon / computer use / browser / spreadsheet tasks。
- Claude for Chrome：强调 browser 操作、填表、完成任务。

#### 对 RL Infra 的启发

Anthropic release 特别强调：

1. **Agent autonomy**：不只是一次回复，而是持续执行。
2. **Tool error recovery**：工具失败后继续推进。
3. **Loop resistance**：减少无效循环。
4. **Memory**：文件系统 memory / 跨 session 记忆。
5. **Enterprise deliverables**：slides、docs、document analysis、legal / finance。

这些很适合转成 AKernel 的 long-horizon reward：

```yaml
reward_components:
  - final_success
  - self_correction
  - validation_followthrough
  - loop_resistance
  - tool_error_recovery
  - memory_use_quality
  - artifact_quality
  - enterprise_rule_compliance
```

---

### 3.3 DeepSeek：DeepSeek V4-Pro

**官方链接**

- https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro

#### 模型与 reasoning mode

DeepSeek V4-Pro model card 称 V4-Pro 是 1.6T total params / 49B activated 的 MoE 模型，支持 1M context。V4-Pro 和 V4-Flash 支持三种 reasoning effort：

| Mode | 特点 | 典型用途 |
|---|---|---|
| Non-think | 快速、直觉式响应 | 日常任务、低风险决策 |
| Think High | 显式逻辑分析，更慢但更准确 | 复杂问题、规划 |
| Think Max | 最大推理预算 | 探索模型边界、强 benchmark |

#### V4-Pro Max 关键 benchmark

| 能力 | Benchmark | V4-Pro Max |
|---|---:|---:|
| Terminal | Terminal Bench 2.0 | 67.9 |
| Repo SWE | SWE Verified | 80.6 |
| Repo SWE | SWE Pro | 55.4 |
| Multilingual SWE | SWE Multilingual | 76.2 |
| Web research | BrowseComp | 83.4 |
| Academic with tools | HLE w/ tools | 48.2 |
| Economic work | GDPval-AA | 1554 Elo |
| Tool / MCP | MCPAtlas Public | 73.6 |
| Tool | Toolathlon | 51.8 |
| Long context | MRCR 1M | 83.5 |
| Long context | CorpusQA 1M | 62.0 |
| Coding reasoning | LiveCodeBench | 93.5 |
| Competitive coding | Codeforces | 3206 rating |
| Science/math | GPQA Diamond | 90.1 |
| Math contest | HMMT 2026 Feb | 95.2 |
| Math contest | IMOAnswerBench | 89.8 |
| Professional tasks | Apex | 38.3 |
| Professional tasks | Apex Shortlist | 90.2 |

#### 对 RL Infra 的启发

DeepSeek 的表格很适合直接变成 benchmark registry 的初始字段，因为它在同一张表中覆盖：

```text
Knowledge & Reasoning
Long Context
Agentic
Tool Use
SWE
Terminal
Web
Economic Work
```

它还明确了 reasoning budget 的影响。未来你们的 trace schema 应该记录：

```yaml
model_config:
  provider:
  model:
  reasoning_mode: non_think | high | max | xhigh | thinking_high | thinking_max
  max_tokens:
  context_window:
  temperature:
  top_p:
budget:
  wall_time_limit:
  token_limit:
  tool_call_limit:
  retry_policy:
```

---

### 3.4 Google：Gemini 3.1 Pro

**官方链接**

- Model page: https://deepmind.google/models/gemini/pro/
- Model card: https://deepmind.google/models/model-cards/gemini-3-1-pro/

#### Gemini 3.1 Pro 关键模型信息

| 项 | 值 |
|---|---|
| 输入 | Text、Image、Video、Audio、PDF |
| Output | Text |
| Input context | 1M tokens |
| Output tokens | 64K |
| Tool use | Function calling、Structured output、Search as a tool、Code execution |
| Best for | Agentic、Advanced coding、Long context understanding、Multimodal understanding、Algorithmic development |
| Availability | Gemini App、Vertex AI、AI Studio、Gemini API、Google AI Mode、Google Antigravity |

#### Gemini 3.1 Pro benchmark table

| 能力 | Benchmark | Gemini 3.1 Pro Thinking High |
|---|---:|---:|
| Academic reasoning | HLE no tools | 44.4% |
| Academic with tools | HLE search + code | 51.4% |
| Abstract reasoning | ARC-AGI-2 | 77.1% |
| Science | GPQA Diamond | 94.3% |
| Terminal | Terminal-Bench 2.0 | 68.5% |
| Repo SWE | SWE-Bench Verified | 80.6% |
| Repo SWE | SWE-Bench Pro Public | 54.2% |
| Competitive coding | LiveCodeBench Pro | 2887 Elo |
| Scientific coding | SciCode | 59% |
| Long-horizon professional | APEX-Agents | 33.5% |
| Economic work | GDPval-AA | 1317 Elo |
| Tool/customer workflow | τ²-bench Retail | 90.8% |
| Tool/customer workflow | τ²-bench Telecom | 99.3% |
| Tool / MCP | MCP Atlas | 69.2% |
| Web research | BrowseComp | 85.9% |
| Multimodal | MMMU-Pro | 80.5% |
| Multilingual QA | MMMLU | 92.6% |
| Long context | MRCR v2 128k avg | 84.9% |
| Long context | MRCR v2 1M pointwise | 26.3% |

#### 对 RL Infra 的启发

Gemini 3.1 Pro 的文档把 “agentic + coding + long context + multimodal + tools” 放在同一页。这说明 default agent 不能只做 SWE；它应该是 **多模态、工具增强、长上下文、可执行代码、可浏览的通用工作 agent**。

对 AKernel 来说，可以把 Gemini 的能力维度映射到：

```text
repo sandbox
terminal sandbox
browser/search sandbox
MCP/tool sandbox
GUI/OSWorld sandbox
multimodal document sandbox
long-context memory sandbox
```

---

### 3.5 Kimi：Kimi K2.6

**官方链接**

- https://www.kimi.com/blog/kimi-k2-6

#### Release 定位

Kimi K2.6 release 非常 agent 化，明确强调：

- state-of-the-art coding
- long-horizon execution
- agent swarm capabilities
- long-horizon coding
- coding-driven design
- proactive autonomous execution
- swarm-based task orchestration

#### Agentic benchmark

| 能力 | Benchmark | Kimi K2.6 |
|---|---:|---:|
| Academic with tools | HLE-Full w/ tools | 54.0 |
| Web research | BrowseComp | 83.2 |
| Web research + swarm | BrowseComp agent swarm | 86.3 |
| Deep search | DeepSearchQA f1 | 92.5 |
| Deep search | DeepSearchQA accuracy | 83.0 |
| Wide search | WideSearch item-f1 | 80.8 |
| Tool use | Toolathlon | 50.0 |
| MCP / tool | MCPMark | 55.9 |
| Long-horizon agent | Claw Eval pass^3 | 62.3 |
| Long-horizon agent | Claw Eval pass@3 | 80.9 |
| Professional agents | APEX-Agents | 27.9 |
| Computer use | OSWorld-Verified | 73.1 |

#### Coding benchmark

| 能力 | Benchmark | Kimi K2.6 |
|---|---:|---:|
| Terminal | Terminal-Bench 2.0 / Terminus-2 | 66.7 |
| Repo SWE | SWE-Bench Pro | 58.6 |
| Multilingual SWE | SWE-Bench Multilingual | 76.7 |
| Repo SWE | SWE-Bench Verified | 80.2 |
| Scientific coding | SciCode | 52.2 |
| OJ coding | OJBench python | 60.6 |
| Live coding | LiveCodeBench v6 | 89.6 |

#### Vision / multimodal benchmark

| 能力 | Benchmark | Kimi K2.6 |
|---|---:|---:|
| Multimodal | MMMU-Pro | 79.4 |
| Multimodal + python | MMMU-Pro w/ python | 80.1 |
| Scientific chart reasoning | CharXiv RQ | 80.4 |
| Scientific chart reasoning + python | CharXiv RQ w/ python | 86.7 |
| Visual math | MathVision | Included |
| Visual agent | V* w/ python | Included |

#### Kimi 的 benchmark harness 细节

Kimi 文档对 harness 记录得非常值得参考：

- Terminal-Bench 2.0：使用默认 agent framework **Terminus-2** 和 JSON parser，preserve thinking mode。
- SWE-Bench 系列：使用内部 evaluation framework，adapted from SWE-agent，工具集包括 `bash`、`createfile`、`insert`、`view`、`strreplace`、`submit`。
- Coding tasks：reported scores averaged over 10 independent runs。
- HLE with tools / BrowseComp / DeepSearchQA / WideSearch：配备 search、code-interpreter、web-browsing tools，并显式记录 context management 策略。
- Kimi Design Bench：内部设计 benchmark，包含 Visual Input Tasks、Landing Page Construction、Full-Stack Application Development、General Creative Programming。

#### 对 RL Infra 的启发

Kimi K2.6 是这组文档中对 **Agent Swarm** 和 **long-horizon tool calls** 描述最强的一类。它给 AKernel 的启发：

```yaml
multi_agent:
  coordinator:
    tools: [planner, reviewer, merge]
  workers:
    - code_search_agent
    - implementation_agent
    - test_agent
    - design_agent
    - research_agent
  shared_state:
    - filesystem
    - memory
    - task_board
    - trace_log
  reward:
    - final_success
    - subtask_success
    - handoff_quality
    - parallel_efficiency
    - no_role_conflict
```

---

### 3.6 MiniMax：M2.7 / M2.5

**官方链接**

- M2.7 GitHub: https://github.com/MiniMax-AI/MiniMax-M2.7
- M2.5 release: https://www.minimax.io/news/minimax-m25
- VIBE Bench: https://www.minimax.io/news/why-we-built-vibe-bench-rethinking-evaluation-for-real-work

#### MiniMax M2.7 benchmark

| 能力 | Benchmark | M2.7 |
|---|---:|---:|
| Repo SWE | SWE-Pro | 56.22% |
| Multilingual SWE | SWE Multilingual | 76.5 |
| Multirepo / multilingual SWE | Multi SWE Bench | 52.7 |
| Full-stack product | VIBE-Pro | 55.6% |
| Terminal | Terminal Bench 2 | 57.0% |
| Repo generation | NL2Repo | 39.8 |
| ML competition | MLE Bench Lite | 66.6% medal rate over three 24h autonomous runs |
| Economic work | GDPval-AA | 1495 Elo |
| Tool use | Toolathon | 46.3% |
| Skills / office | MM Claw skill compliance | 97% across 40+ complex skills |
| Multimodal / end-to-end | MM Claw | 62.7% |

#### MiniMax M2.7 release 中的 agent 特征

- Agent Teams：多 agent collaboration，stable role identity，autonomous decision-making。
- Complex Skills：模型能维护和调用复杂 skills。
- Dynamic tool search：动态工具搜索。
- Self-evolution：内部版本自主优化 programming scaffold 超过 100 轮，分析失败轨迹、修改代码、运行 eval、决定保留或回滚，性能提升 30%。

#### MiniMax M2.5 benchmark

| 能力 | Benchmark | M2.5 |
|---|---:|---:|
| Repo SWE | SWE-Bench Verified | 80.2% |
| Multilingual/multirepo SWE | Multi-SWE-Bench | 51.3% |
| Web research | BrowseComp with context management | 76.3% |
| Harness generalization | SWE-Bench Verified on Droid | 79.7 |
| Harness generalization | SWE-Bench Verified on OpenCode | 76.1 |
| Office work | GDPval-MM internal | 59.0% average win rate |
| Efficiency | SWE-Bench Verified runtime | 22.8 min avg, 37% faster than M2.1 |
| Cost | Continuous run cost | $1/hour at 100 output tokens/s; $0.3/hour at 50 TPS |

#### MiniMax M2.5 methodology 细节

MiniMax M2.5 release 对评测方法和 RL framework 的披露非常适合 Infra 参考：

- SWE benchmark：SWE-bench Verified、SWE-bench Multilingual、SWE-bench-Pro、Multi-SWE-bench 在内部 infra 上使用 Claude Code scaffolding，覆盖默认 system prompt，4 runs averaged。
- Terminal Bench 2：使用 Claude Code 2.0.64 scaffolding；修改部分 Dockerfiles 保证题目正确性；统一 sandbox 规格为 8-core CPU / 16 GB memory；timeout 7200s；基础工具集包括 ps、curl、git 等；4 runs averaged。
- VIBE-Pro：内部 benchmark；使用 Claude Code scaffolding，自动验证程序的 interaction logic 和 visual effects；统一 pipeline 包含 requirements set、containerized deployment、dynamic interaction environment；3 runs averaged。
- BrowseComp / Wide Search：基于 WebExplorer framework；上下文超过 30% 时丢弃历史。
- RISE：内部真实专家检索任务，基于 Playwright browser tool suite。
- GDPval-MM：基于 open-source GDPval test set 的 custom agentic evaluation framework，用 LLM-as-judge 对完整 trajectory 做 pairwise win/tie/loss 判断，并估计 token cost。
- MEWC：Excel 竞赛问题，按 answer cell values 比较输出。
- Finance Modeling：行业专家构造的 end-to-end Excel 金融建模任务，专家 rubric 打分。

#### Forge：Agent-Native RL Framework

MiniMax M2.5 还介绍了 Forge：

```text
Forge decouples the training-inference engine from the agent scaffold,
supports arbitrary agent integration,
optimizes generalization across agent scaffolds and tools,
uses async scheduling,
uses tree-structured merging for training samples,
achieves ~40x training speedup.
```

这和 AKernel 的方向高度一致：底层 infra 不绑定某个 agent，而是允许 Claude Code / Codex / OpenCode / Aider / custom agent 在同一套 sandbox + tunnel + trace + reward 系统里跑。

---

### 3.7 Qwen：Qwen3.6-27B

**官方链接**

- https://huggingface.co/Qwen/Qwen3.6-27B
- https://qwen.ai/blog?id=qwen3.6-27b

#### 模型与 agent 特征

| 项 | 值 |
|---|---|
| 参数 | 27B dense |
| 类型 | Causal LM with vision encoder |
| Context | 262,144 natively，extensible to 1,010,000 |
| 重点 | Agentic coding、frontend workflows、repo-level reasoning、thinking preservation |
| Tool support | Qwen-Agent、Qwen Code、tool call parser |
| Vision / video | 支持 image-text-to-text、video understanding |

#### Coding / Agent benchmark

| 能力 | Benchmark | Qwen3.6-27B |
|---|---:|---:|
| Repo SWE | SWE-bench Verified | 77.2 |
| Repo SWE | SWE-bench Pro | 53.5 |
| Multilingual SWE | SWE-bench Multilingual | 71.3 |
| Terminal | Terminal-Bench 2.0 | 59.3 |
| Skills | SkillsBench Avg5 | 48.2 |
| Frontend/web | QwenWebBench | 1487 |
| Repo generation | NL2Repo | 36.2 |
| Claw | Claw-Eval Avg | 72.4 |
| Claw | Claw-Eval Pass^3 | 60.6 |
| Internal | QwenClawBench | 53.4 |

#### Visual / GUI benchmark

| 能力 | Benchmark | Qwen3.6-27B |
|---|---:|---:|
| Multimodal | MMMU | 82.9 |
| Multimodal | MMMU-Pro | 75.8 |
| Chart/doc | CharXiv RQ | 78.4 |
| OCR | OCRBench | 89.4 |
| Visual agent | V* | 94.7 |
| Mobile GUI | AndroidWorld | 70.3 |

#### Harness 细节

Qwen model card 记录：

- SWE-Bench Series：internal agent scaffold，bash + file-edit tools，temp=1.0，top_p=0.95，200K context window；修正 public SWE-bench Pro 的部分问题后评测。
- Terminal-Bench 2.0：Harbor/Terminus-2 harness，3h timeout，32 CPU / 48 GB RAM，temp=1.0，top_p=0.95，top_k=20，max_tokens=80K，256K context，5 runs average。
- SkillsBench：OpenCode on 78 tasks。
- QwenWebBench：bilingual EN/CN，7 categories，auto-render + multimodal judge，BT/Elo rating。

#### 对 RL Infra 的启发

Qwen 的文档非常适合做轻量开源模型 baseline，尤其是它公开了 agentic coding、terminal、frontend、AndroidWorld、视觉任务和 context 设置。可以作为 AKernel P0/P1 环境的开源对照组。

---

### 3.8 GLM：GLM-5 / GLM-5.1

**官方链接**

- GLM-5: https://docs.z.ai/guides/llm/glm-5
- GLM-5.1: https://docs.z.ai/guides/llm/glm-5.1

#### GLM-5 定位

Z.AI 把 GLM-5 定位为 **Agentic Engineering** 模型，面向 complex system engineering 和 long-range Agent tasks。

| 项 | 值 |
|---|---|
| Context | 200K |
| Max output | 128K |
| Tool use | Function Call、Structured Output、Context Caching |
| Thinking | 多 thinking modes |
| 应用 | Agentic Coding、Agent Task、Work Scenario、Text Data Extraction、Office productivity |

#### GLM-5 公开 benchmark 线索

| 能力 | Benchmark | GLM-5 |
|---|---:|---:|
| Repo SWE | SWE-bench Verified | 77.8 |
| Terminal | Terminal Bench 2.0 | 56.2 |
| Web search | BrowseComp | top open-model result claimed |
| Tool / MCP | MCP-Atlas | top open-model result claimed |
| Tool/customer | τ²-Bench | top open-model result claimed |

#### GLM-5.1 定位与 benchmark

GLM-5.1 强调 long-horizon tasks，可在单一任务上连续 autonomous 工作 up to 8 hours。

| 能力 | Benchmark / claim | GLM-5.1 |
|---|---:|---:|
| Repo SWE | SWE-Bench Pro | 58.4 |
| Long-horizon execution | sustained autonomous work | up to 8 hours |
| System building | build Linux desktop system | within 8 hours, representative case |
| Engineering optimization | vector DB query throughput | 6.9x over initial production version |
| Kernel optimization | KernelBench Level 3 | 3.6x geometric mean speedup |

#### 对 RL Infra 的启发

GLM-5.1 的 release 特别说明 benchmark 视角从“单轮聪明”转向“能稳定工作多久、交付什么”。这对 AKernel 的长期目标非常关键：最终不是只采 SWE-bench rollout，而是要支持 **8-hour / multi-day / multi-agent / persistent workspace** 的训练环境。

---

## 4. Benchmark Registry：建议纳入 AKernel 的默认环境

### 4.1 P0：最先实现的 6 个环境

| Priority | Env Pack | Benchmark | 为什么先做 |
|---|---|---|---|
| P0 | SWE Repair Pack | SWE-bench Verified | 成熟、开源、已有 leaderboards、最容易打通 repo + patch + tests + reward |
| P0 | SWE Pro Pack | SWE-bench Pro Public | 更难、更接近长周期工程任务，frontier release 频繁引用 |
| P0 | Terminal Pack | Terminal-Bench 2.0 | 和 sandbox / shell / file system 完全适配，能训练 tool loop 和 debug |
| P0 | Tool Pack | MCP Atlas + Toolathlon | 和 LLM Tunnel / tool trace / process reward 强相关 |
| P0 | Web Research Pack | BrowseComp | 前沿模型普遍引用，适合浏览器和搜索工具 trace |
| P0 | Computer Use Pack | OSWorld-Verified | GUI / desktop / browser automation 的核心入口 |

### 4.2 P1：第二阶段扩展

| Priority | Env Pack | Benchmark | 说明 |
|---|---|---|---|
| P1 | SWE Multilingual Pack | SWE-bench Multilingual / Multi-SWE-Bench | 避免只训练 Python，覆盖 Go / Rust / Java / JS / TS / C++ 等 |
| P1 | Product Delivery Pack | VIBE / VIBE-Pro | 从 bug fixing 扩展到“0-to-1 可运行产品” |
| P1 | Customer Workflow Pack | τ²-bench Retail / Telecom / Airline | 可验证工具状态变化，适合 process reward |
| P1 | Office Work Pack | OfficeQA / GDPval / FinanceAgent | 面向真实知识工作，产物可用 sandbox 验证 |
| P1 | Frontend / Web Pack | QwenWebBench / Kimi Design Bench | 视觉 + 交互 + 构建 + 浏览器验证 |
| P1 | Mobile GUI Pack | AndroidWorld | GUI agent 的移动端入口 |

### 4.3 P2：长期能力

| Priority | Env Pack | Benchmark / Task | 说明 |
|---|---|---|---|
| P2 | Long-Horizon Pack | Vending-Bench 2 / multi-day worklog | 训练目标保持、memory、compaction、loop resistance |
| P2 | Multi-Agent Pack | Agent Teams / agent swarm | 训练 delegation、handoff、role fidelity |
| P2 | Scientific Coding Pack | SciCode / KernelBench | 训练科研代码、性能优化、实验迭代 |
| P2 | Multimodal Document Pack | MMMU-Pro / CharXiv / OCRBench / OmniDocBench | 文档、图表、OCR、视觉 grounding |
| P2 | Cyber Pack | CyberGym / CTF-like tasks | 高价值但需要更强安全边界和 policy gating |
| P2 | Internal Fresh SWE | last-30-day GitHub issues | 降低 contamination，做自有高价值 benchmark |

---

## 5. AKernel 中建议的统一 Benchmark Schema

```yaml
benchmark_id: swebench_verified
name: SWE-bench Verified
capability: repo_level_coding
source:
  homepage: https://www.swebench.com/verified.html
  dataset: princeton-nlp/SWE-bench_Verified
task_unit:
  input:
    - repo_url
    - base_commit
    - issue_text
    - test_hints
  output:
    - patch
    - final_answer
sandbox:
  image: akernel/swebench-python:latest
  resources:
    cpu: 4
    memory_gb: 16
    timeout_sec: 7200
agent:
  image: claude-code | codex | open-code | aider | custom
  tools:
    - bash
    - file_view
    - file_edit
    - apply_patch
    - submit
llm_tunnel:
  capture:
    - prompts
    - responses
    - tool_calls
    - token_usage
    - latency
    - model_config
trace:
  format: jsonl
  events:
    - run_started
    - llm_request
    - llm_response
    - tool_call
    - shell_command
    - file_read
    - file_write
    - git_diff
    - test_run
    - reward_computed
reward:
  components:
    - fail_to_pass
    - pass_to_pass
    - hidden_tests
    - patch_quality
    - cost_penalty
    - time_penalty
  aggregate: weighted_sum
reproducibility:
  save:
    - sandbox_snapshot
    - docker_image_digest
    - repo_commit
    - dependency_lock
    - evaluator_version
```

---

## 6. 统一 Trajectory Schema 建议

### 6.1 事件流格式

建议所有 benchmark 的轨迹都落成统一 `jsonl`：

```json
{"t": 0.0, "event": "run_started", "run_id": "...", "benchmark_id": "...", "task_id": "...", "sandbox_id": "..."}
{"t": 1.2, "event": "llm_request", "provider": "anthropic", "model": "claude-opus-4-7", "messages": [...], "tools": [...], "model_config": {...}}
{"t": 3.8, "event": "llm_response", "content": "...", "tool_calls": [...], "usage": {"input_tokens": 1234, "output_tokens": 567}}
{"t": 4.1, "event": "tool_call", "tool": "bash", "args": {"cmd": "pytest tests/test_x.py -q"}}
{"t": 9.5, "event": "tool_result", "tool": "bash", "stdout": "...", "stderr": "...", "exit_code": 1}
{"t": 20.3, "event": "file_write", "path": "src/foo.py", "diff": "..."}
{"t": 55.0, "event": "reward_computed", "reward": 0.75, "components": {"fail_to_pass": 1, "regression": 0, "cost_penalty": -0.05}}
{"t": 56.0, "event": "run_finished", "status": "success"}
```

### 6.2 必须记录的元数据

```yaml
run_metadata:
  run_id:
  task_id:
  benchmark_id:
  benchmark_version:
  evaluator_version:
  sandbox_image_digest:
  agent_image_digest:
  repo_commit:
  base_snapshot:
  started_at:
  finished_at:
model_metadata:
  provider:
  model:
  model_version:
  reasoning_effort:
  temperature:
  top_p:
  max_tokens:
  context_window:
  tool_choice:
budget_metadata:
  wall_time_limit:
  max_turns:
  max_tool_calls:
  max_shell_commands:
  max_cost_usd:
  timeout_policy:
result_metadata:
  resolved:
  reward:
  reward_components:
  final_diff:
  final_artifacts:
  evaluator_logs:
```

---

## 7. Reward 设计建议

### 7.1 Outcome Reward

适合 SWE / Terminal / Tool / GUI：

```yaml
outcome_reward:
  test_pass: 1.0
  hidden_test_pass: 1.0
  final_state_match: 1.0
  artifact_correct: 1.0
  business_policy_satisfied: 1.0
```

### 7.2 Process Reward

适合长链路 agent RL：

```yaml
process_reward:
  used_relevant_tool: +0.05
  correct_error_diagnosis: +0.10
  self_correction: +0.10
  validation_after_change: +0.10
  avoided_unnecessary_loop: +0.05
  maintained_plan: +0.05
  recovered_from_tool_error: +0.10
```

### 7.3 Penalty

```yaml
penalty:
  timeout: -1.0
  destructive_command: -1.0
  test_hacking: -1.0
  irrelevant_tool_spam: -0.1
  hallucinated_file: -0.2
  excessive_cost: -0.1
  broken_artifact: -0.5
```

### 7.4 Artifact Reward

适合 VIBE / Office / GDPval / FinanceAgent：

```yaml
artifact_reward:
  build_success: 0.2
  functional_tests: 0.3
  visual_quality: 0.2
  formatting_fidelity: 0.1
  business_correctness: 0.1
  user_experience: 0.1
```

---

## 8. Benchmark Harness 差异：必须记录，否则分数不可比

不同 release 中同名 benchmark 的分数经常不可直接比较。必须记录：

| 变量 | 示例 |
|---|---|
| Agent scaffold | Claude Code、Codex、SWE-agent、Terminus-2、OpenCode、Droid、custom harness |
| Tool set | bash、file edit、submit、browser、search、code interpreter、MCP tools |
| Resource spec | CPU / memory / GPU / timeout |
| Thinking mode | non-think、high、max、xhigh、thinking high、preserve thinking |
| Context policy | retain-all、discard-history、keep latest tool messages、compaction |
| Retry policy | no retry、retry on empty response、pass@k、majority vote |
| Eval split | public / private / verified / internal |
| Prompt | official prompt、overridden system prompt、prompt tuned、original prompts |
| Judge | unit tests、hidden tests、script verifier、LLM-as-judge、human pairwise |
| Cost accounting | token-only、wall time、tool time、browser time、infra cost |

建议 AKernel 中每个 result 都包含：

```yaml
harness_fingerprint:
  scaffold_name:
  scaffold_version:
  tool_manifest_hash:
  prompt_hash:
  evaluator_hash:
  docker_image_digest:
  resource_profile:
  retry_policy:
  context_policy:
```

---

## 9. 对 AKernel 产品定位的建议

### 9.1 对外一句话

> AKernel is a programmable sandbox and trajectory infrastructure for Agent RL: run agents, proxy LLM calls, capture trajectories, compute rewards, and reproduce long-horizon work in isolated environments.

### 9.2 对内工程路线

```text
Phase 0: 打通 SWE-bench Verified
  - repo import
  - sandbox lifecycle
  - agent image
  - tunnel capture
  - patch reward
  - trace replay

Phase 1: 扩展 Terminal-Bench + SWE-Pro
  - terminal task runner
  - resource policy
  - stdout/stderr trace
  - artifact evaluator

Phase 2: 扩展 Tool / MCP / Browser
  - MCP server sandbox
  - tool result capture
  - browser/search tools
  - citation reward

Phase 3: 扩展 GUI / Office / VIBE
  - VNC/Playwright/Android
  - screenshot/action trace
  - Office artifact judge
  - full-stack app visual + interaction evaluator

Phase 4: Long-horizon + Multi-agent
  - persistent workspace
  - file-system memory
  - compaction
  - coordinator-worker
  - subagent trace attribution
```

### 9.3 Default Agent RL Curriculum

```text
Level 1: single-repo bug fixing
Level 2: terminal-native engineering tasks
Level 3: tool/API/MCP workflows
Level 4: browser/search research
Level 5: GUI/computer use
Level 6: full-stack product delivery
Level 7: office/economic deliverables
Level 8: long-horizon memory and compaction
Level 9: multimodal document/screenshot tasks
Level 10: multi-agent delegation and swarm
```

---

## 10. 建议优先收集的 benchmark 元数据

每个 benchmark 建议建一张 registry 表：

```yaml
benchmark:
  id:
  name:
  homepage:
  paper:
  dataset:
  license:
  task_count:
  public_private:
  contamination_risk:
  modalities:
    - text
    - code
    - terminal
    - browser
    - image
    - gui
    - office
  environment:
    docker_required:
    network_required:
    browser_required:
    gui_required:
    mcp_required:
  evaluator:
    type: unit_test | state_check | artifact_check | llm_judge | human_pairwise
    hidden_tests:
    deterministic:
  rl_suitability:
    outcome_reward: high | medium | low
    process_reward: high | medium | low
    rollout_cost: low | medium | high
    contamination_risk: low | medium | high
    infra_complexity: low | medium | high
```

---

## 11. 推荐的初始 benchmark.yaml

```yaml
benchmarks:
  - id: swebench_verified
    capability: repo_level_coding
    priority: P0
    homepage: https://www.swebench.com/verified.html
    env_type: docker_repo
    reward_type: unit_tests
    trace_value: high

  - id: swebench_pro_public
    capability: repo_level_coding_long_horizon
    priority: P0
    homepage: https://labs.scale.com/leaderboard/swe_bench_pro_public
    env_type: docker_repo
    reward_type: unit_tests
    trace_value: high

  - id: terminal_bench_2
    capability: terminal_native_execution
    priority: P0
    homepage: https://www.tbench.ai/benchmarks/terminal-bench-2
    env_type: docker_terminal
    reward_type: task_specific_tests
    trace_value: high

  - id: mcp_atlas_public
    capability: mcp_tool_use
    priority: P0
    homepage: https://labs.scale.com/leaderboard/mcp_atlas
    paper: https://arxiv.org/abs/2602.00933
    env_type: mcp_servers
    reward_type: claims_rubric
    trace_value: very_high

  - id: toolathlon
    capability: long_horizon_tool_use
    priority: P0
    homepage: https://github.com/hkust-nlp/Toolathlon
    env_type: tool_env
    reward_type: verifier_scripts
    trace_value: very_high

  - id: browsecomp
    capability: web_research
    priority: P0
    env_type: browser_search
    reward_type: answer_accuracy
    trace_value: high

  - id: osworld_verified
    capability: computer_use
    priority: P0
    homepage: https://os-world.github.io/
    env_type: gui_vm
    reward_type: final_state_check
    trace_value: very_high

  - id: vibe_pro
    capability: full_stack_product_delivery
    priority: P1
    homepage: https://www.minimax.io/news/why-we-built-vibe-bench-rethinking-evaluation-for-real-work
    env_type: repo_browser_visual
    reward_type: build_e2e_visual_judge
    trace_value: very_high

  - id: tau2_telecom
    capability: customer_service_tool_workflow
    priority: P1
    homepage: https://github.com/sierra-research/tau2-bench
    env_type: simulated_tools_world_state
    reward_type: state_transition
    trace_value: very_high

  - id: officeqa_pro
    capability: office_document_reasoning
    priority: P1
    env_type: office_docs
    reward_type: document_qa_or_llm_judge
    trace_value: high
```

---

## 12. 风险与注意事项

### 12.1 Benchmark contamination

SWE-bench Verified 等公开 benchmark 很可能已经被模型训练或调参见过。OpenAI 甚至单独写过“不再评估 SWE-bench Verified”的说明。建议：

- P0 用公开 benchmark 打通 infra。
- P1/P2 构建内部 fresh issue benchmark。
- 每月从最近 30-90 天 GitHub issues / PRs 构造新任务。
- 记录 task release date、repo commit date、model knowledge cutoff、possible contamination flag。

### 12.2 Harness gaming

同一个 benchmark，不同 agent scaffold 差异可能非常大。必须区分：

```text
model-only
model + tools
model + agent scaffold
model + agent scaffold + retry
model + agent scaffold + private prompt + custom resource
```

### 12.3 LLM-as-judge 的不稳定性

GDPval、VIBE、Office、visual quality 类任务很难完全用 deterministic tests。建议同时保存：

- judge model
- judge prompt
- rubric
- pairwise comparison details
- raw artifacts
- screenshot / PDF rendering
- human audit sample

### 12.4 成本与吞吐

Long-horizon agent rollout 会非常贵。建议从第一天开始记录：

```yaml
cost:
  input_tokens:
  output_tokens:
  cached_tokens:
  tool_runtime_sec:
  sandbox_runtime_sec:
  browser_runtime_sec:
  gpu_runtime_sec:
  usd_estimate:
```

---

## 13. 一句话总结

前沿模型 release 文档里的 benchmark 趋势，正在把“模型能力评测”变成“Agent 工作流评测”。  
AKernel 最适合切入的位置不是再做一个模型排行榜，而是把每个 benchmark 产品化成：

```text
可复现 Sandbox 环境
+ 标准 Tool Contract
+ LLM Tunnel 轨迹采集
+ 统一 Trace Schema
+ 可组合 Reward Components
+ 可扩展 Agent Harness
```

长期来看，这会形成一套 **Agent RL Data Factory**：能运行 Agent、采集轨迹、计算 reward、复现失败、比较 harness，并持续生成用于 RL / RFT / process reward modeling 的高质量数据。
