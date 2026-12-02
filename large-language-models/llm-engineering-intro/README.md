# LLM 工程入门系列

循序渐进介绍大模型从部署到训练的工程实践，涵盖推理服务、检索增强生成、Agent 与工具调用、微调与后训练四大主题。

前置知识：已了解 Transformer、token、attention、logits、next token prediction、KV cache 等基本概念。

## 目录

1. [大模型 Serving 与推理工程入门](01-serving-inference-engine.md): 从单次推理到高并发服务——batching、KV cache 管理、调度策略与 SGLang/vLLM 架构。
2. [RAG 检索增强生成入门](02-rag-retrieval-augmented-generation.md): 为什么需要 RAG、向量数据库、Embedding、检索 + 生成管线与评估方法。
3. [Agent 与工具调用入门](03-agents-tool-calling.md): Agent 架构、Function Calling、MCP、多 Agent 协作与 SWE Agent。
4. [微调与后训练入门](04-finetuning-posttraining.md): SFT、LoRA、DPO、RLHF、PPO、GRPO、Reward Model 与 AReaL。
