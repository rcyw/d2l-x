# 大语言模型

本目录用于沉淀 LLM 相关学习笔记、源码导读和实验记录。

## 专题

- [SGLang](sglang/README.md): LLM 推理服务、运行时、调度和高性能 serving。

## 基础设施

- [大模型基础设施](infrastructure/README.md): GPU / TPU 硬件、数值格式、混合精度、量化、显存与互联基础。

## 推理基础

- [Transformer 与大模型推理过程：新手循序渐进学习笔记](transformer-inference-intro.md): 系统讲解 token、attention、logits、KV cache、采样策略和推理性能概念，并串联 SGLang 与 RL rollout 的关系。

## 后训练与对齐

- [从开源大模型到 RLHF：理解 Tokenizer、Embedding 与后训练链路](open-source-llms-tokenizer-embedding-and-rlhf.md): 从文本如何进入模型讲起，串联开源模型包、tokenizer、embedding、chat template 和 RLHF 的工程检查点。
- [SGLang 与 AReaL 入门笔记](../reinforcement-learning/areal/sglang-and-areal-intro-notes.md): 面向新手梳理推理服务、RL 后训练与 SWE Agent 的完整关系图。

## 训练与工程

- [大模型预训练原理与工程实践](llm-pretraining-principles-and-engineering-practice.md)：从预测下一个 token 讲起，串联语料处理、训练框架、分布式训练与模型评测。
- [3B / 4B 模型、BF16 / FP8 精度与训练条件：循序渐进介绍](3b-4b-bf16-fp8-training-conditions-intro.md): 梳理模型规模、数值精度与训练资源需求，并给出从推理到 RL 训练的实践路径。
- [Megatron 是什么？为什么大模型训练需要它？](megatron-intro.md): 从单卡训练出发，讲清 TP/PP/DP/CP/EP 等并行策略及 Megatron 在超大模型训练中的系统价值。
- [大模型训练中的 FSDP：从零开始循序渐进理解](fsdp-training-guide.md): 聚焦 FSDP 如何分片参数、梯度和优化器状态，缓解显存瓶颈并支持更大模型训练。（[交互演示](../interactive/fsdp-vs-ddp-animator.html)）

## 入门系列

- [从零开始用中学数学理解大型语言模型](understanding-llms-from-scratch/README.md): 13 章自成体系的 LLM 原理讲解，从加法乘法到 Transformer 架构，不假设前置知识。
- [LLM 工程入门系列](llm-engineering-intro/README.md): 4 篇循序渐进的工程实践指南——Serving 与推理引擎、RAG、Agent 与工具调用、微调与后训练。

## 架构对比

- [Attention Atlas 3D 演示](../site/threejs/attention-atlas/README.md) 展开 DeepSeek-V4.1-Flash 的专家路由，跟踪预填充与解码时的全局 KV 缓存。
- [Transformer 与混合专家模型(MoE)对比](transformer-vs-moe.md): 架构差异、路由器机制和训练挑战。（[交互演示](../interactive/transformer-vs-moe.html)）
- [Dense、MoE、MLA、GQA：循序渐进介绍](dense-moe-mla-gqa.md): 从参数激活与 Attention KV 优化两个维度，对比四类关键架构概念与工程影响。
