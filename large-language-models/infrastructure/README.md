# 大模型基础设施

本目录用于沉淀大模型训练与推理所依赖的硬件、数值格式、显存、互联和计算基础知识。

## 推荐阅读顺序

1. [TPU、GPU 与 H200：从计算芯片到大模型训练硬件的完整入门](ai-hardware-guide.md)：建立 CPU、GPU、TPU、显存、互联及集群的整体认知。
2. [大模型中的数据类型：FP32、BF16、FP8、INT8 与 INT4](data-types-and-quantization.md)：理解数值表示、混合精度、量化，以及 dtype 与 Tensor Core、HBM 的关系。
3. [GEMM、Tensor Core、HBM、Roofline 与 Prefill / Decode](gemm-roofline-prefill-decode.md)：把矩阵计算、显存带宽和 Arithmetic Intensity 串联为大模型推理性能模型。

## 与运行手册的边界

本目录解释大模型基础设施的通用原理；具体机器配置、开发环境和实验操作放在 [`dev/`](../../dev/README.md)。
