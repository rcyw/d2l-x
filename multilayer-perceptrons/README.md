# 多层感知机

内容从多层感知机的模型表达开始，逐步展开正则化、反向传播、数值稳定性和一个 Kaggle 表格数据实战。

## 本章内容

1. [多层感知机](mlp.md)
2. [多层感知机的从零开始实现](mlp-scratch.md)
3. [多层感知机的简洁实现](mlp-concise.md)
4. [模型选择、欠拟合和过拟合](underfit-overfit.md)
5. [权重衰减](weight-decay.md)
6. [暂退法](dropout.md)
7. [前向传播、反向传播和计算图](backprop.md)
8. [数值稳定性和模型初始化](numerical-stability-and-init.md)
9. [环境和分布偏移](environment.md)
10. [实战 Kaggle 比赛：预测房价](kaggle-house-price.ipynb)

## 补充笔记

- [反向传播算法详解](backpropagation-explanation.md): 从数学基础到具体数值案例，系统拆解反向传播的原理和计算过程。

## 交互演示

- [神经网络前向传播可视化](../interactive/neural-network-visualization.html): 调节 RGB 和体积输入，观察权重激活和分类结果。
- [反向传播 3D 可视化](../interactive/backpropagation-explanation.html): 反向传播过程的三维交互演示。

## 配套实现

- [x/multilayer_perceptrons](../x/multilayer_perceptrons/README.md): 本章相关的损失评估、数据下载和 Kaggle 房价数据处理工具。
