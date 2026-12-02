# 优化算法

主线从优化问题和凸性开始，逐步进入梯度下降、随机梯度下降、自适应优化方法和学习率调度。

## 本章内容

1. [优化与深度学习](optimization-intro.md)
2. [凸性](convexity.md)
3. [梯度下降](gd.md)
4. [随机梯度下降](sgd.md)
5. [小批量随机梯度下降](minibatch-sgd.md)
6. [动量法](momentum.md)
7. [AdaGrad 算法](adagrad.md)
8. [RMSProp 算法](rmsprop.md)
9. [Adadelta 优化算法](adadelta.md)
10. [Adam 优化算法](adam.md)
11. [学习率调度器](lr-scheduler.md)

## 补充笔记

- [梯度下降详解](gradient-descent.md): 从基本概念到变种算法，系统讲解梯度下降及其数学推导。
- [等高线](contour-line.md): 等高线的数学定义与几何直观，辅助理解梯度方向和损失函数地形。

## 交互演示

- [梯度下降 3D 可视化](../interactive/gradient-descent.html): 三维曲面上的梯度下降轨迹动画。
- [等高线可视化](../interactive/contour-line.html): 常见二维函数的等高线交互探索。

## 配套实现

- [x/optimization](../x/optimization/README.md): 优化轨迹可视化、训练工具、计时器和优化器辅助代码。
