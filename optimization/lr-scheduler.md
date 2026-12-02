# 学习率调度器：深度学习优化的节奏控制

## 引言：为什么学习率如此重要？

在深度学习中，学习率就像是学习过程的"步幅"——它决定了模型在学习过程中每一步迈出的距离。到目前为止，我们主要关注如何更新权重向量的优化算法，但权重更新的速率同样至关重要。想象一下在黑暗中寻找山谷最低点：如果你步子太大，可能会跨过最低点甚至走上对面的山坡；如果步子太小，则可能需要很长时间才能到达目的地。

学习率的调整涉及以下几个关键方面：

- **学习率大小**：学习率的选择直接影响训练的稳定性和效率。如果学习率过大，优化过程会发散（就像在山谷中大步奔跑导致不断冲过最低点）；如果过小，训练将非常缓慢，或者可能陷入局部最小值而无法达到全局最优解。问题的条件数（即最不敏感方向与最敏感方向的变化量比率）在选择适当学习率时起着重要作用（详见[动量法](./momentum.md)）。

- **衰减策略**：随着训练的进行，逐渐减小学习率通常是必要的。如果学习率始终保持较高水平，模型参数可能会在最优解附近不断"弹跳"，难以收敛。理想的衰减速率应该比 $\mathcal{O}(t^{-\frac{1}{2}})$ 慢（这里 $t$ 表示迭代次数），这对于解决凸优化问题特别有效。这个衰减率意味着学习率会随着时间的推移而减小，但减小的速度不会过快，从而保证模型有足够的时间探索参数空间并找到良好的解。关于衰减策略的详细分析可以参考[小批量随机梯度下降](./minibatch-sgd.md)和[随机梯度下降](./sgd.md)章节。

- **初始化与预热**：参数的初始化方式（参见[数值稳定性](../multilayer-perceptrons/numerical-stability-and-init.md)）以及训练初期的学习率管理同样重要。"预热"（warmup）指的是在训练初期逐渐增加学习率，而不是立即使用较大的学习率。这类似于运动前的热身——我们不会立即全速冲刺，而是逐渐提高速度。在训练初期缓慢增加学习率特别有用，因为最初的参数往往是随机初始化的，初始的更新方向可能并不理想。

- **周期性调整**：某些优化策略采用周期性调整学习率的方式，这超出了本章讨论范围。有兴趣的读者可以参考[Izmailov 等人(2018)](https://arxiv.org/abs/1803.05407)的研究，了解如何通过对整个训练路径上的参数求平均来获得更好的解。

鉴于学习率调度的复杂性，大多数深度学习框架都提供了自动管理学习率的工具。在本节中，我们将探讨不同学习率调度策略如何影响模型的训练效果，并学习如何通过**学习率调度器**（learning rate scheduler）来有效控制学习过程。

## 一个简单的实验：感受学习率的影响

为了直观理解学习率的影响，我们从一个简单的实验开始。我们将使用一个现代化版本的 LeNet 网络（使用`ReLU`激活函数而非`sigmoid`，使用最大池化而非平均池化）在 Fashion-MNIST 数据集上进行训练。这个实验虽然简单，但足以展示学习率调度的核心概念。

```python
import math
import torch
from torch import nn
from torch.optim import lr_scheduler
import sys
import os

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# 添加本节依赖的函数：load_data_fashion_mnist、try_gpu、Animator、Accumulator、accuracy、evaluate_accuracy_gpu、train_ch6 等
from x.optimization.optimization import *


def net_fn():
    model = nn.Sequential(
        nn.Conv2d(1, 6, kernel_size=5, padding=2), nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(6, 16, kernel_size=5), nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Flatten(),
        nn.Linear(16 * 5 * 5, 120), nn.ReLU(),
        nn.Linear(120, 84), nn.ReLU(),
        nn.Linear(84, 10))

    return model

loss = nn.CrossEntropyLoss()
device = try_gpu()

batch_size = 256
train_iter, test_iter = load_data_fashion_mnist(batch_size=batch_size)

# 训练函数，支持学习率调度器
def train(net, train_iter, test_iter, num_epochs, loss, trainer, device,
          scheduler=None):
    net.to(device)
    animator = Animator(xlabel='epoch', xlim=[0, num_epochs],
                            legend=['train loss', 'train acc', 'test acc'])

    for epoch in range(num_epochs):
        metric = Accumulator(3)  # train_loss,train_acc,num_examples
        for i, (X, y) in enumerate(train_iter):
            net.train()
            trainer.zero_grad()
            X, y = X.to(device), y.to(device)
            y_hat = net(X)
            l = loss(y_hat, y)
            l.backward()
            trainer.step()
            with torch.no_grad():
                metric.add(l * X.shape[0], accuracy(y_hat, y), X.shape[0])
            train_loss = metric[0] / metric[2]
            train_acc = metric[1] / metric[2]
            if (i + 1) % 50 == 0:
                animator.add(epoch + i / len(train_iter),
                             (train_loss, train_acc, None))

        test_acc = evaluate_accuracy_gpu(net, test_iter)
        animator.add(epoch+1, (None, None, test_acc))

        # 如果提供了调度器，则更新学习率
        if scheduler:
            if scheduler.__module__ == lr_scheduler.__name__:
                # 使用PyTorch内置调度器
                scheduler.step()
            else:
                # 使用自定义调度器
                for param_group in trainer.param_groups:
                    param_group['lr'] = scheduler(epoch)

    print(f'train loss {train_loss:.3f}, train acc {train_acc:.3f}, '
          f'test acc {test_acc:.3f}')
```

首先，让我们使用固定学习率进行训练，观察模型的表现：

```python
lr, num_epochs = 0.3, 30
net = net_fn()
trainer = torch.optim.SGD(net.parameters(), lr=lr)
train(net, train_iter, test_iter, num_epochs, loss, trainer, device)
```

输出：

```log
train loss 0.128, train acc 0.951, test acc 0.885
```

从结果可以观察到，当训练准确率持续提高而测试准确率停滞不前时，模型开始出现过拟合现象。这就像学生在不断记忆考试样题（训练数据）但无法应对新的题目（测试数据）一样。两条准确率曲线之间的差距正是过拟合的体现。

## 学习率调度器：动态调整学习步伐

我们可以在每个训练周期（甚至每个批次）后调整学习率，使其动态适应优化进程。首先，我们演示如何手动调整学习率：

```python
lr = 0.1
trainer.param_groups[0]["lr"] = lr
print(f'learning rate is now {trainer.param_groups[0]["lr"]:.2f}')
```

输出：

```log
learning rate is now 0.10
```

更实用的方法是定义一个调度器，它能根据训练进展自动返回合适的学习率。下面我们实现一个简单的平方根衰减调度器，它将学习率设置为 $\eta = \eta_0 (t + 1)^{-\frac{1}{2}}$，其中 $\eta_0$ 是初始学习率，$t$ 是当前迭代轮数。

```python
class SquareRootScheduler:
    def __init__(self, lr=0.1):
        self.lr = lr

    def __call__(self, num_update):
        return self.lr * pow(num_update + 1.0, -0.5)
```

这个公式意味着学习率会随着训练的进行而逐渐减小，但减小的速度会随时间变缓。我们可以绘制这个调度器在不同迭代轮数下的学习率变化：

```python
scheduler = SquareRootScheduler(lr=0.1)
plot(torch.arange(num_epochs), [scheduler(t) for t in range(num_epochs)])
```

现在，让我们使用这个调度器进行训练，看看效果如何：

```python
net = net_fn()
trainer = torch.optim.SGD(net.parameters(), lr)
train(net, train_iter, test_iter, num_epochs, loss, trainer, device,
      scheduler)
```

输出：

```log
train loss 0.270, train acc 0.901, test acc 0.876
```

与固定学习率相比，使用平方根衰减调度器后模型表现有所改善：学习曲线更加平滑，过拟合程度减小。这有点像长跑比赛中的配速策略——开始时步伐稍大，随着比赛进行逐渐细调步幅，最终达到最佳表现。

关于为什么学习率衰减能减轻过拟合，一种理论认为较小的学习率导致参数更接近零，从而产生更简单的模型。然而，这种解释并不完整，因为我们并非提前停止训练，而只是逐渐降低学习率。实际上，学习率衰减的机制更为复杂，它通过限制参数空间的探索范围，有助于模型在最优解附近更加精细地搜索。

## 常用学习率调度策略

虽然学习率调度器的种类繁多，我们无法一一介绍，但以下是几种最常用的策略：

### 1. 单因子衰减调度器

多项式衰减的一种常见替代方案是乘法衰减（也称为指数衰减），其更新公式为：

$$\eta_{t+1} \leftarrow \eta_t \cdot \alpha$$

其中 $\alpha \in (0, 1)$ 是衰减因子。为了防止学习率衰减到过小的值，通常会设置一个下限：

$$\eta_{t+1} \leftarrow \max(\eta_{\min}, \eta_t \cdot \alpha)$$

这个公式确保学习率始终保持在一个合理的范围内，不会变得过小而导致训练停滞。下面是这种调度器的实现：

```python
class FactorScheduler:
    def __init__(self, factor=1, stop_factor_lr=1e-7, base_lr=0.1):
        self.factor = factor
        self.stop_factor_lr = stop_factor_lr
        self.base_lr = base_lr

    def __call__(self, num_update):
        self.base_lr = max(self.stop_factor_lr, self.base_lr * self.factor)
        return self.base_lr

scheduler = FactorScheduler(factor=0.9, stop_factor_lr=1e-2, base_lr=2.0)
plot(torch.arange(50), [scheduler(t) for t in range(50)])
```

### 2. 多因子调度器（阶梯式衰减）

训练深度网络的一种常见策略是将学习率保持为分段常数，并在特定时间点按给定比例降低学习率。这就像登山时的休息点——在平台上保持稳定步伐，到达新高度后再适应新的步伐。

具体来说，给定一组时间点 $s = \{5, 10, 20\}$，每当迭代轮数 $t \in s$ 时，我们执行 $\eta_{t+1} \leftarrow \eta_t \cdot \alpha$，其中 $\alpha$ 通常小于 1（例如 0.5 或 0.1）。

以下是使用 PyTorch 内置的`MultiStepLR`调度器实现这一策略的示例：

```python
net = net_fn()
trainer = torch.optim.SGD(net.parameters(), lr=0.5)
scheduler = lr_scheduler.MultiStepLR(trainer, milestones=[15, 30], gamma=0.5)

def get_lr(trainer, scheduler):
    lr = scheduler.get_last_lr()[0]
    trainer.step()
    scheduler.step()
    return lr

plot(torch.arange(num_epochs), [get_lr(trainer, scheduler)
                                  for t in range(num_epochs)])
```

这种阶梯式学习率调度的原理是：让优化过程在当前学习率下充分探索，直到权重向量的分布达到相对稳定的状态（驻点），然后降低学习率，使模型能够在更精细的尺度上搜索最优解。这可以提高模型找到更好局部最小值的能力。

```python
train(net, train_iter, test_iter, num_epochs, loss, trainer, device,
      scheduler)
```

输出：

```log
train loss 0.191, train acc 0.928, test acc 0.889
```

从结果看，多因子调度器确实帮助提高了测试准确率，达到了 0.889。

### 3. 余弦退火调度器

余弦调度器是由 Loshchilov 和 Hutter 在 2016 年提出的一种启发式算法。这种方法基于这样的思想：在训练初期，我们希望学习率保持较高以快速探索参数空间；而在训练后期，我们期望使用非常小的学习率来精细调整解决方案。

余弦调度器的公式如下，它定义了学习率在时间 $t \in [0, T]$ 内的变化：

$$\eta_t = \eta_T + \frac{\eta_0 - \eta_T}{2} \left(1 + \cos(\pi t/T)\right)$$

其中：

- $\eta_0$ 是初始学习率
- $\eta_T$ 是最终学习率（当 $t = T$ 时）
- $T$ 是总迭代轮数

当 $t > T$ 时，学习率保持为 $\eta_T$。

这个公式实现了学习率从 $\eta_0$ 到 $\eta_T$ 的平滑过渡，类似于余弦函数从 1 到-1 的变化。以下是余弦调度器的实现：

```python
class CosineScheduler:
    def __init__(self, max_update, base_lr=0.01, final_lr=0,
               warmup_steps=0, warmup_begin_lr=0):
        self.base_lr_orig = base_lr
        self.max_update = max_update
        self.final_lr = final_lr
        self.warmup_steps = warmup_steps
        self.warmup_begin_lr = warmup_begin_lr
        self.max_steps = self.max_update - self.warmup_steps

    def get_warmup_lr(self, epoch):
        increase = (self.base_lr_orig - self.warmup_begin_lr) \
                       * float(epoch) / float(self.warmup_steps)
        return self.warmup_begin_lr + increase

    def __call__(self, epoch):
        if epoch < self.warmup_steps:
            return self.get_warmup_lr(epoch)
        if epoch <= self.max_update:
            self.base_lr = self.final_lr + (
                self.base_lr_orig - self.final_lr) * (1 + math.cos(
                math.pi * (epoch - self.warmup_steps) / self.max_steps)) / 2
        return self.base_lr

scheduler = CosineScheduler(max_update=20, base_lr=0.3, final_lr=0.01)
plot(torch.arange(num_epochs), [scheduler(t) for t in range(num_epochs)])
```

在计算机视觉任务中，余弦退火调度常常能带来性能提升。让我们看看它在我们的实验中的表现：

```python
net = net_fn()
trainer = torch.optim.SGD(net.parameters(), lr=0.3)
train(net, train_iter, test_iter, num_epochs, loss, trainer, device,
      scheduler)
```

输出：

```log
train loss 0.207, train acc 0.923, test acc 0.892
```

余弦调度器进一步提高了测试准确率至 0.892，这证明了合适的学习率调度策略对模型性能的积极影响。

### 4. 预热策略：起步阶段的特殊照顾

对于某些复杂网络结构，特别是非常深的网络，直接使用较大的学习率可能导致训练不稳定甚至发散。而使用过小的学习率又会使训练进展缓慢。这就像车辆启动时，我们既不希望一脚油门导致打滑，也不希望速度太慢而耗时过长。

"预热"（warmup）策略提供了一个优雅的解决方案：在训练初期的几个迭代轮中，逐渐将学习率从较小的值增加到预定的初始值，然后再按照某种调度策略降低学习率。最简单的预热通常采用线性增长。

下面我们展示一个结合预热与余弦衰减的调度器：

```python
scheduler = CosineScheduler(20, warmup_steps=5, base_lr=0.3, final_lr=0.01)
plot(torch.arange(num_epochs), [scheduler(t) for t in range(num_epochs)])
```

这个调度器在前 5 个迭代轮中线性增加学习率，然后按照余弦函数逐渐降低。让我们观察这种策略的效果：

```python
net = net_fn()
trainer = torch.optim.SGD(net.parameters(), lr=0.3)
train(net, train_iter, test_iter, num_epochs, loss, trainer, device,
      scheduler)
```

输出：

```log
train loss 0.261, train acc 0.904, test acc 0.878
```

虽然最终测试准确率略低于纯余弦调度器，但我们可以观察到预热阶段（前 5 个迭代轮）的网络收敛更加平稳。这种平稳的开始对于防止深度网络中参数的过度发散特别重要。

Gotmare 等人（2018）的研究进一步表明，预热阶段能有效限制深度网络参数的发散程度，特别是对于网络中那些在训练初期进展较慢的部分。随机初始化的参数通常存在较大的不确定性，预热期允许模型首先建立一个相对合理的参数分布，然后再进行更大步长的优化。

## 小结与实践建议

学习率调度是深度学习优化的重要组成部分，它能显著影响模型的训练效果。基于我们的讨论，以下是一些关键要点和实践建议：

1. **动态调整的重要性**：在训练期间逐步降低学习率可以提高模型准确性并减少过拟合。这就像长跑比赛中的配速策略——开始略快，然后根据情况调整步伐。

2. **观察信号**：当训练进展趋于稳定时适时降低学习率，这有助于模型跳出局部最小值，找到更优的解。本质上，这确保了优化过程能有效收敛到合适的解，同时通过降低学习率减小参数的固有方差。

3. **调度策略选择**：

   - 简单任务可以使用单因子或平方根衰减
   - 深度网络通常适合阶梯式衰减或余弦退火
   - 计算机视觉任务中，余弦调度器表现尤为出色

4. **预热的价值**：对于复杂的深度网络，在正式训练前使用预热期可以防止参数发散，提高训练稳定性。

5. **整体考量**：学习率调度不仅影响训练速度，还会影响模型在测试集上的泛化能力和过拟合程度。即使训练误差相同，不同的优化算法和学习率调度可能导致测试表现的显著差异。

正如一位经验丰富的驾驶员知道何时加速、何时刹车，一个熟练的深度学习实践者也应该掌握如何根据不同阶段调整学习率，以达到最佳的训练效果。随着你积累更多经验，这种"调度直觉"将成为你的宝贵技能。

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_optimization/lr-scheduler.md)。本篇为 D2L-x 整理的学习笔记。
