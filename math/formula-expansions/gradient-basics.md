# 梯度、链式法则与优化方向

目标：从“函数怎么变化”开始，逐步理解导数、偏导、梯度、学习率、梯度下降、梯度上升、链式法则和反向传播，并解释为什么策略优化代码里经常把要最大化的目标写成带负号的 loss。

这篇文档是 [Policy Gradient](policy-gradient.md) 和 [PPO Ratio 与 Clip](ppo-ratio-and-clip.md) 的前置基础。学习时可以先把梯度理解成“调参数时的方向提示”：它告诉我们如果想让某个目标变大或变小，参数应该往哪个方向移动。

## 1. 为什么训练需要“变化方向”

训练模型时，我们通常有两类量：

| 量 | 例子 | 我们希望它怎样 |
|---|---|---|
| loss | 预测错了多少、负对数似然、cross entropy | 越小越好 |
| objective | 奖励、策略收益、想最大化的分数 | 越大越好 |

模型能调整的是参数。可以把参数想成一排旋钮：一个旋钮控制某个权重，另一个旋钮控制某个偏置，还有更多旋钮控制更深层的权重。

问题是：每个旋钮应该往左拧还是往右拧？每次拧多少？

导数和梯度就是回答这个问题的数学工具。它们不直接告诉你“最终答案是什么”，而是告诉你“在当前这个位置，往哪里动会让函数值变大或变小”。

## 2. 从生活里的坡度理解导数

先只看一个输入和一个输出：

$$
y=f(x)
$$

这里 $x$ 可以理解成一个旋钮的位置，$y$ 是旋钮位置造成的结果。导数表示：当 $x$ 在当前位置稍微变动一点时，$y$ 会怎样变化。

生活化地看，导数就像坡度：

| 坡度 | 数学里的导数 | 直觉 |
|---|---:|---|
| 上坡很陡 | 很大的正数 | 往右走一点，函数值明显变大 |
| 平地 | 接近 $0$ | 往右走一点，函数值几乎不变 |
| 下坡 | 负数 | 往右走一点，函数值变小 |

所以导数不只是“公式结果”，它有方向和强度两个含义：

1. 正负号告诉我们函数值往哪边变。
2. 绝对值大小告诉我们变化有多快。

## 3. 从平均变化率到瞬时变化率

一维函数 $f(x)$ 的平均变化率是：

$$
\frac{f(x+h)-f(x)}{h}
$$

这里：

| 符号 | 含义 |
|---|---|
| $x$ | 当前输入位置 |
| $h$ | 输入上的一小步变化 |
| $x+h$ | 移动一小步之后的新位置 |
| $f(x)$ | 当前位置的函数值 |
| $f(x+h)$ | 新位置的函数值 |
| $f(x+h)-f(x)$ | 输出变化了多少 |
| $\frac{f(x+h)-f(x)}{h}$ | 每移动 1 单位输入，输出平均变化多少 |

如果 $h$ 比较大，这只是“从一个点到另一个点的平均坡度”。导数想要的是“当前位置这一瞬间的坡度”，所以让 $h$ 越来越小：

$$
f'(x)
=
\lim_{h \to 0}
\frac{f(x+h)-f(x)}{h}
$$

符号说明：

| 符号 | 含义 |
|---|---|
| $f'(x)$ | 函数 $f$ 在 $x$ 处的导数 |
| $\lim_{h\to 0}$ | 让 $h$ 越来越接近 $0$ |
| $h\to0$ | 不是真的取 $h=0$，而是观察变化越来越小时的趋势 |

注意一个容易混淆的点：这里不能直接把 $h$ 设成 $0$，因为分母会变成 $0$。极限的意思是看 $h$ 趋近于 $0$ 时，整个比值趋近什么。

## 4. 一个参数：导数告诉我们往哪边调

看一个简单函数：

$$
f(x)=x^2
$$

它的导数是：

$$
f'(x)=2x
$$

在 $x=3$ 时：

$$
f'(3)=6
$$

这表示：在 $x=3$ 附近，$x$ 增加一点，$f(x)$ 会比较快地增加。

用小步近似看：

$$
f(3.01)-f(3)
=
3.01^2-3^2
=
9.0601-9
=
0.0601
$$

输入只增加 $0.01$，输出增加大约 $0.06$，比例接近 $6$。

如果在 $x=-3$：

$$
f'(-3)=-6
$$

这表示：在 $x=-3$ 附近，$x$ 增加一点，$f(x)$ 反而会变小。导数的正负号就是方向提示。

## 5. 多个参数：梯度是一组旋钮的调节提示

模型参数通常不止一个数，而是一组数：

$$
\theta =
(\theta_1,\theta_2,\dots,\theta_n)
$$

这里 $\theta$ 是希腊字母 theta，常用来表示“模型参数整体”。可以把它理解成一个装着所有旋钮位置的向量。

函数也变成：

$$
f(\theta_1,\theta_2,\dots,\theta_n)
$$

当有多个旋钮时，我们可以问：只动第 $i$ 个旋钮，其他旋钮暂时不动，函数会怎么变？这就是偏导：

$$
\frac{\partial f}{\partial \theta_i}
$$

符号说明：

| 符号 | 含义 |
|---|---|
| $\partial$ | 偏导符号，用在多变量函数里 |
| $\frac{\partial f}{\partial \theta_i}$ | 只看 $\theta_i$ 这个参数变化时，$f$ 的局部变化率 |
| 下标 $i$ | 第几个参数 |

把所有偏导排在一起，就得到梯度：

$$
\nabla_\theta f
=
\left(
\frac{\partial f}{\partial \theta_1},
\frac{\partial f}{\partial \theta_2},
\dots,
\frac{\partial f}{\partial \theta_n}
\right)
$$

符号说明：

| 符号 | 含义 |
|---|---|
| $\nabla$ | nabla，读作“梯度”相关的符号 |
| $\nabla_\theta f$ | $f$ 对参数 $\theta$ 的梯度 |
| 梯度向量里的每一项 | 一个参数旋钮的方向提示 |

梯度的直觉：

> $\nabla_\theta f$ 指向让 $f$ 增长最快的局部方向。

如果把参数空间想成一张地图，$f(\theta)$ 是当前位置的高度，那么梯度就是当前位置最陡的上坡方向。想让高度升高，就顺着梯度走；想让高度降低，就反着梯度走。

## 6. 学习率：每次沿提示走多远

梯度告诉我们方向，但不会自动决定走多远。学习率 $\alpha$ 控制每一步的大小。

常见更新里会出现：

$$
\alpha \nabla_\theta f
$$

这里：

| 符号 | 含义 |
|---|---|
| $\alpha$ | 学习率，通常是一个小正数 |
| $\nabla_\theta f$ | 当前梯度方向 |
| $\alpha\nabla_\theta f$ | 实际要走的一步 |

生活化理解：梯度像路牌，学习率像步幅。路牌告诉你往哪边走，步幅决定你一步迈多大。

如果学习率太小，训练可能很慢；如果学习率太大，可能一步跨过合适位置，甚至让 loss 震荡或发散。

## 7. 梯度下降：让 loss 变小

如果目标是最小化 loss：

$$
\min_\theta \mathcal{L}(\theta)
$$

这里 $\mathcal{L}$ 通常表示 loss。梯度：

$$
\nabla_\theta \mathcal{L}(\theta)
$$

指向让 loss 上升最快的方向。我们想让 loss 下降，所以要反着梯度走：

$$
\theta
\leftarrow
\theta
-
\alpha
\nabla_\theta \mathcal{L}(\theta)
$$

符号说明：

| 符号 | 含义 |
|---|---|
| $\leftarrow$ | 用右边的新值更新左边的变量 |
| $\theta$ | 当前参数 |
| $\mathcal{L}(\theta)$ | 当前参数下的 loss |
| $-$ | 反着梯度方向走 |

一个一维例子：

$$
\mathcal{L}(\theta)=(\theta-2)^2
$$

最小点在 $\theta=2$。如果当前 $\theta=-3$：

$$
\frac{d\mathcal{L}}{d\theta}
=
2(\theta-2)
=
2(-3-2)
=
-10
$$

用学习率 $\alpha=0.1$ 更新：

$$
\theta
\leftarrow
-3 - 0.1(-10)
=
-2
$$

参数从 $-3$ 走到 $-2$，确实更靠近最小点 $2$。

## 8. 梯度上升：让 objective 变大

有些目标不是要最小化，而是要最大化。例如策略优化里常写：

$$
\max_\theta J(\theta)
$$

这里 $J$ 常表示 objective，也就是想变大的目标。因为梯度指向让 $J$ 增长最快的方向，所以最大化时顺着梯度走：

$$
\theta
\leftarrow
\theta
+
\alpha
\nabla_\theta J(\theta)
$$

一个一维例子：

$$
J(\theta)=-(\theta-2)^2
$$

这个函数最大点也在 $\theta=2$。如果当前 $\theta=-3$：

$$
\frac{dJ}{d\theta}
=
-2(\theta-2)
=
-2(-3-2)
=
10
$$

用学习率 $\alpha=0.1$ 做梯度上升：

$$
\theta
\leftarrow
-3 + 0.1(10)
=
-2
$$

这和上一节一样，也朝着 $\theta=2$ 走。

## 9. 为什么最大化可以写成最小化负 loss

深度学习框架和优化器通常习惯最小化 loss。那如果数学目标是最大化 $J(\theta)$，可以把它改写成：

$$
\mathcal{L}(\theta)=-J(\theta)
$$

最大化 $J$ 等价于最小化 $-J$，因为一个数越大，它的负数越小。

梯度上也完全对应：

$$
\nabla_\theta \mathcal{L}(\theta)
=
\nabla_\theta[-J(\theta)]
=
-
\nabla_\theta J(\theta)
$$

梯度下降最小化 $\mathcal{L}$：

$$
\theta
\leftarrow
\theta
-
\alpha
\nabla_\theta \mathcal{L}(\theta)
$$

代入 $\nabla_\theta \mathcal{L}(\theta)=-\nabla_\theta J(\theta)$：

$$
\theta
\leftarrow
\theta
-
\alpha
[-\nabla_\theta J(\theta)]
=
\theta
+
\alpha
\nabla_\theta J(\theta)
$$

这正是梯度上升。

结论：

> 最大化 objective $J$，等价于最小化 loss $-J$。

这就是 PPO 或 policy gradient 代码里 actor loss 常带负号的根本原因。负号不是说“好动作要被惩罚”，而是把最大化目标翻译成优化器默认的最小化形式。

## 10. 链式法则：影响会沿路径相乘

模型训练里常见的是复合函数。一个变量先影响中间变量，中间变量再影响最终结果：

```text
x -> u -> y
```

写成公式：

$$
u=g(x)
$$

$$
y=f(u)
$$

链式法则说：

$$
\frac{dy}{dx}
=
\frac{dy}{du}
\frac{du}{dx}
$$

生活化理解：如果一个开关 $x$ 影响水龙头开度 $u$，水龙头开度 $u$ 又影响水量 $y$，那么 $x$ 对水量 $y$ 的影响等于两段影响相乘。

数值例子：

$$
u=3x+1
$$

$$
y=u^2
$$

当 $x=2$：

$$
u=3(2)+1=7
$$

第一段影响：

$$
\frac{du}{dx}=3
$$

第二段影响：

$$
\frac{dy}{du}=2u=14
$$

所以：

$$
\frac{dy}{dx}
=
14 \times 3
=
42
$$

也可以直接把 $u$ 代回去：

$$
y=(3x+1)^2
$$

对 $x$ 求导：

$$
\frac{dy}{dx}
=
2(3x+1)\cdot3
$$

在 $x=2$ 时同样得到 $42$。

## 11. 反向传播：自动把链式法则从后往前算完

神经网络可以看成一长串复合函数：

```text
parameters -> hidden states -> logits -> logprob -> loss
```

训练时，我们关心：

$$
\nabla_\theta \mathcal{L}(\theta)
$$

也就是 loss 对所有参数的梯度。

反向传播做的事情，就是从 loss 开始，沿着计算图一层层往回应用链式法则。每经过一段计算，就乘上这一段的局部导数或局部梯度。

例如某个简化路径：

```text
theta -> z -> y -> loss
```

链式法则对应：

$$
\frac{\partial \mathcal{L}}{\partial \theta}
=
\frac{\partial \mathcal{L}}{\partial y}
\frac{\partial y}{\partial z}
\frac{\partial z}{\partial \theta}
$$

这也是为什么激活函数、softmax、log、loss 的局部导数都会影响训练。它们都在这条反向链路上，把后面传回来的梯度转换后再传给前面。

## 12. 一个和 logprob 有关的最小例子

策略梯度里经常出现：

$$
\log \pi_\theta(a \mid s) A
$$

先拆符号：

| 符号 | 含义 |
|---|---|
| $\pi_\theta$ | 参数为 $\theta$ 的策略模型 |
| $s$ | 状态或输入上下文 |
| $a$ | 采样到的动作，LLM 里可以理解成某个 token |
| $\pi_\theta(a\mid s)$ | 模型在状态 $s$ 下选择动作 $a$ 的概率 |
| $\log \pi_\theta(a\mid s)$ | 这个动作概率的对数，也就是 logprob |
| $A$ | advantage，表示这个动作比基准好多少或差多少 |

考虑非常简化的目标：

$$
J(\theta)
=
\log \pi_\theta(a \mid s) A
$$

这里通常把 $A$ 当作训练信号，而不是 actor loss 要更新的对象。也就是说，对 actor 参数 $\theta$ 求梯度时，$A$ 暂时看作常数：

$$
\nabla_\theta J(\theta)
=
A
\nabla_\theta \log \pi_\theta(a \mid s)
$$

为什么 $A$ 可以被拿到前面？因为它不依赖当前要求导的 actor 参数路径时，对 $\theta$ 来说就是常数。常数乘函数的导数是：

$$
\nabla_\theta [A f(\theta)]
=
A\nabla_\theta f(\theta)
$$

方向直觉：

| $A$ 的符号 | 含义 | 梯度上升会怎样 |
|---|---|---|
| $A>0$ | 这个动作比预期好 | 提高这个动作的 logprob |
| $A<0$ | 这个动作比预期差 | 降低这个动作的 logprob |
| $A=0$ | 和基准差不多 | 几乎不给这个动作额外推动 |

如果优化器要最小化 loss，就写成：

$$
\mathcal{L}(\theta)
=
-
\log \pi_\theta(a \mid s) A
$$

这个负号只是把“最大化好动作的目标”变成“最小化 loss”。

## 13. 常见误区

### 13.1 误区：梯度就是参数更新量

不准确。梯度只是方向和局部变化率，真正更新量还会受到学习率、优化器状态、梯度裁剪、权重衰减等影响。

例如 Adam 不只是用当前梯度更新参数，还会维护一阶、二阶动量估计。因此同一个梯度值，在不同优化器状态下可能产生不同更新量。

### 13.2 误区：loss 越大，梯度一定越大

不一定。梯度取决于局部斜率，不只取决于函数值大小。

一个位置 loss 很大，但曲线很平，梯度也可能很小；另一个位置 loss 不算特别大，但曲线很陡，梯度可能很大。

### 13.3 误区：所有目标都应该梯度下降

优化器通常执行梯度下降，但数学目标有时是最大化。此时需要把目标取负，变成要最小化的 loss。

### 13.4 误区：advantage 一定要被 actor loss 反向传播更新

通常不需要。policy loss 中的 advantage 多数情况下作为训练信号使用，会 `detach` 或视为常数，避免 actor loss 的梯度传回 reward、critic 或 advantage 计算路径。

这不是说 advantage 永远不能来自可学习模型，而是说 actor loss 这条路径通常只希望更新 actor 参数本身。

### 13.5 误区：梯度方向永远是全局最优方向

梯度只描述当前位置附近的局部方向。它告诉你“从当前点走一小步，哪里更可能让函数变大或变小”，不保证一步就到全局最优。

## 14. 和 PPO 的连接

PPO actor objective 是要最大化：

$$
L^{\mathrm{CLIP}}(\theta)
=
\mathbb{E}_t
\left[
\min
\left(
\rho_t(\theta)A_t,
\operatorname{clip}
\left(
\rho_t(\theta),
1-\epsilon,
1+\epsilon
\right)A_t
\right)
\right]
$$

这篇不展开 PPO 公式，只先解释里面第一次看到容易困惑的符号：

| 符号 | 含义 |
|---|---|
| $L^{\mathrm{CLIP}}(\theta)$ | PPO 想最大化的 clipped objective |
| $\mathbb{E}_t[\cdot]$ | 对时间步或 token 位置取平均 |
| $\rho_t(\theta)$ | 当前策略和旧策略的概率比值 |
| $A_t$ | 第 $t$ 个位置的 advantage |
| $\operatorname{clip}(\cdot)$ | 把比值限制在一个区间内 |
| $\epsilon$ | clip 区间的宽度超参数 |
| $\min(\cdot,\cdot)$ | 在未裁剪项和裁剪项里取更保守的那个 |

当前只需要抓住一件事：这个 $L^{\mathrm{CLIP}}(\theta)$ 是要最大化的 objective。

代码里常写成最小化：

$$
\mathcal{L}_{\mathrm{actor}}(\theta)
=
-
L^{\mathrm{CLIP}}(\theta)
$$

因此读 PPO 代码时看到负号，不要理解成“惩罚好动作”。它只是把最大化目标转换成优化器习惯的最小化 loss。

继续阅读时，可以把这篇作为几个问题的前置答案：

1. 为什么 `loss.backward()` 能算出参数更新方向？
2. 为什么最大化目标常写成负 loss？
3. 为什么 `advantage` 的正负号会决定提高还是降低某个 token 的 logprob？
4. 为什么 PPO 里 actor objective 和 actor loss 只差一个负号？
