# Actor-Critic 算法详解

## 1. 强化学习基础概念

**强化学习**是机器学习的一个分支，通过让智能体（Agent）与环境互动来学习最优决策。与监督学习不同，强化学习没有明确的"正确答案"，而是通过**奖励信号**引导学习过程。

想象一个小孩学习骑自行车：

- 没有人能精确告诉他肌肉应该如何用力（没有标签数据）
- 他通过尝试、跌倒、调整来学习（与环境互动）
- 当能保持平衡骑行时获得成就感（奖励信号）

强化学习有两种基本方法：

- **基于策略（Policy-based）**：直接学习"做什么"的策略
- **基于价值（Value-based）**：学习每个状态或动作的"价值"

**A2C（Advantage Actor-Critic）** 是一种结合了这两种方法优点的强化学习算法。A2C 代表"Advantage Actor-Critic"，它是 A3C（Asynchronous Advantage Actor-Critic）算法的同步版本，保留了优势函数的核心思想，但采用了更稳定的同步更新机制。

## 2. Actor-Critic 框架解析

### 2.1 双重架构的设计思想

Actor-Critic 框架结合了策略学习和价值评估：

- **Actor（演员）**：负责策略学习，决定在给定状态下应采取什么动作
- **Critic（评论家）**：负责价值估计，评判状态和动作的好坏

框架交互流程如下：

```
                状态 s
                  ↓
┌─────────────────────────────────────┐
│              Environment            │
└─────────────────────────────────────┘
        ↑                    ↓
    动作 a               奖励 r, 新状态 s'
        ↑                    ↓
 ┌─────────┐              ┌──────────┐
 │  Actor  │←─────────────│  Critic  │
 └─────────┘   优势值 A    └──────────┘
    策略 π        A = r + γV(s') - V(s)
```

这个交互过程展示了：

1. Actor 根据当前状态 s 选择动作 a
2. 环境接收动作并返回奖励 r 和新状态 s'
3. Critic 评估状态价值并计算优势值 A
4. Actor 根据优势值调整策略

### 2.2 生活化比喻：餐厅经营

想象经营一家餐厅：

- **厨师**（Actor）尝试不同的菜谱和烹饪方法
- **品鉴师**（Critic）对每道菜进行评分
- 两者共同努力使餐厅菜品达到最佳水平

### 2.3 数学表示

- Actor 维护一个策略函数 $\pi_\theta(a|s)$，表示在状态 $s$ 下选择动作 $a$ 的概率，其中 $\theta$ 是策略参数
- Critic 维护一个价值函数 $V_\phi(s)$，估计状态 $s$ 的长期价值，其中 $\phi$ 是价值函数参数

#### 2.3.1 策略函数的具体形式

策略函数的具体形式取决于动作空间的类型：

1. **离散动作空间**：使用 Softmax 函数

   ```python
   def policy_discrete(state):
       logits = actor_network(state)  # 输出原始分数
       probs = softmax(logits)        # 转换为概率分布
       return probs
   ```

   数学形式：
   $$\pi_\theta(a|s) = \frac{e^{f_\theta(s,a)}}{\sum_{a'} e^{f_\theta(s,a')}}$$

   **为什么选择 Softmax**：

   - 将任意实数值转换为(0,1)区间内的值
   - 确保所有动作概率的总和为 1，满足概率分布的基本要求
   - 保持各动作之间的相对大小关系
   - 可微分，便于反向传播优化

2. **连续动作空间**：使用高斯分布

   ```python
   def policy_continuous(state):
       mean = actor_network(state)    # 神经网络输出动作均值

       # 标准差的两种处理方式:
       # 方式1: 作为可学习参数(推荐)
       log_std = policy_std_parameter  # 可学习参数，通常初始化为0附近的值
       std = torch.exp(log_std)        # 使用exp确保标准差为正

       # 方式2: 由神经网络预测
       # log_std = std_network(state)  # 另一个神经网络预测标准差的对数值
       # std = torch.exp(log_std)      # 同样使用exp确保为正

       return Normal(mean, std)       # 返回高斯分布
   ```

   数学形式：
   $$\pi_\theta(a|s) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(a-\mu_\theta(s))^2}{2\sigma^2}\right)$$

   **为什么选择高斯分布**：

   - 在连续空间中提供平滑的概率密度函数
   - 积分为 1，满足概率密度函数的要求
   - 只需定义均值和方差两个参数即可表示
   - 支持重参数化技巧，便于梯度传播
   - 最大熵性质，在给定均值和方差约束下，高斯分布具有最大熵

其中：

- $\mu_\theta(s)$ 是神经网络预测的动作均值，完全由状态决定
- $\sigma$ 是动作分布的标准差，有两种常见处理方式：
  1. 作为独立的可学习参数向量（与状态无关）
  2. 通过另一个神经网络从状态预测（$\sigma_\theta(s)$）
- 使用对数标准差（log_std）而非直接的标准差，确保训练稳定性并保持标准差恒正

## 3. 优势函数：智能决策的核心

### 3.1 基本价值函数

强化学习中有两种基本价值函数：

- **状态价值函数 $V(s)$**：处于状态 $s$ 并遵循当前策略的预期累积奖励
- **动作价值函数 $Q(s,a)$**：在状态 $s$ 下执行动作 $a$ 并之后遵循当前策略的预期累积奖励

### 3.2 优势函数定义

优势函数结合了这两种价值函数，定义为：

$$A(s, a) = Q(s, a) - V(s)$$

优势函数回答的问题是："这个动作比平均水平好多少？"

- 如果 $A(s,a) > 0$：动作 $a$ 比平均水平好
- 如果 $A(s,a) < 0$：动作 $a$ 比平均水平差
- 如果 $A(s,a) = 0$：动作 $a$ 与平均水平相当

### 3.3 生活化比喻：投资决策

想象你有多种投资选择：

- 市场平均回报率是 8%（$V(s)$）
- 投资 A 的预期回报率是 10%（$Q(s,a_1)$）
- 投资 B 的预期回报率是 6%（$Q(s,a_2)$）

那么：

- 投资 A 的优势是 +2%（$A(s,a_1) = 10\% - 8\% = 2\%$）
- 投资 B 的优势是 -2%（$A(s,a_2) = 6\% - 8\% = -2\%$）

这清晰地表明，投资 A 比平均水平好，而投资 B 比平均水平差。

## 4. A2C 工作流程

### 4.1 算法步骤解析

1. **初始化**：

   - 随机初始化 Actor 的策略参数 $\theta$
   - 随机初始化 Critic 的价值函数参数 $\phi$

2. **收集经验**：

   - Actor 观察当前状态 $s$
   - 根据策略 $\pi_\theta(a|s)$ 选择动作 $a$
   - 执行动作 $a$，获得奖励 $r$ 和新状态 $s'$
   - 存储经验元组 $(s, a, r, s')$

3. **计算目标和优势**：

   - Critic 计算当前状态价值 $V_\phi(s)$
   - Critic 计算下一状态价值 $V_\phi(s')$
   - 计算时序差分（TD）目标：$y = r + \gamma V_\phi(s')$，其中 $\gamma$ 是折扣因子
   - 计算优势：$A(s,a) = y - V_\phi(s) = r + \gamma V_\phi(s') - V_\phi(s)$

4. **更新 Critic**：

   - 损失函数：$L_\text{Critic}(\phi) = \frac{1}{2}(y - V_\phi(s))^2$
   - 梯度下降更新：$\phi \leftarrow \phi - \alpha_\text{critic} \nabla_\phi L_\text{Critic}(\phi)$

5. **更新 Actor**：
   - 策略梯度：$\nabla_\theta J(\theta) = \nabla_\theta \log \pi_\theta(a|s) \cdot A(s,a)$
   - 梯度上升更新：$\theta \leftarrow \theta + \alpha_\text{actor} \nabla_\theta J(\theta)$

### 4.2 梯度符号 $\nabla$ 的含义

梯度 $\nabla$ 是偏导数的向量表示形式，指示函数值增长最快的方向。在标量函数 $f(x_1, x_2, ..., x_n)$ 中，梯度定义为：

$$\nabla f = \left(\frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, ..., \frac{\partial f}{\partial x_n}\right)$$

在 A2C 算法中：

- $\nabla_\theta \log \pi_\theta(a|s)$ 表示策略函数对数的梯度，指示如何调整参数 $\theta$ 来增加选择动作 $a$ 的概率
- $\nabla_\phi L_\text{Critic}(\phi)$ 表示 Critic 损失函数的梯度，指示如何调整参数 $\phi$ 来减小预测误差

### 4.3 策略梯度中的对数函数

在 A2C 的策略梯度公式中使用对数函数有三个主要原因：

1. **对数梯度技巧（Log-derivative trick）**：
   使用对数梯度技巧可以将复杂的概率梯度转化为易于计算的形式：
   $$\nabla_\theta P(\tau|\theta) = P(\tau|\theta) \nabla_\theta \log P(\tau|\theta)$$
   这使我们可以从样本中估计梯度，而无需知道概率分布的完整形式。

2. **数值稳定性**：
   概率值 $\pi_\theta(a|s)$ 通常很小，对数函数可以将小概率值转换为更适合计算的范围。

3. **比例更新**：
   对数函数将乘法变为加法，实现按比例调整策略的效果，即：
   - 当 $A(s,a) > 0$ 时，按比例增加选择动作 $a$ 的概率
   - 当 $A(s,a) < 0$ 时，按比例减少选择动作 $a$ 的概率

## 5. 贝尔曼方程：强化学习的基石

### 5.1 贝尔曼方程定义

贝尔曼方程描述了最优决策的递归特性。状态价值函数的贝尔曼方程为：

$$V^\pi(s) = \mathbb{E}_{a \sim \pi}\left[ r(s,a) + \gamma \mathbb{E}_{s' \sim P} [V^\pi(s')] \right]$$

完整展开形式：

$$V^\pi(s) = \sum_{a} \pi(a|s) \left( r(s,a) + \gamma \sum_{s'} P(s'|s,a) V^\pi(s') \right)$$

其中：

- $V^\pi(s)$：遵循策略 $\pi$ 时，状态 $s$ 的价值
- $\pi(a|s)$：在状态 $s$ 下选择动作 $a$ 的概率
- $r(s,a)$：在状态 $s$ 下执行动作 $a$ 的即时奖励
- $\gamma$：折扣因子（$0 \leq \gamma \leq 1$）
- $P(s'|s,a)$：在状态 $s$ 下执行动作 $a$ 后转移到状态 $s'$ 的概率

### 5.2 贝尔曼方程的直观理解

贝尔曼方程表明：当前状态的价值 = 即时奖励 + 未来状态价值的折扣。

就像旅游规划：

- 当前城市的价值 = 这个城市的直接体验 + 从这里可以去的下一个城市的折扣价值
- 如果当前城市有美食（高即时奖励），即使下一站一般，总体体验也可能不错
- 如果当前城市平淡，但能方便地去到一个绝佳目的地（高未来价值），也值得考虑

### 5.3 A2C 与贝尔曼方程的联系

在 A2C 中，Critic 试图学习符合贝尔曼方程的价值函数，通过最小化时序差分（TD）误差：

$$\delta = r + \gamma V(s') - V(s)$$

这个 TD 误差实际上是优势函数的一种单步近似：

$$A(s,a) \approx r + \gamma V(s') - V(s) = \delta$$

TD 误差作为优势函数的近似有以下特点：

1. **计算简单**：只需要当前奖励和相邻两个状态的价值估计
2. **在线更新**：每步交互后即可更新，不需要等待完整轨迹
3. **偏差存在**：假设当前价值函数估计准确，但在学习初期往往不够准确
4. **适合非回合性任务**：对于连续性、无明确终止状态的任务尤为适用

这种近似是实际实现中常用的方法，特别是在训练初期，但在一些需要更精确优势估计的情况下，可能需要使用更复杂的方法（如 GAE）。

## 6. 优势函数的详细推导

从定义开始：$A(s,a) = Q(s,a) - V(s)$

动作价值函数 $Q(s,a)$ 可以表示为：
$$Q(s,a) = r(s,a) + \gamma \mathbb{E}_{s'} [V(s')]$$

优势函数可以通过不同方式近似：

1. **单步近似（TD 误差）**：
   使用单步采样得到的样本估计优势：
   $$A(s,a) \approx r + \gamma V(s') - V(s) = \delta$$

   这种方法计算简单但可能高偏差。

2. **蒙特卡洛估计**：
   使用完整轨迹的折扣回报：
   $$A(s,a) \approx G_t - V(s)$$

   其中 $G_t = \sum_{i=t}^T \gamma^{i-t} r_i$ 是从时间 $t$ 直到轨迹结束的折扣回报总和。

   这种方法无偏但高方差。

3. **n 步优势**：
   结合以上两种方法的优点：
   $$A(s,a) \approx \sum_{i=0}^{n-1} \gamma^i r_{t+i} + \gamma^n V(s_{t+n}) - V(s_t)$$

   通过调整 $n$ 值可以在偏差和方差之间取得平衡。

4. **广义优势估计（GAE）**：
   最常用的方法，将不同步长的优势估计进行指数加权平均：
   $$A^{GAE(\gamma, \lambda)}_t = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}$$

   其中 $\lambda$ 是控制偏差-方差平衡的超参数（0≤λ≤1）。

## 7. 策略梯度公式的完整推导

策略梯度定理的核心公式是：

$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\left[\nabla_\theta \log \pi_\theta(a|s) \cdot Q^{\pi_\theta}(s,a)\right]$$

引入基线（状态值函数）减少方差：

$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\left[\nabla_\theta \log \pi_\theta(a|s) \cdot \left(Q^{\pi_\theta}(s,a) - V^{\pi_\theta}(s)\right)\right]$$

这里 $Q^{\pi_\theta}(s,a) - V^{\pi_\theta}(s)$ 就是优势函数 $A^{\pi_\theta}(s,a)$，所以：

$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\left[\nabla_\theta \log \pi_\theta(a|s) \cdot A^{\pi_\theta}(s,a)\right]$$

在实践中，我们使用时序差分(TD)误差作为优势函数的近似，最终得到：

$$\nabla_\theta J(\theta) \approx \mathbb{E}_{\pi_\theta}\left[\nabla_\theta \log \pi_\theta(a|s) \cdot \delta\right]$$

### 7.1 为什么使用期望？

策略梯度中使用期望有两个重要原因：

1. **随机性处理**：强化学习环境本质上是随机的

   - 策略是概率分布
   - 环境转移可能是随机的
   - 期望帮助我们处理这种随机性

2. **样本效率**：
   - 不可能尝试所有可能的状态-动作对
   - 通过采样近似期望
   - 使用重要性采样进行离线学习

### 7.2 对数梯度技巧的直观解释

对数梯度技巧（Log-derivative trick）是策略梯度的核心：

$$\nabla_\theta \pi_\theta(a|s) = \pi_\theta(a|s) \nabla_\theta \log \pi_\theta(a|s)$$

这个技巧的直观理解：

1. **数值稳定性**：

   ```python
   # 不稳定的直接梯度
   direct_gradient = compute_gradient(probability)

   # 稳定的对数梯度
   log_gradient = probability * compute_gradient(log_probability)
   ```

2. **比例更新**：
   - 对数函数将乘法转换为加法
   - 梯度更新与概率成正比
   - 防止小概率动作的梯度消失

### 7.3 基线减除的直观理解

引入基线（通常是状态值函数）：

$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\left[\nabla_\theta \log \pi_\theta(a|s) \cdot (Q^{\pi_\theta}(s,a) - V^{\pi_\theta}(s))\right]$$

为什么这样做？让我们通过一个具体例子理解：

```python
# 假设在某个状态下有两个动作
actions = {
    'left': {'probability': 0.3, 'reward': 5},
    'right': {'probability': 0.7, 'reward': 8}
}

# 不使用基线
gradient_left = log_gradient(0.3) * 5    # 较小的正梯度
gradient_right = log_gradient(0.7) * 8   # 较大的正梯度

# 使用基线 (假设 V(s) = 7)
gradient_left = log_gradient(0.3) * (5 - 7)    # 负梯度
gradient_right = log_gradient(0.7) * (8 - 7)   # 正梯度
```

基线减除的好处：

1. **相对优势**：

   - 不再是绝对的好坏
   - 而是相对于平均水平的好坏
   - 帮助区分真正好的动作

2. **方差减少**：

   - 减少奖励规模的影响
   - 使训练更稳定
   - 加快收敛速度

3. **自适应基准**：
   - 基线随环境变化而调整
   - 适应不同的奖励尺度
   - 处理非平稳环境

### 7.4 数学证明的补充说明

基线减除不引入偏差的证明中：

$$\mathbb{E}_{\pi_\theta}\left[\nabla_\theta \log \pi_\theta(a|s) \cdot b(s)\right] = 0$$

这个等式的直观理解：

1. **概率和为 1**：

   - $\sum_a \pi_\theta(a|s) = 1$ 对任何 $\theta$ 都成立
   - 因此其导数必须为 0

2. **对数导数的性质**：

   - $\nabla_\theta \log \pi_\theta(a|s) = \frac{\nabla_\theta \pi_\theta(a|s)}{\pi_\theta(a|s)}$
   - 这就是为什么对数梯度与概率的乘积会抵消

3. **基线的独立性**：
   - $b(s)$ 只依赖于状态
   - 不影响动作的相对优势
   - 可以安全地减去而不改变期望梯度

## 8. 基线减除的数学证明

为什么在策略梯度中减去基线（状态值函数）不会引入偏差？我们可以证明：

$$\mathbb{E}_{\pi_\theta}\left[\nabla_\theta \log \pi_\theta(a|s) \cdot b(s)\right] = 0$$

其中 $b(s)$ 是仅依赖于状态 $s$ 的任意函数（基线）。

证明：

$$
\begin{align*}
\mathbb{E}_{\pi_\theta}\left[\nabla_\theta \log \pi_\theta(a|s) \cdot b(s)\right] &= \sum_a \pi_\theta(a|s) \nabla_\theta \log \pi_\theta(a|s) \cdot b(s)\\
&= b(s) \sum_a \pi_\theta(a|s) \nabla_\theta \log \pi_\theta(a|s)\\
&= b(s) \sum_a \pi_\theta(a|s) \frac{\nabla_\theta \pi_\theta(a|s)}{\pi_\theta(a|s)}\\
&= b(s) \sum_a \nabla_\theta \pi_\theta(a|s)\\
&= b(s) \nabla_\theta \sum_a \pi_\theta(a|s)\\
&= b(s) \nabla_\theta 1\\
&= 0
\end{align*}
$$

这证明了减去基线不会改变梯度的期望，但可以减小方差。

## 9. 实际应用：从迷宫到现实世界

### 9.1 迷宫导航示例

考虑一个机器人在迷宫中寻找出口的场景：

- **状态空间**：迷宫中的所有可能位置（x,y 坐标）
- **动作空间**：上、下、左、右四个移动方向
- **奖励设计**：
  - 到达出口：+100（主要目标）
  - 撞墙：-10（强烈惩罚）
  - 每一步：-1（鼓励寻找最短路径）

在学习过程中，机器人从随机探索逐渐发现通往出口的最优路径。优势函数帮助机器人区分哪些动作真正有助于找到出口。

### 9.2 现实世界应用

A2C 算法在多个领域展现了强大能力：

1. **机器人控制**：机械臂操作、双足行走机器人
2. **智能交通系统**：优化信号灯控制，减少交通拥堵
3. **能源管理**：优化能源分配，降低成本并提高效率

### 9.3 环境设计的关键考量

在实际应用 A2C（或任何强化学习算法）时，环境设计尤为关键：

1. **状态表示**：

   - 确保状态包含足够信息，使任务满足马尔可夫性质
   - 避免冗余信息导致维度灾难
   - 考虑适当的状态归一化，加速训练收敛

2. **奖励函数设计**：

   - 稀疏奖励 vs 密集奖励：权衡探索效率和目标导向性
   - 避免奖励过度工程（reward hacking）：智能体可能找到意外的优化捷径
   - 使用奖励整形（reward shaping）为学习提供中间反馈，但需谨慎

3. **常见陷阱**：
   - 奖励过度稀疏：智能体难以获得有效学习信号
   - 时序信用分配问题：延迟奖励难以关联到早期的关键决策
   - 状态空间采样不均：智能体可能过度拟合常见状态而忽略边缘情况

好的环境设计能大幅提高 A2C 的性能，而不良的设计可能导致算法无法收敛或学习到次优策略。

## 10. A2C 的技术特点与优化

### 10.1 同步架构

A2C（Advantage Actor-Critic）使用同步架构，这是它与 A3C（Asynchronous Advantage Actor-Critic）的主要区别：

- **A3C (异步架构)**：

  - 多个独立工作线程各自维护自己的环境和策略副本
  - 每个线程独立收集样本并独立更新全局策略
  - 线程之间不需要相互等待或协调
  - 优点：计算效率高、实现简单
  - 缺点：更新频繁且不协调，可能导致训练不稳定

- **A2C (同步架构)**：
  - 多个环境并行收集数据，但使用单一策略
  - 所有环境的数据都收集完毕后，一次性统一更新模型
  - 相当于对多个环境的梯度进行批量更新
  - 优点：更稳定的训练过程，更一致的收敛性能
  - 缺点：计算效率可能略低于异步版本

同步架构的核心优势：

1. **批量更新**：汇总多个环境的数据统一更新，相当于使用了更大的批量，减少梯度估计方差
2. **减少冲突**：避免多线程对同一模型的频繁竞争性更新
3. **更稳定的目标**：避免在计算价值函数目标时，因策略频繁更新导致的不一致性
4. **方便并行计算**：现代 GPU 可以轻松处理多环境的批量数据，弥补同步等待的效率损失

在实践中，尽管 A3C 理论上可能更有效率，但 A2C 因为其训练稳定性和实现简单性，往往成为更常用的选择。

### 10.2 方差减少技术

A2C 通过两种方式减少策略梯度的方差：

1. **基线减除**：使用 $V(s)$ 作为基线
2. **多环境平均**：从多个环境收集数据，平均梯度

### 10.3 实现中的数学技巧

1. **归一化优势**：
   $$A_\text{normalized}(s,a) = \frac{A(s,a) - \mu_A}{\sigma_A + \epsilon}$$

2. **熵正则化**：防止过早收敛到次优解
   $$J_\text{entropy}(\theta) = J(\theta) + \beta H(\pi_\theta)$$
   其中 $H(\pi_\theta)$ 是策略的熵，$\beta$ 是控制探索程度的超参数。

3. **广义优势估计 (GAE-λ)**：结合多步优势估计的方法

   $$
   A^{GAE(\gamma, \lambda)}_t = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}
   $$

   其中 $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ 是单步 TD 误差。

   参数 λ 的作用：

   - λ = 0：退化为单步 TD 误差 (高偏差，低方差)
   - λ = 1：退化为蒙特卡洛估计 (低偏差，高方差)
   - 0 < λ < 1：在偏差和方差间取得平衡，推荐值 0.9-0.95

4. **折扣因子的累积计算**：计算 n-step 回报
   $$
   G_t = \begin{cases}
   r_t + \gamma V(s_{t+1}) & \text{if } t = T-1 \\
   r_t + \gamma G_{t+1} & \text{otherwise}
   \end{cases}
   $$

### 10.4 A2C 实现伪代码

$$
\begin{align*}
&\textbf{Algorithm 1: Advantage Actor-Critic (A2C)} \\
&\textbf{Initialize:} \\
&\quad \text{Policy network parameters } \theta \\
&\quad \text{Value network parameters } \phi \\
&\textbf{repeat:} \\
&\quad \text{// Collect trajectories from multiple environments} \\
&\quad \textbf{for } \text{each environment do:} \\
&\quad\quad \text{Collect trajectory } (s_t, a_t, r_t, s_{t+1}) \text{ until T steps} \\
&\quad \textbf{end for} \\
&\quad \text{// Compute returns and advantages} \\
&\quad \textbf{for } \text{each timestep } t \text{ do:} \\
&\quad\quad G_t \leftarrow \sum_{i=t}^T \gamma^{i-t} r_i \text{ // Compute discounted returns} \\
&\quad\quad A_t \leftarrow G_t - V_\phi(s_t) \text{ // Compute advantages using MC estimation} \\
&\quad \textbf{end for} \\
&\quad \text{// 可选: 使用GAE计算优势 (常用于现代实现)} \\
&\quad \textbf{for } \text{each timestep } t \text{ from T-1 to 0 do:} \\
&\quad\quad \delta_t \leftarrow r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t) \text{ // TD误差} \\
&\quad\quad A_t \leftarrow \delta_t + \gamma \lambda A_{t+1} \text{ if } t < T-1 \text{ else } \delta_t \text{ // GAE递归计算} \\
&\quad \textbf{end for} \\
&\quad \text{// Update value network (Critic)} \\
&\quad \phi \leftarrow \phi - \alpha_{\text{critic}} \nabla_\phi \sum_t (V_\phi(s_t) - G_t)^2 \\
&\quad \text{// Update policy network (Actor)} \\
&\quad \theta \leftarrow \theta + \alpha_{\text{actor}} \nabla_\theta \sum_t [\log \pi_\theta(a_t|s_t) \cdot A_t] \\
&\textbf{until } \text{convergence}
\end{align*}
$$

### 10.5 超参数调优指南

A2C 算法的性能很大程度上依赖于超参数的选择。以下是主要超参数的调优建议：

1. **学习率（Learning Rate）**

   - Actor 学习率：通常在 1e-4 到 1e-3 之间
   - Critic 学习率：通常设置为 Actor 学习率的 2-3 倍
   - 调优策略：从小值开始（1e-4），如果学习太慢则逐渐增加
   - 建议使用学习率调度器，在训练后期降低学习率

2. **折扣因子（Discount Factor） $\gamma$**

   - 范围：0.95 - 0.99
   - 短期任务：使用较小值（0.95）
   - 长期任务：使用较大值（0.99）
   - 影响：较大的值会使训练更稳定但收敛更慢

3. **GAE-Lambda ($\lambda$)**

   - 参数范围：0.9 - 1.0
   - 作用：控制广义优势估计(GAE)中偏差与方差的平衡（见 10.3 节第 3 点）
   - 较大的值（接近 1）：减少偏差，但可能增加方差
   - 较小的值（接近 0）：减少方差，但可能增加偏差
   - 建议默认值：0.95

4. **熵系数（Entropy Coefficient） $\beta$**

   - 范围：0.01 - 0.001
   - 初始阶段：使用较大值促进探索
   - 后期阶段：逐渐减小值以提高利用
   - 可以使用自适应熵系数

5. **网络架构参数**
   - 隐藏层大小：64-256 个神经元
   - 层数：通常 2-3 层足够
   - 激活函数：ReLU 或 Tanh
   - 建议使用 Layer Normalization

#### 调参最佳实践

1. **渐进式调优**

   ```python
   # 基础配置
   config = {
       'actor_lr': 1e-4,
       'critic_lr': 3e-4,
       'gamma': 0.99,
       'gae_lambda': 0.95,
       'entropy_coef': 0.01,
   }
   ```

2. **监控指标**

   - 平均回报（Average Return）
   - 价值损失（Value Loss）
   - 策略损失（Policy Loss）
   - 动作熵（Action Entropy）

3. **常见问题及解决方案**
   | 问题 | 可能原因 | 解决方案 |
   |------|---------|----------|
   | 训练不稳定 | 学习率过大 | 降低学习率或使用梯度裁剪 |
   | 收敛过慢 | 学习率过小 | 增加学习率或调整网络结构 |
   | 性能波动大 | GAE-λ 过大 | 减小 λ 值或增加批量大小 |
   | 过早收敛 | 熵系数过小 | 增加熵系数或使用更大的网络 |

4. **环境特定调整**
   - 对于稀疏奖励环境：使用较大的折扣因子
   - 对于高维状态空间：使用更深的网络架构
   - 对于连续动作空间：考虑使用较小的初始策略标准差

### 10.6 完整代码实现示例

以下是一个使用 PyTorch 实现的完整 A2C 示例：

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gym
from torch.distributions import Categorical

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()

        # Shared feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.LayerNorm(128)
        )

        # Actor head (policy network)
        self.actor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)
        )

        # Critic head (value network)
        self.critic = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, state):
        features = self.feature_extractor(state)
        action_probs = self.actor(features)
        state_value = self.critic(features)
        return action_probs, state_value

class A2CAgent:
    def __init__(self, state_dim, action_dim, config):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network = ActorCritic(state_dim, action_dim).to(self.device)

        # Hyperparameters
        self.gamma = config['gamma']
        self.entropy_coef = config['entropy_coef']

        # Optimizers
        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=config['learning_rate']
        )

    def select_action(self, state):
        state = torch.FloatTensor(state).to(self.device)
        action_probs, state_value = self.network(state)

        # Sample action from the probability distribution
        dist = Categorical(action_probs)
        action = dist.sample()

        return (
            action.item(),
            dist.log_prob(action),
            dist.entropy(),
            state_value
        )

    def update(self, rewards, log_probs, entropies, values):
        # Convert to tensor
        rewards = torch.FloatTensor(rewards).to(self.device)

        # Calculate returns and advantages
        returns = []
        advantages = []
        R = 0

        for r, v in zip(reversed(rewards), reversed(values)):
            R = r + self.gamma * R
            advantage = R - v.item()
            returns.append(R)
            advantages.append(advantage)

        returns = torch.FloatTensor(returns[::-1]).to(self.device)
        advantages = torch.FloatTensor(advantages[::-1]).to(self.device)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Calculate losses
        policy_loss = []
        value_loss = []
        entropy_loss = []

        for log_prob, entropy, value, R, advantage in zip(
            log_probs, entropies, values, returns, advantages
        ):
            # Policy loss
            policy_loss.append(-log_prob * advantage.detach())

            # Value loss
            value_loss.append(nn.MSELoss()(value, torch.tensor([R]).to(self.device)))

            # Entropy loss (for exploration)
            entropy_loss.append(-entropy)

        # Combine losses
        total_loss = (
            torch.stack(policy_loss).mean() +
            0.5 * torch.stack(value_loss).mean() +
            self.entropy_coef * torch.stack(entropy_loss).mean()
        )

        # Optimize
        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
        self.optimizer.step()

        return total_loss.item()

def train(env_name, config, max_episodes=1000):
    # Create environment
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # Create agent
    agent = A2CAgent(state_dim, action_dim, config)

    # Training loop
    for episode in range(max_episodes):
        state = env.reset()
        done = False
        episode_reward = 0

        # Lists to store episode data
        rewards = []
        log_probs = []
        entropies = []
        values = []

        while not done:
            # Select action
            action, log_prob, entropy, value = agent.select_action(state)

            # Take action in environment
            next_state, reward, done, _ = env.step(action)

            # Store step data
            rewards.append(reward)
            log_probs.append(log_prob)
            entropies.append(entropy)
            values.append(value)

            episode_reward += reward
            state = next_state

        # Update agent
        loss = agent.update(rewards, log_probs, entropies, values)

        # Log progress
        if (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1}, Reward: {episode_reward:.2f}, Loss: {loss:.4f}")

if __name__ == "__main__":
    # Configuration
    config = {
        'gamma': 0.99,
        'entropy_coef': 0.01,
        'learning_rate': 3e-4
    }

    # Train agent
    train('CartPole-v1', config)
```

这个实现包含了以下关键特性：

1. **网络架构**

   - 共享特征提取器
   - 独立的 Actor 和 Critic 头
   - Layer Normalization 用于稳定训练

2. **优化技巧**

   - 优势标准化
   - 梯度裁剪
   - 熵正则化

3. **训练流程**
   - 经验收集
   - 优势计算
   - 策略和价值更新

**注意**：以上实现是针对**离散动作空间**的，例如 CartPole 环境。对于**连续动作空间**，需要进行以下修改：

1. 将 Actor 网络输出从 Softmax 改为输出动作均值
2. 额外学习标准差或直接预测标准差
3. 使用正态分布（Normal）替代分类分布（Categorical）
4. 修改动作采样和 log 概率计算逻辑

对于连续动作空间的关键代码片段：

```python
# 连续动作空间的Actor网络
self.actor_mean = nn.Sequential(
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, action_dim)  # 输出动作均值，无激活函数
)
# 可学习的标准差参数
self.action_log_std = nn.Parameter(torch.zeros(action_dim))

# 动作选择函数
def select_action(self, state):
    state = torch.FloatTensor(state).to(self.device)
    features = self.feature_extractor(state)
    action_mean = self.actor_mean(features)
    action_std = torch.exp(self.action_log_std)

    # 创建正态分布
    dist = torch.distributions.Normal(action_mean, action_std)
    action = dist.sample()
    log_prob = dist.log_prob(action).sum()  # 对多维动作的概率取和

    # 如果环境需要，限制动作范围
    action_clipped = torch.clamp(action, -1.0, 1.0)

    state_value = self.critic(features)
    return action_clipped.cpu().numpy(), log_prob, dist.entropy().mean(), state_value
```

使用方法：

```python
# 创建自定义环境配置
custom_config = {
    'gamma': 0.99,
    'entropy_coef': 0.01,
    'learning_rate': 3e-4
}

# 训练智能体
train('CartPole-v1', custom_config, max_episodes=1000)
```

## 11. 与其他强化学习算法的比较

扩展算法比较表，增加复杂度和适用场景分析：

| 算法          | 类型     | 主要优点                                   | 主要缺点                            | 计算复杂度 | 样本效率 | 最佳适用场景                   |
| ------------- | -------- | ------------------------------------------ | ----------------------------------- | ---------- | -------- | ------------------------------ |
| **DQN**       | 基于价值 | 实现简单，经验回放提高样本利用率           | 仅适用于离散动作空间，过高估计 Q 值 | 中等       | 中-高    | 离散动作的游戏环境，如 Atari   |
| **REINFORCE** | 基于策略 | 概念简单，直接学习策略，适用于连续动作     | 高方差，样本效率低，需要完整轨迹    | 低         | 低       | 简单的短回合任务，策略梯度入门 |
| **A2C**       | 混合     | 同时学习策略和价值，支持连续动作，方差较低 | 训练稳定性依赖超参数调整            | 中等       | 中等     | 需要平衡探索与稳定性的任务     |
| **PPO**       | 混合     | 训练稳定，性能一致，避免过大策略更新       | 实现稍复杂，计算开销较大            | 中-高      | 中-高    | 复杂控制问题，需要稳定训练过程 |
| **SAC**       | 混合     | 最高样本效率，熵正则化促进探索             | 实现复杂，调参困难                  | 高         | 高       | 复杂连续控制任务，高维动作空间 |
| **TRPO**      | 基于策略 | 单调策略改进保证，避免性能崩溃             | 数学推导复杂，计算代价高            | 很高       | 中等     | 需要严格策略稳定性的高风险环境 |

### 11.1 算法间的关键区别

1. **更新机制**：

   - DQN：使用目标网络，通过时序差分学习更新 Q 值
   - A2C：通过 Actor 和 Critic 双网络同步更新
   - PPO：使用截断的目标函数和多轮小批量更新
   - SAC：通过最大化熵和软 Q 学习来更新策略

2. **探索策略**：

   - DQN：ε-贪心或波尔兹曼探索
   - A2C：策略熵正则化
   - PPO：在约束区域内的随机性策略
   - SAC：熵最大化自动调整探索程度

3. **样本利用率**：
   - REINFORCE：单次使用样本后丢弃
   - A2C：单次使用但可并行收集
   - PPO：样本重复使用多个小批量
   - SAC：使用经验回放进行离策略学习

A2C 在实现复杂度和性能之间取得了良好平衡，特别适合作为从基础策略梯度过渡到更复杂算法的中间步骤。对于计算资源有限但需要合理性能的应用场景，A2C 往往是很好的选择。

## 12. 总结：A2C 的核心思想

A2C 算法通过结合策略学习和价值评估，实现了强化学习的高效解决方案：

1. **双重学习**：同时学习"做什么"（策略）和"值多少"（价值）
2. **相互促进**：价值评估指导策略改进，策略探索产生更好的价值估计
3. **优势引导**：通过优势函数聚焦于真正好的动作，而非仅仅因为状态好而显得好的动作

通过贝尔曼方程的数学基础和优势函数的引导，A2C 将复杂的序列决策问题转化为可迭代优化的学习过程，为解决现实世界的复杂控制任务提供了强大工具。
