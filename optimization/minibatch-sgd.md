# 小批量随机梯度下降

## 引言

在机器学习优化领域，我们之前已经探讨了两种极端的梯度下降方法：

1. **梯度下降**：使用整个数据集计算梯度并更新参数
2. **随机梯度下降**：每次仅使用一个样本计算梯度并更新参数

这两种方法各有优缺点。今天我们将探讨它们之间的折中方案：**小批量随机梯度下降**。

## 向量化与缓存效率

### 计算设备的内存层次结构

为何需要小批量处理？这与计算机硬件架构密切相关。现代计算设备（如 CPU 和 GPU）通常具有复杂的内存层次结构：

- **CPU**：拥有寄存器、L1/L2/L3 缓存和主内存
  - 寄存器：几 KB，访问延迟约 0.4ns
  - L1 缓存：几十 KB，访问延迟约 1.2ns
  - L2 缓存：几百 KB，访问延迟约 3ns
  - L3 缓存：几 MB 至几十 MB，访问延迟约 10ns
  - 主内存：GB 级别，访问延迟约 100ns
- **GPU**：拥有更复杂的内存结构和大量并行计算单元
  - 共享内存：每个计算单元组(SM)几十 KB
  - 全局内存：几 GB 至几十 GB

这些设备的计算能力远超其内存接口所能提供的数据传输速率。举例来说，一个 2GHz、16 核、支持 AVX-512 向量化的 CPU 理论上每秒可处理：

$$2 \cdot 10^9 \cdot 16 \cdot 32 = 10^{12} \text{ 字节}$$

而典型的中端服务器处理器带宽可能不超过 100Gb/s (约 12.5GB/s)，这远低于处理器满负荷运算所需的十分之一。此外，内存访问模式（连续访问 vs 随机访问）对性能影响极大。

这就像一个工厂的流水线能力很强，但原材料供应跟不上一样。批量处理就是在这种情况下的最优解决方案。

### 矩阵乘法的优化实例

以矩阵乘法 $\mathbf{A} = \mathbf{B}\mathbf{C}$ 为例，有多种计算方式：

1. **逐元素计算**：$\mathbf{A}_{ij} = \mathbf{B}_{i,:} \mathbf{C}_{:,j}^\top$（计算每个元素需要读取整行和整列）

   - 例如，计算一个 $256 \times 256$ 的矩阵乘法，对于每个元素都需要进行 256 次乘法和 255 次加法操作
   - 总共需要 $256 \times 256 \times 256$ 次乘法和 $256 \times 256 \times 255$ 次加法
   - 每计算一个元素都要重新从内存加载数据，造成大量重复访问

2. **按列/行计算**：$\mathbf{A}_{:,j} = \mathbf{B} \mathbf{C}_{:,j}^\top$（一次计算一列或一行）

   - 计算每一列时，矩阵$\mathbf{B}$可以保持在缓存中
   - 计算 A 的第 j 列时，我们只需将 B 与 C 的第 j 列相乘

3. **整体计算**：直接计算 $\mathbf{A} = \mathbf{B} \mathbf{C}$

   - 利用高度优化的 BLAS (Basic Linear Algebra Subprograms)库
   - 矩阵运算被完全向量化，充分利用 CPU 的 SIMD 指令或 GPU 的并行处理能力

4. **分块计算**：将矩阵分成小块，一次处理一个区块
   - 将矩阵 B 和 C 划分为较小的块，例如 64×64 的子矩阵
   - 对于两个 256×256 的矩阵，可以划分为 16 个 64×64 的子矩阵
   - 每次只处理能完全放入缓存的子矩阵

第一种方法需要频繁从非连续内存位置读取数据，效率极低。第二种方法能够保持一个向量在缓存中，提高效率。第三种方法理论上最好，但实际中大矩阵可能超出缓存容量。第四种方法提供了平衡的解决方案，将适当大小的矩阵块加载到缓存中处理。

这与烹饪类似：可以为每道菜单独准备原料（效率低），也可以一次准备所有原料（可能超出工作台空间），最优方案是将菜单分组，每组菜一起准备原料。

下面通过代码实验比较不同方法的性能：

```python
import hashlib
import os
import time
from matplotlib import pyplot as plt
from matplotlib_inline import backend_inline
import requests
import torch
import numpy as np
from torch import nn
from IPython import display
```

定义一个 Timer 用于记录时间

```python
class Timer:
    """Record multiple running times."""

    def __init__(self):
        """Defined in :numref:`sec_minibatch_sgd`"""
        self.times = []
        self.start()

    def start(self):
        """Start the timer."""
        self.tik = time.time()

    def stop(self):
        """Stop the timer and record the time in a list."""
        self.times.append(time.time() - self.tik)
        return self.times[-1]

    def avg(self):
        """Return the average time."""
        return sum(self.times) / len(self.times)

    def sum(self):
        """Return the sum of time."""
        return sum(self.times)

    def cumsum(self):
        """Return the accumulated time."""
        return np.array(self.times).cumsum().tolist()
```

```python
timer = Timer()
A = torch.zeros(256, 256)
B = torch.randn(256, 256)
C = torch.randn(256, 256)
```

### 性能对比：四种矩阵乘法方式

1. **逐元素计算** - 效率最低：

```python
# 逐元素计算A=BC
timer.start()
for i in range(256):
    for j in range(256):
        A[i, j] = torch.dot(B[i, :], C[:, j])
timer.stop()
```

2. **按列计算** - 效率提高：

```python
# 逐列计算A=BC
timer.start()
for j in range(256):
    A[:, j] = torch.mv(B, C[:, j])
timer.stop()
```

3. **整体计算** - 效率最高：

```python
# 一次性计算A=BC
timer.start()
A = torch.mm(B, C)
timer.stop()
```

4. **分块计算** - 平衡内存和性能：

```python
timer.start()
for j in range(0, 256, 64):
    A[:, j:j+64] = torch.mm(B, C[:, j:j+64])
timer.stop()
print(f'performance in Gigaflops: block {2 / timer.times[3]:.3f}')
```

性能比较（以每秒十亿次浮点运算衡量）：

```python
# 为什么使用 2/i 计算性能？
# 因为 2 是操作的次数，i 是操作的时间。
# 乘法和加法作为单独的操作（在实践中融合）
# Gigaflops 是每秒十亿次浮点运算。
gigaflops = [2/i for i in timer.times]
print(f'performance in Gigaflops: element {gigaflops[0]:.3f}, '
      f'column {gigaflops[1]:.3f}, full {gigaflops[2]:.3f}')
```

实验结果通常表明，整体计算方法速度最快，但在实际应用中，当矩阵过大时（如超过缓存大小的 10,000×10,000 矩阵），分块计算提供了最佳的平衡。典型的结果可能为：

- 逐元素计算: 0.5-2 GFlops
- 按列计算: 5-15 GFlops
- 整体计算: 50-100 GFlops
- 分块计算: 30-80 GFlops (对于大矩阵可能超过整体计算)

## 小批量处理的原理

### 为什么使用小批量？

小批量处理在统计效率和计算效率之间寻求平衡：

1. **统计效率**：更新频率影响优化速度，随机梯度下降每次只用一个样本更新，统计效率高
2. **计算效率**：批量处理能更好地利用现代硬件（GPU、向量化运算）

当我们使用小批量 $\mathcal{B}_t$ 而非单个样本时，梯度计算变为：

$$\mathbf{g}_t = \partial_{\mathbf{w}} \frac{1}{|\mathcal{B}_t|} \sum_{i \in \mathcal{B}_t} f(\mathbf{x}_{i}, \mathbf{w})$$

相比单样本梯度：
$$\mathbf{g}_t = \partial_{\mathbf{w}} f(\mathbf{x}_{t}, \mathbf{w})$$

这两个公式的具体展开如下：

1. **单样本梯度**：对于一个线性回归问题，假设损失函数为均方误差，则
   $$f(\mathbf{x}_t, \mathbf{w}) = \frac{1}{2}(y_t - \mathbf{w}^T\mathbf{x}_t)^2$$

   其梯度为
   $$\mathbf{g}_t = \partial_{\mathbf{w}} f(\mathbf{x}_t, \mathbf{w}) = -(y_t - \mathbf{w}^T\mathbf{x}_t)\mathbf{x}_t$$

   例如，如果 $\mathbf{x}_t = [1, 2]^T$，$y_t = 5$，$\mathbf{w} = [1, 1]^T$，则
   $$\mathbf{w}^T\mathbf{x}_t = 1 \times 1 + 1 \times 2 = 3$$
   $$\mathbf{g}_t = -(5 - 3)[1, 2]^T = -2[1, 2]^T = [-2, -4]^T$$

2. **小批量梯度**：假设批量大小为 2，$\mathcal{B}_t = \{1, 2\}$，对应的样本为 $\mathbf{x}_1 = [1, 2]^T$，$y_1 = 5$ 和 $\mathbf{x}_2 = [2, 1]^T$，$y_2 = 4$，$\mathbf{w} = [1, 1]^T$，则

   批量梯度为两个样本梯度的平均：
   $$\mathbf{g}_t = \frac{1}{2}[-(5-3)[1, 2]^T - (4-3)[2, 1]^T] = \frac{1}{2}[[-2, -4]^T + [-2, -1]^T] = [-2, -2.5]^T$$

### 批量大小对统计特性的影响

小批量梯度的统计特性：

- **期望值**：与单样本随机梯度相同（无偏估计）
  $$\mathbb{E}[\mathbf{g}_{\text{小批量}}] = \mathbb{E}[\mathbf{g}_{\text{单样本}}] = \mathbf{g}_{\text{真实}}$$

- **方差**：显著降低，标准差减小了 $b^{-\frac{1}{2}}$ 倍（$b$ 为批量大小）
  $$\text{Var}[\mathbf{g}_{\text{小批量}}] = \frac{1}{b}\text{Var}[\mathbf{g}_{\text{单样本}}]$$

这里是方差缩减的数学推导：
假设每个样本的梯度 $\mathbf{g}_i$ 是独立同分布的随机变量，方差为 $\sigma^2$。
对于批量大小为 $b$ 的小批量梯度 $\mathbf{g}_{\text{batch}} = \frac{1}{b}\sum_{i=1}^{b}\mathbf{g}_i$，其方差为：

$$
\begin{align}
\text{Var}[\mathbf{g}_{\text{batch}}] &= \text{Var}\left[\frac{1}{b}\sum_{i=1}^{b}\mathbf{g}_i\right] \\
&= \frac{1}{b^2}\text{Var}\left[\sum_{i=1}^{b}\mathbf{g}_i\right] \\
&= \frac{1}{b^2}\sum_{i=1}^{b}\text{Var}[\mathbf{g}_i] \quad \text{(由于梯度独立)} \\
&= \frac{1}{b^2} \cdot b \cdot \sigma^2 \\
&= \frac{\sigma^2}{b}
\end{align}
$$

因此标准差减小的比例为 $\sqrt{\frac{\sigma^2}{b}} / \sqrt{\sigma^2} = \frac{1}{\sqrt{b}} = b^{-\frac{1}{2}}$

举例说明：

- 对于批量大小为 1：标准差为 $\sigma$
- 对于批量大小为 4：标准差为 $\frac{\sigma}{2}$，减少了 50%
- 对于批量大小为 100：标准差为 $\frac{\sigma}{10}$，减少了 90%

这类似于投掷硬币：单次投掷结果变化大，但多次投掷取平均值会更接近真实概率。例如：

- 投掷 1 次：要么是 0 要么是 1，标准差为 0.5
- 投掷 4 次取平均：可能是 0, 0.25, 0.5, 0.75 或 1，标准差约为 0.25
- 投掷 100 次取平均：结果将非常接近 0.5，标准差约为 0.05

在实践中，我们选择一个平衡点，使批量大小足够大以提供良好的计算效率，同时足够小以适应 GPU 内存并保持一定的随机性。典型的批量大小包括 32, 64, 128, 256 等，这些值通常是 2 的幂，以便于内存对齐和计算优化。

## 数据加载与实验

让我们使用 NASA 的机翼噪声数据集来进行实验：

```python
DATA_HUB = dict()
DATA_URL = 'http://d2l-data.s3-accelerate.amazonaws.com/'


DATA_HUB['airfoil'] = (DATA_URL + 'airfoil_self_noise.dat',
                       '76e5be1548fd8222e5074cf0faae75edff8cf93f')


def download(url, folder='../data', sha1_hash=None):
    """Download a file to folder and return the local filepath."""
    if not url.startswith('http'):
        # For back compatability
        url, sha1_hash = DATA_HUB[url]
    os.makedirs(folder, exist_ok=True)
    fname = os.path.join(folder, url.split('/')[-1])
    # Check if hit cache
    if os.path.exists(fname) and sha1_hash:
        sha1 = hashlib.sha1()
        with open(fname, 'rb') as f:
            while True:
                data = f.read(1048576)
                if not data:
                    break
                sha1.update(data)
        if sha1.hexdigest() == sha1_hash:
            return fname
    # Download
    print(f'Downloading {fname} from {url}...')
    r = requests.get(url, stream=True, verify=True)
    with open(fname, 'wb') as f:
        f.write(r.content)
    return fname

def load_array(data_arrays, batch_size, is_train=True):
    """Construct a PyTorch data iterator."""
    dataset = torch.utils.data.TensorDataset(*data_arrays)
    return torch.utils.data.DataLoader(dataset, batch_size, shuffle=is_train)

def get_data_ch11(batch_size=10, n=1500):
    data = np.genfromtxt(download('airfoil'),
                         dtype=np.float32, delimiter='\t')
    data = torch.from_numpy((data - data.mean(axis=0)) / data.std(axis=0))
    data_iter = load_array((data[:n, :-1], data[:n, -1]),
                           batch_size, is_train=True)
    return data_iter, data.shape[1]-1
```

## 优化算法实现与比较

### 从零开始实现小批量随机梯度下降

首先实现 SGD 优化器：

```python
def sgd(params, states, hyperparams):
    for p in params:
        p.data.sub_(hyperparams['lr'] * p.grad)
        p.grad.data.zero_()
```

通用训练函数：

```python
reshape = lambda x, *args, **kwargs: x.reshape(*args, **kwargs)
reduce_sum = lambda x, *args, **kwargs: x.sum(*args, **kwargs)
size = lambda x, *args, **kwargs: x.numel(*args, **kwargs)
matmul = torch.matmul

def linreg(X, w, b):
    """The linear regression model."""
    return matmul(X, w) + b


def squared_loss(y_hat, y):
    """Squared loss."""
    return (y_hat - reshape(y, y_hat.shape)) ** 2 / 2

def set_axes(axes, xlabel, ylabel, xlim, ylim, xscale, yscale, legend):
    """Set the axes for matplotlib."""

    axes.set_xlabel(xlabel), axes.set_ylabel(ylabel)
    axes.set_xscale(xscale), axes.set_yscale(yscale)
    axes.set_xlim(xlim),     axes.set_ylim(ylim)
    if legend:
        axes.legend(legend)
    axes.grid()


class Animator:
    """For plotting data in animation."""

    def __init__(self, xlabel=None, ylabel=None, legend=None, xlim=None,
                 ylim=None, xscale='linear', yscale='linear',
                 fmts=('-', 'm--', 'g-.', 'r:'), nrows=1, ncols=1,
                 figsize=(3.5, 2.5)):
        """Defined in :numref:`sec_utils`"""
        # Incrementally plot multiple lines
        if legend is None:
            legend = []
        use_svg_display()
        self.fig, self.axes = plt.subplots(nrows, ncols, figsize=figsize)
        if nrows * ncols == 1:
            self.axes = [self.axes, ]
        # Use a lambda function to capture arguments
        self.config_axes = lambda: set_axes(
            self.axes[0], xlabel, ylabel, xlim, ylim, xscale, yscale, legend)
        self.X, self.Y, self.fmts = None, None, fmts

    def add(self, x, y):
        # Add multiple data points into the figure
        if not hasattr(y, "__len__"):
            y = [y]
        n = len(y)
        if not hasattr(x, "__len__"):
            x = [x] * n
        if not self.X:
            self.X = [[] for _ in range(n)]
        if not self.Y:
            self.Y = [[] for _ in range(n)]
        for i, (a, b) in enumerate(zip(x, y)):
            if a is not None and b is not None:
                self.X[i].append(a)
                self.Y[i].append(b)
        self.axes[0].cla()
        for x, y, fmt in zip(self.X, self.Y, self.fmts):
            self.axes[0].plot(x, y, fmt)
        self.config_axes()
        display.display(self.fig)
        display.clear_output(wait=True)


def evaluate_loss(net, data_iter, loss):
    """Evaluate the loss of a model on the given dataset."""

    metric = Accumulator(2)  # Sum of losses, no. of examples
    for X, y in data_iter:
        out = net(X)
        y = reshape(y, out.shape)
        l = loss(out, y)
        metric.add(reduce_sum(l), size(l))
    return metric[0] / metric[1]


class Accumulator:
    """For accumulating sums over `n` variables."""

    def __init__(self, n):
        """Defined in :numref:`sec_utils`"""
        self.data = [0.0] * n

    def add(self, *args):
        self.data = [a + float(b) for a, b in zip(self.data, args)]

    def reset(self):
        self.data = [0.0] * len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def use_svg_display():
    """Use the svg format to display a plot in Jupyter."""
    backend_inline.set_matplotlib_formats('svg')


def train_ch11(trainer_fn, states, hyperparams, data_iter,
               feature_dim, num_epochs=2):
    # 初始化模型
    w = torch.normal(mean=0.0, std=0.01, size=(feature_dim, 1),
                     requires_grad=True)
    b = torch.zeros((1), requires_grad=True)
    net, loss = lambda X: linreg(X, w, b), squared_loss
    # 训练模型
    animator = Animator(xlabel='epoch', ylabel='loss',
                        xlim=[0, num_epochs], ylim=[0.22, 0.35])
    n, timer = 0, Timer()
    for _ in range(num_epochs):
        for X, y in data_iter:
            l = loss(net(X), y).mean()
            l.backward()
            trainer_fn([w, b], states, hyperparams)
            n += X.shape[0]
            if n % 200 == 0:
                timer.stop()
                animator.add(n/X.shape[0]/len(data_iter),
                             (evaluate_loss(net, data_iter, loss),))
                timer.start()
    print(f'loss: {animator.Y[0][-1]:.3f}, {timer.avg():.3f} sec/epoch')
    return timer.cumsum(), animator.Y[0]
```

### 不同批量大小的实验对比

让我们比较不同批量大小的优化性能：

1. **批量梯度下降**（批量大小=1500，即全部数据）：

```python
def train_sgd(lr, batch_size, num_epochs=2):
    data_iter, feature_dim = get_data_ch11(batch_size)
    return train_ch11(
        sgd, None, {'lr': lr}, data_iter, feature_dim, num_epochs)
```

```python
gd_res = train_sgd(1, 1500, 10)
```

2. **随机梯度下降**（批量大小=1）：

```python
sgd_res = train_sgd(0.005, 1)
```

3. **小批量随机梯度下降**（批量大小=100）：

```python
mini1_res = train_sgd(.4, 100)
```

4. **小批量随机梯度下降**（批量大小=10）：

```python
mini2_res = train_sgd(.05, 10)
```

注意上面代码中学习率的设置：

- 批量梯度下降：lr=1.0
- 随机梯度下降：lr=0.005
- 小批量 SGD (批量=100)：lr=0.4
- 小批量 SGD (批量=10)：lr=0.05

这些学习率的差异反映了不同批量大小下梯度方差的不同。通常情况下，批量越大，可以使用越大的学习率，因为梯度估计更加稳定。一个经验法则是学习率与批量大小的平方根成正比：$\text{lr} \propto \sqrt{\text{batch\_size}}$。

### 结果比较与可视化

我们可以绘制各种方法的损失值与运行时间的关系：

```python
def set_figsize(figsize=(3.5, 2.5)):
    """Set the figure size for matplotlib."""
    use_svg_display()
    plt.rcParams['figure.figsize'] = figsize


def plot(X, Y=None, xlabel=None, ylabel=None, legend=[], xlim=None,
         ylim=None, xscale='linear', yscale='linear',
         fmts=('-', 'm--', 'g-.', 'r:'), figsize=(3.5, 2.5), axes=None):
    """Plot data points."""

    def has_one_axis(X):  # True if X (tensor or list) has 1 axis
        return (hasattr(X, "ndim") and X.ndim == 1 or isinstance(X, list)
                and not hasattr(X[0], "__len__"))

    if has_one_axis(X):
        X = [X]
    if Y is None:
        X, Y = [[]] * len(X), X
    elif has_one_axis(Y):
        Y = [Y]
    if len(X) != len(Y):
        X = X * len(Y)

    set_figsize(figsize)
    if axes is None:
        axes = plt.gca()
    axes.cla()
    for x, y, fmt in zip(X, Y, fmts):
        axes.plot(x, y, fmt) if len(x) else axes.plot(y, fmt)
    set_axes(axes, xlabel, ylabel, xlim, ylim, xscale, yscale, legend)
```

```python
set_figsize([6, 3])
plot(*list(map(list, zip(gd_res, sgd_res, mini1_res, mini2_res))),
         'time (sec)', 'loss', xlim=[1e-2, 10],
         legend=['gd', 'sgd', 'batch size=100', 'batch size=10'])
plt.gca().set_xscale('log')
```

为理解这个图，我们来分析一个典型结果：

- 批量梯度下降(GD)：损失下降最稳定，但每次迭代时间最长
- 随机梯度下降(SGD)：初始下降最快，但最终收敛效果较差，曲线波动大
- 小批量(batch=100)：收敛速度与最终结果接近 GD，但计算时间大幅减少
- 小批量(batch=10)：比批量为 100 的方法更快开始收敛，但曲线有更多波动

这说明：

- 批量过大：计算量大，收敛慢
- 批量过小：噪声大，难以收敛到最优解
- 中等批量：在计算效率和收敛效果间取得平衡

### 使用框架 API 的简洁实现

最后，我们使用 PyTorch 的内置优化器实现相同的功能：

```python
def train_concise_ch11(trainer_fn, hyperparams, data_iter, num_epochs=4):
    # 初始化模型
    net = nn.Sequential(nn.Linear(5, 1))

    def init_weights(m):
        if type(m) == nn.Linear:
            torch.nn.init.normal_(m.weight, std=0.01)
    net.apply(init_weights)

    optimizer = trainer_fn(net.parameters(), **hyperparams)
    loss = nn.MSELoss(reduction='none')
    animator = Animator(xlabel='epoch', ylabel='loss',
                        xlim=[0, num_epochs], ylim=[0.22, 0.35])
    n, timer = 0, Timer()
    for _ in range(num_epochs):
        for X, y in data_iter:
            optimizer.zero_grad()
            out = net(X)
            y = y.reshape(out.shape)
            l = loss(out, y)
            l.mean().backward()
            optimizer.step()
            n += X.shape[0]
            if n % 200 == 0:
                timer.stop()
                # MSELoss计算平方误差时不带系数1/2
                animator.add(n/X.shape[0]/len(data_iter),
                             (evaluate_loss(net, data_iter, loss) / 2,))
                timer.start()
    print(f'loss: {animator.Y[0][-1]:.3f}, {timer.avg():.3f} sec/epoch')
```

```python
data_iter, _ = get_data_ch11(10)
trainer = torch.optim.SGD
train_concise_ch11(trainer, {'lr': 0.01}, data_iter)
```

其中：

- `torch.optim.SGD` 是 PyTorch 内置的随机梯度下降优化器
- 参数 `{'lr': 0.01}` 设置了学习率为 0.01
- `data_iter` 是批量大小为 10 的数据迭代器

## 小结

小批量随机梯度下降在实际应用中如此流行，原因可归纳为：

1. **计算效率与统计效率的平衡**：

   - 像汽车在高速公路上的最佳经济车速一样，小批量找到了性能与资源消耗的平衡点
   - 批量过大：每次更新的计算开销太大
   - 批量过小：无法充分利用硬件加速

2. **收敛行为**：

   - 小批量 SGD 比随机梯度下降收敛更稳定，同时保留了一定的随机性
   - 这种随机性有助于逃离局部最小值，类似于在山地徒步时偶尔的"随机性探索"可能发现更好的路径

3. **内存利用**：
   - 适当的批量大小可以最大化硬件缓存利用率
   - 像是把材料恰好装满一个卡车，既不浪费装载能力，也不需要额外派车

在实践中，批量大小通常是超参数调优的重要部分，需要根据具体问题、硬件条件和优化目标来选择。常见的批量大小选择有：

- GPU 训练：32/64/128/256（根据 GPU 内存大小和模型复杂度调整）
- CPU 训练：8/16/32（较小以适应 CPU 缓存）
- 大模型训练：使用梯度累积技术，逻辑批量可大于物理批量

## 练习思考

1. 如何选择最优批量大小？可以尝试不同批量大小并观察损失下降速度与计算时间的关系

   - 可以测试批量大小从 1 开始，按 2 的幂次方递增：1, 2, 4, 8, 16...
   - 绘制"批量大小-训练时间"和"批量大小-收敛损失"曲线，寻找平衡点
   - 典型选择往往在 16-256 之间，取决于问题性质和硬件限制

2. 如果数据被复制（每个样本出现两次），不同优化方法的性能会如何变化？

   - 批量梯度下降：结果不变，只是计算量增加一倍
   - 随机梯度下降：会有更多的梯度振荡，因为同一样本可能连续出现
   - 小批量 SGD：受影响程度介于两者之间

3. 小批量 SGD 与有放回采样相比有何不同？有放回采样可能导致同一样本在一个 epoch 中被多次使用或完全不用，这会增加梯度方差。

   具体数值比较：

   - 无放回采样：每个样本在每个 epoch 中恰好使用一次
   - 有放回采样：遵循二项分布，批量大小为 b 时，任一样本在 n 个样本构成的数据集中一个 epoch 内不被选中的概率为$(1-\frac{1}{n})^n \approx e^{-b}$
   - 对于 b=n 的情况，约有 36.8%的样本不会被使用，而某些样本会被使用多次

教材对照：[《动手学深度学习》对应章节](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_optimization/minibatch-sgd.md)。本篇为 D2L-x 整理的学习笔记。
