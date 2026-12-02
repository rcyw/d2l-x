# x.optimization

本目录服务于 [优化算法](../../optimization/README.md) 章节，包含优化实验、训练辅助工具和一个单独的 `Accumulator` Notebook。

## 内容

- [optimization.py](optimization.py): 绘图、优化轨迹、训练循环、计时器、数据下载和优化器实验工具。
- [accumulator.ipynb](accumulator.ipynb): `Accumulator` 类说明。
- [__init__.py](__init__.py): 模块导出入口。

## optimization.py 分析

本文档对 `optimization.py` 模块进行详细分析，该模块实现了多种深度学习优化算法和辅助工具。

### 导入依赖

```python
import hashlib
import os
import time
from typing import List, Tuple, Optional, Callable, Union, Any, Dict
from matplotlib import pyplot as plt
from matplotlib_inline import backend_inline
import requests
import torch
import numpy as np
from torch import nn
from IPython import display
```

这部分导入了必要的库，包括：

- 基本 Python 库：hashlib, os, time
- 类型提示：typing
- 数据可视化：matplotlib
- 数据请求：requests
- 深度学习框架：torch (PyTorch)
- 数值计算：numpy
- 交互式显示：IPython.display

### 可视化工具函数

模块实现了多个用于数据可视化的辅助函数：

#### use_svg_display

```python
def use_svg_display() -> None:
    """Use the svg format to display a plot in Jupyter."""
    backend_inline.set_matplotlib_formats('svg')
```

设置 Matplotlib 在 Jupyter 中使用 SVG 格式显示图表，SVG 格式可以提供更清晰的矢量图形。

#### set_figsize

```python
def set_figsize(figsize: Tuple[float, float] = (3.5, 2.5)) -> None:
    """Set the figure size for matplotlib."""
    use_svg_display()
    plt.rcParams['figure.figsize'] = figsize
```

设置 Matplotlib 图形的大小，默认为 (3.5, 2.5) 英寸，同时调用 `use_svg_display()` 确保使用 SVG 格式。

#### set_axes

```python
def set_axes(axes: plt.Axes,
             xlabel: Optional[str],
             ylabel: Optional[str],
             xlim: Optional[Tuple[float, float]],
             ylim: Optional[Tuple[float, float]],
             xscale: str,
             yscale: str,
             legend: Optional[List[str]]) -> None:
    """Set the axes for matplotlib."""

    axes.set_xlabel(xlabel), axes.set_ylabel(ylabel)
    axes.set_xscale(xscale), axes.set_yscale(yscale)
    axes.set_xlim(xlim),     axes.set_ylim(ylim)
    if legend:
        axes.legend(legend)
    axes.grid()
```

配置坐标轴的各种属性，包括：

- 坐标轴标签（xlabel、ylabel）
- 坐标轴范围（xlim、ylim）
- 坐标轴尺度（xscale、yscale）
- 图例（legend）
- 显示网格线（grid）

#### plot

```python
def plot(X: List[Union[List, np.ndarray, torch.Tensor]],
         Y: Optional[List[Union[List, np.ndarray, torch.Tensor]]] = None,
         xlabel: Optional[str] = None,
         ylabel: Optional[str] = None,
         legend: List[str] = [],
         xlim: Optional[Tuple[float, float]] = None,
         ylim: Optional[Tuple[float, float]] = None,
         xscale: str = 'linear',
         yscale: str = 'linear',
         fmts: Tuple[str, ...] = ('-', 'm--', 'g-.', 'r:'),
         figsize: Tuple[float, float] = (3.5, 2.5),
         axes: Optional[plt.Axes] = None) -> None:
    """Plot data points."""

    def has_one_axis(X: Any) -> bool:  # True if X (tensor or list) has 1 axis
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

绘制数据点的通用函数，支持多条曲线和各种格式设置：

- 处理一维和多维输入数据
- 支持不同的线条样式（fmts）
- 调用 set_figsize 和 set_axes 来配置图形

#### annotate

```python
def annotate(text: str, xy: Tuple[float, float], xytext: Tuple[float, float]) -> None:
    plt.gca().annotate(text, xy=xy, xytext=xytext,
                       arrowprops=dict(arrowstyle='->'))
```

向图形添加带箭头的注释文本，指定文本内容和箭头位置。

#### show_trace_2d

```python
def show_trace_2d(f: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                  results: List[Tuple[float, float]]) -> None:
    """Show the trace of 2D variables during optimization."""

    set_figsize()
    plt.plot(*zip(*results), '-o', color='#ff7f0e')
    x1, x2 = torch.meshgrid(torch.arange(-5.5, 1.0, 0.1),
                            torch.arange(-3.0, 1.0, 0.1), indexing='ij')
    plt.contour(x1, x2, f(x1, x2), colors='#1f77b4')
    plt.xlabel('x1')
    plt.ylabel('x2')
```

显示 2D 优化过程的轨迹：

- 绘制优化点的路径（橙色线带圆点）
- 绘制目标函数的等高线图（蓝色）
- 设置 x1 和 x2 坐标轴标签

### 优化训练工具

#### train_2d

```python
def train_2d(trainer: Callable, steps: int = 20, f_grad: Optional[Callable] = None) -> List[Tuple[float, float]]:
    """Optimize a 2D objective function with a customized trainer."""

    # `s1` and `s2` are internal state variables that will be used in Momentum, adagrad, RMSProp
    x1, x2, s1, s2 = -5, -2, 0, 0
    results = [(x1, x2)]
    for i in range(steps):
        if f_grad:
            x1, x2, s1, s2 = trainer(x1, x2, s1, s2, f_grad)
        else:
            x1, x2, s1, s2 = trainer(x1, x2, s1, s2)
        results.append((x1, x2))
    print(f'epoch {i + 1}, x1: {float(x1):f}, x2: {float(x2):f}')
    return results
```

使用自定义训练器优化 2D 目标函数：

- 从固定的初始点 (-5, -2) 开始优化
- s1、s2 作为状态变量（用于动量法、AdaGrad、RMSProp 等）
- 支持有/无梯度函数的调用方式
- 记录并返回优化过程中的所有点

### 辅助工具类

#### Timer 类

```python
class Timer:
    """Record multiple running times."""

    def __init__(self) -> None:
        """Defined in :numref:`sec_minibatch_sgd`"""
        self.times: List[float] = []
        self.start()

    def start(self) -> None:
        """Start the timer."""
        self.tik = time.time()

    def stop(self) -> float:
        """Stop the timer and record the time in a list."""
        self.times.append(time.time() - self.tik)
        return self.times[-1]

    def avg(self) -> float:
        """Return the average time."""
        return sum(self.times) / len(self.times)

    def sum(self) -> float:
        """Return the sum of time."""
        return sum(self.times)

    def cumsum(self) -> List[float]:
        """Return the accumulated time."""
        return np.array(self.times).cumsum().tolist()
```

记录和分析运行时间的工具类：

- `start()`：开始计时
- `stop()`：停止计时并记录时间间隔
- `avg()`：计算平均时间
- `sum()`：计算总时间
- `cumsum()`：计算累积时间

#### Animator 类

```python
class Animator:
    """For plotting data in animation."""

    def __init__(self, xlabel: Optional[str] = None, ylabel: Optional[str] = None,
                 legend: Optional[List[str]] = None, xlim: Optional[Tuple[float, float]] = None,
                 ylim: Optional[Tuple[float, float]] = None, xscale: str = 'linear',
                 yscale: str = 'linear', fmts: Tuple[str, ...] = ('-', 'm--', 'g-.', 'r:'),
                 nrows: int = 1, ncols: int = 1, figsize: Tuple[float, float] = (3.5, 2.5)) -> None:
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

    def add(self, x: Union[float, List[float]], y: Union[float, List[float]]) -> None:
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
```

用于创建动态更新的图表的类：

- 初始化图表和坐标轴
- `add()` 方法添加新数据点并重新绘制图表
- 通过 IPython 的 display 实现图表的动态更新

#### Accumulator 类

```python
class Accumulator:
    """For accumulating sums over `n` variables."""

    def __init__(self, n: int) -> None:
        """Defined in :numref:`sec_utils`"""
        self.data: List[float] = [0.0] * n

    def add(self, *args: float) -> None:
        self.data = [a + float(b) for a, b in zip(self.data, args)]

    def reset(self) -> None:
        self.data = [0.0] * len(self.data)

    def __getitem__(self, idx: int) -> float:
        return self.data[idx]
```

累加多个变量的和的工具类：

- 初始化 n 个变量的累加器
- `add()` 方法累加多个值
- `reset()` 方法重置累加器
- 通过索引访问累加值

### 辅助函数与线性回归

```python
reshape = lambda x, *args, **kwargs: x.reshape(*args, **kwargs)
reduce_sum = lambda x, *args, **kwargs: x.sum(*args, **kwargs)
size = lambda x, *args, **kwargs: x.numel(*args, **kwargs)
matmul = torch.matmul
```

定义了常用的张量操作：

- `reshape`：重塑张量形状
- `reduce_sum`：计算总和
- `size`：计算元素总数
- `matmul`：矩阵乘法（使用 PyTorch 的实现）

#### linreg

```python
def linreg(X: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The linear regression model."""
    return matmul(X, w) + b
```

线性回归模型的计算：$\hat{y} = Xw + b$

#### squared_loss

```python
def squared_loss(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Squared loss."""
    return (y_hat - reshape(y, y_hat.shape)) ** 2 / 2
```

均方损失函数：$L(\hat{y}, y) = \frac{1}{2}(\hat{y} - y)^2$

#### evaluate_loss

```python
def evaluate_loss(net: Callable[[torch.Tensor], torch.Tensor],
                  data_iter: torch.utils.data.DataLoader,
                  loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> float:
    """Evaluate the loss of a model on the given dataset."""

    metric = Accumulator(2)  # Sum of losses, no. of examples
    for X, y in data_iter:
        out = net(X)
        y = reshape(y, out.shape)
        l = loss(out, y)
        metric.add(reduce_sum(l), size(l))
    return metric[0] / metric[1]
```

评估模型在给定数据集上的损失：

- 遍历数据集的每个批次
- 计算预测值和损失
- 使用 Accumulator 累加损失和样本数
- 返回平均损失

### 数据加载与处理

```python
DATA_HUB: Dict[str, Tuple[str, str]] = dict()
DATA_URL = 'http://d2l-data.s3-accelerate.amazonaws.com/'


DATA_HUB['airfoil'] = (DATA_URL + 'airfoil_self_noise.dat',
                       '76e5be1548fd8222e5074cf0faae75edff8cf93f')
```

定义数据源的 URL 和 SHA1 哈希值用于验证。

#### download

```python
def download(url: str, folder: str = '../data', sha1_hash: Optional[str] = None) -> str:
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
```

下载数据文件的函数：

- 支持使用 DATA_HUB 中的预定义数据集名称
- 创建目标文件夹（如果不存在）
- 检查本地缓存和 SHA1 哈希值
- 下载并保存数据文件

#### load_array

```python
def load_array(data_arrays: Tuple[torch.Tensor, ...], batch_size: int, is_train: bool = True) -> torch.utils.data.DataLoader:
    """Construct a PyTorch data iterator."""
    dataset = torch.utils.data.TensorDataset(*data_arrays)
    return torch.utils.data.DataLoader(dataset, batch_size, shuffle=is_train)
```

构建 PyTorch 数据迭代器：

- 将张量转换为 TensorDataset
- 创建 DataLoader 用于批处理
- 训练模式下自动打乱数据

#### get_data_ch11

```python
def get_data_ch11(batch_size: int = 10, n: int = 1500) -> Tuple[torch.utils.data.DataLoader, int]:
    data = np.genfromtxt(download('airfoil'),
                         dtype=np.float32, delimiter='\t')
    data = torch.from_numpy((data - data.mean(axis=0)) / data.std(axis=0))
    data_iter = load_array((data[:n, :-1], data[:n, -1]),
                           batch_size, is_train=True)
    return data_iter, data.shape[1]-1
```

获取 airfoil 数据集：

- 下载并加载数据
- 对数据进行标准化（减均值除以标准差）
- 创建数据迭代器
- 返回数据迭代器和特征维度

### 优化算法实现

#### sgd

```python
def sgd(params: List[torch.Tensor],
        states: Optional[Any],
        hyperparams: Dict[str, float]) -> None:
    for p in params:
        p.data.sub_(hyperparams['lr'] * p.grad)
        p.grad.data.zero_()
```

随机梯度下降算法实现：

- 对每个参数执行梯度更新：$\theta \leftarrow \theta - \alpha \nabla_{\theta} J(\theta)$
- 清零梯度以准备下一次计算

### 模型训练函数

#### train_ch11

```python
def train_ch11(trainer_fn: Callable,
               states: Optional[Any],
               hyperparams: Dict[str, float],
               data_iter: torch.utils.data.DataLoader,
               feature_dim: int,
               num_epochs: int = 2) -> Tuple[List[float], List[float]]:
    """Train a model with a given trainer function."""

    # Initialization
    w = torch.normal(mean=0.0, std=0.01, size=(feature_dim, 1),
                     requires_grad=True)
    b = torch.zeros((1), requires_grad=True)
    net, loss = lambda X: linreg(X, w, b), squared_loss
    # Train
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
    print(
        f'loss: {animator.Y[0][-1]:.3f}, {timer.sum()/num_epochs:.3f} sec/epoch')
    return timer.cumsum(), animator.Y[0]
```

使用给定优化器训练线性回归模型：

- 初始化模型参数（w, b）
- 定义网络和损失函数
- 使用 Animator 实时显示训练进度
- 使用 Timer 记录训练时间
- 返回累积时间和损失历史

#### train_sgd

```python
def train_sgd(lr: float, batch_size: int, num_epochs: int = 2) -> Tuple[List[float], List[float]]:
    data_iter, feature_dim = get_data_ch11(batch_size)
    return train_ch11(
        sgd, None, {'lr': lr}, data_iter, feature_dim, num_epochs)
```

使用 SGD 优化器训练模型：

- 获取数据迭代器和特征维度
- 调用 train_ch11 函数并传入 sgd 优化器
- 返回训练结果

#### train_concise_ch11

```python
def train_concise_ch11(trainer_fn: Callable,
                       hyperparams: Dict[str, float],
                       data_iter: torch.utils.data.DataLoader,
                       num_epochs: int = 4) -> None:
    """Train a model with a given trainer function."""
    # Initialization
    net = nn.Sequential(nn.Linear(5, 1))

    def init_weights(module: nn.Module) -> None:
        if type(module) == nn.Linear:
            torch.nn.init.normal_(module.weight, std=0.01)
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
                # `MSELoss` computes squared error without the 1/2 factor
                animator.add(n/X.shape[0]/len(data_iter),
                             (evaluate_loss(net, data_iter, loss) / 2,))
                timer.start()
    print(
        f'loss: {animator.Y[0][-1]:.3f}, {timer.sum()/num_epochs:.3f} sec/epoch')
```

使用 PyTorch 内置优化器训练模型：

- 使用 nn.Sequential 构建网络
- 初始化网络权重
- 创建优化器和损失函数
- 训练循环中执行前向传播、反向传播和参数更新
- 使用 Animator 实时显示训练进度
- 使用 Timer 记录训练时间

### 总结

`optimization.py` 模块实现了深度学习优化所需的多种工具和算法，包括：

1. **数据可视化工具**：用于可视化优化过程和训练结果
2. **辅助工具类**：Timer（计时器）、Animator（动画制作）、Accumulator（累加器）
3. **模型与损失函数**：线性回归模型和均方损失函数
4. **数据处理工具**：数据下载、加载和标准化
5. **优化算法**：SGD（随机梯度下降）
6. **训练函数**：用于训练和评估模型的通用函数

这些工具和算法为实现和比较不同优化方法提供了基础框架。
