import math
import random
import time
from typing import Generator, List, Tuple, Optional, Callable, Union, Any
from matplotlib import pyplot as plt
from matplotlib_inline import backend_inline
import torch
import numpy as np
from torch import nn
from IPython import display
from torch.utils import data
from torchvision import transforms
import torchvision
from torch.utils.data import DataLoader

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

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


def use_svg_display() -> None:
    """Use the svg format to display a plot in Jupyter."""
    backend_inline.set_matplotlib_formats('svg')


def set_figsize(figsize: Tuple[float, float] = (3.5, 2.5)) -> None:
    """Set the figure size for matplotlib."""
    use_svg_display()
    plt.rcParams['figure.figsize'] = figsize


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


def synthetic_data(w: torch.Tensor, b: torch.Tensor, num_examples: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """生成y=Xw+b+噪声

    Args:
        w (torch.Tensor): 权重
        b (torch.Tensor): 偏置
        num_examples (int): 样本数量

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: 特征和标签


    用于生成线性回归模型的数据集，包括特征和标签。

    1. 使用 torch.normal 生成符合正态分布的随机特征 X，均值为0，方差为1。
    2. 计算标签 y = Xw + b。
    3. 添加服从正态分布的噪声，均值为0，方差为0.01。
    4. 返回特征 X 和标签 y。

    比如：X 是一个 1000*2 的矩阵，w 是一个 2*1 的矩阵，b 是一个 1*1 的矩阵，那么 y 是一个 1000*1 的矩阵。
    """
    X = torch.normal(0, 1, (num_examples, len(w)))
    y = torch.matmul(X, w) + b
    y += torch.normal(0, 0.01, y.shape)
    return X, y.reshape((-1, 1))


def linreg(X: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """线性回归模型"""
    return torch.matmul(X, w) + b


def squared_loss(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """均方损失"""
    return (y_hat - y.reshape(y_hat.shape)) ** 2 / 2


def sgd(params: List[torch.Tensor], lr: float, batch_size: int) -> None:
    """小批量随机梯度下降"""
    with torch.no_grad():
        for param in params:
            param -= lr * param.grad / batch_size
            param.grad.zero_()


def data_iter(batch_size: int, features: torch.Tensor, labels: torch.Tensor) -> Generator[Tuple[torch.Tensor, torch.Tensor], None, None]:
    """数据迭代器

    Args:
        batch_size (int): 批量大小
        features (torch.Tensor): 特征
        labels (torch.Tensor): 标签

    Returns:
        Generator[Tuple[torch.Tensor, torch.Tensor], None, None]: 数据迭代器
    """
    num_examples = len(features)
    indices = list(range(num_examples))
    # 这些样本是随机读取的，没有特定的顺序
    random.shuffle(indices)
    for i in range(0, num_examples, batch_size):
        batch_indices = torch.tensor(
            indices[i: min(i + batch_size, num_examples)])
        yield features[batch_indices], labels[batch_indices]


def load_array(data_arrays: List[torch.Tensor], batch_size: int, is_train: bool = True) -> torch.utils.data.DataLoader:
    """构造一个PyTorch数据迭代器"""
    dataset = data.TensorDataset(*data_arrays)
    return data.DataLoader(dataset, batch_size, shuffle=is_train)


def get_fashion_mnist_labels(labels: torch.Tensor) -> List[str]:
    """返回Fashion-MNIST数据集的文本标签"""
    text_labels = ['t-shirt', 'trouser', 'pullover', 'dress', 'coat',
                   'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']
    return [text_labels[int(i)] for i in labels]


def show_images(imgs: List[torch.Tensor], num_rows: int, num_cols: int, titles: Optional[List[str]] = None, scale: float = 1.5) -> List[plt.Axes]:
    """绘制图像列表"""
    figsize = (num_cols * scale, num_rows * scale)
    _, axes = plt.subplots(num_rows, num_cols, figsize=figsize)
    axes = axes.flatten()
    for i, (ax, img) in enumerate(zip(axes, imgs)):
        if torch.is_tensor(img):
            # 图片张量
            ax.imshow(img.numpy())
        else:
            # PIL图片
            ax.imshow(img)
        ax.axes.get_xaxis().set_visible(False)
        ax.axes.get_yaxis().set_visible(False)
        if titles:
            ax.set_title(titles[i])
    return axes


def get_dataloader_workers() -> int:
    """使用4个进程来读取数据"""
    return 4


def load_data_fashion_mnist(batch_size: int, resize: Optional[int] = None) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """下载Fashion-MNIST数据集，然后将其加载到内存中"""
    trans = [transforms.ToTensor()]
    if resize:
        trans.insert(0, transforms.Resize(resize))
    trans = transforms.Compose(trans)
    mnist_train = torchvision.datasets.FashionMNIST(
        root="../data", train=True, transform=trans, download=True)
    mnist_test = torchvision.datasets.FashionMNIST(
        root="../data", train=False, transform=trans, download=True)
    return (data.DataLoader(mnist_train, batch_size, shuffle=True,
                            num_workers=get_dataloader_workers()),
            data.DataLoader(mnist_test, batch_size, shuffle=False,
                            num_workers=get_dataloader_workers()))


def softmax(X: torch.Tensor) -> torch.Tensor:
    """softmax函数"""
    X_exp = torch.exp(X)
    partition = X_exp.sum(1, keepdim=True)
    return X_exp / partition  # 这里应用了广播机制


def cross_entropy(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """交叉熵损失"""
    return - torch.log(y_hat[range(len(y_hat)), y])


def accuracy(y_hat: torch.Tensor, y: torch.Tensor) -> float:
    """计算预测正确的数量

    Args:
        y_hat (torch.Tensor): 预测值
        y (torch.Tensor): 真实值

    Returns:
        float: 预测正确的数量

    用于计算预测正确的数量。

    1. 如果预测值 y_hat 是一个多维张量，并且维度大于1，则使用 y_hat.argmax(axis=1) 获取每个样本的预测类别。
    2. 使用 cmp 比较预测类别和真实类别，生成一个布尔值张量。
    3. 将布尔值张量转换为 y.dtype 类型，并计算其中为 True 的数量。
    4. 返回布尔值张量中为 True 的数量。

    比如：y_hat 是一个 1000*10 的矩阵，y 是一个 1000*1 的矩阵，那么 y_hat.argmax(axis=1) 是一个 1000*1 的矩阵，表示每个样本的预测类别。

    为什么 y_hat 可能是一个多维张量？

        - 因为 y_hat 是 softmax 函数的输出，softmax 函数的输出是一个概率分布，表示每个样本属于每个类别的概率。
        - 所以 y_hat 可能是一个 1000*10 的矩阵，表示每个样本属于每个类别的概率。

    为什么 y 是一个 1000*1 的矩阵？

        - 因为 y 是真实标签，表示每个样本的真实类别。
        - 所以 y 可能是一个 1000*1 的矩阵，表示每个样本的真实类别。
    """
    if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
        y_hat = y_hat.argmax(axis=1)
    cmp = y_hat.type(y.dtype) == y
    return float(cmp.type(y.dtype).sum())


class Accumulator:
    """在n个变量上累加"""

    def __init__(self, n):
        self.data = [0.0] * n

    def add(self, *args: float) -> None:
        self.data = [a + float(b) for a, b in zip(self.data, args)]

    def reset(self) -> None:
        self.data = [0.0] * len(self.data)

    def __getitem__(self, idx: int) -> float:
        return self.data[idx]


def evaluate_accuracy(net: torch.nn.Module, data_iter: torch.utils.data.DataLoader) -> float:
    """计算在指定数据集上模型的精度

    Args:
        net (torch.nn.Module): 模型
        data_iter (torch.utils.data.DataLoader): 数据集

    Returns:
        float: 精度

    用于评估模型在指定数据集上的精度，表示模型在数据集上的准确率。

    1. 使用 torch.no_grad() 上下文管理器来禁用梯度计算，这样可以减少内存消耗并加速计算，特别是在评估模型时不需要计算梯度。
    2. 使用 net.eval() 将模型设置为评估模式，这样可以关闭 dropout 等训练特有的层，确保评估过程中不会使用训练过程中的随机性。
    3. 使用 Accumulator 类来累加正确预测数和预测总数。
    4. 遍历数据集中的所有样本，计算预测正确的数量和样本总数。
    5. 最后，返回正确预测数除以预测总数，得到模型在数据集上的准确率。
    """
    if isinstance(net, torch.nn.Module):
        net.eval()  # 将模型设置为评估模式
    metric = Accumulator(2)  # 正确预测数、预测总数
    with torch.no_grad():
        for X, y in data_iter:
            # y.numel() 返回 y 中元素的总数
            metric.add(accuracy(net(X), y), y.numel())
    return metric[0] / metric[1]


def train_epoch_ch3(net: torch.nn.Module, train_iter: torch.utils.data.DataLoader, loss: torch.nn.Module, updater: torch.optim.Optimizer | Callable[[torch.Tensor], None]) -> Tuple[float, float]:
    """训练模型一个迭代周期

    Args:
        net (torch.nn.Module): 模型
        train_iter (torch.utils.data.DataLoader): 训练数据集
        loss (torch.nn.Module): 损失函数
        updater (torch.optim.Optimizer | Callable[[torch.Tensor], None]): 优化器

    Returns:
        Tuple[float, float]: 训练损失和训练精度

    用于训练模型一个迭代周期，计算训练损失和训练精度。

    1. 将模型设置为训练模式，这样可以启用 dropout 等训练特有的层。
    2. 使用 Accumulator 类来累加训练损失和训练准确度。
    3. 遍历训练数据集中的所有样本，计算预测值和真实值之间的损失，并更新模型参数。
    4. 最后，返回训练损失和训练精度。


    训练精度表示模型在训练数据集上的准确率，即模型在训练数据集上的预测正确的数量除以训练数据集的总样本数。

    训练损失表示模型在训练数据集上的平均损失，即模型在训练数据集上的预测值和真实值之间的损失的平均值。
    """
    # 将模型设置为训练模式
    if isinstance(net, torch.nn.Module):
        net.train()
    # 训练损失总和、训练准确度总和、样本数
    metric = Accumulator(3)
    for X, y in train_iter:
        # 计算梯度并更新参数
        y_hat = net(X)
        l = loss(y_hat, y)
        if isinstance(updater, torch.optim.Optimizer):
            # 使用PyTorch内置的优化器和损失函数
            updater.zero_grad()
            l.mean().backward()
            updater.step()
        else:
            # 使用定制的优化器和损失函数
            l.sum().backward()
            updater(X.shape[0])
        metric.add(float(l.sum()), accuracy(y_hat, y), y.numel())
    # 返回训练损失和训练精度
    return metric[0] / metric[2], metric[1] / metric[2]


class Animator:
    """在动画中绘制数据"""

    def __init__(self, xlabel: Optional[str] = None, ylabel: Optional[str] = None, legend: Optional[List[str]] = None, xlim: Optional[Tuple[float, float]] = None,
                 ylim: Optional[Tuple[float, float]] = None, xscale: str = 'linear', yscale: str = 'linear',
                 fmts: Tuple[str, ...] = ('-', 'm--', 'g-.', 'r:'), nrows: int = 1, ncols: int = 1,
                 figsize: Tuple[float, float] = (3.5, 2.5)):
        # 增量地绘制多条线
        if legend is None:
            legend = []
        use_svg_display()
        self.fig, self.axes = plt.subplots(nrows, ncols, figsize=figsize)
        if nrows * ncols == 1:
            self.axes = [self.axes, ]
        # 使用lambda函数捕获参数
        self.config_axes = lambda: set_axes(
            self.axes[0], xlabel, ylabel, xlim, ylim, xscale, yscale, legend)
        self.X, self.Y, self.fmts = None, None, fmts

    def add(self, x: Any, y: Any) -> None:
        # 向图表中添加多个数据点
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


def train_ch3(net: torch.nn.Module, train_iter: torch.utils.data.DataLoader, test_iter: torch.utils.data.DataLoader, loss: torch.nn.Module, num_epochs: int, updater: torch.optim.Optimizer | Callable[[torch.Tensor], None]) -> None:
    """训练模型

    Args:
        net (torch.nn.Module): 模型
        train_iter (torch.utils.data.DataLoader): 训练数据集
        test_iter (torch.utils.data.DataLoader): 测试数据集
        loss (torch.nn.Module): 损失函数
        num_epochs (int): 训练周期数
        updater (torch.optim.Optimizer | Callable[[torch.Tensor], None]): 优化器


    用于训练模型，计算训练损失和训练精度、测试精度。

    1. 使用 Animator 类来绘制训练损失、训练精度和测试精度。
    2. 遍历训练数据集和测试数据集，计算训练损失和训练精度、测试精度。
    3. 绘制训练损失、训练精度和测试精度。
    4. 断言训练损失小于0.5，训练精度大于0.7，测试精度大于0.7。
    5. 方法没有返回值。

    其他说明：

    1. 训练损失表示模型在训练数据集上的平均损失，即模型在训练数据集上的预测值和真实值之间的损失的平均值。
    2. 训练精度表示模型在训练数据集上的准确率，即模型在训练数据集上的预测正确的数量除以训练数据集的总样本数。
    3. 测试精度表示模型在测试数据集上的准确率，即模型在测试数据集上的预测正确的数量除以测试数据集的总样本数。
    """
    animator = Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0.3, 0.9],
                        legend=['train loss', 'train acc', 'test acc'])
    for epoch in range(num_epochs):
        # 训练一个迭代周期
        train_metrics = train_epoch_ch3(net, train_iter, loss, updater)
        # 计算测试精度
        test_acc = evaluate_accuracy(net, test_iter)
        # 绘制训练损失、训练精度和测试精度
        animator.add(epoch + 1, train_metrics + (test_acc,))

    train_loss, train_acc = train_metrics
    assert train_loss < 0.5, train_loss
    assert train_acc <= 1 and train_acc > 0.7, train_acc
    assert test_acc <= 1 and test_acc > 0.7, test_acc


def predict_ch3(net: torch.nn.Module, test_iter: torch.utils.data.DataLoader, n: int = 6) -> None:
    """预测标签

    Args:
        net (torch.nn.Module): 模型
        test_iter (torch.utils.data.DataLoader): 测试数据集
        n (int): 预测的样本数量

    Returns:
        None: 方法没有返回值。

    用于预测标签，绘制预测标签的样本。

    1. 遍历测试数据集，获取测试数据和测试标签。
    2. 使用 get_fashion_mnist_labels 函数获取测试标签的文本标签。
    3. 使用 net 模型预测测试数据的标签。
    4. 使用 get_fashion_mnist_labels 函数获取预测标签的文本标签。
    5. 使用 show_images 函数绘制预测标签的样本。
    """
    for X, y in test_iter:
        break
    trues = get_fashion_mnist_labels(y)
    preds = get_fashion_mnist_labels(net(X).argmax(axis=1))
    titles = [true + '\n' + pred for true, pred in zip(trues, preds)]
    show_images(
        X[0:n].reshape((n, 28, 28)), 1, n, titles=titles[0:n])
