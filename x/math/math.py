from typing import List, Optional, Tuple, Any, Union
import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib_inline import backend_inline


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
