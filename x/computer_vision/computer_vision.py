import collections
import shutil
from typing import Callable, List, Optional, Tuple, Any, Union
import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib_inline import backend_inline
from PIL import Image
import torchvision
from x.computational_performance.computational_performance import *


def train_batch_ch13(net, X, y, loss, trainer, devices):
    """用多GPU进行小批量训练"""
    if isinstance(X, list):
        # 微调BERT中所需
        X = [x.to(devices[0]) for x in X]
    else:
        X = X.to(devices[0])
    y = y.to(devices[0])
    net.train()
    trainer.zero_grad()
    pred = net(X)
    l = loss(pred, y)
    l.sum().backward()
    trainer.step()
    train_loss_sum = l.sum()
    train_acc_sum = accuracy(pred, y)
    return train_loss_sum, train_acc_sum


def train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs,
               devices=try_all_gpus()):
    """用多GPU进行模型训练"""
    timer, num_batches = Timer(), len(train_iter)
    animator = Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 1],
                        legend=['train loss', 'train acc', 'test acc'])
    net = nn.DataParallel(net, device_ids=devices).to(devices[0])
    for epoch in range(num_epochs):
        # 4个维度：储存训练损失，训练准确度，实例数，特点数
        metric = Accumulator(4)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            l, acc = train_batch_ch13(
                net, features, labels, loss, trainer, devices)
            metric.add(l, acc, labels.shape[0], labels.numel())
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], metric[1] / metric[3],
                              None))
        test_acc = evaluate_accuracy_gpu(net, test_iter)
        animator.add(epoch + 1, (None, None, test_acc))
    print(f'loss {metric[0] / metric[2]:.3f}, train acc '
          f'{metric[1] / metric[3]:.3f}, test acc {test_acc:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec on '
          f'{str(devices)}')


DATA_HUB['hotdog'] = (DATA_URL + 'hotdog.zip',
                      'fba480ffa8aa7e0febbb511d181409f899b9baa5')


def box_corner_to_center(boxes):
    """
    将 (xmin, ymin, xmax, ymax) 格式的边界框转换为 (x_center, y_center, width, height) 格式。
    Convert bounding boxes from (xmin, ymin, xmax, ymax) to (x_center, y_center, width, height).
    """
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    cx = (x1 + x2) / 2  # 中心x坐标为两个x坐标的平均值
    cy = (y1 + y2) / 2  # 中心y坐标为两个y坐标的平均值
    w = x2 - x1  # 宽度为两个x坐标之差
    h = y2 - y1  # 高度为两个y坐标之差
    boxes = torch.stack((cx, cy, w, h), axis=-1)
    return boxes


def box_center_to_corner(boxes):
    """从（中间，宽度，高度）转换到（左上，右下）"""
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx - 0.5 * w  # 左上x = 中心x - 一半宽度
    y1 = cy - 0.5 * h  # 左上y = 中心y - 一半高度
    x2 = cx + 0.5 * w  # 右下x = 中心x + 一半宽度
    y2 = cy + 0.5 * h  # 右下y = 中心y + 一半高度
    boxes = torch.stack((x1, y1, x2, y2), axis=-1)
    return boxes


def bbox_to_rect(bbox, color):
    """
    将边界框(左上x,左上y,右下x,右下y)格式转换成matplotlib格式：
    ((左上x,左上y),宽,高)
    """
    return plt.Rectangle(
        xy=(bbox[0], bbox[1]), width=bbox[2]-bbox[0], height=bbox[3]-bbox[1],
        fill=False, edgecolor=color, linewidth=2)


def multibox_prior(data, sizes, ratios):
    """
    为输入数据（通常是特征图）的每个像素生成具有不同形状的锚框。
    Generate anchor boxes with different shapes centered at each pixel of the input data.
    """
    in_height, in_width = data.shape[-2:]  # 获取输入数据的高度和宽度 (例如特征图 H, W)
    device = data.device  # 获取数据所在的设备 (CPU/GPU)
    num_sizes, num_ratios = len(sizes), len(ratios)  # 缩放比的数量和宽高比的数量
    boxes_per_pixel = (num_sizes + num_ratios - 1)  # 每个像素生成的锚框数量

    # 将 sizes 和 ratios 转换为张量，并放到与输入数据相同的设备上
    size_tensor = torch.tensor(sizes, device=device)
    ratio_tensor = torch.tensor(ratios, device=device)

    # 为了将锚点定位在像素的中心，需要设置偏移量。
    # 由于每个像素的归一化高度和宽度可以视为1（在计算中心点时），我们将中心偏移0.5个单位。
    offset_h, offset_w = 0.5, 0.5

    # 计算在y轴和x轴上每个像素的步长（归一化坐标系中）
    # steps_h 和 steps_w 代表每个像素在归一化坐标系中的大小
    steps_h = 1.0 / in_height  # y轴上每个像素的归一化高度
    steps_w = 1.0 / in_width  # x轴上每个像素的归一化宽度

    # 生成所有锚框中心点的y坐标和x坐标 (归一化)
    # torch.arange(in_height, device=device) -> [0, 1, ..., in_height-1]
    # (torch.arange(in_height, device=device) + offset_h) -> [0.5, 1.5, ..., in_height-0.5] (像素中心)
    # (...) * steps_h -> 将像素中心坐标归一化到 [0,1] 范围
    center_h = (torch.arange(in_height, device=device) + offset_h) * steps_h
    center_w = (torch.arange(in_width, device=device) + offset_w) * steps_w

    # 使用meshgrid生成所有像素中心点的 (y, x) 坐标对网格
    # indexing='ij' 使得输出的 shift_y 的形状是 (in_height, in_width)，shift_x 的形状也是 (in_height, in_width)
    # shift_y[i,j] 是第i行第j列像素的中心y坐标, shift_x[i,j] 是其中心x坐标
    shift_y, shift_x = torch.meshgrid(center_h, center_w, indexing='ij')
    shift_y, shift_x = shift_y.reshape(-1), shift_x.reshape(-1)  # 展平成一维，方便后续计算，长度为 in_height * in_width

    # 计算锚框的宽度和高度 (归一化)。
    # 首先计算基于 (s, r1) 和 (s1, r) 组合的宽度和高度。
    # 宽度计算: w_normalized = s * sqrt(r) * (in_height / in_width)
    #   乘以 (in_height / in_width) 是为了在非正方形图像上调整锚框的基础形状，
    #   使其有效基准更接近于一个正方形区域（相对于图像高度进行缩放）。
    #   这意味着锚框的实际像素宽度将是 H_img * s * sqrt(r)。
    # 高度计算: h_normalized = s / sqrt(r)
    #   锚框的实际像素高度将是 H_img * s / sqrt(r)。
    #
    # `torch.cat` 用于拼接由 (s_i, r_1) 和 (s_1, r_j for j>0) 生成的宽高列表
    w = torch.cat((size_tensor * torch.sqrt(ratio_tensor[0]),  # s_i * sqrt(r_1)
                   sizes[0] * torch.sqrt(ratio_tensor[1:])))\
        * in_height / in_width  # 针对非正方形输入图像进行宽度调整
    h = torch.cat((size_tensor / torch.sqrt(ratio_tensor[0]),  # s_i / sqrt(r_1)
                   sizes[0] / torch.sqrt(ratio_tensor[1:])))  # s_1 / sqrt(r_j)

    # `anchor_manipulations` 存储了每个锚框相对于其中心点的 (dx_min, dy_min, dx_max, dy_max)
    # 其中 dx_min = -w/2, dy_min = -h/2, dx_max = w/2, dy_max = h/2
    # .T 表示转置，repeat复制这些操作，使其数量与总锚点数匹配
    # 结果的形状将是 (in_height * in_width * boxes_per_pixel, 4)
    anchor_manipulations = torch.stack((-w, -h, w, h)).T.repeat(
        in_height * in_width, 1) / 2

    # `out_grid` 存储了所有锚框的中心点坐标 (x_center, y_center, x_center, y_center)
    # 每个中心点 (shift_x, shift_y) 需要重复 `boxes_per_pixel` 次，因为每个中心点有多个锚框
    # `repeat_interleave` 实现了这种重复
    out_grid = torch.stack([shift_x, shift_y, shift_x, shift_y],
                           dim=1).repeat_interleave(boxes_per_pixel, dim=0)

    # 将中心点坐标与相应的宽高偏移量相加，得到最终的锚框坐标 (xmin, ymin, xmax, ymax)
    # 这些坐标是归一化到 [0,1] 范围的
    output = out_grid + anchor_manipulations
    return output.unsqueeze(0)  # 在最前面增加一个批量维度，形状变为 (1, num_anchors, 4)


def show_bboxes(axes, bboxes, labels=None, colors=None):
    """
    在图像上显示一个或多个边界框。
    Display one or more bounding boxes on the image.

    参数:
    axes: matplotlib 的 Axes 对象，表示绘图区域。
    bboxes: 边界框列表或张量。每个边界框格式为 [xmin, ymin, xmax, ymax]。
            可以是单个边界框 [xmin, ymin, xmax, ymax]，也可以是包含多个边界框的列表或张量 [[...], [...]]。
    labels: (可选) 与每个边界框对应的标签列表。
    colors: (可选) 与每个边界框对应的颜色列表。如果未提供或数量不足，则循环使用默认颜色。
    """
    def _make_list(obj, default_values=None):
        # 辅助函数，确保输入是列表格式
        if obj is None:
            obj = default_values
        elif not isinstance(obj, (list, tuple)):  # 如果 obj 不是列表或元组，将其转为单元素列表
            obj = [obj]
        return obj

    labels = _make_list(labels)  # 确保 labels 是列表
    colors = _make_list(colors, ['b', 'g', 'r', 'm', 'c'])  # 确保 colors 是列表，并提供默认颜色

    for i, bbox in enumerate(bboxes):  # 遍历每个边界框
        color = colors[i % len(colors)]  # 选择颜色，循环使用
        # `bbox_to_rect` 是一个辅助函数 (在 x.computer_vision.computer_vision 中定义)
        # 它将 [xmin, ymin, xmax, ymax] 格式的边界框转换为 matplotlib 的 Rectangle 对象以便绘制
        rect = bbox_to_rect(bbox.detach().cpu().numpy(), color)  # 分离张量，转到CPU，转为numpy，然后创建矩形对象
        axes.add_patch(rect)  # 将矩形添加到绘图区域

        # 如果提供了标签，并且当前边界框有对应的标签，则在边界框左上角添加文本标签
        if labels and len(labels) > i:
            text_color = 'k' if color == 'w' else 'w'  # 根据背景色选择文本颜色 (黑或白)
            axes.text(rect.xy[0], rect.xy[1], labels[i],  # rect.xy[0]是xmin, rect.xy[1]是ymin
                      va='center', ha='center', fontsize=9, color=text_color,
                      bbox=dict(facecolor=color, lw=0))  # 给文本添加背景色块，使其更清晰


def box_iou(boxes1, boxes2):
    """
    计算两组边界框列表中每对边界框的交并比 (IoU)。
    Calculate the Intersection over Union (IoU) for every pair of bounding boxes from two lists.

    参数:
    boxes1: 第一组边界框，形状为 (N, 4) 的张量，N是边界框数量。
            每个边界框格式为 [xmin, ymin, xmax, ymax]。
    boxes2: 第二组边界框，形状为 (M, 4) 的张量，M是边界框数量。
            每个边界框格式为 [xmin, ymin, xmax, ymax]。

    返回:
    iou: 形状为 (N, M) 的张量，其中 iou[i, j] 是 boxes1[i] 和 boxes2[j] 之间的 IoU 值。
    """

    # 定义一个 lambda 函数快速计算一组边界框的面积
    # 面积 = (xmax - xmin) * (ymax - ymin)
    def box_area(boxes): return ((boxes[:, 2] - boxes[:, 0]) *  # xmax - xmin (宽度)
                                 (boxes[:, 3] - boxes[:, 1]))  # ymax - ymin (高度)

    # 计算两组边界框各自的面积
    # areas1 形状: (N,), areas2 形状: (M,)
    areas1 = box_area(boxes1)
    areas2 = box_area(boxes2)

    # 计算交集区域的坐标
    # 为了计算 N 个 boxes1 中的框与 M 个 boxes2 中的框的交集，我们需要扩展维度进行广播操作。
    # boxes1[:, None, :2] 结果形状 (N, 1, 2), 包含所有 boxes1 的左上角坐标 (xmin, ymin)
    # boxes2[:, :2] 结果形状 (M, 2), 包含所有 boxes2 的左上角坐标 (xmin, ymin)
    # torch.max(boxes1[:, None, :2], boxes2[:, :2]) 会进行广播，结果形状 (N, M, 2)
    # inter_upperlefts[i, j, :] 是 boxes1[i] 和 boxes2[j] 交集区域的左上角坐标 (max(xmin1, xmin2), max(ymin1, ymin2))
    inter_upperlefts = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    # 同理，计算交集区域的右下角坐标 (min(xmax1, xmax2), min(ymax1, ymax2))
    inter_lowerrights = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])

    # 计算交集区域的宽度和高度
    # inters_wh 形状: (N, M, 2)
    # 如果 inter_lowerrights < inter_upperlefts (例如 xmax_inter < xmin_inter)，说明没有交集，宽度/高度应为0。
    # .clamp(min=0) 确保宽度和高度不为负。
    inters_wh = (inter_lowerrights - inter_upperlefts).clamp(min=0)

    # 计算交集区域的面积
    # inter_areas 形状: (N, M)
    # inter_areas[i, j] 是 boxes1[i] 和 boxes2[j] 的交集面积
    inter_areas = inters_wh[:, :, 0] * inters_wh[:, :, 1]  # 交集宽度 * 交集高度

    # 计算并集区域的面积
    # 并集面积 = 面积1 + 面积2 - 交集面积
    # areas1[:, None] 形状 (N, 1), areas2 形状 (M, )
    # union_areas 形状: (N, M)
    union_areas = areas1[:, None] + areas2 - inter_areas

    # 计算 IoU
    # 为避免除以零的情况（例如两个框没有并集，理论上不应发生，但数值上可能），可以加一个很小的 eps。
    # 但在此处，如果 union_areas 为0，意味着两个框面积都为0且无交集，iou也应为0。
    return inter_areas / union_areas


def assign_anchor_to_bbox(ground_truth, anchors, device, iou_threshold=0.5):
    """
    将最接近的真实边界框 (ground-truth bounding box) 分配给锚框。
    Assign the closest ground-truth bounding box to each anchor box.

    参数:
    ground_truth: 真实边界框，形状为 (num_gt_boxes, 4) 的张量。
                  每个真实框格式为 [xmin, ymin, xmax, ymax]。
    anchors: 锚框，形状为 (num_anchors, 4) 的张量。
             每个锚框格式为 [xmin, ymin, xmax, ymax]。
    device: 计算设备 (例如, 'cpu' 或 'cuda')。
    iou_threshold: IoU 阈值。用于判断一个锚框是否与某个真实框充分重叠。

    返回:
    anchors_bbox_map: 长度为 num_anchors 的张量。
                      anchors_bbox_map[i] 表示与第 i 个锚框匹配的真实边界框的索引。
                      如果第 i 个锚框没有匹配到任何真实框（被视为背景），则值为 -1。
    """
    num_anchors, num_gt_boxes = anchors.shape[0], ground_truth.shape[0]

    # 计算所有锚框与所有真实边界框之间的 IoU
    # jaccard 矩阵的形状为 (num_anchors, num_gt_boxes)
    # jaccard[i, j] 是第 i 个锚框和第 j 个真实边界框的 IoU
    jaccard = box_iou(anchors, ground_truth)

    # 初始化一个张量，用于存储每个锚框分配到的真实边界框的索引。默认为 -1 (背景)。
    anchors_bbox_map = torch.full((num_anchors,), -1, dtype=torch.long, device=device)

    # 规则 1：为每个锚框找到 IoU 最大的真实边界框。
    # 如果这个最大 IoU 大于或等于 iou_threshold，则将该真实边界框分配给这个锚框。
    # max_ious 形状 (num_anchors,)，存储每个锚框与所有真实框的最大IoU值
    # indices  形状 (num_anchors,)，存储每个锚框取得最大IoU值的真实框的索引
    max_ious, indices = torch.max(jaccard, dim=1)  # dim=1 表示按行（每个锚框）查找最大值

    # 找到那些最大 IoU >= iou_threshold 的锚框的索引 (anc_i)
    anc_i = torch.nonzero(max_ious >= iou_threshold).reshape(-1)
    # 找到这些锚框对应的真实边界框的索引 (box_j)
    box_j = indices[max_ious >= iou_threshold]
    # 进行分配
    anchors_bbox_map[anc_i] = box_j

    # 规则 2：确保每个真实边界框至少被一个锚框匹配（强制匹配）。
    # 这可以覆盖一些情况：某个真实框可能与所有锚框的IoU都不高，但我们仍希望有锚框去预测它。
    # 为此，我们迭代 num_gt_boxes 次（真实框的数量）。
    # 在每次迭代中，我们找到整个 jaccard 矩阵中当前 IoU 最大的那一对 (锚框, 真实框)。
    # 将这个真实框分配给这个锚框。然后，为了避免这个真实框或这个锚框被再次选中，
    # 我们将 jaccard 矩阵中与这个真实框对应的列和与这个锚框对应的行的值设为一个非常小的值（逻辑上的"丢弃"）。

    # col_discard 和 row_discard 用于逻辑上"丢弃"jaccard矩阵中的行和列
    col_discard = torch.full((num_anchors,), -1.0)  # 用来填充列
    row_discard = torch.full((num_gt_boxes,), -1.0)  # 用来填充行

    for _ in range(num_gt_boxes):  # 对每个真实边界框执行一次
        max_idx = torch.argmax(jaccard)  # 找到当前整个 jaccard 矩阵中最大 IoU 值的扁平化索引

        # 将扁平化索引转换回二维索引 (anc_idx, box_idx)
        # box_idx 是真实框的索引, anc_idx 是锚框的索引
        box_idx = (max_idx % num_gt_boxes).long()  # 列索引 -> 真实框索引
        anc_idx = (max_idx / num_gt_boxes).long()  # 行索引 -> 锚框索引

        # 将 box_idx 对应的真实边界框分配给 anc_idx 对应的锚框
        # 这个分配会覆盖基于阈值的分配（如果之前已分配）
        anchors_bbox_map[anc_idx] = box_idx

        # "丢弃"jaccard矩阵中与已分配的真实框 (box_idx) 对应的列，
        # 以及与已分配的锚框 (anc_idx) 对应的行，防止它们在后续迭代中被再次选中。
        jaccard[:, box_idx] = col_discard  # 将第 box_idx 列全部设为 -1
        jaccard[anc_idx, :] = row_discard  # 将第 anc_idx 行全部设为 -1

    return anchors_bbox_map


def offset_boxes(anchors, assigned_bb, eps=1e-6):
    """
    计算锚框相对于分配给它的真实边界框的偏移量。
    Calculate the offset of anchors relative to their assigned ground-truth bounding boxes.
    偏移量经过了参数化处理，以便于模型学习。

    参数:
    anchors: 锚框，形状为 (N, 4)，格式 (xmin, ymin, xmax, ymax)。
    assigned_bb: 分配给这些锚框的真实边界框，形状为 (N, 4)，格式 (xmin, ymin, xmax, ymax)。
    eps: 一个很小的数，用于防止计算 log(0) 时出现错误。

    返回:
    offset: 偏移量张量，形状为 (N, 4)。
            每一行是 [offset_x, offset_y, offset_w, offset_h]。
    """
    # 将锚框和真实边界框从 (角点坐标) 转换为 (中心点坐标, 宽高)
    c_anc = box_corner_to_center(anchors)           # (x_a, y_a, w_a, h_a)
    c_assigned_bb = box_corner_to_center(assigned_bb)  # (x_b, y_b, w_b, h_b)

    # 计算中心点偏移量 (参数化)
    # offset_x = 10 * (x_b - x_a) / w_a
    # offset_y = 10 * (y_b - y_a) / h_a
    # 这里的 10 相当于 1/sigma_xy，sigma_xy=0.1
    offset_xy = 10 * (c_assigned_bb[:, :2] - c_anc[:, :2]) / c_anc[:, 2:]

    # 计算宽高偏移量 (参数化，对数空间)
    # offset_w = 5 * log(w_b / w_a)
    # offset_h = 5 * log(h_b / h_a)
    # 这里的 5 相当于 1/sigma_wh，sigma_wh=0.2
    # eps 用于防止除以零或取 log(0)
    offset_wh = 5 * torch.log(eps + c_assigned_bb[:, 2:] / c_anc[:, 2:])

    # 将xy偏移和wh偏移拼接起来
    offset = torch.cat([offset_xy, offset_wh], axis=1)
    return offset


def multibox_target(anchors, labels):
    """
    为锚框生成学习目标：类别标签和边界框偏移量。
    Generate learning targets (class labels and bounding box offsets) for anchor boxes.

    参数:
    anchors: 锚框，形状为 (1, num_anchors, 4) 或 (num_anchors, 4) 的张量。
             通常输入时会有一个批量维度，即使批量大小为1。
    labels:  真实标签，形状为 (batch_size, num_gt_boxes, 5) 的张量。
             其中 5 代表 [class_id, xmin, ymin, xmax, ymax]。
             class_id 是从0开始的类别索引。

    返回:
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bbox_offset: 形状 (batch_size, num_anchors * 4)，每个锚框的4个偏移量。
        bbox_mask:   形状 (batch_size, num_anchors * 4)，用于指示哪些偏移量是有效的（非背景）。
        class_labels:形状 (batch_size, num_anchors)，每个锚框的类别标签 (0代表背景)。
    """
    batch_size = labels.shape[0]
    anchors = anchors.squeeze(0)  # 移除批次维度 (num_anchors, 4)，假设输入时锚框对批次内所有图片是共享的

    batch_offset, batch_mask, batch_class_labels = [], [], []
    device, num_anchors = anchors.device, anchors.shape[0]

    for i in range(batch_size):  # 遍历批次中的每张图片
        label_per_image = labels[i, :, :]  # 当前图片的真实标签 (num_gt_boxes, 5)

        # 为当前图片的锚框分配真实边界框
        # ground_truth_bboxes_per_image 形状 (num_gt_boxes, 4)
        # anchors_bbox_map[k] = j 表示第 k 个锚框匹配到了第 j 个真实框, -1 表示背景
        anchors_bbox_map = assign_anchor_to_bbox(
            label_per_image[:, 1:], anchors, device)  # label[:, 1:] 提取真实框坐标

        # 创建边界框掩码 (bbox_mask)
        # 如果 anchors_bbox_map[k] >= 0，说明第 k 个锚框是正样本，其偏移量有效。
        # bbox_mask 形状 (num_anchors, 4)，对于正样本锚框，对应位置为1，背景锚框为0。
        bbox_mask = ((anchors_bbox_map >= 0).float().unsqueeze(-1)).repeat(1, 4)

        # 初始化类别标签和分配到的真实边界框坐标
        class_labels_per_image = torch.zeros(num_anchors, dtype=torch.long, device=device)  # 默认为背景类 (0)
        assigned_bb_coords = torch.zeros((num_anchors, 4), dtype=torch.float32, device=device)  # 默认为全0坐标

        # 为正样本锚框标记类别和记录其对应的真实边界框坐标
        # indices_true 是那些成功匹配到真实框的锚框的索引
        indices_true = torch.nonzero(anchors_bbox_map >= 0).reshape(-1)
        if indices_true.numel() > 0:  # 如果存在正样本锚框
            # bb_idx 是这些正样本锚框所匹配到的真实边界框的索引
            bb_idx = anchors_bbox_map[indices_true]

            # 将真实边界框的类别标签赋给对应的锚框。
            # label_per_image[bb_idx, 0] 是真实框的类别 (从0开始)
            # +1 是因为我们通常将背景类设为0，物体类别从1开始。
            class_labels_per_image[indices_true] = label_per_image[bb_idx, 0].long() + 1

            # 记录这些正样本锚框对应的真实边界框的坐标
            assigned_bb_coords[indices_true] = label_per_image[bb_idx, 1:]

        # 计算偏移量
        # 只对正样本锚框计算有意义的偏移量，背景锚框的偏移量将是0（因为 bbox_mask 的作用）
        offset = offset_boxes(anchors, assigned_bb_coords) * bbox_mask

        batch_offset.append(offset.reshape(-1))  # 展平并添加到批次列表
        batch_mask.append(bbox_mask.reshape(-1))  # 展平并添加到批次列表
        batch_class_labels.append(class_labels_per_image)  # 添加到批次列表

    # 将列表堆叠成张量
    bbox_offset_batch = torch.stack(batch_offset)
    bbox_mask_batch = torch.stack(batch_mask)
    class_labels_batch = torch.stack(batch_class_labels)

    return (bbox_offset_batch, bbox_mask_batch, class_labels_batch)


def offset_inverse(anchors, offset_preds):
    """
    根据锚框和预测的偏移量，应用逆偏移变换，得到预测的边界框坐标。
    Apply inverse offset transformation to anchors using predicted offsets to get predicted bounding box coordinates.

    参数:
    anchors: 原始锚框，形状 (N, 4)，格式 (xmin, ymin, xmax, ymax)。
    offset_preds: 模型预测的参数化偏移量，形状 (N, 4)，格式 (dx, dy, dw, dh)。

    返回:
    predicted_bbox: 预测的边界框，形状 (N, 4)，格式 (xmin, ymin, xmax, ymax)。
    """
    # 将锚框从 (角点坐标) 转换为 (中心点坐标, 宽高)
    anc_format_center = box_corner_to_center(anchors)  # (x_a, y_a, w_a, h_a)

    # 从预测偏移量中恢复边界框的中心坐标和宽高 (逆参数化)
    # offset_x = 10 * (x_b_pred - x_a) / w_a  =>  x_b_pred = (offset_x * w_a / 10) + x_a
    # offset_y = 10 * (y_b_pred - y_a) / h_a  =>  y_b_pred = (offset_y * h_a / 10) + y_a
    pred_bbox_xy_center = (offset_preds[:, :2] * anc_format_center[:, 2:] / 10) + anc_format_center[:, :2]

    # offset_w = 5 * log(w_b_pred / w_a)  =>  w_b_pred = exp(offset_w / 5) * w_a
    # offset_h = 5 * log(h_b_pred / h_a)  =>  h_b_pred = exp(offset_h / 5) * h_a
    pred_bbox_wh = torch.exp(offset_preds[:, 2:] / 5) * anc_format_center[:, 2:]

    # 将预测的 (中心坐标, 宽高) 拼接起来
    pred_bbox_center_format = torch.cat((pred_bbox_xy_center, pred_bbox_wh), axis=1)

    # 将预测的边界框从 (中心点坐标, 宽高) 转换回 (角点坐标)
    predicted_bbox_corner_format = box_center_to_corner(pred_bbox_center_format)
    return predicted_bbox_corner_format


def nms(boxes, scores, iou_threshold):
    """
    对预测边界框及其置信度执行非极大值抑制 (NMS)。
    Perform Non-Maximum Suppression (NMS) on predicted bounding boxes and their scores.

    参数:
    boxes: 预测的边界框，形状为 (num_boxes, 4)，格式 (xmin, ymin, xmax, ymax)。
    scores: 每个边界框对应的置信度分数，形状为 (num_boxes,)。
    iou_threshold: NMS 过程中用于判断重叠的 IoU 阈值。

    返回:
    keep: 一个张量，包含应该保留的边界框的索引。
    """
    # 首先，根据置信度分数对边界框的索引进行降序排序
    # B 存储的是排序后的原始索引
    B = torch.argsort(scores, dim=-1, descending=True)

    keep = []  # 用于存储要保留的边界框的索引
    while B.numel() > 0:  # 当还有候选框时
        i = B[0]  # 选择当前置信度最高的框的索引
        keep.append(i)  # 保留这个框

        if B.numel() == 1:  # 如果只剩最后一个框，直接结束
            break

        # 计算当前选中的框 (boxes[i]) 与剩余其他框 (boxes[B[1:]]) 之间的 IoU
        # boxes[i, :].reshape(-1, 4) 确保是 (1, 4) 形状
        # boxes[B[1:], :] 选取剩余的框
        iou = box_iou(boxes[i, :].reshape(-1, 4),
                      boxes[B[1:], :].reshape(-1, 4)).reshape(-1)  # 结果形状 (num_remaining_boxes,)

        # 找到那些与当前选中框 IoU 小于或等于阈值的框的索引 (相对于 B[1:] 的索引)
        # 这些是需要保留下来进行下一轮比较的框
        inds = torch.nonzero(iou <= iou_threshold).reshape(-1)

        # 更新 B，只保留未被抑制的框的原始索引
        # B[inds + 1] 是因为 inds 是相对于 B[1:] 的，所以要加1映射回 B 的索引
        B = B[inds + 1]

    return torch.tensor(keep, device=boxes.device)  # 将保留的索引列表转换为张量


def multibox_detection(cls_probs, offset_preds, anchors, nms_threshold=0.5,
                       pos_threshold=0.009999999):
    """
    使用非极大值抑制 (NMS) 从锚框、类别概率和偏移量预测中检测目标。
    Detect objects using Non-Maximum Suppression (NMS) from anchors, class probabilities, and offset predictions.

    参数:
    cls_probs: 类别概率，形状 (batch_size, num_classes + 1, num_anchors)。
               num_classes + 1 是因为包含了背景类。通常背景类在索引0。
    offset_preds: 预测的边界框偏移量，形状 (batch_size, num_anchors * 4)。
    anchors: 原始锚框，形状为 (1, num_anchors, 4) 或 (num_anchors, 4)。
    nms_threshold: NMS 的 IoU 阈值。
    pos_threshold: 置信度阈值，低于此阈值的非背景预测将被视为背景。

    返回:
    output: 形状为 (batch_size, num_anchors, 6) 的张量。
            对于每个锚框位置，6个值是:
            [predicted_class_id, confidence, xmin, ymin, xmax, ymax]
            predicted_class_id = -1 表示背景或被NMS抑制。
            类别 id 是相对于非背景类的 (例如，如果原始有背景、狗、猫，这里狗是0，猫是1)。
    """
    device, batch_size = cls_probs.device, cls_probs.shape[0]
    anchors = anchors.squeeze(0)  # 假设锚框对批内所有图像共享，移除批次维度 -> (num_anchors, 4)
    num_classes = cls_probs.shape[1] - 1  # 实际物体类别数量 (除去背景类)
    num_anchors = cls_probs.shape[2]

    out = []
    for i in range(batch_size):  # 遍历批次中的每张图片
        cls_prob_per_image = cls_probs[i]       # (num_classes + 1, num_anchors)
        offset_pred_per_image = offset_preds[i].reshape(-1, 4)  # (num_anchors, 4)

        # 确定每个锚框的最高置信度的非背景类别及其置信度分数
        # cls_prob_per_image[1:] 忽略背景类的概率
        # torch.max(..., dim=0) 在各个类别间为每个锚框找到最大概率
        conf, class_id = torch.max(cls_prob_per_image[1:], dim=0)  # conf 和 class_id 形状都是 (num_anchors,)
        # class_id 是相对于非背景类的索引 (0 到 num_classes-1)

        # 应用逆偏移变换，得到预测的边界框坐标
        predicted_bb = offset_inverse(anchors, offset_pred_per_image)  # (num_anchors, 4)

        # 执行 NMS
        # keep 是经过 NMS 后保留下来的锚框的原始索引 (相对于0到num_anchors-1)
        keep = nms(predicted_bb, conf, nms_threshold)

        # 将未被NMS保留的框的类别标记为背景 (-1)
        all_idx = torch.arange(num_anchors, dtype=torch.long, device=device)

        # 找出那些不在 keep 列表中的索引 (non_keep)
        # combined, uniques, counts 是一种找出 non_keep 的方法
        combined = torch.cat((keep, all_idx))
        uniques, counts = combined.unique(return_counts=True)
        non_keep = uniques[counts == 1]  # 只出现一次的索引即为 non_keep

        # 将 class_id 重新排序，使得 keep 的在前，non_keep 的在后
        all_id_sorted = torch.cat((keep, non_keep))

        # 更新 class_id: non_keep 的锚框类别设为 -1 (背景/被抑制)
        class_id_updated = class_id.clone()  # 先复制一份
        class_id_updated[non_keep] = -1       # 标记 non_keep 为 -1
        class_id_updated = class_id_updated[all_id_sorted]  # 按 all_id_sorted 顺序排列

        # conf 和 predicted_bb 也按 all_id_sorted 顺序排列
        conf_sorted = conf[all_id_sorted]
        predicted_bb_sorted = predicted_bb[all_id_sorted]

        # 应用置信度阈值：低于 pos_threshold 的预测也视为背景
        below_min_idx = (conf_sorted < pos_threshold)
        class_id_updated[below_min_idx] = -1  # 类别设为 -1
        # 对于这些低置信度的框，它们的置信度分数可以设为 1 - conf，或者其他不敏感的值
        # 原代码中是 conf_sorted[below_min_idx] = 1 - conf_sorted[below_min_idx]，这里保持一致
        conf_final = conf_sorted.clone()
        conf_final[below_min_idx] = 1 - conf_final[below_min_idx]  # 这行似乎有点奇怪，通常是直接丢弃或置信度设为原值
        # 但为了与原文一致，保留此操作。
        # 更常见的做法可能是直接将这些框的 conf 也设为0或原始conf，
        # 并在后续处理中根据 class_id == -1 来过滤。

        # 准备输出信息：[class_id, confidence, xmin, ymin, xmax, ymax]
        pred_info = torch.cat((class_id_updated.unsqueeze(1).float(),  # 类别转float
                               conf_final.unsqueeze(1),
                               predicted_bb_sorted), dim=1)
        out.append(pred_info)

    return torch.stack(out)  # (batch_size, num_anchors, 6)


DATA_HUB['banana-detection'] = (
    DATA_URL + 'banana-detection.zip',
    '5de26c8fce5ccdea9f91267273464dc968d20d72')


def read_data_bananas(is_train=True):
    """读取香蕉检测数据集中的图像和标签"""
    data_dir = download_extract('banana-detection')
    csv_fname = os.path.join(data_dir, 'bananas_train' if is_train
                             else 'bananas_val', 'label.csv')
    csv_data = pd.read_csv(csv_fname)
    csv_data = csv_data.set_index('img_name')
    images, targets = [], []
    for img_name, target in csv_data.iterrows():
        images.append(torchvision.io.read_image(
            os.path.join(data_dir, 'bananas_train' if is_train else
                         'bananas_val', 'images', f'{img_name}')))
        # 这里的target包含（类别，左上角x，左上角y，右下角x，右下角y），
        # 其中所有图像都具有相同的香蕉类（索引为0）
        targets.append(list(target))
    return images, torch.tensor(targets).unsqueeze(1) / 256


class BananasDataset(torch.utils.data.Dataset):
    """一个用于加载香蕉检测数据集的自定义数据集"""

    def __init__(self, is_train):
        self.features, self.labels = read_data_bananas(is_train)
        print('read ' + str(len(self.features)) + (f' training examples' if
              is_train else f' validation examples'))

    def __getitem__(self, idx):
        return (self.features[idx].float(), self.labels[idx])

    def __len__(self):
        return len(self.features)


def load_data_bananas(batch_size):
    """加载香蕉检测数据集"""
    train_iter = torch.utils.data.DataLoader(BananasDataset(is_train=True),
                                             batch_size, shuffle=True)
    val_iter = torch.utils.data.DataLoader(BananasDataset(is_train=False),
                                           batch_size)
    return train_iter, val_iter


DATA_HUB['voc2012'] = (DATA_URL + 'VOCtrainval_11-May-2012.tar',
                       '4e443f8a2eca6b1dac8a6c57641b67dd40621a49')


def read_voc_images(voc_dir, is_train=True):
    """
    读取VOC数据集中的所有图像和对应的语义分割标注

    参数:
        voc_dir: VOC数据集的根目录路径
        is_train: 是否读取训练集（True）还是验证集（False）

    返回:
        features: 输入图像列表
        labels: 对应的标注图像列表
    """
    # 根据是否为训练集选择相应的文件列表
    txt_fname = os.path.join(voc_dir, 'ImageSets', 'Segmentation',
                             'train.txt' if is_train else 'val.txt')

    # 设置图像读取模式为RGB彩色模式
    mode = torchvision.io.image.ImageReadMode.RGB

    # 读取文件名列表
    with open(txt_fname, 'r') as f:
        images = f.read().split()

    features, labels = [], []
    for i, fname in enumerate(images):
        # 读取原始图像（JPG格式）
        features.append(torchvision.io.read_image(os.path.join(
            voc_dir, 'JPEGImages', f'{fname}.jpg')))

        # 读取对应的标注图像（PNG格式）
        labels.append(torchvision.io.read_image(os.path.join(
            voc_dir, 'SegmentationClass', f'{fname}.png'), mode))

    return features, labels


# RGB颜色值到类别的映射表
VOC_COLORMAP = [[0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0],
                [0, 0, 128], [128, 0, 128], [0, 128, 128], [128, 128, 128],
                [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0],
                [64, 0, 128], [192, 0, 128], [64, 128, 128], [192, 128, 128],
                [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0],
                [0, 64, 128]]

# 对应的类别名称
VOC_CLASSES = ['background', 'aeroplane', 'bicycle', 'bird', 'boat',
               'bottle', 'bus', 'car', 'cat', 'chair', 'cow',
               'diningtable', 'dog', 'horse', 'motorbike', 'person',
               'potted plant', 'sheep', 'sofa', 'train', 'tv/monitor']


def voc_colormap2label():
    """
    构建从RGB颜色值到VOC类别索引的映射表

    原理：将RGB三个通道的值合并成一个唯一的索引值
    公式：index = R * 256² + G * 256 + B

    返回:
        colormap2label: 大小为256³的张量，存储颜色到类别的映射
    """
    # 创建一个大小为256³的零张量
    # 256³ = 16,777,216，覆盖所有可能的RGB组合
    colormap2label = torch.zeros(256 ** 3, dtype=torch.long)

    # 为每种预定义的颜色设置对应的类别索引
    for i, colormap in enumerate(VOC_COLORMAP):
        # 将RGB值转换为唯一的线性索引
        # 这是一种将3D坐标压平为1D索引的标准方法
        colormap2label[
            (colormap[0] * 256 + colormap[1]) * 256 + colormap[2]] = i

    return colormap2label


def voc_label_indices(colormap, colormap2label):
    """
    将VOC标注图像中的RGB颜色值映射为对应的类别索引

    参数:
        colormap: 标注图像，形状为(C, H, W)
        colormap2label: 颜色到类别的映射表

    返回:
        类别索引张量，形状为(H, W)
    """
    # 调整维度顺序：从(C, H, W)转换为(H, W, C)
    colormap = colormap.permute(1, 2, 0).numpy().astype('int32')

    # 将每个像素的RGB值转换为线性索引
    idx = ((colormap[:, :, 0] * 256 + colormap[:, :, 1]) * 256
           + colormap[:, :, 2])

    # 根据索引查找对应的类别标签
    return colormap2label[idx]


def voc_rand_crop(feature, label, height, width):
    """
    对输入图像和对应标注进行相同区域的随机裁剪

    参数:
        feature: 输入图像，形状为(C, H, W)
        label: 标注图像，形状为(C, H, W)
        height: 裁剪后的目标高度
        width: 裁剪后的目标宽度

    返回:
        裁剪后的输入图像和标注图像

    关键点：必须对输入图像和标注图像应用完全相同的裁剪参数
    """
    # 使用torchvision获取随机裁剪参数
    # 这确保了输入图像和标注图像使用相同的裁剪区域
    rect = torchvision.transforms.RandomCrop.get_params(
        feature, (height, width))

    # 对输入图像应用裁剪
    feature = torchvision.transforms.functional.crop(feature, *rect)

    # 对标注图像应用相同的裁剪
    label = torchvision.transforms.functional.crop(label, *rect)

    return feature, label


class VOCSegDataset(torch.utils.data.Dataset):
    """
    Pascal VOC2012语义分割数据集的自定义实现

    主要功能：
    1. 数据加载和预处理
    2. 图像标准化
    3. 随机裁剪数据增强
    4. 质量控制和过滤
    """

    def __init__(self, is_train, crop_size, voc_dir):
        """
        初始化数据集

        参数:
            is_train: 是否为训练集
            crop_size: 随机裁剪的目标尺寸 (height, width)
            voc_dir: VOC数据集根目录
        """
        # 定义图像标准化变换
        # 使用ImageNet预训练模型的标准化参数
        self.transform = torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # RGB三个通道的均值
            std=[0.229, 0.224, 0.225])   # RGB三个通道的标准差

        self.crop_size = crop_size

        # 读取所有图像和标注
        features, labels = read_voc_images(voc_dir, is_train=is_train)

        # 过滤尺寸过小的图像，然后进行标准化
        self.features = [self.normalize_image(feature)
                         for feature in self.filter(features)]

        # 过滤对应的标注图像
        self.labels = self.filter(labels)

        # 创建颜色到类别的映射表
        self.colormap2label = voc_colormap2label()

        print('read ' + str(len(self.features)) + ' examples')

    def normalize_image(self, img):
        """
        对输入图像进行标准化

        步骤:
        1. 将像素值从[0,255]范围缩放到[0,1]
        2. 应用ImageNet标准化参数

        参数:
            img: 输入图像张量

        返回:
            标准化后的图像张量
        """
        return self.transform(img.float() / 255)

    def filter(self, imgs):
        """
        过滤尺寸过小的图像

        原因：如果图像尺寸小于裁剪目标尺寸，
        随机裁剪操作会失败

        参数:
            imgs: 图像列表

        返回:
            过滤后的图像列表
        """
        return [img for img in imgs if (
            img.shape[1] >= self.crop_size[0] and  # 高度足够
            img.shape[2] >= self.crop_size[1])]    # 宽度足够

    def __getitem__(self, idx):
        """
        获取指定索引的数据样本

        参数:
            idx: 样本索引

        返回:
            (feature, label): 输入图像和对应的类别标注
        """
        # 对输入图像和标注进行随机裁剪
        feature, label = voc_rand_crop(
            self.features[idx], self.labels[idx], *self.crop_size)

        # 将标注图像的RGB值转换为类别索引
        label_indices = voc_label_indices(label, self.colormap2label)

        return (feature, label_indices)

    def __len__(self):
        """返回数据集大小"""
        return len(self.features)


def load_data_voc(batch_size, crop_size):
    """
    加载Pascal VOC2012语义分割数据集的完整流水线

    参数:
        batch_size: 批量大小
        crop_size: 随机裁剪尺寸 (height, width)

    返回:
        train_iter: 训练数据迭代器
        test_iter: 测试数据迭代器

    功能特点:
    1. 自动下载和解压数据集
    2. 创建自定义数据集实例
    3. 配置数据加载器
    4. 支持多进程加速
    """
    # 下载并解压VOC2012数据集
    voc_dir = download_extract('voc2012', os.path.join(
        'VOCdevkit', 'VOC2012'))

    # 获取系统最优的工作进程数
    num_workers = get_dataloader_workers()

    # 创建训练数据加载器
    train_iter = torch.utils.data.DataLoader(
        VOCSegDataset(True, crop_size, voc_dir),   # 训练数据集
        batch_size,
        shuffle=True,                              # 随机打乱
        drop_last=True,                            # 丢弃不完整批次
        num_workers=num_workers)                   # 多进程加载

    # 创建测试数据加载器
    test_iter = torch.utils.data.DataLoader(
        VOCSegDataset(False, crop_size, voc_dir),  # 测试数据集
        batch_size,
        drop_last=True,                            # 丢弃不完整批次
        num_workers=num_workers)                   # 多进程加载

    return train_iter, test_iter


# 实战 Kaggle 比赛：图像分类 (CIFAR-10)
DATA_HUB['cifar10_tiny'] = (DATA_URL + 'kaggle_cifar10_tiny.zip',
                            '2068874e4b9a9f0fb07ebe0ad2b29754449ccacd')

# 实战 Kaggle 比赛：狗的品种识别（ImageNet Dogs）
DATA_HUB['dog_tiny'] = (DATA_URL + 'kaggle_dog_tiny.zip',
                        '0cb91d09b814ecdc07b50f31f8dcad3e81d6a86d')


def read_csv_labels(fname):
    """
    读取CSV标签文件的函数

    参数说明：
    fname: 标签文件路径

    返回值：
    字典 - 文件名到标签的映射 {图片文件名: 对应类别}

    工作原理：
    就像读取考试的答案纸，每行都是"题目号,正确答案"的格式
    """
    with open(fname, 'r') as f:
        # 跳过第一行（列名行），就像跳过表格的标题行
        lines = f.readlines()[1:]

    # 将每行按逗号分割，得到文件名和标签对
    tokens = [l.rstrip().split(',') for l in lines]

    # 构建字典映射：文件名 -> 标签
    return dict(((name, label) for name, label in tokens))


def copyfile(filename, target_dir):
    """
    文件复制工具函数

    功能：将文件复制到指定目录，如果目录不存在则自动创建
    类比：就像整理文件时，将文档分类放入不同的文件夹
    """
    os.makedirs(target_dir, exist_ok=True)  # 创建目录（如果不存在）
    shutil.copy(filename, target_dir)       # 复制文件


def reorg_train_valid(data_dir, labels, valid_ratio):
    """
    将训练集分割为训练集和验证集

    参数说明：
    data_dir: 数据目录路径
    labels: 标签字典（文件名->类别）
    valid_ratio: 验证集比例（0.1表示10%作为验证集）

    核心思想：
    为了保证每个类别在验证集中都有代表性，我们需要从每个类别中
    按比例抽取样本作为验证集
    """

    # 步骤1：找到样本数最少的类别
    # 就像找到"瓶颈"，确保每个类别都能贡献足够的验证样本
    n = collections.Counter(labels.values()).most_common()[-1][1]

    # 步骤2：计算每个类别应该贡献多少验证样本
    # 使用floor确保至少有1个样本，避免某些类别在验证集中缺失
    n_valid_per_label = max(1, math.floor(n * valid_ratio))

    label_count = {}  # 记录每个类别已分配的验证样本数

    # 步骤3：遍历所有训练文件，进行分类存放
    for train_file in os.listdir(os.path.join(data_dir, 'train')):
        # 获取文件对应的标签
        label = labels[train_file.split('.')[0]]
        fname = os.path.join(data_dir, 'train', train_file)

        # 所有文件都复制到train_valid目录（完整训练集）
        copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                     'train_valid', label))

        # 判断是否应该分配给验证集
        if label not in label_count or label_count[label] < n_valid_per_label:
            # 分配给验证集
            copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                         'valid', label))
            label_count[label] = label_count.get(label, 0) + 1
        else:
            # 分配给训练集
            copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                         'train', label))

    return n_valid_per_label


def reorg_test(data_dir):
    """
    整理测试集文件结构

    目的：将所有测试图片放入统一的'unknown'文件夹
    这样做的原因：测试集没有标签，我们不知道每张图片的真实类别
    """
    for test_file in os.listdir(os.path.join(data_dir, 'test')):
        copyfile(os.path.join(data_dir, 'test', test_file),
                 os.path.join(data_dir, 'train_valid_test', 'test',
                              'unknown'))  # 所有测试图片都标记为'unknown'
