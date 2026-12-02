import hashlib
import math
import os
import random
import re
import time
from typing import Callable, Dict, Generator, List, Optional, Tuple, Any, Union
import numpy as np
import requests
import torch
from matplotlib import pyplot as plt
from matplotlib_inline import backend_inline
from IPython import display
from torch.utils import data
import collections
from torch import nn
from torch.nn import functional as F
from x.recurrent_modern.recurrent_modern import *


def show_heatmaps(matrices: torch.Tensor, xlabel: str, ylabel: str, titles: Optional[List[str]] = None, figsize: Tuple[float, float] = (2.5, 2.5),
                  cmap: str = 'Reds') -> None:
    """显示矩阵热图"""
    use_svg_display()
    num_rows, num_cols = matrices.shape[0], matrices.shape[1]
    fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize,
                             sharex=True, sharey=True, squeeze=False)
    for i, (row_axes, row_matrices) in enumerate(zip(axes, matrices)):
        for j, (ax, matrix) in enumerate(zip(row_axes, row_matrices)):
            pcm = ax.imshow(matrix.detach().numpy(), cmap=cmap)
            if i == num_rows - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(ylabel)
            if titles:
                ax.set_title(titles[j])
    fig.colorbar(pcm, ax=axes, shrink=0.6)


def sequence_mask(X: torch.Tensor, valid_len: torch.Tensor, value: float = 0) -> torch.Tensor:
    """在序列中屏蔽不相关的项"""
    maxlen = X.size(1)
    mask = torch.arange((maxlen), dtype=torch.float32,
                        device=X.device)[None, :] < valid_len[:, None]
    X[~mask] = value
    return X


def masked_softmax(X: torch.Tensor, valid_lens: Optional[torch.Tensor] = None) -> torch.Tensor:
    """通过在最后一个轴上掩蔽元素来执行softmax操作"""
    # X:3D张量，valid_lens:1D或2D张量
    if valid_lens is None:
        return nn.functional.softmax(X, dim=-1)
    else:
        shape = X.shape
        if valid_lens.dim() == 1:
            valid_lens = torch.repeat_interleave(valid_lens, shape[1])
        else:
            valid_lens = valid_lens.reshape(-1)
        # 最后一轴上被掩蔽的元素使用一个非常大的负值替换，从而其softmax输出为0
        X = sequence_mask(X.reshape(-1, shape[-1]), valid_lens,
                          value=-1e6)
        return nn.functional.softmax(X.reshape(shape), dim=-1)


class AdditiveAttention(nn.Module):
    """加性注意力"""

    def __init__(self, key_size: int, query_size: int, num_hiddens: int, dropout: float, **kwargs) -> None:
        super(AdditiveAttention, self).__init__(**kwargs)
        self.W_k = nn.Linear(key_size, num_hiddens, bias=False)
        self.W_q = nn.Linear(query_size, num_hiddens, bias=False)
        self.w_v = nn.Linear(num_hiddens, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, valid_lens: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 线性变换前：
        # queries 的形状：(batch_size，查询的个数，query_size)
        # keys 的形状：(batch_size，"键－值"对的个数，key_size)

        # 线性层变换后：
        # queries 的形状：(batch_size，查询的个数，num_hidden)
        # keys 的形状：(batch_size，"键－值"对的个数，num_hidden)
        queries, keys = self.W_q(queries), self.W_k(keys)

        # queries 和 keys 通过 unsqueeze 维度扩展后
        # queries 的形状：(batch_size，查询的个数，1，num_hidden)
        # keys 的形状：(batch_size，1，"键－值"对的个数，num_hiddens)
        # 然后使用广播方式进行求和获得 features
        features = queries.unsqueeze(2) + keys.unsqueeze(1)
        features = torch.tanh(features)

        # self.w_v 仅有一个输出，因此从形状中移除最后那个维度。
        # scores 的形状：(batch_size，查询的个数，"键-值"对的个数)
        scores = self.w_v(features).squeeze(-1)
        self.attention_weights = masked_softmax(scores, valid_lens)
        # values 的形状：(batch_size，"键-值"对的个数，值的维度)
        return torch.bmm(self.dropout(self.attention_weights), values)


class DotProductAttention(nn.Module):
    """缩放点积注意力"""

    def __init__(self, dropout: float, **kwargs) -> None:
        super(DotProductAttention, self).__init__(**kwargs)
        self.dropout = nn.Dropout(dropout)

    # queries的形状：(batch_size，查询的个数，d)
    # keys的形状：(batch_size，"键－值"对的个数，d)
    # values的形状：(batch_size，"键－值"对的个数，值的维度)
    # valid_lens的形状:(batch_size，)或者(batch_size，查询的个数)
    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, valid_lens: Optional[torch.Tensor] = None) -> torch.Tensor:
        d = queries.shape[-1]
        # 设置transpose_b=True为了交换keys的最后两个维度
        scores = torch.bmm(queries, keys.transpose(1, 2)) / math.sqrt(d)
        self.attention_weights = masked_softmax(scores, valid_lens)
        return torch.bmm(self.dropout(self.attention_weights), values)


class AttentionDecoder(Decoder):
    """带有注意力机制解码器的基本接口"""

    def __init__(self, **kwargs):
        super(AttentionDecoder, self).__init__(**kwargs)

    @property
    def attention_weights(self) -> List[torch.Tensor]:
        raise NotImplementedError


class Seq2SeqAttentionDecoder(AttentionDecoder):
    def __init__(self, vocab_size: int, embed_size: int, num_hiddens: int, num_layers: int,
                 dropout: float = 0, **kwargs):
        super(Seq2SeqAttentionDecoder, self).__init__(**kwargs)
        self.attention = AdditiveAttention(
            num_hiddens, num_hiddens, num_hiddens, dropout)
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.GRU(
            embed_size + num_hiddens, num_hiddens, num_layers,
            dropout=dropout)
        self.dense = nn.Linear(num_hiddens, vocab_size)

    def init_state(self, enc_outputs: Tuple[torch.Tensor, torch.Tensor], enc_valid_lens: torch.Tensor, *args) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # outputs的形状为(batch_size，num_steps，num_hiddens).
        # hidden_state的形状为(num_layers，batch_size，num_hiddens)
        outputs, hidden_state = enc_outputs
        return (outputs.permute(1, 0, 2), hidden_state, enc_valid_lens)

    def forward(self, X: torch.Tensor, state: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # enc_outputs的形状为(batch_size,num_steps,num_hiddens).
        # hidden_state的形状为(num_layers,batch_size,num_hiddens)
        enc_outputs, hidden_state, enc_valid_lens = state
        # 输出X的形状为(num_steps,batch_size,embed_size)
        X = self.embedding(X).permute(1, 0, 2)
        outputs, self._attention_weights = [], []
        # 遍历每个时间步
        for x in X:
            # hidden_state[-1] 是最后一个时间步的隐藏状态，形状为(batch_size,num_hiddens)
            # 使用 unsqueeze 扩展维度，使其形状变为(batch_size,1,num_hiddens)
            # 因此 query的形状为(batch_size,1,num_hiddens)，为什么使用 1？因为注意力机制需要将查询向量扩展为(batch_size,1,num_hiddens)，1 表示查询向量只有一个
            query = torch.unsqueeze(hidden_state[-1], dim=1)
            # context的形状为(batch_size,1,num_hiddens)
            context = self.attention(
                query, enc_outputs, enc_outputs, enc_valid_lens)
            # x 的形状为(batch_size, embed_size)，torch.unsqueeze(x, dim=1) 在特征维度上扩展为(batch_size, 1, embed_size)
            # 在特征维度上连结 context 和 x，得到(batch_size,1,embed_size+num_hiddens)
            x = torch.cat((context, torch.unsqueeze(x, dim=1)), dim=-1)
            # 通过 x.permute(1, 0, 2) 将 x 变形为 (1, batch_size, embed_size+num_hiddens)
            # 获得 RNN 的输出 out 和隐藏状态 hidden_state
            out, hidden_state = self.rnn(x.permute(1, 0, 2), hidden_state)
            # out 的形状为 (1, batch_size, num_hiddens)
            outputs.append(out)
            # self.attention.attention_weights 的形状为 (batch_size, 1, num_steps)
            self._attention_weights.append(self.attention.attention_weights)

        # outputs 是 list，长度为 num_steps，每个元素的形状为 (1, batch_size, num_hiddens)
        # 将 outputs 在 dim=0 上拼接，得到 (num_steps, batch_size, num_hiddens)
        # 全连接层变换后，outputs的形状为 (num_steps,batch_size,vocab_size)
        outputs = self.dense(torch.cat(outputs, dim=0))
        # 将outputs变形为(batch_size,num_steps,vocab_size)
        return outputs.permute(1, 0, 2), [enc_outputs, hidden_state,
                                          enc_valid_lens]

    @property
    def attention_weights(self) -> List[torch.Tensor]:
        return self._attention_weights


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制实现

    这个类实现了Transformer中的多头注意力机制，允许模型
    同时关注不同子空间的信息表示。
    """

    def __init__(self, key_size: int, query_size: int, value_size: int, num_hiddens: int,
                 num_heads: int, dropout: float, bias: bool = False, **kwargs) -> None:
        """
        初始化多头注意力模块

        参数说明：
        - key_size: 键的特征维度
        - query_size: 查询的特征维度
        - value_size: 值的特征维度
        - num_hiddens: 隐藏层维度（通常等于模型维度）
        - num_heads: 注意力头的数量
        - dropout: dropout概率，用于防止过拟合
        - bias: 是否在线性层中使用偏置项
        """
        super(MultiHeadAttention, self).__init__(**kwargs)
        self.num_heads = num_heads

        # 使用点积注意力作为基础注意力机制
        self.attention = DotProductAttention(dropout)

        # 创建四个线性变换层
        # 注意：每个头会处理 num_hiddens/num_heads 维度的特征
        self.W_q = nn.Linear(query_size, num_hiddens, bias=bias)  # 查询投影
        self.W_k = nn.Linear(key_size, num_hiddens, bias=bias)    # 键投影
        self.W_v = nn.Linear(value_size, num_hiddens, bias=bias)  # 值投影
        self.W_o = nn.Linear(num_hiddens, num_hiddens, bias=bias)  # 输出投影

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, valid_lens: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播过程

        输入形状说明：
        - queries: (batch_size, 查询数量, query_size)
        - keys: (batch_size, 键值对数量, key_size)
        - values: (batch_size, 键值对数量, value_size)
        - valid_lens: (batch_size,) 或 (batch_size, 查询数量)

        返回形状：(batch_size, 查询数量, num_hiddens)
        """

        # === 步骤1：线性投影变换 ===
        # 将原始输入转换到模型的隐藏空间
        queries = self.W_q(queries)  # (batch_size, 查询数量, num_hiddens)
        keys = self.W_k(keys)        # (batch_size, 键值对数量, num_hiddens)
        values = self.W_v(values)    # (batch_size, 键值对数量, num_hiddens)

        # === 步骤2：重塑张量以支持多头并行计算 ===
        # 将特征维度拆分为多个头，每个头处理部分特征
        queries = transpose_qkv(queries, self.num_heads)  # (batch_size*num_heads, 查询数量, num_hiddens/num_heads)
        keys = transpose_qkv(keys, self.num_heads)  # (batch_size*num_heads, 键值对数量, num_hiddens/num_heads)
        values = transpose_qkv(values, self.num_heads)  # (batch_size*num_heads, 键值对数量, num_hiddens/num_heads)

        # === 步骤3：处理有效长度mask ===
        if valid_lens is not None:
            # 为每个注意力头复制有效长度信息
            # 这样每个头都能正确处理序列的实际长度
            # 输入：(batch_size,) 或 (batch_size, 查询数量)
            # 输出：(batch_size*num_heads,) 或 (batch_size*num_heads, 查询数量)
            valid_lens = torch.repeat_interleave(
                valid_lens, repeats=self.num_heads, dim=0)

        # === 步骤4：批量计算所有头的注意力 ===
        # 此时所有头被重新组织在batch维度中，通过矩阵运算同时处理
        output = self.attention(queries, keys, values, valid_lens)
        # 输出形状: (batch_size*num_heads, 查询数量, num_hiddens/num_heads)

        # === 步骤5：重新组织多头输出 ===
        # 将多头的结果重新组织回原始的batch结构
        output_concat = transpose_output(output, self.num_heads)
        # 输出形状: (batch_size, 查询数量, num_hiddens)

        # === 步骤6：最终线性变换 ===
        # 通过输出投影层整合所有头的信息
        return self.W_o(output_concat)


def transpose_qkv(X: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    为多头注意力准备输入张量的形状变换

    目标：将特征维度拆分为多个头，并重新组织张量结构以支持并行计算

    输入：X.shape = (batch_size, seq_len, num_hiddens)
    输出：X.shape = (batch_size*num_heads, seq_len, num_hiddens/num_heads)
    """

    # === 步骤1：拆分特征维度 ===
    # 将最后一个维度(num_hiddens)拆分为(num_heads, num_hiddens/num_heads)
    X = X.reshape(X.shape[0], X.shape[1], num_heads, -1)
    # 现在形状：(batch_size, seq_len, num_heads, num_hiddens/num_heads)

    # === 步骤2：调整维度顺序 ===
    # 将num_heads维度移到第二位，方便后续操作
    X = X.permute(0, 2, 1, 3)
    # 现在形状：(batch_size, num_heads, seq_len, num_hiddens/num_heads)

    # === 步骤3：合并batch和heads维度 ===
    # 将多个头的计算转换为批量矩阵运算，提高计算效率
    return X.reshape(-1, X.shape[2], X.shape[3])
    # 最终形状：(batch_size*num_heads, seq_len, num_hiddens/num_heads)


def transpose_output(X: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    逆转transpose_qkv函数的操作，恢复原始张量结构

    输入：X.shape = (batch_size*num_heads, seq_len, num_hiddens/num_heads)
    输出：X.shape = (batch_size, seq_len, num_hiddens)
    """

    # === 步骤1：恢复batch和heads的分离 ===
    X = X.reshape(-1, num_heads, X.shape[1], X.shape[2])
    # 现在形状：(batch_size, num_heads, seq_len, num_hiddens/num_heads)

    # === 步骤2：调整维度顺序 ===
    # 将seq_len维度移回第二位
    X = X.permute(0, 2, 1, 3)
    # 现在形状：(batch_size, seq_len, num_heads, num_hiddens/num_heads)

    # === 步骤3：合并特征维度 ===
    # 将最后两个维度合并，恢复原始的特征维度
    return X.reshape(X.shape[0], X.shape[1], -1)
    # 最终形状：(batch_size, seq_len, num_hiddens)


class PositionalEncoding(nn.Module):
    """位置编码

    在Transformer模型中，由于没有循环或卷积操作，位置信息需要通过额外的方式加入。
    位置编码通过为序列中的每个位置生成唯一的编码向量，使模型能够区分不同位置的token。

    这里使用的是正弦和余弦函数的组合来生成位置编码，具有以下特点：
    1. 不同位置有唯一的编码
    2. 位置之间的相对距离可以通过编码值推断
    3. 可以扩展到未见过的序列长度（虽然有max_len限制）
    """

    def __init__(self, num_hiddens: int, dropout: float, max_len: int = 1000) -> None:
        """初始化位置编码

        Args:
            num_hiddens: 隐藏层维度，必须与输入的embedding维度相同
            dropout: dropout比率，用于防止过拟合
            max_len: 支持的最大序列长度，默认为1000
        """
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(dropout)

        # 创建一个足够长的P张量作为位置编码矩阵
        # 形状为(1, max_len, num_hiddens)，第一维为1便于后续与batch维度广播
        self.P = torch.zeros((1, max_len, num_hiddens))

        # 创建一个张量X，包含从0到max_len-1的位置索引
        # 形状调整为(max_len, 1)以便后续与frequency张量进行运算
        X = torch.arange(max_len, dtype=torch.float32).reshape(-1, 1)  # X的形状: (max_len, 1)

        # 创建一个频率张量，形状为(num_hiddens/2,)
        # 不同位置的编码使用不同频率的正弦/余弦函数
        # 10000的幂次按维度递增，使得不同维度捕获不同范围的位置信息
        frequency = torch.pow(10000, torch.arange(0, num_hiddens, 2, dtype=torch.float32) / num_hiddens)

        # 计算位置与频率的比值，这将作为正弦/余弦函数的输入
        # X的形状变为(max_len, num_hiddens/2)，每行对应一个位置，每列对应一个频率
        X = X / frequency

        # 填充位置编码矩阵P
        # 偶数索引位置(0, 2, 4...)使用正弦函数，奇数索引位置(1, 3, 5...)使用余弦函数
        # P[:, :, 0::2]选择P中第三维度的偶数索引列，形状为(1, max_len, num_hiddens/2)
        # P[:, :, 1::2]选择P中第三维度的奇数索引列，形状为(1, max_len, num_hiddens/2)
        self.P[:, :, 0::2] = torch.sin(X)  # 偶数索引使用sin
        self.P[:, :, 1::2] = torch.cos(X)  # 奇数索引使用cos

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """前向传播函数

        Args:
            X: 输入张量，形状为(batch_size, num_steps, num_hiddens)
               通常是embedding层的输出

        Returns:
            添加了位置编码并应用dropout后的张量，形状与输入相同
        """
        # 输入X的形状为(batch_size, num_steps, num_hiddens)
        # num_hiddens必须与初始化时的num_hiddens一致

        # 将位置编码与输入相加
        # 1. 使用X.shape[1]获取当前序列的实际长度(num_steps)
        # 2. 从预计算的P中截取对应长度的位置编码[:, :X.shape[1], :]
        # 3. 将位置编码转移到与X相同的设备上(.to(X.device))
        # 4. 通过广播机制，P的第一维(1)会扩展为X的batch_size
        X = X + self.P[:, :X.shape[1], :].to(X.device)

        # 应用dropout并返回结果
        # dropout在训练时随机将一部分位置编码信息置零，增强模型鲁棒性
        return self.dropout(X)


class PositionWiseFFN(nn.Module):
    """基于位置的前馈网络"""

    def __init__(self, ffn_num_input: int, ffn_num_hiddens: int, ffn_num_outputs: int,
                 **kwargs) -> None:
        super(PositionWiseFFN, self).__init__(**kwargs)
        self.dense1 = nn.Linear(ffn_num_input, ffn_num_hiddens)
        self.relu = nn.ReLU()
        self.dense2 = nn.Linear(ffn_num_hiddens, ffn_num_outputs)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # 输入X的形状（批量大小，时间步数或序列长度，隐单元数或特征维度）
        # 通过 self.dense1 线性变换后，X 的形状变为 (batch_size, seq_len, ffn_num_hiddens)
        # 通过 self.relu 激活函数后，X 的形状变为 (batch_size, seq_len, ffn_num_hiddens)
        # 通过 self.dense2 线性变换后，X 的形状变为 (batch_size, seq_len, ffn_num_outputs)
        return self.dense2(self.relu(self.dense1(X)))


class AddNorm(nn.Module):
    """残差连接后进行层规范化"""

    def __init__(self, normalized_shape: Union[int, List[int], torch.Size], dropout: float, **kwargs) -> None:
        super(AddNorm, self).__init__(**kwargs)
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(normalized_shape)

    def forward(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        # 将 Y 和 X 相加，然后进行层规范化
        return self.ln(self.dropout(Y) + X)


class EncoderBlock(nn.Module):
    """
    Transformer编码器块

    参数:
        key_size: 键的维度
        query_size: 查询的维度
        value_size: 值的维度
        num_hiddens: 隐藏层的维度
        norm_shape: 层规范化的形状 [(sequence_length, feature_dim)]
        ffn_num_input: 前馈网络的输入维度
        ffn_num_hiddens: 前馈网络的隐藏层维度
        num_heads: 多头注意力的头数
        dropout: 丢弃率
        use_bias: 是否使用偏置

    输入:
        X: 输入张量，形状为 (batch_size, sequence_length, feature_dim)
        valid_lens: 有效长度张量，形状为 (batch_size,)

    输出:
        out: 输出张量，形状为 (batch_size, sequence_length, feature_dim)
    """

    def __init__(self, key_size: int, query_size: int, value_size: int, num_hiddens: int,
                 norm_shape: Union[int, List[int], torch.Size], ffn_num_input: int, ffn_num_hiddens: int, num_heads: int,
                 dropout: float, use_bias: bool = False, **kwargs) -> None:
        super(EncoderBlock, self).__init__(**kwargs)
        self.attention = MultiHeadAttention(
            key_size, query_size, value_size, num_hiddens, num_heads, dropout,
            use_bias)
        self.addnorm1 = AddNorm(norm_shape, dropout)
        self.ffn = PositionWiseFFN(
            ffn_num_input, ffn_num_hiddens, num_hiddens)
        self.addnorm2 = AddNorm(norm_shape, dropout)

    def forward(self, X: torch.Tensor, valid_lens: torch.Tensor) -> torch.Tensor:
        # 1. X 通过 self.attention 进行多头注意力计算
        # 2. 将结果与 X 相加，然后进行层规范化，得到 Y
        Y = self.addnorm1(X, self.attention(X, X, X, valid_lens))
        # 3. 将 Y 通过 self.ffn 进行前馈神经网络计算
        # 4. 将 ffn 结果与 Y 相加，然后进行层规范化（Y + ffn(Y) 实际上是残差连接）
        return self.addnorm2(Y, self.ffn(Y))


class TransformerEncoder(Encoder):
    """Transformer编码器

    Args:
        vocab_size: 词表大小
        key_size: 键大小
        query_size: 查询大小
        value_size: 值大小
        num_hiddens: 隐藏单元数
        norm_shape: 层规范化形状
        ffn_num_input: 前馈神经网络输入大小
        ffn_num_hiddens: 前馈神经网络隐藏单元数
        num_heads: 注意力头数
        num_layers: 编码器块数
        dropout: 丢弃率
        use_bias: 是否使用偏置
    """

    def __init__(self, vocab_size: int, key_size: int, query_size: int, value_size: int,
                 num_hiddens: int, norm_shape: Union[int, List[int], torch.Size], ffn_num_input: int, ffn_num_hiddens: int,
                 num_heads: int, num_layers: int, dropout: float, use_bias: bool = False, **kwargs) -> None:
        super(TransformerEncoder, self).__init__(**kwargs)
        self.num_hiddens = num_hiddens
        self.embedding = nn.Embedding(vocab_size, num_hiddens)
        self.pos_encoding = PositionalEncoding(num_hiddens, dropout)
        self.blks = nn.Sequential()

        # 堆叠 num_layers 个 EncoderBlock 类的实例
        for i in range(num_layers):
            self.blks.add_module("block"+str(i),
                                 EncoderBlock(key_size, query_size, value_size, num_hiddens,
                                              norm_shape, ffn_num_input, ffn_num_hiddens,
                                              num_heads, dropout, use_bias))

    def forward(self, X: torch.Tensor, valid_lens: torch.Tensor, *args) -> torch.Tensor:
        # 因为位置编码值在-1和1之间，因此嵌入值乘以嵌入维度的平方根进行缩放，然后再与位置编码相加。
        X = self.pos_encoding(self.embedding(X) * math.sqrt(self.num_hiddens))
        self.attention_weights = [None] * len(self.blks)
        for i, blk in enumerate(self.blks):
            X = blk(X, valid_lens)
            self.attention_weights[i] = blk.attention.attention.attention_weights
        return X


class DecoderBlock(nn.Module):
    """解码器中第i个块

    Args:
        key_size: 键大小
        query_size: 查询大小
        value_size: 值大小
        num_hiddens: 隐藏单元数
        norm_shape: 层规范化形状
        ffn_num_input: 前馈神经网络输入大小
        ffn_num_hiddens: 前馈神经网络隐藏单元数

    Transformer解码器也是由多个相同的层组成。

    DecoderBlock 类中实现的每个层包含了三个子层：

      - 解码器自注意力
      - "编码器-解码器"注意力
      - 基于位置的前馈网络

    这些子层也都被残差连接和紧随的层规范化围绕。

    在掩蔽多头解码器自注意力层（第一个子层）中，查询、键和值都来自上一个解码器层的输出。

    关于序列到序列模型（sequence-to-sequence model）

      - 在训练阶段，其输出序列的所有位置（时间步）的词元都是已知的；
      - 然而，在预测阶段，其输出序列的词元是逐个生成的。因此，在任何解码器时间步中，只有生成的词元才能用于解码器的自注意力计算中。

    为了在解码器中保留自回归的属性，其掩蔽自注意力设定了参数 dec_valid_lens，以便任何查询都只会与解码器中所有已经生成词元的位置（即直到该查询位置为止）进行注意力计算。
    """

    def __init__(self, key_size: int, query_size: int, value_size: int, num_hiddens: int,
                 norm_shape: Union[int, List[int], torch.Size], ffn_num_input: int, ffn_num_hiddens: int, num_heads: int,
                 dropout: float, i: int, **kwargs) -> None:
        super(DecoderBlock, self).__init__(**kwargs)
        self.i = i
        self.attention1 = MultiHeadAttention(
            key_size, query_size, value_size, num_hiddens, num_heads, dropout)
        self.addnorm1 = AddNorm(norm_shape, dropout)
        self.attention2 = MultiHeadAttention(
            key_size, query_size, value_size, num_hiddens, num_heads, dropout)
        self.addnorm2 = AddNorm(norm_shape, dropout)
        self.ffn = PositionWiseFFN(ffn_num_input, ffn_num_hiddens,
                                   num_hiddens)
        self.addnorm3 = AddNorm(norm_shape, dropout)

    def forward(self, X: torch.Tensor, state: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        参数：
            X: 当前时间步的词元，形状为 (batch_size, num_steps, num_hiddens)
            state: 处理解码器的状态，state 包含三个元素
                state[0]: 编码器的输出，形状为 (batch_size, num_steps, num_hiddens)
                state[1]: 编码器输出的有效长度，形状为 (batch_size,)
                state[2]: 解码器的缓存，是一个长度为 num_layers 的列表，每个元素对应一个解码器层的缓存
        """

        # 获取编码器输出和有效长度
        enc_outputs, enc_valid_lens = state[0], state[1]

        # 训练阶段和推理阶段的处理有所不同：
        # 1. 训练阶段：输出序列的所有词元都一次性提供，state[2][self.i] 初始化为 None，只使用当前输入 X
        # 2. 推理阶段：输出序列是逐个生成的，state[2][self.i] 保存了该层以前所有时间步的输出表示
        #    每次推理时，将新的输入 X 与缓存的状态拼接，实现自回归生成
        if state[2][self.i] is None:
            key_values = X
        else:
            # 在推理阶段，将历史信息与当前输入拼接，形成完整的序列上下文
            key_values = torch.cat((state[2][self.i], X), axis=1)

        # 更新缓存，供下一个时间步使用
        state[2][self.i] = key_values

        # 掩蔽处理，确保自回归属性
        if self.training:
            batch_size, num_steps, _ = X.shape
            # dec_valid_lens 的形状: (batch_size,num_steps), 其中每一行是[1,2,...,num_steps]
            # 为什么 dec_valid_lens 在训练时是 [1,2,...,num_steps]？因为训练时，输出序列的所有词元都在同一时间处理，那么在 1 时，表示第1个序列的有效长度为1，第2个序列的有效长度为2，以此类推，第num_steps个序列的有效长度为num_steps。那么就可以在每一个时间步，只考虑已经生成的词元，而忽略未生成的词元。
            dec_valid_lens = torch.arange(
                1, num_steps + 1, device=X.device).repeat(batch_size, 1)
        else:
            # 预测时，输出序列的词元是逐个生成的，因此 dec_valid_lens 为 None，表示所有词元都是有效的
            dec_valid_lens = None

        # 解码器中的掩蔽自注意力：在解码器自注意力中，查询、键和值都来自上一个解码器层的输出。但是，解码器中的每个位置只能考虑该位置之前的所有位置。这种掩蔽（masked）注意力保留了自回归（auto-regressive）属性，确保预测仅依赖于已生成的输出词元。
        X2 = self.attention1(X, key_values, key_values, dec_valid_lens)

        # 将 X 和 X2 相加（残差连接），然后进行层规范化，得到 Y
        Y = self.addnorm1(X, X2)

        # 编码器－解码器注意力：查询来自解码器前一层的输出，而键和值则来自编码器的输出。这使得解码器能够关注输入序列中的相关信息，从而生成适当的输出序列。
        # enc_outputs的开头: (batch_size,num_steps,num_hiddens)
        Y2 = self.attention2(Y, enc_outputs, enc_outputs, enc_valid_lens)

        # 将 Y 和 Y2 相加（残差连接），然后进行层规范化，得到 Z
        Z = self.addnorm2(Y, Y2)

        # 将 Z 通过 self.ffn 进行前馈神经网络计算，然后和 Z 相加（残差连接），再进行层规范化，得到输出
        return self.addnorm3(Z, self.ffn(Z)), state


class TransformerDecoder(AttentionDecoder):
    """Transformer解码器

    Args:
        vocab_size: 词表大小
        key_size: 键大小
        query_size: 查询大小
        value_size: 值大小
        num_hiddens: 隐藏单元数
        norm_shape: 层规范化形状
        ffn_num_input: 前馈神经网络输入大小
        ffn_num_hiddens: 前馈神经网络隐藏单元数
        num_heads: 注意力头数
        num_layers: 解码器块数
        dropout: 丢弃率

    构建了由 num_layers 个 DecoderBlock 实例组成的完整的 Transformer 解码器。

    原始的 TransformerDecoder 实现存在 BUG：

    目前 predict_seq2seq 实现函数，在预测时每次送入解码器的 X 都是 1 批量 1时间步的，因此 TransformerDecoder 的 forward 函数第一步中
    X = self.pos_encoding(self.embedding(X) * math.sqrt(self.num_hiddens)) 将永远使用第一位置，导致在预测时解码器的位置编码失效。

    为了使运行逻辑正确需要进行一些修改，对 TransformerDecoder 类的 init_state 和 forward 函数进行了少量修改修复了这个问题。

    大致思想是在预测时把之前每一步的预测结果拼接在一起保存在 TransformerDecoder 对象里，在进行位置编码时使用完整的预测序列，然后再取出最后一步的 X 即可，此时 X 就具有正确的位置编码，并且运算成本不会显著增加。
    """

    def __init__(self, vocab_size: int, key_size: int, query_size: int, value_size: int,
                 num_hiddens: int, norm_shape: Union[int, List[int], torch.Size], ffn_num_input: int, ffn_num_hiddens: int,
                 num_heads: int, num_layers: int, dropout: float, **kwargs) -> None:
        super(TransformerDecoder, self).__init__(**kwargs)
        self.num_hiddens = num_hiddens
        self.num_layers = num_layers
        # 词嵌入层：输入 X 的形状为 (batch_size, num_steps)，输出 X 的形状为 (batch_size, num_steps, num_hiddens)
        self.embedding = nn.Embedding(vocab_size, num_hiddens)
        # 位置编码层：输入 X 的形状为 (batch_size, num_steps, num_hiddens)，输出 X 的形状为 (batch_size, num_steps, num_hiddens)
        self.pos_encoding = PositionalEncoding(num_hiddens, dropout)
        # 堆叠 num_layers 个 DecoderBlock 类的实例
        self.blks = nn.Sequential()
        for i in range(num_layers):
            self.blks.add_module("block"+str(i),
                                 DecoderBlock(key_size, query_size, value_size, num_hiddens,
                                              norm_shape, ffn_num_input, ffn_num_hiddens,
                                              num_heads, dropout, i))
        # 通过一个全连接层计算所有 vocab_size 个可能的输出词元的预测值
        self.dense = nn.Linear(num_hiddens, vocab_size)

    def init_state(self, enc_outputs: torch.Tensor, enc_valid_lens: torch.Tensor, *args) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """
        初始化状态
        1. 编码器输出 enc_outputs, 形状为 (batch_size, num_steps, num_hiddens)
        2. 有效长度 enc_valid_lens, 形状为 (batch_size, num_steps)
        3. 每个块的输出表示 key_values, 形状为 (batch_size, num_steps, num_hiddens)

        训练阶段: 每一次 train 时，都会调用 init_state，state[2][i] 初始化为 None，只使用当前输入 X
        推理阶段: 只会调用一次 init_state，state[2][i] 保存了该层以前所有时间步的输出表示
        """
        self.seqX = None  # modify
        return [enc_outputs, enc_valid_lens, [None] * self.num_layers]

    def forward(self, X: torch.Tensor, state: Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]]:
        if not self.training:  # modify
            self.seqX = X if self.seqX is None else torch.cat((self.seqX, X), dim=1)
            X = self.seqX

        # 输入 X 的形状为 (batch_size, num_steps)，通过 embedding 层和位置编码层，得到 X 的形状为 (batch_size, num_steps, num_hiddens)
        X = self.pos_encoding(self.embedding(X) * math.sqrt(self.num_hiddens))

        if not self.training:  # modify
            X = X[:, -1:, :]

        self._attention_weights = [[None] * len(self.blks) for _ in range(2)]
        for i, blk in enumerate(self.blks):
            X, state = blk(X, state)
            # 解码器自注意力权重
            self._attention_weights[0][
                i] = blk.attention1.attention.attention_weights
            # "编码器－解码器"自注意力权重
            self._attention_weights[1][
                i] = blk.attention2.attention.attention_weights
        return self.dense(X), state

    @property
    def attention_weights(self) -> List[List[torch.Tensor]]:
        return self._attention_weights
