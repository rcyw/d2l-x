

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
from x.convolutional_neural_networks.convolutional_neural_networks import *
import logging

# 在文件开头添加日志配置
logging.basicConfig(level=logging.INFO)  # 默认INFO级别，可通过环境变量调整
logger = logging.getLogger(__name__)

DATA_HUB['time_machine'] = (DATA_URL + 'timemachine.txt',
                            '090b5e7e70c295757f55df93cb0a180b9691891a')


def read_time_machine() -> List[str]:
    """
    加载《时光机器》数据集并进行基础清理。

    处理流程：
    1. 📁 文件读取：从本地或远程加载文本文件
    2. 🧹 文本清理：移除标点符号，统一大小写
    3. 📝 格式整理：按行组织，去除多余空白

    返回值:
        List[str]: 清理后的文本行列表，每个元素是一行文本

    清理规则说明：
    - 保留字母：只保留A-Z和a-z字符
    - 移除标点：删除所有非字母字符（包括数字、标点符号）
    - 统一大小写：全部转换为小写，避免同一单词的不同形式
    - 空白处理：去除行首行尾空白，将多个空格合并为单个空格
    """
    # 下载并打开文件（如果本地不存在会自动下载）
    with open(download('time_machine'), 'r') as f:
        lines = f.readlines()

    # 文本清理：使用正则表达式进行标准化处理
    # [^A-Za-z]+ 匹配一个或多个非字母字符，替换为单个空格
    cleaned_lines = []
    for line in lines:
        # 步骤1：移除非字母字符，替换为空格
        cleaned = re.sub('[^A-Za-z]+', ' ', line)
        # 步骤2：去除首尾空白并转换为小写
        cleaned = cleaned.strip().lower()
        cleaned_lines.append(cleaned)

    return cleaned_lines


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


def tokenize(lines: List[str], token: str = 'word') -> List[List[str]]:
    """
    将文本行拆分为词元（tokens）。

    参数说明:
        lines: 文本行列表，每个元素是一行字符串
        token: 词元化策略，支持 'word'（单词级）或 'char'（字符级）

    返回值:
        List[List[str]]: 嵌套列表，外层列表对应文本行，内层列表包含该行的词元

    词元化策略详解:
        - 'word': 按空白字符分割，适合英文等有明确词边界的语言
        - 'char': 按字符分割，适合中文等无明确词边界的语言或字符级建模任务

    示例:
        输入: ["hello world", "good morning"]
        word模式输出: [["hello", "world"], ["good", "morning"]]
        char模式输出: [["h","e","l","l","o"," ","w","o","r","l","d"],
                      ["g","o","o","d"," ","m","o","r","n","i","n","g"]]
    """
    if token == 'word':
        # 单词级词元化：按空白字符分割每一行
        # split()方法会自动处理多个连续空格，并去除首尾空白
        return [line.split() for line in lines]
    elif token == 'char':
        # 字符级词元化：将每一行转换为字符列表
        # list()函数将字符串转换为字符列表，保留所有字符（包括空格）
        return [list(line) for line in lines]
    else:
        # 错误处理：提供清晰的错误信息
        print(f'❌ 错误: 未知的词元化类型 "{token}"')
        print('💡 支持的类型: "word" (单词级) 或 "char" (字符级)')
        return []


class Vocab:
    """
    词表类：实现词元与索引之间的双向映射。

    核心功能：
    1. 🔄 双向映射：词元 ↔ 索引
    2. 📊 频率统计：支持基于频率的词表过滤
    3. 🔍 未知词处理：自动处理未见过的词元
    4. 🎯 特殊词元：支持预留特殊标记
    """

    def __init__(self, tokens: Optional[List[str]] = None, min_freq: int = 0, reserved_tokens: Optional[List[str]] = None):
        """
        初始化词表。

        参数说明:
            tokens: 用于构建词表的词元列表（可以是嵌套列表）
            min_freq: 词元的最小出现频率阈值（低于此频率的词元将被忽略）
            reserved_tokens: 预留的特殊词元列表，如 ['<pad>', '<bos>', '<eos>']
                           这些词元会被优先分配索引，不受频率限制

        词表构建流程:
            1. 统计词频 → 2. 按频率排序 → 3. 分配索引 → 4. 建立映射
        """
        # 参数初始化和默认值处理
        if tokens is None:
            tokens = []
        if reserved_tokens is None:
            reserved_tokens = []

        # 步骤1: 统计语料库中所有词元的出现频率
        counter = count_corpus(tokens)

        # 步骤2: 按频率降序排列，高频词优先获得较小的索引
        # 这样做的好处：
        # 1. 高频词索引小，在某些压缩算法中有优势
        # 2. 便于调试和分析（高频词排在前面）
        # 3. 符合Zipf定律的自然分布特征
        self._token_freqs = sorted(counter.items(), key=lambda x: x[1], reverse=True)

        # 步骤3: 初始化词表结构
        # 索引0永远保留给未知词元<unk>，这是NLP的标准约定
        self.idx_to_token = ['<unk>'] + reserved_tokens

        # 构建反向映射：从词元到索引的字典
        self.token_to_idx = {token: idx
                             for idx, token in enumerate(self.idx_to_token)}

        # 步骤4: 添加满足频率要求的词元到词表
        for token, freq in self._token_freqs:
            # 频率过滤：跳过低频词元
            if freq < min_freq:
                break
            # 避免重复添加（特殊词元可能已经在reserved_tokens中）
            if token not in self.token_to_idx:
                self.idx_to_token.append(token)
                self.token_to_idx[token] = len(self.idx_to_token) - 1

    def __len__(self):
        """返回词表大小（词元总数）。"""
        return len(self.idx_to_token)

    def __getitem__(self, tokens):
        """
        将词元转换为索引（词表的核心功能之一）。

        参数:
            tokens: 单个词元（字符串）或词元列表

        返回:
            对应的索引或索引列表

        处理逻辑:
            - 已知词元 → 返回对应索引
            - 未知词元 → 返回<unk>的索引（通常是0）
        """
        if not isinstance(tokens, (list, tuple)):
            # 单个词元的情况：查找索引，未找到则返回<unk>的索引
            return self.token_to_idx.get(tokens, self.unk)

        # 多个词元的情况：递归调用处理每个词元
        return [self.__getitem__(token) for token in tokens]

    def to_tokens(self, indices):
        """
        将索引转换为词元（反向查找）。

        参数:
            indices: 单个索引（整数）或索引列表

        返回:
            对应的词元或词元列表

        注意: 这里假设索引都是有效的（0 ≤ index < len(vocab)），
              实际应用中建议添加边界检查以提高鲁棒性
        """
        if not isinstance(indices, (list, tuple)):
            # 单个索引的情况：直接通过索引获取词元
            return self.idx_to_token[indices]

        # 多个索引的情况：批量转换
        return [self.idx_to_token[index] for index in indices]

    @property
    def unk(self):
        """返回未知词元<unk>的索引（按约定总是0）。"""
        return 0

    @property
    def token_freqs(self):
        """返回词元频率统计结果。"""
        return self._token_freqs


def count_corpus(tokens):
    """
    统计语料库中词元的出现频率。

    参数:
        tokens: 词元列表，可以是：
               - 扁平列表: ['word1', 'word2', ...]
               - 嵌套列表: [['word1', 'word2'], ['word3', 'word4'], ...]

    返回:
        collections.Counter对象，包含每个词元的出现次数

    处理逻辑:
        1. 检测输入格式（扁平 vs 嵌套）
        2. 如果是嵌套列表，先展平为单一列表
        3. 使用Counter统计频率
    """
    # 处理空输入的边界情况
    if len(tokens) == 0 or isinstance(tokens[0], list):
        # 嵌套列表情况：展平所有子列表
        # 使用列表推导式：[item for sublist in list_of_lists for item in sublist]
        tokens = [token for line in tokens for token in line]

    # 使用Counter进行高效的频率统计
    return collections.Counter(tokens)


def load_corpus_time_machine(max_tokens: int = -1, token_type: str = 'char') -> Tuple[List[int], Vocab]:
    """
    加载《时光机器》语料库并完成完整的预处理流程。

    这个函数整合了文本预处理的四个核心步骤：
    1. 📖 数据加载：读取原始文本文件
    2. 🔤 词元化：将文本拆分为基本单位
    3. 📚 词表构建：建立词元-索引映射
    4. 🔢 数值转换：生成数字序列

    参数说明:
        max_tokens: 最大词元数量限制（-1表示不限制）
        token_type: 词元化类型，'char'（字符级）或'word'（单词级）

    返回值:
        corpus: 扁平化的数字索引列表，表示整个语料库
        vocab: 词表对象，包含词元-索引的双向映射

    使用场景:
        - 字符级建模：适合文本生成、字符级RNN等任务
        - 单词级建模：适合文本分类、情感分析等任务
    """
    print(f"🚀 开始完整预处理流程（{token_type}级词元化）...")

    # 步骤1: 数据加载
    print("   📖 步骤1: 加载原始文本...")
    lines = read_time_machine()
    print(f"      ✅ 成功加载 {len(lines)} 行文本")

    # 步骤2: 词元化
    print(f"   🔤 步骤2: 执行{token_type}级词元化...")
    tokens = tokenize(lines, token_type)
    non_empty_lines = sum(1 for line in tokens if line)
    print(f"      ✅ 处理完成，{non_empty_lines} 行非空内容")

    # 步骤3: 构建词表
    print("   📚 步骤3: 构建词表...")
    vocab = Vocab(tokens)
    print(f"      ✅ 词表构建完成，包含 {len(vocab)} 个唯一词元")

    # 步骤4: 数值转换和扁平化
    print("   🔢 步骤4: 转换为数字序列...")
    # 将所有文本行展平为单一的数字序列
    # 扁平化的原因：
    # 1. 时光机器数据集的每行可能不是完整的语义单位
    # 2. 扁平化后形成连续的文本流，更适合语言建模
    # 3. 简化后续的序列切分和批处理操作
    corpus = [vocab[token] for line in tokens for token in line]

    # 可选的长度限制
    if max_tokens > 0:
        corpus = corpus[:max_tokens]
        print(f"      ⚠️  序列已截断至 {max_tokens} 个词元")

    print(f"      ✅ 数值转换完成，生成 {len(corpus)} 个数字索引")
    print("🎉 预处理流程全部完成！")

    return corpus, vocab


def seq_data_iter_random(corpus: List[int], batch_size: int, num_steps: int) -> Generator[Tuple[torch.Tensor, torch.Tensor], None, None]:
    """使用随机抽样生成一个小批量子序列

    参数:
        corpus: 完整的词序列列表
        batch_size: 批量大小（每批包含多少个序列）
        num_steps: 每个序列的长度（时间步数）

    返回:
        生成器，每次返回(X, Y)元组，其中X是特征，Y是标签
    """
    # 从随机偏移量开始对序列进行分区
    # 随机范围包括num_steps-1，确保有足够的数据生成完整序列
    corpus = corpus[random.randint(0, num_steps - 1):]

    # 减去1，是因为我们需要考虑标签（Y需要比X多一个位置）
    num_subseqs = (len(corpus) - 1) // num_steps

    # 长度为num_steps的子序列的起始索引
    # 每个子序列间隔num_steps个位置
    initial_indices = list(range(0, num_subseqs * num_steps, num_steps))

    # 在随机抽样的迭代过程中，打乱起始索引
    # 来自两个相邻的、随机的、小批量中的子序列不一定在原始序列上相邻
    random.shuffle(initial_indices)

    def data(pos):
        """返回从pos位置开始的长度为num_steps的序列"""
        return corpus[pos: pos + num_steps]

    # 计算能够生成的完整批次数量
    num_batches = num_subseqs // batch_size

    # 按批次生成数据
    for i in range(0, batch_size * num_batches, batch_size):
        # 获取当前批次的起始索引
        initial_indices_per_batch = initial_indices[i: i + batch_size]

        # 构建特征X：从每个起始位置提取num_steps长度的序列
        X = [data(j) for j in initial_indices_per_batch]

        # 构建标签Y：从每个起始位置+1提取num_steps长度的序列
        # 这样Y就是X向后移动一个位置的结果
        Y = [data(j + 1) for j in initial_indices_per_batch]

        # 转换为张量并返回
        yield torch.tensor(X), torch.tensor(Y)


def seq_data_iter_sequential(corpus: List[int], batch_size: int, num_steps: int) -> Generator[Tuple[torch.Tensor, torch.Tensor], None, None]:
    """使用顺序分区生成一个小批量子序列

    参数:
        corpus: 完整的词序列列表
        batch_size: 批量大小
        num_steps: 每个序列的长度

    返回:
        生成器，每次返回(X, Y)元组
    """
    # 从随机偏移量开始划分序列（仅在开始时随机一次）
    offset = random.randint(0, num_steps)

    # 计算可用于训练的词元总数
    # 需要为每个批次预留足够的数据
    num_tokens = ((len(corpus) - offset - 1) // batch_size) * batch_size

    # 构建特征张量X和标签张量Y
    Xs = torch.tensor(corpus[offset: offset + num_tokens])
    Ys = torch.tensor(corpus[offset + 1: offset + 1 + num_tokens])

    # 重塑张量：将一维序列重塑为二维矩阵
    # 行数=batch_size，列数=自动计算
    Xs, Ys = Xs.reshape(batch_size, -1), Ys.reshape(batch_size, -1)

    # 计算可以生成的批次数量
    num_batches = Xs.shape[1] // num_steps

    # 按顺序生成批次
    for i in range(0, num_steps * num_batches, num_steps):
        # 提取当前批次的特征和标签
        X = Xs[:, i: i + num_steps]
        Y = Ys[:, i: i + num_steps]
        yield X, Y


class SeqDataLoader:
    """加载序列数据的迭代器

    这个类封装了两种不同的数据采样策略，提供统一的接口
    """

    def __init__(self, batch_size: int, num_steps: int, use_random_iter: bool, max_tokens: int):
        """
        参数:
            batch_size: 批量大小
            num_steps: 序列长度
            use_random_iter: 是否使用随机采样（True）还是顺序分区（False）
            max_tokens: 最大词元数量（用于限制语料库大小）
        """
        # 根据参数选择采样策略
        if use_random_iter:
            self.data_iter_fn = seq_data_iter_random
        else:
            self.data_iter_fn = seq_data_iter_sequential

        # 加载和预处理语料库
        self.corpus, self.vocab = load_corpus_time_machine(max_tokens)
        self.batch_size, self.num_steps = batch_size, num_steps

    def __iter__(self):
        """实现迭代器协议，返回数据迭代器"""
        return self.data_iter_fn(self.corpus, self.batch_size, self.num_steps)


def load_data_time_machine(batch_size: int, num_steps: int,
                           use_random_iter: bool = False, max_tokens: int = 10000) -> Tuple[SeqDataLoader, Vocab]:
    """返回时光机器数据集的迭代器和词表

    参数:
        batch_size: 批量大小
        num_steps: 序列长度（时间步数）
        use_random_iter: 是否使用随机采样
        max_tokens: 最大词元数量

    返回:
        data_iter: 数据迭代器
        vocab: 词表对象
    """
    data_iter = SeqDataLoader(
        batch_size, num_steps, use_random_iter, max_tokens)
    return data_iter, data_iter.vocab


def try_gpu(i=0):
    """Return gpu(i) if exists, otherwise return cpu()."""

    if torch.cuda.device_count() >= i + 1:
        return torch.device(f'cuda:{i}')
    try:
        return torch.device('mps')
    except:
        return torch.device('cpu')


def get_params(vocab_size: int, num_hiddens: int, device: torch.device) -> List[torch.Tensor]:
    """
    初始化RNN模型的所有参数

    参数:
        vocab_size: 词表大小，决定输入和输出的维度
        num_hiddens: 隐藏单元数，决定模型的记忆容量
        device: 计算设备（CPU或GPU）

    返回:
        包含所有模型参数的列表
    """
    # 在语言模型中，输入和输出维度相同，都等于词表大小
    num_inputs = num_outputs = vocab_size

    def normal(shape):
        """创建正态分布初始化的权重矩阵"""
        return torch.randn(size=shape, device=device) * 0.01

    # 🔗 隐藏层参数 - RNN的核心记忆组件
    W_xh = normal((num_inputs, num_hiddens))   # 输入到隐藏状态的权重矩阵
    W_hh = normal((num_hiddens, num_hiddens))  # 隐藏状态自循环的权重矩阵
    b_h = torch.zeros(num_hiddens, device=device)  # 隐藏层偏置向量

    # 📤 输出层参数 - 将隐藏状态转换为词表概率分布
    W_hq = normal((num_hiddens, num_outputs))  # 隐藏状态到输出的权重矩阵
    b_q = torch.zeros(num_outputs, device=device)  # 输出层偏置向量

    # 🎯 设置所有参数为可训练状态
    params = [W_xh, W_hh, b_h, W_hq, b_q]
    for param in params:
        param.requires_grad_(True)  # 启用梯度计算

    return params


def init_rnn_state(batch_size: int, num_hiddens: int, device: torch.device) -> Tuple[torch.Tensor, ...]:
    """
    初始化RNN的隐藏状态

    参数:
        batch_size: 批量大小，表示同时处理多少个序列
        num_hiddens: 隐藏单元数，表示记忆容量的大小
        device: 计算设备（CPU或GPU）

    返回:
        包含初始隐藏状态的元组
    """
    return (torch.zeros((batch_size, num_hiddens), device=device), )


def rnn(inputs: torch.Tensor, state: torch.Tensor, params: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    RNN前向传播的核心实现

    参数:
        inputs: 输入序列，形状为 (时间步数, 批量大小, 词表大小)
        state: 初始隐藏状态，包含在元组中
        params: 模型参数列表 [W_xh, W_hh, b_h, W_hq, b_q]

    返回:
        outputs: 所有时间步的输出，形状为 (时间步数*批量大小, 词表大小)  
        final_state: 最终的隐藏状态，包含在元组中
    """
    # 🔧 解包模型参数
    W_xh, W_hh, b_h, W_hq, b_q = params
    H, = state  # 从元组中提取隐藏状态
    outputs = []  # 存储每个时间步的输出

    # 🔄 逐时间步处理序列数据
    for X in inputs:  # X的形状: (批量大小, 词表大小)
        # 💭 步骤1: 计算新的隐藏状态
        # 实现公式: H = tanh(X·W_xh + H·W_hh + b_h)

        input_contribution = torch.mm(X, W_xh)      # 当前输入的贡献
        memory_contribution = torch.mm(H, W_hh)    # 历史记忆的贡献
        combined = input_contribution + memory_contribution + b_h  # 线性组合
        H = torch.tanh(combined)  # 非线性激活，更新隐藏状态

        # 📤 步骤2: 基于隐藏状态计算输出
        # 实现公式: Y = H·W_hq + b_q
        Y = torch.mm(H, W_hq) + b_q
        outputs.append(Y)  # 保存当前时间步的输出

    # 🔗 将所有时间步的输出连接成一个张量
    # 输出形状从 list[(批量大小, 词表大小)] 变为 (时间步数*批量大小, 词表大小)
    concatenated_outputs = torch.cat(outputs, dim=0)

    return concatenated_outputs, (H,)  # 返回输出和最终隐藏状态


class RNNModelScratch:
    """
    从零开始实现的循环神经网络模型

    这个类封装了RNN的完整功能：
    - 参数管理和初始化
    - 隐藏状态的创建和管理  
    - 前向传播计算
    - 数据预处理（独热编码）
    """

    def __init__(self, vocab_size, num_hiddens, device,
                 get_params, init_state, forward_fn):
        """
        初始化RNN模型

        参数:
            vocab_size: 词表大小
            num_hiddens: 隐藏单元数，决定模型的记忆容量
            device: 计算设备（CPU或GPU）
            get_params: 参数初始化函数
            init_state: 隐藏状态初始化函数
            forward_fn: 前向传播函数
        """
        # 💾 保存模型的基本配置
        self.vocab_size, self.num_hiddens = vocab_size, num_hiddens

        # 🎯 初始化模型参数
        self.params = get_params(vocab_size, num_hiddens, device)

        # 🔧 保存功能函数，实现模块化设计
        self.init_state, self.forward_fn = init_state, forward_fn

    def __call__(self, X, state):
        """
        模型的前向传播调用

        参数:
            X: 输入序列，形状为 (批量大小, 时间步数)，包含词元索引
            state: 隐藏状态

        返回:
            output: 模型输出
            new_state: 更新后的隐藏状态
        """
        # 🔄 数据预处理：将词元索引转换为独热编码
        # 转置: (批量大小, 时间步数) → (时间步数, 批量大小)
        # 独热: (时间步数, 批量大小) → (时间步数, 批量大小, 词表大小)
        X = F.one_hot(X.T, self.vocab_size).type(torch.float32)

        # 🚀 执行前向传播
        return self.forward_fn(X, state, self.params)

    def begin_state(self, batch_size, device):
        """
        创建初始隐藏状态

        参数:
            batch_size: 批量大小
            device: 计算设备

        返回:
            初始化的隐藏状态
        """
        return self.init_state(batch_size, self.num_hiddens, device)


class GradClippingStats:
    """梯度裁剪统计类"""

    def __init__(self):
        self.total_steps = 0
        self.clipped_steps = 0
        self.norm_sum = 0.0
        self.max_norm = 0.0
        self.min_norm = float('inf')

    def update(self, norm: float, clipped: bool):
        self.total_steps += 1
        self.norm_sum += norm
        self.max_norm = max(self.max_norm, norm)
        self.min_norm = min(self.min_norm, norm)
        if clipped:
            self.clipped_steps += 1

    def get_summary(self) -> str:
        if self.total_steps == 0:
            return "暂无统计数据"

        avg_norm = self.norm_sum / self.total_steps
        clip_rate = self.clipped_steps / self.total_steps * 100

        return (f"梯度统计 - 总步数: {self.total_steps}, "
                f"裁剪率: {clip_rate:.1f}%, "
                f"平均范数: {avg_norm:.4f}, "
                f"范数范围: [{self.min_norm:.4f}, {self.max_norm:.4f}]")


# 全局统计对象
_grad_stats = GradClippingStats()


def reset_grad_clipping_stats():
    """重置梯度裁剪统计信息"""
    global _grad_stats
    _grad_stats = GradClippingStats()


def grad_clipping(net: nn.Module | RNNModelScratch, theta: float, report_interval: int = 100):
    """
    实现梯度裁剪，防止梯度爆炸

    参数:
        net: 神经网络模型（PyTorch模型或自定义模型）
        theta: 梯度裁剪阈值，控制梯度范数的上限

    功能:
        当梯度范数超过theta时，按比例缩放所有梯度
        保持梯度方向不变，只限制梯度大小
    """
    global _grad_stats
    # 🔍 步骤1: 根据网络类型获取所有可训练参数
    if isinstance(net, nn.Module):
        # 对于PyTorch标准模型，获取requires_grad=True的参数
        params = [p for p in net.parameters() if p.requires_grad]
    else:
        # 对于自定义模型（如我们的RNNModelScratch），直接使用params属性
        params = net.params

    # 📏 步骤2: 计算所有参数梯度的L2范数
    # 实现公式: ||g|| = sqrt(Σ(gi^2))
    squared_gradients = []
    for param in params:
        if param.grad is not None:  # 确保梯度存在
            squared_gradients.append(torch.sum(param.grad ** 2))

    # 计算总的梯度范数
    norm = torch.sqrt(sum(squared_gradients))
    clipped = norm > theta

    # 📊 步骤3: 梯度裁剪判断和执行
    if clipped:
        # 计算缩放因子: α = θ/||g||
        scaling_factor = theta / norm

        # 对所有参数的梯度进行等比例缩放
        for param in params:
            if param.grad is not None:
                param.grad.data.mul_(scaling_factor)  # 就地操作，节省内存

        # 验证裁剪后的范数
        new_norm = torch.sqrt(sum(torch.sum(p.grad ** 2) for p in params if p.grad is not None))
        logger.debug(f"⚠️  梯度裁剪触发！原范数: {norm:.4f}, 阈值: {theta}, 缩放比例: {scaling_factor:.4f}, ✅ 裁剪后范数: {new_norm:.4f}")

    # 更新统计信息
    _grad_stats.update(norm.item(), clipped)

    # 定期输出统计报告
    if _grad_stats.total_steps % report_interval == 0:
        logger.info(_grad_stats.get_summary())


def train_epoch_ch8(net: nn.Module | Tuple[torch.Tensor, ...], train_iter: torch.utils.data.DataLoader, loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], updater: torch.optim.Optimizer | Callable[[torch.Tensor], None], device: torch.device, use_random_iter: bool) -> Tuple[float, float]:
    """训练网络一个迭代周期"""
    state, timer = None, Timer()
    metric = Accumulator(2)  # 训练损失之和,词元数量
    # X, Y 的形状为 (batch_size, num_steps)
    for X, Y in train_iter:
        if state is None or use_random_iter:
            # 在第一次迭代或使用随机抽样时初始化state
            state = net.begin_state(batch_size=X.shape[0], device=device)
        else:
            if isinstance(net, nn.Module) and not isinstance(state, tuple):
                # state对于nn.GRU是个张量
                state.detach_()
            else:
                # state对于nn.LSTM或对于我们从零开始实现的模型是个张量
                for s in state:
                    s.detach_()
        # 将 Y 的形状从 (batch_size, num_steps) 变形为 (num_steps, batch_size)，然后展平为 (num_steps * batch_size,)
        y = Y.T.reshape(-1)
        X, y = X.to(device), y.to(device)
        # y_hat 的形状为 (num_steps * batch_size, num_inputs)
        y_hat, state = net(X, state)
        l = loss(y_hat, y.long()).mean()
        if isinstance(updater, torch.optim.Optimizer):
            updater.zero_grad()
            l.backward()
            grad_clipping(net, 1)
            updater.step()
        else:
            l.backward()
            grad_clipping(net, 1)
            # 因为已经调用了mean函数
            updater(batch_size=1)
        metric.add(l * y.numel(), y.numel())
    return math.exp(metric[0] / metric[1]), metric[1] / timer.stop()


def sgd(params: List[torch.Tensor], lr: float, batch_size: int) -> None:
    """小批量随机梯度下降"""
    with torch.no_grad():
        for param in params:
            param -= lr * param.grad / batch_size
            param.grad.zero_()


def train_ch8(net: nn.Module | Tuple[torch.Tensor, ...], train_iter: torch.utils.data.DataLoader, vocab: Vocab, lr: float, num_epochs: int, device: torch.device,
              use_random_iter: bool = False):
    """训练模型"""
    loss = nn.CrossEntropyLoss()
    animator = Animator(xlabel='epoch', ylabel='perplexity',
                        legend=['train'], xlim=[10, num_epochs])
    # 初始化
    if isinstance(net, nn.Module):
        updater = torch.optim.SGD(net.parameters(), lr)
    else:
        def updater(batch_size): return sgd(net.params, lr, batch_size)

    def predict(prefix): return predict_ch8(prefix, 50, net, vocab, device)
    # 训练和预测
    for epoch in range(num_epochs):
        ppl, speed = train_epoch_ch8(
            net, train_iter, loss, updater, device, use_random_iter)
        if (epoch + 1) % 10 == 0:
            print(predict('time traveller'))
            animator.add(epoch + 1, [ppl])
    print(f'困惑度 {ppl:.1f}, {speed:.1f} 词元/秒 {str(device)}')
    print(predict('time traveller'))
    print(predict('traveller'))


class RNNModel(nn.Module):
    """循环神经网络模型"""

    def __init__(self, rnn_layer: nn.Module, vocab_size: int, **kwargs):
        super(RNNModel, self).__init__(**kwargs)
        self.rnn = rnn_layer
        self.vocab_size = vocab_size
        self.num_hiddens = self.rnn.hidden_size
        # 如果RNN是双向的（之后将介绍），num_directions应该是2，否则应该是1
        if not self.rnn.bidirectional:
            self.num_directions = 1
            self.linear = nn.Linear(self.num_hiddens, self.vocab_size)
        else:
            self.num_directions = 2
            self.linear = nn.Linear(self.num_hiddens * 2, self.vocab_size)

    def forward(self, inputs: torch.Tensor, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        X = F.one_hot(inputs.T.long(), self.vocab_size)
        X = X.to(torch.float32)
        Y, state = self.rnn(X, state)
        # 全连接层首先将Y的形状改为(时间步数*批量大小,隐藏单元数)
        # 它的输出形状是(时间步数*批量大小,词表大小)。
        output = self.linear(Y.reshape((-1, Y.shape[-1])))
        return output, state

    def begin_state(self, device: torch.device, batch_size: int = 1) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(self.rnn, nn.LSTM):
            # nn.GRU以张量作为隐状态
            return torch.zeros((self.num_directions * self.rnn.num_layers,
                                batch_size, self.num_hiddens),
                               device=device)
        else:
            # nn.LSTM以元组作为隐状态
            return (torch.zeros((
                self.num_directions * self.rnn.num_layers,
                batch_size, self.num_hiddens), device=device),
                torch.zeros((
                    self.num_directions * self.rnn.num_layers,
                    batch_size, self.num_hiddens), device=device))


def predict_ch8(prefix, num_preds, net, vocab, device):
    """
    基于给定前缀生成新文本

    参数:
        prefix: 文本前缀，用于提供生成的上下文
        num_preds: 要生成的新字符数量
        net: 训练好的RNN模型
        vocab: 词汇表对象
        device: 计算设备（CPU或GPU）

    返回:
        生成的完整文本（前缀 + 新生成的内容）
    """
    # 🏁 初始化：准备生成过程的起始状态
    state = net.begin_state(batch_size=1, device=device)  # 创建初始隐藏状态
    outputs = [vocab[prefix[0]]]  # 输出列表，从前缀的第一个字符开始

    # 🔧 辅助函数：将当前输出转换为模型输入格式
    def get_input(): return torch.tensor([outputs[-1]], device=device).reshape((1, 1))

    # 🔥 预热期：让模型消化理解前缀文本
    logger.debug(f"📚 预热期：处理前缀 '{prefix}'")
    for i, char in enumerate(prefix[1:], 1):  # 跳过第一个字符（已在outputs中）
        _, state = net(get_input(), state)  # 更新隐藏状态，不保存输出
        outputs.append(vocab[char])         # 添加当前字符到输出序列
        logger.debug(f"   处理字符 {i}: '{char}' (索引: {vocab[char]})")

    # 🚀 生成期：基于理解的上下文生成新内容
    logger.debug(f"✨ 生成期：创造 {num_preds} 个新字符")
    for i in range(num_preds):
        y, state = net(get_input(), state)  # 获取模型预测和更新状态

        # 📊 选择策略：使用贪心算法选择概率最高的字符
        predicted_idx = int(y.argmax(dim=1).reshape(1))
        predicted_char = vocab.idx_to_token[predicted_idx]

        outputs.append(predicted_idx)
        logger.debug(f"   生成字符 {i+1}: '{predicted_char}' (概率最高，索引: {predicted_idx})")

    # 🔗 将所有字符索引转换回文本字符串
    generated_text = ''.join([vocab.idx_to_token[i] for i in outputs])

    logger.debug(f"🎯 生成完成！总长度: {len(generated_text)}")
    return generated_text
