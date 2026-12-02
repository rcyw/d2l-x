import tarfile
import zipfile
from x.recurrent_neural_networks.recurrent_neural_networks import *
from torch.utils import data

DATA_HUB['fra-eng'] = (DATA_URL + 'fra-eng.zip',
                       '94646ad1522d915e7b0f9296181140edcf86a4f5')


def read_data_nmt():
    """载入"英语－法语"数据集"""
    data_dir = download_extract('fra-eng')
    with open(os.path.join(data_dir, 'fra.txt'), 'r',
              encoding='utf-8') as f:
        return f.read()


def download_extract(name, folder=None):
    """Download and extract a zip/tar file."""
    fname = download(name)
    base_dir = os.path.dirname(fname)
    data_dir, ext = os.path.splitext(fname)
    if ext == '.zip':
        fp = zipfile.ZipFile(fname, 'r')
    elif ext in ('.tar', '.gz'):
        fp = tarfile.open(fname, 'r')
    else:
        assert False, 'Only zip/tar files can be extracted.'
    fp.extractall(base_dir)
    return os.path.join(base_dir, folder) if folder else data_dir


def preprocess_nmt(text: str) -> str:
    """预处理"英语－法语"数据集"""
    def no_space(char: str, prev_char: str) -> bool:
        return char in set(',.!?') and prev_char != ' '

    # 使用空格替换不间断空格
    # 使用小写字母替换大写字母
    text = text.replace('\u202f', ' ').replace('\xa0', ' ').lower()
    # 在单词和标点符号之间插入空格
    out = [' ' + char if i > 0 and no_space(char, text[i - 1]) else char
           for i, char in enumerate(text)]
    return ''.join(out)


def tokenize_nmt(text: str, num_examples: int = None) -> Tuple[List[List[str]], List[List[str]]]:
    """词元化"英语－法语"数据数据集"""
    source, target = [], []
    for i, line in enumerate(text.split('\n')):
        if num_examples and i > num_examples:
            break
        parts = line.split('\t')
        if len(parts) == 2:
            source.append(parts[0].split(' '))
            target.append(parts[1].split(' '))
    return source, target


def show_list_len_pair_hist(legend, xlabel, ylabel, xlist, ylist):
    """绘制列表长度对的直方图"""
    set_figsize()
    _, _, patches = plt.hist(
        [[len(l) for l in xlist], [len(l) for l in ylist]])
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    for patch in patches[1].patches:
        patch.set_hatch('/')
    plt.legend(legend)


def truncate_pad(line: List[str], num_steps: int, padding_token: str) -> List[str]:
    """截断或填充文本序列"""
    if len(line) > num_steps:
        return line[:num_steps]  # 截断
    return line + [padding_token] * (num_steps - len(line))  # 填充


def build_array_nmt(lines: List[List[str]], vocab: Vocab, num_steps: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """将机器翻译的文本序列转换成小批量"""
    lines = [vocab[l] for l in lines]
    lines = [l + [vocab['<eos>']] for l in lines]
    array = torch.tensor([truncate_pad(
        l, num_steps, vocab['<pad>']) for l in lines])
    valid_len = (array != vocab['<pad>']).type(torch.int32).sum(1)
    return array, valid_len


def load_data_nmt(batch_size: int, num_steps: int, num_examples: int = 600) -> Tuple[data.DataLoader, Vocab, Vocab]:
    """返回翻译数据集的迭代器和词表"""
    text = preprocess_nmt(read_data_nmt())
    source, target = tokenize_nmt(text, num_examples)
    src_vocab = Vocab(source, min_freq=2,
                      reserved_tokens=['<pad>', '<bos>', '<eos>'])
    tgt_vocab = Vocab(target, min_freq=2,
                      reserved_tokens=['<pad>', '<bos>', '<eos>'])
    src_array, src_valid_len = build_array_nmt(source, src_vocab, num_steps)
    tgt_array, tgt_valid_len = build_array_nmt(target, tgt_vocab, num_steps)
    data_arrays = (src_array, src_valid_len, tgt_array, tgt_valid_len)
    data_iter = load_array(data_arrays, batch_size)
    return data_iter, src_vocab, tgt_vocab


class Encoder(nn.Module):
    """编码器-解码器架构的基本编码器接口"""

    def __init__(self, **kwargs):
        super(Encoder, self).__init__(**kwargs)

    def forward(self, X: torch.Tensor, *args) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class Decoder(nn.Module):
    """编码器-解码器架构的基本解码器接口"""

    def __init__(self, **kwargs):
        super(Decoder, self).__init__(**kwargs)

    def init_state(self, enc_outputs: torch.Tensor, *args) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, X: torch.Tensor, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class EncoderDecoder(nn.Module):
    """编码器-解码器架构的基类"""

    def __init__(self, encoder: Encoder, decoder: Decoder, **kwargs):
        super(EncoderDecoder, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, enc_X: torch.Tensor, dec_X: torch.Tensor, *args) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        参数:
            enc_X: 编码器的输入，形状为(batch_size, num_steps)
            dec_X: 解码器的输入，形状为(batch_size, num_steps)
            *args: 其他参数
        """
        enc_outputs = self.encoder(enc_X, *args)
        dec_state = self.decoder.init_state(enc_outputs, *args)
        return self.decoder(dec_X, dec_state)


class Seq2SeqEncoder(Encoder):
    """
    用于序列到序列学习的循环神经网络编码器

    功能：将可变长度的输入序列编码为固定维度的上下文表示
    类比：相当于一个"理解专家"，负责理解输入句子的含义
    """

    def __init__(self, vocab_size: int, embed_size: int, num_hiddens: int, num_layers: int,
                 dropout: float = 0, **kwargs):
        super(Seq2SeqEncoder, self).__init__(**kwargs)

        # 嵌入层：将词元索引转换为密集向量表示
        # vocab_size: 词汇表大小，embed_size: 嵌入向量维度
        self.embedding = nn.Embedding(vocab_size, embed_size)

        # GRU循环神经网络层：处理序列信息
        # embed_size: 输入特征维度，num_hiddens: 隐状态维度
        # num_layers: GRU层数，dropout: 防止过拟合的丢弃率
        self.rnn = nn.GRU(embed_size, num_hiddens, num_layers,
                          dropout=dropout)

    def forward(self, X: torch.Tensor, *args) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        编码器前向传播过程

        参数：
            X: 输入序列，形状为 (batch_size, num_steps)
               每个元素是词汇表中词元的索引

        返回：
            output: 所有时间步的隐状态，形状为 (num_steps, batch_size, num_hiddens)
            state: 最终的隐状态，形状为 (num_layers, batch_size, num_hiddens)
        """

        # 步骤1：词元嵌入转换
        # 输入X形状：(batch_size, num_steps) - 批次大小 × 序列长度
        # 嵌入后X形状：(batch_size, num_steps, embed_size) - 批次大小 × 序列长度 × 嵌入维度
        X = self.embedding(X)

        # 步骤2：调整维度顺序以适配RNN
        # PyTorch的RNN期望输入格式为 (序列长度, 批次大小, 特征维度)
        # 因此需要将第0维和第1维交换
        X = X.permute(1, 0, 2)  # 调整为 (num_steps, batch_size, embed_size)

        # 步骤3：通过GRU处理序列
        # 如果未提供初始隐状态，GRU会自动初始化为零向量
        output, state = self.rnn(X)

        # 返回值说明：
        # output: 每个时间步的隐状态输出，形状为 (num_steps, batch_size, num_hiddens)
        # state: 最后一个时间步的隐状态，形状为 (num_layers, batch_size, num_hiddens)
        #        这个state将作为解码器的初始隐状态
        return output, state


class Seq2SeqDecoder(Decoder):
    """
    用于序列到序列学习的循环神经网络解码器

    功能：基于编码器的上下文和已生成序列，逐步预测下一个词元
    类比：相当于一个"表达专家"，负责将理解转化为目标语言
    """

    def __init__(self, vocab_size: int, embed_size: int, num_hiddens: int, num_layers: int,
                 dropout: float = 0, **kwargs):
        super(Seq2SeqDecoder, self).__init__(**kwargs)

        # 嵌入层：将目标语言词元索引转换为密集向量
        self.embedding = nn.Embedding(vocab_size, embed_size)

        # GRU层：注意输入维度是 embed_size + num_hiddens
        # 因为要同时处理词元嵌入和上下文向量
        self.rnn = nn.GRU(embed_size + num_hiddens, num_hiddens, num_layers,
                          dropout=dropout)

        # 输出层：将隐状态转换为词汇表大小的分数向量
        self.dense = nn.Linear(num_hiddens, vocab_size)

    def init_state(self, enc_outputs: torch.Tensor, *args) -> torch.Tensor:
        """
        初始化解码器状态

        参数：
            enc_outputs: 编码器的输出 (output, state)
        返回：
            编码器的最终隐状态，作为解码器的初始状态
        """
        # 使用编码器的最终隐状态初始化解码器
        # 这实现了编码器 → 解码器的信息传递
        return enc_outputs[1]

    def forward(self, X: torch.Tensor, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        解码器前向传播过程

        参数：
            X: 解码器输入序列，形状为 (batch_size, num_steps)
               在训练时是目标序列右移一位的结果
            state: 解码器隐状态，形状为 (num_layers, batch_size, num_hiddens)

        返回：
            output: 每个时间步的词汇表分数，形状为 (batch_size, num_steps, vocab_size)
            state: 更新后的隐状态，形状为 (num_layers, batch_size, num_hiddens)
        """

        # 步骤1：词元嵌入并调整维度
        # 输入X: (batch_size, num_steps) → 嵌入后: (batch_size, num_steps, embed_size)
        # 调整维度: (num_steps, batch_size, embed_size) 以适配RNN
        X = self.embedding(X).permute(1, 0, 2)

        # 步骤2：准备上下文向量
        # state[-1]: 最后一层的隐状态，形状为 (batch_size, num_hiddens)
        # 需要将上下文向量复制到每个时间步
        context = state[-1].repeat(X.shape[0], 1, 1)  # (num_steps, batch_size, num_hiddens)

        # 步骤3：融合词元嵌入和上下文信息
        # 将当前词元的嵌入与上下文向量拼接
        # X: (num_steps, batch_size, embed_size)
        # context: (num_steps, batch_size, num_hiddens)
        # 拼接后: (num_steps, batch_size, embed_size + num_hiddens)
        X_and_context = torch.cat((X, context), 2)

        # 步骤4：通过GRU处理融合后的信息
        # 输入: (num_steps, batch_size, embed_size + num_hiddens)
        # 输出: output (num_steps, batch_size, num_hiddens), state (num_layers, batch_size, num_hiddens)
        output, state = self.rnn(X_and_context, state)

        # 步骤5：生成词汇表分数
        # 通过全连接层将隐状态映射到词汇表大小
        # output: (num_steps, batch_size, num_hiddens) → (num_steps, batch_size, vocab_size)
        output = self.dense(output)

        # 步骤6：调整输出维度顺序
        # 从 (num_steps, batch_size, vocab_size) 调整为 (batch_size, num_steps, vocab_size)
        # 这是因为后续损失计算期望batch_size在第一维
        output = output.permute(1, 0, 2)

        return output, state


def sequence_mask(X: torch.Tensor, valid_len: torch.Tensor, value: float = 0) -> torch.Tensor:
    """
    在序列中屏蔽不相关的项

    参数：
        X: 输入张量，形状为 (batch_size, max_len, ...)
        valid_len: 每个序列的有效长度，形状为 (batch_size,)
        value: 用于替换无效位置的值，默认为0

    返回：
        屏蔽后的张量，无效位置被替换为指定值

    类比：给考试卷子打分时，只对有答案的题目计分，空白题目不计分
    """
    maxlen = X.size(1)  # 获取序列的最大长度

    # 创建位置索引：[0, 1, 2, ..., maxlen-1]
    # [None, :] 将形状从 (maxlen,) 变为 (1, maxlen)
    position_indices = torch.arange(maxlen, dtype=torch.float32, device=X.device)[None, :]

    # 创建掩码：比较位置索引与有效长度
    # valid_len[:, None] 将形状从 (batch_size,) 变为 (batch_size, 1)
    # 广播比较：(1, maxlen) < (batch_size, 1) → (batch_size, maxlen)
    mask = position_indices < valid_len[:, None]

    # 应用掩码：将无效位置（mask为False的位置）替换为指定值
    X[~mask] = value

    return X


class MaskedSoftmaxCELoss(nn.CrossEntropyLoss):
    """
    带屏蔽的softmax交叉熵损失函数

    功能：计算序列预测的损失，自动忽略填充词元
    类比：考试评分时只对有效答案计分，空白不扣分
    """

    def forward(self, pred: torch.Tensor, label: torch.Tensor, valid_len: torch.Tensor) -> torch.Tensor:
        """
        前向传播计算损失

        参数：
            pred: 预测结果，形状为 (batch_size, num_steps, vocab_size)
            label: 真实标签，形状为 (batch_size, num_steps)
            valid_len: 有效长度，形状为 (batch_size,)

        返回：
            每个序列的平均损失，形状为 (batch_size,)
        """

        # 步骤1：创建权重掩码
        # 初始化与标签相同形状的权重张量，全部设为1.0
        weights = torch.ones_like(label, dtype=torch.float32)

        # 步骤2：应用序列屏蔽
        # 根据有效长度将无效位置的权重设为0
        weights = sequence_mask(weights, valid_len)

        # 步骤3：设置损失计算模式
        # reduction='none' 表示不对损失进行聚合，保持原始形状
        self.reduction = 'none'

        # 步骤4：计算原始交叉熵损失
        # 需要调整pred的维度顺序以符合CrossEntropyLoss的期望
        # 从 (batch_size, num_steps, vocab_size) 调整为 (batch_size, vocab_size, num_steps)
        unweighted_loss = super(MaskedSoftmaxCELoss, self).forward(
            pred.permute(0, 2, 1), label)

        # 步骤5：应用权重并计算平均损失
        # unweighted_loss形状: (batch_size, num_steps)
        # weights形状: (batch_size, num_steps)
        # 逐元素相乘后沿时间步维度求平均
        weighted_loss = (unweighted_loss * weights).mean(dim=1)

        return weighted_loss


def train_seq2seq(net: nn.Module, data_iter: data.DataLoader, lr: float, num_epochs: int, tgt_vocab: Vocab, device: torch.device) -> None:
    """
    训练序列到序列模型

    参数：
        net: Seq2Seq模型
        data_iter: 数据迭代器
        lr: 学习率
        num_epochs: 训练轮数
        tgt_vocab: 目标语言词汇表
        device: 计算设备

    类比：就像训练一个翻译官，通过大量例子让其学会翻译
    """

    def xavier_init_weights(m):
        """
        Xavier权重初始化
        目的：让初始权重既不太大也不太小，有利于梯度传播
        """
        if type(m) == nn.Linear:
            nn.init.xavier_uniform_(m.weight)
        if type(m) == nn.GRU:
            for param in m._flat_weights_names:
                if "weight" in param:
                    nn.init.xavier_uniform_(m._parameters[param])

    # 步骤1：模型初始化
    net.apply(xavier_init_weights)  # 应用权重初始化
    net.to(device)                  # 将模型移到指定设备
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)  # 优化器
    loss_fn = MaskedSoftmaxCELoss()  # 带掩码的损失函数
    net.train()                     # 设置为训练模式

    # 步骤2：训练监控设置
    animator = Animator(xlabel='epoch', ylabel='loss', xlim=[10, num_epochs])

    # 步骤3：开始训练循环
    for epoch in range(num_epochs):
        timer = Timer()
        metric = Accumulator(2)  # 累计器：[损失总和, 词元总数]

        # 遍历每个训练批次
        for batch in data_iter:
            optimizer.zero_grad()  # 清空梯度

            # 步骤3.1：准备批次数据
            X, X_valid_len, Y, Y_valid_len = [x.to(device) for x in batch]
            # X: 源序列，形状 (batch_size, num_steps)
            # X_valid_len: 源序列有效长度，形状 (batch_size,)
            # Y: 目标序列，形状 (batch_size, num_steps)
            # Y_valid_len: 目标序列有效长度，形状 (batch_size,)

            # 步骤3.2：构建强制教学的解码器输入
            # 创建开始标记张量
            bos = torch.tensor([tgt_vocab['<bos>']] * Y.shape[0],
                               device=device).reshape(-1, 1)

            # 构建解码器输入：`<bos>` + 目标序列[:-1]
            # 这实现了强制教学策略
            dec_input = torch.cat([bos, Y[:, :-1]], 1)
            # Y 的形状为(batch_size, num_steps)，Y[:, :-1] 的形状为(batch_size, num_steps-1)，表示目标序列去掉最后一个词元
            # torch.cat([bos, Y[:, :-1]], 1) 将 bos 和 Y[:, :-1] 在第2个维度上拼接，形状为(batch_size, num_steps)
            # 拼接的目的是将目标序列的开始标记'<bos>'作为解码器的第一个输入，表示强制教学的解码器输入

            # 步骤3.3：前向传播
            Y_hat, _ = net(X, dec_input, X_valid_len)
            # Y_hat: 预测输出，形状 (batch_size, num_steps, vocab_size)

            # 步骤3.4：计算损失
            l = loss_fn(Y_hat, Y, Y_valid_len)
            # l: 每个序列的损失，形状 (batch_size,)

            # 步骤3.5：反向传播
            l.sum().backward()  # 对批次总损失进行反向传播

            # 步骤3.6：梯度裁剪（防止梯度爆炸）
            grad_clipping(net, 1)  # 将梯度裁剪到[-1, 1]范围

            # 步骤3.7：参数更新
            num_tokens = Y_valid_len.sum()  # 批次中的总词元数
            optimizer.step()  # 更新模型参数

            # 步骤3.8：记录训练指标
            with torch.no_grad():
                metric.add(l.sum(), num_tokens)

        # 步骤4：定期记录训练进度
        if (epoch + 1) % 10 == 0:
            animator.add(epoch + 1, (metric[0] / metric[1],))

    # 步骤5：输出训练结果
    print(f'最终损失: {metric[0] / metric[1]:.3f}, '
          f'训练速度: {metric[1] / timer.stop():.1f} tokens/sec '
          f'设备: {str(device)}')


def predict_seq2seq(net: EncoderDecoder, src_sentence: str, src_vocab: Vocab, tgt_vocab: Vocab, num_steps: int,
                    device: torch.device, save_attention_weights: bool = False) -> Tuple[str, List[List[float]]]:
    """
    序列到序列模型的预测

    Args:
        net: 序列到序列模型
        src_sentence: 输入句子
        src_vocab: 源语言词表
        tgt_vocab: 目标语言词表
        num_steps: 预测步数
        device: 设备
        save_attention_weights: 是否保存注意力权重

    Returns:
        str: 预测的句子
        List[List[float]]: 注意力权重序列
    """
    # 在预测时将net设置为评估模式
    net.eval()
    # 将输入句子转换为词元索引，添加'<eos>'标记，并进行填充
    src_tokens = src_vocab[src_sentence.lower().split(' ')] + [
        src_vocab['<eos>']]
    # 计算源序列的有效长度，形状为(1,)
    enc_valid_len = torch.tensor([len(src_tokens)], device=device)
    # 将源序列进行填充，使其长度为 num_steps，填充的值为 src_vocab['<pad>']
    src_tokens = truncate_pad(src_tokens, num_steps, src_vocab['<pad>'])
    # 添加批量轴，添加前的形状为(num_steps,)，添加后的形状为(1, num_steps)
    enc_X = torch.unsqueeze(
        torch.tensor(src_tokens, dtype=torch.long, device=device), dim=0)
    # 使用编码器处理输入序列，不同的编码器返回的 enc_outputs 不同
    enc_outputs = net.encoder(enc_X, enc_valid_len)
    # 使用解码器的初始化方法初始化解码器，获取解码器的隐状态
    dec_state = net.decoder.init_state(enc_outputs, enc_valid_len)
    # 默认从目标语言的开始标记'<bos>'开始预测，同时添加批量轴，添加前的形状为(1,)，添加后的形状为(1, 1)
    # 解码器输入 dec_X 的形状为(1, 1) 表示（batch_size=1, num_steps=1）
    dec_X = torch.unsqueeze(torch.tensor(
        [tgt_vocab['<bos>']], dtype=torch.long, device=device), dim=0)
    output_seq, attention_weight_seq = [], []
    for _ in range(num_steps):
        # 使用解码器处理输入序列，获取预测结果和隐状态
        # Y 的形状为(1, 1, vocab_size), vocab_size 为 len(tgt_vocab)
        # Y 实际上形状为(batch_size, num_steps, vocab_size)，batch_size=1
        # 注意：这里的序列长度 num_steps=1，与训练时的序列长度不同
        # 这种形状差异对模型设计有重要影响：层规范化等组件必须能够处理可变长度的序列
        # 例如，如果层规范化 (LayerNorm) 包含序列长度维度，在推理时会产生形状不匹配错误
        Y, dec_state = net.decoder(dec_X, dec_state)
        # 我们使用具有预测最高可能性的词元，作为解码器在下一时间步的输入
        # Y 通过 Y.argmax(dim=2) 获取预测的最高可能性的词元，形状为(1, 1)
        dec_X = Y.argmax(dim=2)
        # 去掉批量轴，将 dec_X 的形状从(1, 1)变形为(1,), pred 就是预测的词元，它的概率最大
        pred = dec_X.squeeze(dim=0).type(torch.int32).item()
        # 保存注意力权重（稍后讨论）
        if save_attention_weights:
            attention_weight_seq.append(net.decoder.attention_weights)
        # 一旦序列结束词元被预测，输出序列的生成就完成了
        if pred == tgt_vocab['<eos>']:
            break
        # 将预测的词元添加到输出序列中
        output_seq.append(pred)
    # 将输出序列转换为字符串，并返回
    return ' '.join(tgt_vocab.to_tokens(output_seq)), attention_weight_seq


def bleu(pred_seq: str, label_seq: str, k: int) -> float:
    """
    计算BLEU评分

    参数：
        pred_seq: 预测序列（字符串）
        label_seq: 参考序列（字符串）
        k: 最大n-gram长度（通常为4）

    返回：
        BLEU分数（0-1之间，越高越好）

    类比：像老师给作文打分，既看用词准确性，又看语句流畅性
    """

    # 步骤1：分词预处理
    pred_tokens = pred_seq.split(' ')   # 预测序列的词元列表
    label_tokens = label_seq.split(' ')  # 参考序列的词元列表
    len_pred, len_label = len(pred_tokens), len(label_tokens)

    # 步骤2：计算长度惩罚系数（Brevity Penalty）
    # 防止模型通过生成超短句子获得虚高分数
    if len_pred >= len_label:
        brevity_penalty = 1.0  # 无惩罚
    else:
        brevity_penalty = math.exp(1 - len_label / len_pred)  # 有惩罚

    # 步骤3：计算各阶n-gram精确率
    precision_scores = []

    for n in range(1, k + 1):  # 从1-gram到k-gram
        # 步骤3.1：统计参考序列中的n-gram
        label_ngrams = collections.defaultdict(int)
        for i in range(len_label - n + 1):
            ngram = ' '.join(label_tokens[i: i + n])
            label_ngrams[ngram] += 1

        # 步骤3.2：统计预测序列中匹配的n-gram
        num_matches = 0
        total_ngrams = len_pred - n + 1  # 预测序列中n-gram总数

        if total_ngrams <= 0:  # 预测序列太短，无法形成n-gram
            precision_scores.append(0.0)
            continue

        for i in range(total_ngrams):
            ngram = ' '.join(pred_tokens[i: i + n])
            if label_ngrams[ngram] > 0:
                num_matches += 1
                label_ngrams[ngram] -= 1  # 避免重复计数

        # 步骤3.3：计算n-gram精确率
        precision = num_matches / total_ngrams
        precision_scores.append(precision)

    # 步骤4：计算加权几何平均
    # 使用权重 1/2^n，越长的n-gram权重越小但更重要
    geometric_mean = 1.0
    for n, precision in enumerate(precision_scores, 1):
        if precision == 0:  # 如果任何n-gram精确率为0，整体BLEU为0
            return 0.0
        weight = math.pow(0.5, n)  # 权重：1/2, 1/4, 1/8, 1/16...
        geometric_mean *= math.pow(precision, weight)

    # 步骤5：计算最终BLEU分数
    bleu_score = brevity_penalty * geometric_mean

    return bleu_score
