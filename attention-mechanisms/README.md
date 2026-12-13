# 注意力机制

阅读顺序从注意力提示和核回归建立直觉，再进入评分函数、Bahdanau 注意力、多头注意力、自注意力、位置编码和 Transformer。

## 本章内容

1. [注意力提示](attention-cues.md)
2. [注意力汇聚：Nadaraya-Watson 核回归](nadaraya-waston.md)
3. [注意力评分函数](attention-scoring-functions.md)
4. [Bahdanau 注意力](bahdanau-attention.md)
5. [多头注意力](multihead-attention.md)
6. [自注意力和位置编码](self-attention-and-positional-encoding.md)
7. [Transformer](transformer.md)

## 补充材料

- [Attention Atlas 3D 演示](../site/threejs/attention-atlas/README.md) 对照 Transformer 与 DeepSeek-V4.1-Flash，观察每个位置能读取哪些 token。
- [Attention 机制详解：从直观认知到数学原理](attention.md)
- [自注意力机制详解](self-attention.md)
- [位置编码可视化学习](positional-encoding.md)

## 配套实现

- [x/attention_mechanisms](../x/attention_mechanisms/README.md): 注意力热力图、掩蔽 softmax、注意力层和 Transformer 相关组件。
