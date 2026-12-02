# LeNet 示例

本目录提供一个独立的 LeNet 训练脚本，用于在 Fashion-MNIST 上验证卷积神经网络的训练流程。

## 内容

- [main.py](main.py): 数据加载、LeNet 定义、训练器封装和训练入口。

## 运行方式

```shell
python main.py
```

脚本默认将数据下载到 `~/DataSets`，并使用 CUDA、MPS 或 CPU 中可用的设备运行。

