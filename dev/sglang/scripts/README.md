# SGLang 远程脚本

- `sglang-source-env-setup.sh`：为固定 release checkout 创建独立、editable、cu129 对齐的 `external/sglang/.venv`。
- `sglang-d2l-gpu-smoke.sh`：从源码 venv 检查 CUDA/版本身份、启动单卡 SGLang、发送 OpenAI 兼容请求并清理服务。
- `sglang-d2l-gpu-study.py`：对已启动的服务执行 Radix Cache 冷/热请求和并发 `1/2/4` 的小规模实验；只使用 Python 标准库。
- `sglang-d2l-gpu-memory-matrix.py`：依次启动不同 `mem_fraction_static`，采集 KV 容量、CUDA Graph 后余量、峰值显存和清理状态。
- `sglang-d2l-gpu-benchmark.py`：对已启动的服务执行多轮 cold/warm streaming benchmark，统计 TTFT、TPOT、E2E、吞吐和 P50/P95。

setup 脚本只创建被忽略的 `.venv`、package metadata 和用户 cache，不修改受 Git 跟踪的上游源码。运行和实验脚本操作服务进程，并按参数指定的位置保存日志与结果；Runbook 示例统一使用 `/tmp`。

典型顺序：

```shell
bash dev/sglang/scripts/sglang-source-env-setup.sh \
  --ref v0.5.10.post1 \
  --cuda-tag cu129 \
  --proxy-url http://127.0.0.1:7890
bash dev/sglang/scripts/sglang-d2l-gpu-smoke.sh --preflight-only
bash dev/sglang/scripts/sglang-d2l-gpu-smoke.sh --keep-server
python dev/sglang/scripts/sglang-d2l-gpu-study.py
```

`--keep-server` 会打印服务 PID 和受管 pidfile。实验结束后使用脚本校验进程身份并停止服务：

```shell
bash dev/sglang/scripts/sglang-d2l-gpu-smoke.sh --stop-server
```

pidfile 丢失时不要直接终止不确定的 PID；先定位并人工确认：

```shell
ps -eo pid=,cmd= | grep -E '[s]glang.launch_server.*--port 30000'
```

显存比例矩阵和正式 benchmark 的参数、执行顺序与实测结果见 [d2l-gpu SGLang Runbook](../d2l-gpu-smoke-runbook.md#8-实验-d静态显存比例)。示例命令通过 `--output` 将 JSON 原始结果写入 `/tmp`，不提交到仓库。
