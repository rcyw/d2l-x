# d2l-gpu 上的 AReaL Smoke Runbook

本文档专门记录 **AReaL 在 `d2l-gpu`（WSL2 + RTX 4060 Ti 8GB）上的可复用执行方案**，与通用远程机器说明解耦。

如果你只需要机器基础信息（SSH、代理、WOL、适用范围），先看 `dev/remote-gpu.md`。

## 目标与边界

- 目标：在单卡 8GB 环境中，稳定复现 AReaL 官方示例的最小闭环（1 step smoke）。
- 边界：这是“可运行验证”配置，不是最佳训练配置，也不用于正式 benchmark。

## 产物位置

- 远程执行脚本（可在远程机器直接运行）：
  - `dev/areal/scripts/areal-d2l-gpu-smoke.sh`
- 本地分发执行脚本（会先 `scp` 再 `ssh` 运行）：
  - `dev/areal/scripts/areal-d2l-gpu-copy-run.sh`

## 推荐执行方式

### 方式 A：本地一键分发并执行（推荐）

在本地仓库根目录执行：

```shell
bash dev/areal/scripts/areal-d2l-gpu-copy-run.sh \
  --host d2l-gpu \
  --repo-dir $HOME/github-projects/rcyw/d2l-x
```

该命令会做三件事：

1. 把 `dev/areal/scripts/areal-d2l-gpu-smoke.sh` 临时复制到远程 `/tmp`。
2. 在远程执行全流程（环境准备 + 依赖安装 + smoke run）。
3. 执行结束后删除远程临时脚本。

### 方式 B：远程直接执行

先登录远程，再执行：

```shell
cd $HOME/github-projects/rcyw/d2l-x
bash dev/areal/scripts/areal-d2l-gpu-smoke.sh
```

## 已验证配置

脚本默认采用以下 low-memory 参数：

- `actor.path=Qwen/Qwen2.5-0.5B-Instruct`
- `actor.backend=fsdp:d1p1t1`
- `+total_train_steps=1`
- `train_dataset.batch_size=1`
- `valid_dataset.batch_size=1`
- `+train_dataset.max_length=128`
- `+valid_dataset.max_length=128`
- `actor.mb_spec.max_tokens_per_mb=128`

该配置在 `d2l-gpu` 上可完成 1 step，并以 `exit_code=0` 结束。

## 成功信号

出现以下日志可视为 smoke 成功：

- `Train step 1/... done`
- `StatsLogger INFO: Training completes!`
- 进程退出码为 `0`

## 常见问题

### 1. Worker creation timed out

常见原因是代理污染本地 RPC 链路。脚本已自动设置 `NO_PROXY/no_proxy`，如果你手动运行命令，记得包含：

```text
127.0.0.1,localhost,::1,<wsl-ip>
```

### 2. `flash_attn_func` 导入失败

需要安装 AReaL README 推荐的 prebuilt `flash-attn` wheel。脚本已包含该步骤。

### 3. 训练阶段 OOM

在 8GB 显存下默认配置很容易 OOM。建议优先降低：

1. `+train_dataset.max_length`
2. `actor.mb_spec.max_tokens_per_mb`
3. `train_dataset.batch_size`

## 可配置参数

`dev/areal/scripts/areal-d2l-gpu-smoke.sh` 支持以下常用参数：

- `--repo-dir`
- `--proxy-url`
- `--python-version`
- `--model`
- `--experiment-name`
- `--trial-name`
- `--skip-sync`

可通过 `--help` 查看完整说明。
