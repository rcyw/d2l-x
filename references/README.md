# References

本目录记录外部源码、论文、文档和版本信息，便于复现学习上下文。

## 内容

- [sources.yaml](sources.yaml): 本地 `external/` 中外部源码仓库的 remote、branch 和用途。

## 使用

- 使用 `make sources-sync` 按 `sources.yaml` 自动 clone/pull 外部源码仓库。
- 使用 `make sources-status` 查看 `external/` 中仓库状态（分支、提交、工作区是否干净）。
