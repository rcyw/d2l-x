# SWE User-defined 数据准出规范

本文面向 SWE RL 训练前的数据消费质检，用于说明一批 SWE user-defined script 数据在进入 RL 训练前需要额外满足的条件。

本文不是替代数据侧已有的通用准出规范。数据侧仍然需要先完成自己的数据生产、字段完整性、镜像构建、镜像可拉取性、测试脚本生成和基础质量检查；本文关注的是这些数据进入 SWE RL 链路前，训练侧还需要确认的 patch 生成、patch 应用和 `eval_script` 判分闭环。

这套规范不绑定某个特定 Agent harness，也不绑定特定 sandbox backend。只要训练或评测链路是：

```text
Agent 生成 patch -> apply patch -> 执行 eval_script -> 根据退出码或 reward 文件判分
```

就应该先完成数据侧原有准出，再按本文完成 SWE RL 消费质检。只有两边都通过的数据，才进入 RL 训练。

## 通用准出口径

SWE RL 消费质检不需要复刻某个 Agent harness 的内部兼容逻辑，只需要保证样本满足通用的 SWE patch 训练和评测约定：镜像启动后 `/testbed` 是可用 Git 工作区，`base_commit` 和初始 HEAD 一致，标准答案 patch 可以被应用，`eval_script` 可以独立完成最终判分。

推荐按下面的 patch apply 顺序做 gold patch 质检。这个顺序接近常见 SWE harness 的行为，比只跑 `git apply --check` 更贴近真实消费场景。

```bash
cd /testbed
cat > /tmp/patch.diff <<'PATCH'
<gold_patch 内容>
PATCH

git apply --verbose /tmp/patch.diff \
  || git apply --verbose --reject /tmp/patch.diff \
  || patch --batch --fuzz=5 -p1 -i /tmp/patch.diff \
  || {
    git config --global --add safe.directory /testbed || true
    git reset --hard "<base_commit>"
    git apply --verbose /tmp/patch.diff \
      || git apply --verbose --reject /tmp/patch.diff \
      || patch --batch --fuzz=5 -p1 -i /tmp/patch.diff
  }

cat > /eval.sh <<'EOF'
<eval_script 内容>
EOF

bash /eval.sh
```

准出流程里不要执行 `git clean -fd`。标准镜像应尽量让 `/testbed` 工作区没有 untracked 文件；依赖目录、构建缓存或预装资源应被 `.gitignore` 忽略，或放在仓库工作区之外。即使某些镜像存在运行时必需的 untracked 资源，也不能依赖 `git clean -fd` 清理环境才能通过，因为这可能破坏 `eval_script` 的执行环境。

## 输入字段

每条 JSONL 至少包含：

- `sample_id` 或 `instance_id`
- `image_name`
- `repo`
- `base_commit`
- `problem_statement`
- `eval_script`
- `gold_patch`

约定：

- `image_name` 指向可拉取的冻结镜像 tag。
- `base_commit` 必须是镜像内 `/testbed` 初始 `HEAD`。
- `eval_script` 是最终评分逻辑，执行成功表示 reward=1，执行失败表示 reward=0。
- `gold_patch` 是标准答案 patch，用于验证镜像和 `eval_script` 是否闭环。
- `eval_script` 需要包含 `test_patch` 或等价评测输入的处理逻辑。消费侧只负责应用模型生成的业务 patch 并执行 `eval_script`，不额外注入测试 patch。

最小 JSONL 示例：

```json
{
  "sample_id": "owner__repo__123",
  "instance_id": "owner__repo__123",
  "image_name": "ling-swe-acr-registry-vpc.ap-southeast-3.cr.aliyuncs.com/<namespace>/<image>:<frozen_tag>",
  "repo": "owner/repo",
  "base_commit": "0123456789abcdef0123456789abcdef01234567",
  "problem_statement": "问题描述文本",
  "gold_patch": "diff --git a/src/example.py b/src/example.py\n...",
  "eval_script": "#!/usr/bin/env bash\nset -euo pipefail\ncd /testbed\ncat > /tmp/test.patch <<'PATCH'\n<test_patch 内容>\nPATCH\ngit apply /tmp/test.patch\n<run tests>\n"
}
```

实际 JSONL 文件中每行是一条完整 JSON。`gold_patch` 和 `eval_script` 可以包含换行，但必须按 JSON 字符串正确转义。

## Git 元数据质检

只要训练链路需要从 Git 工作区提取模型修改，镜像内 `/testbed` 的 Git 元数据就必须完整且一致。即使 `gold_patch + eval_script` 能通过，如果 Git 元数据异常，真实训练中也可能无法导出模型生成的 patch。

在镜像内执行以下检查。`<base_commit>` 替换成 JSONL 中该样本的 `base_commit`。这组检查确认 Git 工作区可用、HEAD 和 `base_commit` 一致、tracked 文件干净、Git object 不缺失。

```bash
cd /testbed
git config --global --add safe.directory /testbed || true

git rev-parse --is-inside-work-tree
git rev-parse --verify HEAD
test "$(git rev-parse HEAD)" = "<base_commit>"

test -f .git/index
git cat-file -e "<base_commit>^{commit}"

git diff --quiet "<base_commit>" --
test -z "$(git status --short --untracked-files=no)"
test -z "$(git ls-files --others --exclude-standard)"

git ls-files -s | awk '$1 != 160000 {print $2}' | sort -u \
  | git cat-file --batch-check='%(objecttype)' \
  | awk '$1 != "blob" { exit 1 }'
```

各命令含义：

- `git rev-parse --is-inside-work-tree`：确认 `/testbed` 是 Git 工作区。
- `git rev-parse --verify HEAD`：确认 HEAD 可解析。
- `test "$(git rev-parse HEAD)" = "<base_commit>"`：确认初始 HEAD 和数据中的 `base_commit` 一致。
- `test -f .git/index`：确认 index 存在。
- `git cat-file -e "<base_commit>^{commit}"`：确认 commit 对象存在。
- `git diff --quiet "<base_commit>" --`：确认 tracked 内容相对 `base_commit` 没有初始脏改动。
- `git status --short --untracked-files=no`：检查 tracked 文件状态。
- `git ls-files --others --exclude-standard`：检查是否存在未被 `.gitignore` 忽略的 untracked 文件。
- `git ls-files ... git cat-file --batch-check`：确认 tracked 文件引用的 blob 对象完整。

准出要求：

- 上述命令全部成功。
- `/testbed` 的 tracked 文件必须干净。
- 标准准出建议不存在未被 `.gitignore` 忽略的 untracked 文件；如果历史镜像确实存在这类文件，最低训练准入可先作为 warn，但它们不能影响 patch apply 和 eval。
- `git remote` 是否为空不是提取 patch 的硬要求；如果数据侧希望镜像更干净，可以额外检查：

```bash
test -z "$(git remote)"
```

## empty patch + eval_script

empty patch 用于验证评测脚本不会误放水。该检查不应用任何业务 patch，直接在新容器或 sandbox 的 `/testbed` 里执行 `eval_script`。

示例：

```bash
cd /testbed

cat > /eval.sh <<'EOF'
<eval_script 内容>
EOF

bash /eval.sh
echo "exit_code=$?"
```

准出要求：

- empty patch 不应得到 reward=1。
- 如果 `eval_script` 通过退出码判分，预期退出码应为非 0。
- 如果 `eval_script` 写 `reward.txt`，预期 reward 应为 `0`。

如果 empty patch 能通过，通常说明：

- 测试没有覆盖问题；
- 镜像初始状态已经包含答案；
- `eval_script` 判分逻辑过宽；
- `eval_script` 没有正确返回失败退出码或 reward。

这类样本不能进入 RL 训练。

## gold_patch + eval_script

gold patch 用于验证标准答案 patch、镜像环境和 `eval_script` 能闭环。建议先按通用 apply 顺序尝试应用 `gold_patch`，只有 apply 失败时才 fallback 到 `git reset --hard <base_commit>` 后重试，不执行 `git clean`。

示例：

```bash
cd /testbed

cat > /tmp/patch.diff <<'PATCH'
<gold_patch 内容>
PATCH

git apply --verbose /tmp/patch.diff \
  || git apply --verbose --reject /tmp/patch.diff \
  || patch --batch --fuzz=5 -p1 -i /tmp/patch.diff \
  || {
    git config --global --add safe.directory /testbed || true
    git reset --hard "<base_commit>"
    git apply --verbose /tmp/patch.diff \
      || git apply --verbose --reject /tmp/patch.diff \
      || patch --batch --fuzz=5 -p1 -i /tmp/patch.diff
  }

cat > /eval.sh <<'EOF'
<eval_script 内容>
EOF

bash /eval.sh
echo "exit_code=$?"
```

准出要求：

- `gold_patch` 能通过上述通用 apply 流程应用成功。
- `eval_script` 得到 reward=1。
- 如果 `eval_script` 通过退出码判分，预期退出码为 0。
- 如果 `eval_script` 写 `reward.txt`，预期 reward 为 `1`。

如果 gold patch 失败，优先检查：

- `gold_patch` 是否和镜像内 `base_commit` 匹配；
- `eval_script` 的工作目录是否固定为 `/testbed`；
- `eval_script` 是否依赖不存在的文件、命令或环境变量；
- 测试依赖是否已经在镜像中准备好；
- patch 是否污染了 untracked 文件或构建产物。

## eval_script 约定

推荐 `eval_script` 具备以下行为：

- 从 `/testbed` 执行。
- 不依赖外部网络，除非数据集明确声明。
- 所有测试依赖应在镜像构建阶段准备好。
- 包含 `test_patch` 或等价评测输入的处理逻辑，例如在脚本中写入测试 patch、应用测试 patch，或调用镜像内已经准备好的评测输入。
- 用退出码表达最终结果：成功返回 0，失败返回非 0。
- 如果写 `reward.txt` 或 `verification_report.json`，内容必须和退出码一致。
- 不要在脚本末尾无条件 `exit 0`。

如果评测需要额外的 `test_patch`，推荐把它直接内嵌到 `eval_script` 中，或确保镜像内存在固定路径的评测输入。不要假设消费侧会在评测阶段额外提供 `/tmp/env-build-input/test.patch` 这类文件；这类输入应该由数据侧在 `eval_script` 或镜像中自洽准备。

推荐脚本末尾形态：

```bash
set +e
<run tests>
TEST_STATUS=$?
set -e

if [ "$TEST_STATUS" = "0" ]; then
  echo 1 > /logs/verifier/reward.txt
  exit 0
else
  echo 0 > /logs/verifier/reward.txt
  exit "$TEST_STATUS"
fi
```

## 准出交付物

面向 SWE RL 训练交付数据时，建议同步以下材料：

- 最终 JSONL。
- OCI 冻结镜像列表。
- Nydus 冻结镜像列表。
- 原始镜像到冻结镜像的映射表。
- JSONL 字段检查报告。
- empty patch 质检报告。
- gold patch 质检报告。
- Git 元数据质检报告。
- 剔除样本列表和剔除原因。

训练侧会基于同一批数据再做消费侧兜底质检；通过后再注册 dataset 并进入 SWE RL 训练。
