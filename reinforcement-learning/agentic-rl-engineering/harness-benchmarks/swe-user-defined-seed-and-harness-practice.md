# SWE User-defined 种子与 Harness 最佳实践

本文面向两类场景：一是准备 SWE user-defined RL 种子数据和镜像，二是实现新的 SWE 类 agent harness。它沉淀的是通用消费约定，不绑定某个具体 Agent、sandbox backend 或部署平台。

配套的数据准出规范见 [SWE User-defined 数据准出规范](swe-user-defined-data-qualification-standard.md)。那份文档用于面向数据侧说明进入 SWE RL 前需要做哪些消费质检；本文更偏工程实现视角，说明一个可被训练链路稳定消费的种子镜像和 harness 应该遵循什么约定。

## 总体流程

推荐把 SWE user-defined 任务抽象成下面的稳定流程：

```text
加载样本 JSONL
-> 启动样本镜像
-> Agent 在 /testbed 修改代码
-> 从 Git 工作区导出模型 patch
-> 在干净评测环境应用 patch
-> 执行 eval_script
-> 按退出码或 reward 文件返回 reward
```

这套流程的核心是假设 `/testbed` 是目标仓库工作区，并且所有 patch、Git 和 eval 行为都围绕 `/testbed` 发生。

## 种子数据字段

每条 JSONL 至少建议包含：

- `sample_id` 或 `instance_id`
- `image_name`
- `repo`
- `base_commit`
- `problem_statement`
- `eval_script`
- `gold_patch`

其中 `gold_patch` 用于准出质检，真实训练时消费侧应用的是模型生成 patch。`eval_script` 必须表达最终判分逻辑，成功返回 reward=1，失败返回 reward=0。

## 镜像工作区约定

| 项目 | 要求 |
| --- | --- |
| `/testbed` 工作目录 | 镜像内必须存在 `/testbed`，且 `/testbed` 是目标仓库工作区。 |
| 初始代码状态 | `/testbed` 内必须是未应用业务 patch 的原始仓库代码。 |
| Git 工作区可用 | `git rev-parse --is-inside-work-tree` 必须成功。 |
| `base_commit` 一致 | 镜像内初始 `HEAD` 必须等于 JSONL 中的 `base_commit`。 |
| Git commit 对象完整 | `git cat-file -e "<base_commit>^{commit}"` 必须成功。 |
| Git index 存在 | `.git/index` 必须存在且可用。 |
| tracked 文件干净 | tracked 文件相对 `base_commit` 不能有初始脏改动。 |
| tracked blob 完整 | tracked 文件引用的 blob 对象必须完整，不能缺 Git object。 |
| Git diff 能力 | 训练侧需要能基于 Git 工作区提取模型修改，因此 `git add`、`git commit`、`git diff` 等 index 行为必须可用。 |
| Git remote 信息 | 标准镜像准出建议不残留 remote 信息；最低训练准入可先作为 warn，但不建议长期依赖。 |
| future commit 清理 | 镜像需要保留到 `base_commit` 为止的必要历史信息，但不能把工作区停在 `base_commit` 之后的未来提交。 |
| untracked 文件 | 标准镜像应尽量不存在未被 `.gitignore` 忽略的 untracked 文件；依赖目录、构建缓存、预装资源应被 `.gitignore` 忽略，或放在仓库工作区之外。 |
| 禁止依赖 `git clean -fd` | 准出流程不应靠 `git clean -fd` 清理环境才能通过。 |

推荐的 Git 元数据检查：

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

如果希望按更严格的标准镜像准出，可以额外检查：

```bash
test -z "$(git remote)"
test -z "$(git rev-list --max-count=1 "<base_commit>..HEAD")"
```

`git remote` 是否为空不直接影响 patch 提取，但 remote refs 和额外分支信息容易带来镜像不可复现或误用问题，因此建议在标准准出中收敛。

## Patch 提取最佳实践

不要用裸 `git diff` 作为模型 patch 提取方式。裸 `git diff` 只看 tracked 文件的工作区差异，容易漏掉模型新建文件。推荐流程是先把模型修改纳入 index，再提交成临时 commit，最后比较 `base_commit` 和 `HEAD`：

```bash
cd /testbed
git add -A
git config --global user.email "<email>"
git config --global user.name "<name>"
git commit --no-verify -m "<commit message>"
git --no-pager diff --no-color "<base_commit>" HEAD > /tmp/model.patch
```

这个流程可以覆盖新增文件、删除文件、重命名文件和普通修改。模型新建的文件只要进入 `git add -A`，就会出现在最终 patch 里。

标准镜像应避免出现未被 `.gitignore` 忽略的 untracked 文件。对于历史镜像或第三方镜像，如果确实存在这类文件，harness 可以自行做兜底处理，避免把未被模型修改过的环境文件误收进 patch。但这只是消费侧兼容增强，不是标准数据必须依赖的流程；数据侧仍应优先在镜像构建阶段把依赖、缓存和预装资源放到正确位置或加入 `.gitignore`。

## Patch 应用最佳实践

评测阶段建议按常见 SWE harness 顺序应用 patch：

```bash
cd /testbed
cat > /tmp/patch.diff <<'PATCH'
<model patch 或 gold_patch 内容>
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
```

不要把 `git clean -fd` 放进默认流程。即使标准镜像应尽量没有未忽略的 untracked 文件，现实中仍可能存在运行时必需的未跟踪资源；强行清理可能改变评测环境。只有明确知道某个数据集的环境不依赖 untracked 文件时，才可以在专用链路中额外清理。

## eval_script 约定

`eval_script` 应该自洽完成最终判分：

- 从 `/testbed` 执行。
- 不依赖外部互联网访问，除非数据集明确声明并被训练链路允许。
- 不依赖镜像外的本地文件路径。
- 所有测试依赖应在镜像构建阶段准备好，eval 阶段不应临时联网安装依赖。
- 如果评测需要 `test_patch` 或等价输入，应内嵌在 `eval_script` 中，或固定存在于镜像内。
- 成功返回 0，失败返回非 0。
- 如果写 `reward.txt` 或 `verification_report.json`，内容必须和退出码语义一致。
- 末尾不能无条件 `exit 0`。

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

## Empty Patch 和 Gold Patch

每批数据进入训练前，建议至少做两类质检：

| 检查 | 期望 |
| --- | --- |
| empty patch | 不应用业务 patch，直接执行 `eval_script`，必须得到 reward=0。 |
| gold patch | 应用 `gold_patch` 后执行 `eval_script`，必须得到 reward=1。 |

empty patch 通过通常说明测试覆盖不足、镜像初始状态已包含答案，或 `eval_script` 判分过宽。gold patch 失败通常说明 `gold_patch` 和 `base_commit` 不匹配、测试依赖缺失、`eval_script` 工作目录或测试输入处理有问题。

## Harness 实现建议

新的 SWE 类 harness 建议遵循以下原则：

- 把 `/testbed` 作为唯一代码工作区，避免在多个路径之间复制仓库后产生状态不一致。
- patch 提取使用 `git add -A -> git commit -> git diff <base_commit> HEAD`，不要使用裸 `git diff`。
- patch 应用使用 `git apply -> git apply --reject -> patch --fuzz -> reset 后重试` 的顺序。
- 默认不执行 `git clean -fd`。
- eval 只依赖样本镜像和 JSONL 中的字段，不依赖消费侧额外注入测试文件。
- runtime infra error、patch apply error、eval script failed 和模型未产出 patch 应该分桶记录，不要都混成 reward=0。
- 对于训练消费，empty patch / gold patch / Git 元数据质检应作为正式任务前的兜底检查。

## 准入结论

一条 user-defined 种子满足以下条件后，可以认为具备进入 SWE RL 训练的基础消费条件：

- 数据侧已有准出通过。
- 本文中的 Git 元数据检查通过。
- empty patch 得到 reward=0。
- gold patch 得到 reward=1。
- 镜像 tag 冻结且可拉取。
- `eval_script` 自洽，不依赖消费侧额外文件注入。
- 训练侧在真实运行环境中完成兜底质检。

如果这些条件都满足，后续即使换 agent harness 或 sandbox backend，也具备比较清晰的消费边界。
