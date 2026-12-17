# 课程站开发

在仓库根目录运行 `pnpm install --frozen-lockfile` 和 `pnpm dev`，打开[本地站点](http://127.0.0.1:4321/)。修改课程、配图、演示、模板或构建代码后，等待终端显示 `Built`，再刷新浏览器。开发服务器会合并连续的文件变更并串行执行完整构建。构建失败时可继续查看上一次成功的版本。修改监听器本身或依赖后需重启开发服务器。

## 添加内容

- 在[课程索引](../index.md)的课程分组下添加指向章目录 `README.md` 的链接。分组名、分页大小和跨目录补充笔记在[配置](config.ts)里维护。修改课程分组名时同步修改配置。
- 在章目录的 README 中按阅读顺序链接笔记和子目录 README。构建器依次展开这些链接，最后按路径追加未列出的 Markdown。正文引用不会改变顺序。
- 在 [interactive](../interactive/README.md) 下添加独立 HTML 演示时，在[演示目录](../interactive/index.html)的 section 中放一张带有 `class="card"` 的链接卡片。用 `href` 指定文件名，可用 `data-caption` 指定短窗口标题，用 `data-lessons` 指定空格分隔的仓库相对 Markdown 路径。演示本身的 title 用于配套演示链接。
- Three.js 场景按[场景开发说明](threejs/README.md)维护自己的元数据和浏览器入口。

## TypeScript 代码规范

在仓库根目录运行以下命令。[ESLint](eslint.config.mjs) 检查 TypeScript、类型导入、未处理的 Promise 和 React Hooks，[Prettier](.prettierrc.json) 统一缩进、引号和换行。检查范围包括站点自有的 `.ts`、`.tsx` 源码和测试，跳过第三方 `vendor/`、`dist/` 和临时构建目录。格式化命令还会处理 ESLint 配置。

| 命令 | 用途 |
| --- | --- |
| `pnpm lint` | 检查代码规则 |
| `pnpm lint:fix` | 修复 ESLint 可自动修复的问题 |
| `pnpm format` | 统一格式并写回文件 |
| `pnpm format:check` | 仅检查格式 |

## 构建与验证

[构建入口](build.ts)先读取[课程](content/curriculum.ts)和[演示](content/demos.ts)，检查[输出路径](content/routes.ts)是否冲突，再把 [Markdown](markdown/renderer.tsx) 和 [React 静态模板](templates/Layout.tsx) 渲染为 HTML。[资源构建](build/assets.ts)单独打包浏览器端桌面和依赖。[发布步骤](build/publish.ts)会先检查临时目录中的内部链接、图片和锚点，通过后再替换 `site/dist/`。开发预览和单次构建使用相同的检查。

在仓库根目录运行 `pnpm check` 完成代码规则、格式和类型检查、构建回归测试、站点生成和链接检查。单独运行测试可用 `pnpm --filter @d2l-x/site test`。用 `pnpm build` 生成一次静态站点，`pnpm preview` 只提供已有产物的预览。
