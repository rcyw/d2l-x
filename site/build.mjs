import { build as bundle } from "esbuild";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import MarkdownIt from "markdown-it";
import texmath from "markdown-it-texmath";
import katex from "katex";
import GithubSlugger from "github-slugger";
import { buildScenes, listScenes } from "./threejs/build.mjs";

const site = path.dirname(fileURLToPath(import.meta.url));
const root = path.dirname(site);
const out = path.join(site, "dist");
const sourceURL = "https://github.com/rcyw/d2l-x";
const md = new MarkdownIt({ html: false }).use(texmath, {
  engine: katex,
  delimiters: ["dollars", "brackets"],
  katexOptions: { output: "mathml", strict: "ignore" },
});
const escape = md.utils.escapeHtml;
const read = (file) => fs.readFileSync(path.join(root, file), "utf8");
const docs = new Map();
const assets = new Set();
const entry = "index.md";
const extra = "x/recurrent_neural_networks/rnn_shape_explanation.md";
const route = (file) =>
  file.replace(/(^|\/)README\.md$/, "$1index.md").replace(/\.md$/, ".html");
const relative = (file, dest) =>
  path.posix.relative(path.posix.dirname(route(file)), dest);
const link = (href, label) =>
  '<a href="' + escape(href) + '">' + escape(label) + "</a>";

function load(file) {
  const tokens = md.parse(read(file), {});
  const first = tokens.findIndex((token) => token.tag === "h1");
  if (first < 0) throw new Error("Missing title in " + file);
  const title = tokens[first + 1].children
    .map((child) => child.content)
    .join("");
  const links = tokens
    .flatMap((token) => token.children ?? [])
    .filter((token) => token.type === "link_open")
    .map((token) => token.attrGet("href"));
  docs.set(file, { file, tokens, title, links });
}

function loadDir(dir) {
  for (const item of fs.readdirSync(path.join(root, dir), {
    withFileTypes: true,
  })) {
    const file = path.posix.join(dir, item.name);
    if (item.isDirectory()) loadDir(file);
    else if (item.name.endsWith(".md") && item.name !== "AGENTS.md") load(file);
  }
}

load(entry);
// The curriculum is the first two sections of the existing reading guide.
const groups = [];
let section;
for (const token of docs.get(entry).tokens) {
  if (token.type === "heading_open") section = undefined;
  if (token.type !== "inline") continue;
  if (["阅读主线", "扩展专题"].includes(token.content)) {
    section = { title: token.content, chapters: [] };
    groups.push(section);
  } else if (section) {
    for (const child of token.children ?? []) {
      if (child.type === "link_open")
        section.chapters.push(child.attrGet("href"));
    }
  }
}

const chapters = groups.flatMap((group) => group.chapters);
for (const file of chapters) loadDir(path.dirname(file));
load(extra);
const scenes = listScenes(docs);
const chapterOf = (file) =>
  file === extra
    ? "recurrent-neural-networks/README.md"
    : file.split("/")[0] + "/README.md";
const order = new Map();
for (const chapter of chapters) {
  const seen = new Set();
  function visit(file) {
    if (seen.has(file) || !docs.has(file) || chapterOf(file) !== chapter)
      return;
    seen.add(file);
    // Only the author's directories determine the order, not links in lesson prose.
    if (path.basename(file) === "README.md") {
      for (const href of docs.get(file).links)
        visit(path.join(path.dirname(file), href.split("#")[0]));
    }
  }
  visit(chapter);
  for (const file of docs.keys()) visit(file);
  order.set(chapter, [...seen]);
}

function destination(file, href, image) {
  if (/^(?:[a-z][a-z\d+.-]*:|\/\/|#)/i.test(href)) return href;
  const [, raw, suffix] = href.match(/^([^?#]*)(.*)$/);
  const target = path.normalize(
    path.join(path.dirname(file), decodeURIComponent(raw)),
  );
  if (target === "interactive/README.md")
    return relative(file, "interactive/index.html") + suffix;
  if (target === "site/threejs/README.md")
    return relative(file, "interactive/index.html") + "#threejs";
  if (target.startsWith("site/threejs/")) {
    const scene = scenes.find(({ id }) => target === `site/threejs/${id}/README.md`);
    if (scene) return relative(file, scene.file) + suffix;
  }
  if (
    /^interactive\/[\w-]+\.html$/.test(target) &&
    fs.existsSync(path.join(root, target))
  )
    return relative(file, target) + suffix;
  if (docs.has(target)) return relative(file, route(target)) + suffix;
  const disk = path.resolve(root, target);
  if (!disk.startsWith(root + "/") || !fs.existsSync(disk))
    throw new Error(file + " → " + href);
  if (image && /\.(svg|png|jpe?g|webp|gif)$/i.test(target)) {
    assets.add(target);
    return relative(file, target) + suffix;
  }
  const kind = fs.statSync(disk).isDirectory() ? "tree" : "blob";
  return (
    sourceURL +
    "/" +
    kind +
    "/main/" +
    target.split("/").map(encodeURIComponent).join("/") +
    suffix
  );
}

function render(doc) {
  const slugger = new GithubSlugger();
  const sections = [];
  for (const [index, token] of doc.tokens.entries()) {
    if (token.type === "heading_open") {
      const text = doc.tokens[index + 1].children
        .map((child) => child.content)
        .join("");
      const id = slugger.slug(text);
      token.attrSet("id", id);
      if (token.level === 0 && ["h2", "h3"].includes(token.tag))
        sections.push({ index, id, label: text, tag: token.tag });
    }
    for (const child of token.children ?? []) {
      const attr =
        child.type === "image"
          ? "src"
          : child.type === "link_open"
            ? "href"
            : null;
      if (attr)
        child.attrSet(
          attr,
          destination(doc.file, child.attrGet(attr), attr === "src"),
        );
    }
  }
  const renderTokens = (tokens) => md.renderer.render(tokens, md.options, {});
  if (path.basename(doc.file) === "README.md") return renderTokens(doc.tokens);

  const tokens = [...doc.tokens];
  let manual;
  const candidate = sections.find((section) => section.label === "目录");
  const targets = new Set(
    sections.map((section) => "#" + encodeURIComponent(section.id)),
  );
  if (candidate && sections.length > 1) {
    const listStart = candidate.index + 3;
    const list = tokens[listStart];
    if (["ordered_list_open", "bullet_list_open"].includes(list?.type)) {
      const end = tokens.findIndex(
        (token, index) =>
          index > listStart &&
          token.level === list.level &&
          token.nesting === -1,
      );
      const entries = tokens.slice(listStart + 1, end);
      // Only replace a source index when every item links to a generated entry.
      const isIndex = entries.every((token) => {
        if (token.type !== "inline")
          return [
            "list_item",
            "paragraph",
            "ordered_list",
            "bullet_list",
          ].includes(token.type.replace(/_(open|close)$/, ""));
        const children = token.children;
        return (
          children[0]?.type === "link_open" &&
          targets.has(children[0].attrGet("href")) &&
          children.at(-1)?.type === "link_close" &&
          children.filter((child) => child.type === "link_open").length === 1
        );
      });
      if (end > listStart && isIndex) {
        manual = candidate;
        tokens.splice(
          manual.index,
          end - manual.index + 1 + Number(tokens[end + 1]?.type === "hr"),
        );
      }
    }
  }
  const outline = sections.filter((section) => section !== manual);
  if (!outline.length) return renderTokens(tokens);
  const titleEnd =
    tokens.findIndex((t) => t.type === "heading_close" && t.tag === "h1") + 1;
  const items = outline
    .map(
      ({ id, label, tag }) =>
        `<li${tag === "h3" ? ' class="outline-subheading"' : ""}>${link("#" + encodeURIComponent(id), label)}</li>`,
    )
    .join("");
  return (
    renderTokens(tokens.slice(0, titleEnd)) +
    `<div class="reading-layout has-outline"><details class="document-outline"${manual ? ' id="' + escape(manual.id) + '"' : ""} open><summary lang="en">Contents</summary><nav aria-label="Contents"><ul role="list">${items}</ul></nav></details><div class="reading-body">${renderTokens(tokens.slice(titleEnd))}</div></div>`
  );
}

const codeFence = md.renderer.rules.fence;
md.renderer.rules.fence = (tokens, i, ...rest) => {
  const { info, content } = tokens[i];
  if (info.trim() === "mermaid")
    return '<pre class="mermaid">' + escape(content) + "</pre>\n";
  if (info.trim() === "math")
    return (
      "<section>" +
      katex.renderToString(content, {
        displayMode: true,
        output: "mathml",
        strict: "ignore",
      }) +
      "</section>\n"
    );
  return codeFence(tokens, i, ...rest);
};

const directoryPages = Array.from(
  { length: Math.ceil(chapters.length / 10) },
  (_, i) => (i === 0 ? entry : `contents-${i + 1}.html`),
);
function catalog(index) {
  const visible = chapters.slice(index * 10, (index + 1) * 10);
  return (
    "<h1>学习目录</h1>" +
    groups
      .map((group) => ({
        ...group,
        chapters: group.chapters.filter((file) => visible.includes(file)),
      }))
      .filter((group) => group.chapters.length)
      .map(
        (group) =>
          "<section><h2>" +
          group.title +
          '</h2><ul class="catalog">' +
          group.chapters
            .map(
              (file) =>
                '<li><a href="' +
                route(file) +
                '"><img class="folder" src="assets/folder.svg" alt=""><strong class="post-preview-title">' +
                escape(docs.get(file).title) +
                "</strong><small>" +
                (order.get(file).length > 1
                  ? order.get(file).length - 1 + " 篇"
                  : docs
                      .get(file)
                      .links.filter((href) => href.endsWith(".ipynb")).length +
                    " notebooks") +
                "</small></a></li>",
            )
            .join("") +
          "</ul></section>",
      )
      .join("")
  );
}

const demoIndex = "interactive/index.html";
const standalone = fs
  .readdirSync(path.join(root, "interactive"))
  .filter((file) => file.endsWith(".html") && file !== "index.html")
  .sort();
const demoPages = [
  demoIndex,
  ...scenes.map((scene) => scene.file),
  ...standalone.map((name) => "interactive/" + name),
];

function sceneCatalog() {
  const cards = scenes.map(({ id, file, title, description, preview }) => {
    const image = preview
      ? `<img src="threejs/run/${id}.svg" width="144" height="82" alt="">`
      : "";
    return `<a class="card scene-card" href="${relative(demoIndex, file)}">${image}<div><h3>${escape(title)}</h3><p>${escape(description)}</p></div></a>`;
  });
  return `<section id="threejs" lang="en"><h2>Three.js</h2><div class="grid">${cards.join("")}</div></section>`;
}

const lessonDemos = new Map();
function addLessonDemo(lesson, source, title) {
  if (!lessonDemos.has(lesson)) lessonDemos.set(lesson, []);
  lessonDemos.get(lesson).push({ source, title });
}
for (const scene of scenes) {
  for (const { file, prompt, focus } of scene.lessons) {
    const query = focus ? "?focus=" + encodeURIComponent(focus) : "";
    addLessonDemo(file, scene.file + query, `${scene.title} · ${prompt}`);
  }
}

// Standalone HTML demos still use the original README for lesson links.
for (const token of md.parse(read("interactive/README.md"), {})) {
  const hrefs = (token.children ?? [])
    .filter((child) => child.type === "link_open")
    .map((child) => child.attrGet("href"));
  const demo = hrefs.find((href) => /^[\w-]+\.html$/.test(href));
  if (!demo) continue;
  for (const href of hrefs.filter((href) => href.endsWith(".md"))) {
    const lesson = path.normalize(path.join("interactive", href));
    if (!docs.has(lesson)) continue;
    const source = path.join("interactive", demo);
    const title = read(source).match(/<title>(.*?)<\/title>/is)[1];
    addLessonDemo(lesson, source, title);
  }
}

const controls = read("site/vendor/desk/reading-controls.html");
// Keep window captions compact while preserving each demo's original page title.
const demoCaptions = new Map([
  ["neural-network-visualization.html", "Neural Network"],
  ["neural-network-visualization-simple.html", "Neural Network (Simple)"],
  ["backpropagation-explanation.html", "Backpropagation"],
  ["gradient-descent.html", "Gradient Descent"],
  ["gradient-descent-explained.html", "Gradient Descent Guide"],
  ["gradient-descent-no-views.html", "Gradient Descent (No Views)"],
  ["contour-line.html", "Contour Lines"],
  ["softmax-explanation.html", "Softmax"],
  ["transformer-vs-moe.html", "Transformer vs MoE"],
  ["transformer-vs-moe-animator.html", "MoE Token Routing"],
  ["fsdp-vs-ddp-animator.html", "DDP vs FSDP"],
]);

function page(doc, demoBody) {
  const { file, title } = doc;
  const directoryIndex = directoryPages.indexOf(file);
  const home = directoryIndex >= 0;
  const app = demoBody === undefined ? "Courses" : "Demos";
  const readingList =
    app === "Courses"
      ? home
        ? directoryPages
        : order.get(chapterOf(file))
      : demoPages;
  const pos = readingList.indexOf(file);
  const button = (url, label, current) =>
    `<a class="p9-button surface-button" href="${escape(url)}"${current ? ' aria-current="page"' : ""}>${label}</a>`;
  const arrow = (direction, target) => {
    const attrs = `class="p9-button surface-button" data-page-direction="${direction}" aria-label="${direction === "prev" ? "Previous" : "Next"}" title="${escape(docs.get(target)?.title ?? (target ? path.basename(target, ".html") : direction))}"`;
    return target
      ? `<a ${attrs} href="${relative(file, route(target))}"></a>`
      : `<button ${attrs} disabled></button>`;
  };
  const playingDemo = app === "Demos" && file !== demoIndex;
  const body = demoBody ?? (home ? catalog(directoryIndex) : render(doc));
  const related = (lessonDemos.get(file) ?? []).map((demo) =>
    link(relative(file, demo.source), demo.title),
  );
  const assetsPath = relative(file, "assets");
  const courses = relative(file, "index.html"),
    demos = relative(file, demoIndex);
  const source = home ? sourceURL : doc.source ?? `${sourceURL}/blob/main/${file}`;
  const expand = doc.runner
    ? `<a data-scene href="${doc.runner}" target="_blank" rel="noopener" aria-label="Open scene in a new tab">Expand ↗</a>`
    : "";
  return `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${escape(home ? "学习目录" : title)} · D2L-x</title><link rel="stylesheet" href="${assetsPath}/desktop.css"><script src="${assetsPath}/preferences.js"></script></head>
<body data-app="${app}" data-window-title="${playingDemo ? "Demos · " + escape(demoCaptions.get(path.basename(file)) ?? title) : app}" data-courses="${courses}" data-demos="${demos}"><div id="shell"></div>
<main id="reader" class="blog-window">
<nav class="blog-toolbar" aria-label="Study navigation">${button(courses, "Courses", home)}${button(demos, "Demos", file === demoIndex)}<div class="blog-toolbar-actions">${home ? link(relative(file, "attribution.html"), "Credits") : ""}${expand}${link(source, "Source ↗")}</div></nav>
<div class="blog-content" tabindex="-1">${playingDemo ? body : `<article class="blog-page ${home || file === demoIndex ? "directory" : "article-prose"}">${body}${related.length ? `<section><h2>配套演示</h2><ul>${related.map((item) => "<li>" + item + "</li>").join("")}</ul></section>` : ""}</article>`}</div>
<footer class="reading-footer blog-footer"><nav class="blog-pagination" aria-label="Pagination"><span class="pagination-count">${home ? "Page " + (directoryIndex + 1) + " of " + directoryPages.length : pos + 1 + " / " + readingList.length}</span><div>${arrow("prev", readingList[pos - 1])}${arrow("next", readingList[pos + 1])}</div></nav>${playingDemo ? "" : controls}</footer></main>
<script defer src="${assetsPath}/desktop.js"></script>
${body.includes('<pre class="mermaid">') ? '<script defer src="' + assetsPath + '/mermaid.min.js"></script><script defer src="' + assetsPath + '/diagrams.js"></script>' : ""}</body></html>`;
}

fs.rmSync(out, { recursive: true, force: true });
fs.mkdirSync(path.join(out, "assets"), { recursive: true });
const credits = read("ATTRIBUTION.md").replace(/\]\((?!https?:)([^)]+)\)/g, (_, href) =>
  href.startsWith("licenses/") ? `](assets/${path.basename(href)})` : `](${sourceURL}/blob/main/${href})`);
fs.writeFileSync(path.join(out, "attribution.html"), `<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>来源与署名 · D2L-x</title><main><a href="index.html">Courses</a>${md.render(credits)}<p><a href="assets/d2l-zh-Apache-2.0.txt">Apache License 2.0</a></p></main></html>`);
fs.copyFileSync(path.join(root, "LICENSE"), path.join(out, "assets/project-MIT.txt"));
for (const file of fs.globSync("licenses/*.txt", { cwd: root }))
  fs.copyFileSync(path.join(root, file), path.join(out, "assets", path.basename(file)));
for (const dependency of ["react", "react-dom"]) {
  fs.copyFileSync(path.join(site, "node_modules", dependency, "LICENSE"), path.join(out, "assets", dependency + "-LICENSE.txt"));
}
for (const doc of docs.values()) {
  const dest = path.join(out, route(doc.file));
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  fs.writeFileSync(dest, page(doc));
}
for (const file of directoryPages.slice(1))
  fs.writeFileSync(path.join(out, file), page({ file, title: "学习目录" }));
fs.copyFileSync(
  path.join(site, "folder.svg"),
  path.join(out, "assets/folder.svg"),
);
const demoDir = path.join(out, "interactive");
fs.mkdirSync(path.join(demoDir, "run"), { recursive: true });
await buildScenes(scenes, demoDir, escape);
for (const scene of scenes) {
  const runner = `run/${scene.id}.html`;
  const source = `${sourceURL}/tree/main/site/threejs/${scene.id}`;
  const body = `<iframe class="demo-runner" title="${escape(scene.title)}"></iframe>`;
  fs.writeFileSync(
    path.join(out, scene.file),
    page({ ...scene, source, runner }, body),
  );
}
for (const file of ["index.html", ...standalone]) {
  const source = read("interactive/" + file);
  const title = source.match(/<title>(.*?)<\/title>/is)[1];
  let body;
  if (file === "index.html") {
    body =
      "<h1>交互演示</h1>" +
      sceneCatalog() +
      [...source.matchAll(/<section>[\s\S]*?<\/section>/g)]
        .map((m) => m[0])
        .join("");
  } else {
    // Demos keep their own styling and scripts inside the reader window.
    const runnable = source
      .replace(/href="index.html"/g, 'target="_parent" href="../index.html"')
      .replace(
        /href="\.\.\/([^"]+)\.md"/g,
        'target="_parent" href="../../$1.html"',
      );
    fs.writeFileSync(path.join(demoDir, "run", file), runnable);
    body = `<iframe class="demo-runner" title="${escape(title)}" src="run/${file}"></iframe>`;
  }
  fs.writeFileSync(
    path.join(demoDir, file),
    page({ file: "interactive/" + file, title }, body),
  );
}
for (const asset of assets) {
  fs.mkdirSync(path.dirname(path.join(out, asset)), { recursive: true });
  fs.copyFileSync(path.join(root, asset), path.join(out, asset));
}
await bundle({
  absWorkingDir: site,
  entryPoints: ["desktop.tsx"],
  bundle: true,
  jsx: "automatic",
  outfile: path.join(out, "assets/desktop.js"),
  minify: true,
  loader: { ".woff2": "file" },
  assetNames: "fonts/[name]-[hash]",
  define: { "process.env.NODE_ENV": '"production"' },
});
fs.copyFileSync(
  path.join(site, "vendor/desk/reading-preferences.js"),
  path.join(out, "assets/preferences.js"),
);
fs.copyFileSync(
  path.join(site, "diagrams.js"),
  path.join(out, "assets/diagrams.js"),
);
for (const name of [
  "LICENSE",
  "Inter-OFL.txt",
  "NotoSansSC-OFL.txt",
  "ChicagoKare-MIT.txt",
]) {
  fs.copyFileSync(
    path.join(site, "vendor/desk", name),
    path.join(out, "assets", "desk-" + name),
  );
}
for (const asset of ["dist/mermaid.min.js", "LICENSE", "THIRD_PARTY_NOTICES"])
  fs.copyFileSync(
    path.join(site, "node_modules/mermaid", asset),
    path.join(out, "assets", path.basename(asset)),
  );
console.log(
  docs.size +
    " pages, " +
    chapters.length +
    " chapters, " +
    scenes.length +
    (scenes.length === 1 ? " Three.js scene, " : " Three.js scenes, ") +
    assets.size +
    " illustrations.",
);
