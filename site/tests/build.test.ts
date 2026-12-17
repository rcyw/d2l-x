import assert from "node:assert/strict";
import test from "node:test";
import {
  document,
  groupsFrom,
  readingOrder,
  paginate,
  loadCurriculum,
} from "../content/curriculum.ts";
import { parseCatalog, parseRunner, loadDemos } from "../content/demos.ts";
import { createRoutes } from "../content/routes.ts";
import { route } from "../content/paths.ts";
import { render } from "../markdown/renderer.tsx";
import { renderPage, type Page } from "../templates/Layout.tsx";

await test("missing, empty and duplicate curriculum entries fail loudly", () => {
  const group = "## Main\n\n- [A](a/README.md)";
  assert.throws(() => groupsFrom(group, ["Other"]), /missing or empty/);
  assert.throws(() => groupsFrom("## Main", ["Main"]), /missing or empty/);
  assert.throws(
    () => groupsFrom(group + "\n- [Again](a/README.md)", ["Main"]),
    /duplicate chapter/,
  );
  assert.throws(() => document("empty.md", "text"), /missing H1/);
});

await test("pagination preserves group boundaries and chapter order", () => {
  const groups = [
    { title: "A", chapters: ["1", "2", "3"] },
    { title: "B", chapters: ["4"] },
  ];
  assert.deepEqual(paginate(groups, 2), [
    [{ title: "A", chapters: ["1", "2"] }],
    [{ title: "A", chapters: ["3"] }, groups[1]],
  ]);
});

await test("reading order follows nested indexes, ignores prose links and breaks cycles", () => {
  const docs = new Map<string, ReturnType<typeof document>>();
  for (const [file, links] of [
    ["a/README.md", "[sub](sub/README.md) [two](2.md#more)"],
    ["a/3.md", ""],
    ["a/2.md", ""],
    ["a/sub/README.md", "[up](../README.md) [one](1.md)"],
    ["a/sub/1.md", "[three](../3.md)"],
  ])
    docs.set(file, document(file, "# Title\n\n" + links));
  assert.deepEqual(readingOrder("a/README.md", docs), [
    "a/README.md",
    "a/sub/README.md",
    "a/sub/1.md",
    "a/2.md",
    "a/3.md",
  ]);
});

await test("rendering is repeatable and preserves repeated headings and manual anchors", () => {
  const doc = document(
    "note.md",
    "# Note\n\n## 目录\n\n- [Step](#step)\n\n## Step\n\n[Next](next.md)\n\n## Step",
  );
  const renderNote = () =>
    render(doc, (_, href) =>
      href.startsWith("#") ? href : "prefix/" + route(href),
    );
  const { body: html } = renderNote();
  assert.equal(renderNote().body, html);
  assert.match(html, /details class="document-outline" id="目录"/);
  assert.match(html, /href="#step-1"/);
  assert.match(html, /href="prefix\/next.html"/);
  assert.doesNotMatch(html, /<h2 id="目录"/);
});

await test("ordinary lists under 目录 are not discarded", () => {
  const { body: html } = render(
    document("note.md", "# Note\n\n## 目录\n\n- keep me\n\n## End"),
    (_, href) => href,
  );
  assert.match(html, /keep me/);
  assert.match(html, /<h2 id="目录"/);
});

await test("HTML demos accept attributed sections and rewrite only real anchors", () => {
  const { cards } = parseCatalog(
    `<title>Demos</title><section class="group"><a href='a.html' data-lessons="a.md b.md" class="card"></a></section>`,
  );
  assert.deepEqual(cards.get("a.html")?.lessons, ["a.md", "b.md"]);
  const { html, title } = parseRunner(
    "a.html",
    `<title>A &amp; B</title><a href='../foo/README.md?q=x#top'>go</a><script>const text='href="index.html"'</script>`,
  );
  assert.equal(title, "A & B");
  assert.match(
    html,
    /href="..\/..\/foo\/index.html\?q=x#top" target="_parent"/,
  );
  assert.match(html, /const text='href="index.html"'/);
});

await test("static layout keeps navigation, escaped titles and the toolbar contract", () => {
  const list: Page[] = ["a", "b"].map((file) => ({
    file: "chapter/" + file + ".md",
    title: "A & B",
    kind: "lesson",
    body: "<p>hello</p>",
  }));
  const html = renderPage({ list, index: 0, controls: "" });
  assert.match(html, /A &amp; B/);
  assert.match(html, /data-page-direction="prev"[^>]*disabled/);
  assert.match(html, /data-page-direction="next"[^>]*href="b.html"/);
  assert.match(html, /data-courses="..\/index.html"/);
  assert.doesNotMatch(html, /Credits/);
});

const course = loadCurriculum();
const demos = loadDemos(course);
await test("every published document belongs to exactly one reading list and every chapter appears once", () => {
  const files = [...course.order.values()].flat();
  assert.deepEqual(files.sort(), [...course.docs.keys()].sort());
  assert.deepEqual(
    course.pages.flat(2).flatMap((g) => g.chapters),
    [...course.order.keys()],
  );
  assert.ok(
    course.order
      .get("recurrent-neural-networks/README.md")
      ?.includes("x/recurrent_neural_networks/rnn_shape_explanation.md"),
  );
});

await test("project routes preserve nested paths, query strings and both demo formats", () => {
  const { destination } = createRoutes(course, demos);
  const lesson = "attention-mechanisms/transformer.md";
  assert.equal(
    destination(
      lesson,
      "../site/threejs/attention-atlas/README.md?focus=t-masked",
      false,
    ),
    "../interactive/threejs/attention-atlas.html?focus=t-masked",
  );
  assert.equal(destination(lesson, "README.md#top", false), "index.html#top");
  assert.ok(
    demos.related
      .get(lesson)
      ?.some((d) => d.source.endsWith("?focus=t-masked")),
  );
  assert.ok(
    demos.related
      .get("optimization/gradient-descent.md")
      ?.some((d) => d.source === "interactive/gradient-descent.html"),
  );
  assert.throws(
    () => destination(lesson, "missing-file.md", false),
    /missing-file/,
  );
});

await test("two source files cannot overwrite one output", () => {
  const docs = new Map(course.docs);
  docs.set(
    "attention-mechanisms/index.md",
    document("attention-mechanisms/index.md", "# Duplicate"),
  );
  assert.throws(
    () => createRoutes({ ...course, docs }, demos),
    /Duplicate output route/,
  );
});

await test("subheadings keep the active curriculum group until the next H2", () => {
  const source =
    "## Main\n\n- [A](a/README.md)\n\n### More\n\n- [B](b/README.md)\n\n## Resources\n\n- [C](c/README.md)";
  assert.deepEqual(groupsFrom(source, ["Main"]), [
    { title: "Main", chapters: ["a/README.md", "b/README.md"] },
  ]);
  assert.throws(() => paginate([], 0), /page size/);
});

await test("local routes preserve current-page queries and default demo anchors", () => {
  const { destination } = createRoutes(course, demos);
  const file = "attention-mechanisms/transformer.md";
  assert.equal(destination(file, "?focus=x#topic", false), "?focus=x#topic");
  assert.equal(
    destination(file, "../site/threejs/README.md?mode=list", false),
    "../interactive/index.html?mode=list#threejs",
  );
  assert.throws(
    () => destination(file, "../%invalid", false),
    /transformer.md.*%invalid/,
  );
  assert.throws(
    () => destination(file, "../../outside", false),
    /Invalid repository path/,
  );
});

await test("Mermaid dependencies follow real Markdown fences", () => {
  const renderNote = (text: string) =>
    render(document("test.md", "# Title\n\n" + text), (_, href) => href);
  assert.equal(renderNote("~~~mermaid\ngraph LR\n~~~").mermaid, true);
  assert.equal(
    renderNote('~~~html\n<pre class="mermaid">\n~~~').mermaid,
    false,
  );
});

await test("duplicate demo associations are rejected", () => {
  assert.throws(
    () =>
      parseCatalog(
        '<title>Demo</title><section><a class="card" href="a.html" data-lessons="a.md a.md"></a></section>',
      ),
    /Duplicate lesson/,
  );
});
