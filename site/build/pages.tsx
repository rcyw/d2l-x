import fs from "node:fs";
import path from "node:path";
import { renderToStaticMarkup } from "react-dom/server";
import { demoIndex, read, sourceURL } from "../config.ts";
import type { Curriculum } from "../content/curriculum.ts";
import type { Demos } from "../content/demos.ts";
import type { createRoutes } from "../content/routes.ts";
import { route } from "../content/paths.ts";
import { render } from "../markdown/renderer.tsx";
import { renderCredits } from "../templates/Credits.tsx";
import { Catalog, DemoCatalog } from "../templates/Catalog.tsx";
import { renderPage, type Page } from "../templates/Layout.tsx";

export function writePages(
  out: string,
  course: Curriculum,
  demos: Demos,
  routes: ReturnType<typeof createRoutes>,
) {
  const controls = read("site/vendor/desk/reading-controls.html");
  function write(file: string, html: string) {
    const dest = path.join(out, route(file));
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    fs.writeFileSync(dest, html);
  }
  function writeList(list: Page[]) {
    list.forEach(({ file }, index) =>
      write(file, renderPage({ list, index, controls })),
    );
  }
  write("attribution.html", renderCredits(read("ATTRIBUTION.md")));
  writeList(
    routes.directories.map((file, index) => ({
      file,
      title: "学习目录",
      kind: "directory",
      body: renderToStaticMarkup(<Catalog course={course} index={index} />),
    })),
  );
  for (const order of course.order.values()) {
    writeList(
      order.map((file) => {
        const doc = course.docs.get(file)!;
        return {
          file,
          title: doc.title,
          kind: "lesson",
          ...render(doc, routes.destination),
          related: demos.related.get(file),
        };
      }),
    );
  }
  const pages: Page[] = [
    {
      file: demoIndex,
      title: demos.catalog.title,
      kind: "demos",
      body: renderToStaticMarkup(<DemoCatalog demos={demos} />),
    },
  ];
  for (const demo of demos.items) {
    const { file, title } = demo;
    if (demo.kind === "scene") {
      pages.push({
        file,
        title,
        kind: "demo",
        expand: `run/${demo.id}.html`,
        source: `${sourceURL}/tree/main/site/threejs/${demo.id}`,
        body: renderToStaticMarkup(
          <iframe className="demo-runner" title={title} />,
        ),
      });
    } else {
      write("interactive/" + demo.runner, demo.html);
      pages.push({
        file,
        title,
        caption: demo.caption,
        kind: "demo",
        body: renderToStaticMarkup(
          <iframe className="demo-runner" title={title} src={demo.runner} />,
        ),
      });
    }
  }
  writeList(pages);
}
