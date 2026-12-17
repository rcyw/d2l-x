import { renderToStaticMarkup } from "react-dom/server";
import path from "node:path/posix";
import { demoIndex, sourceURL } from "../config.ts";
import { relative, route } from "../content/paths.ts";
import type { Related } from "../content/demos.ts";

export interface Page {
  file: string;
  title: string;
  kind: "directory" | "lesson" | "demos" | "demo";
  source?: string;
  caption?: string;
  expand?: string;
  related?: Related[];
  body: string;
  mermaid?: boolean;
}

function Toolbar({
  page,
  courses,
  demos,
}: {
  page: Page;
  courses: string;
  demos: string;
}) {
  const source =
    page.kind === "directory"
      ? sourceURL
      : (page.source ?? `${sourceURL}/blob/main/${page.file}`);
  return (
    <nav className="blog-toolbar" aria-label="Study navigation">
      <a
        className="p9-button surface-button"
        href={courses}
        aria-current={page.kind === "directory" ? "page" : undefined}
      >
        Courses
      </a>
      <a
        className="p9-button surface-button"
        href={demos}
        aria-current={page.kind === "demos" ? "page" : undefined}
      >
        Demos
      </a>
      <div className="blog-toolbar-actions">
        {page.expand && (
          <a
            data-scene=""
            href={page.expand}
            target="_blank"
            rel="noopener"
            aria-label="Open scene in a new tab"
          >
            Expand ↗
          </a>
        )}
        <a href={source}>Source ↗</a>
      </div>
    </nav>
  );
}

interface Navigation {
  list: Page[];
  index: number;
}
function Pagination({ list, index }: Navigation) {
  const page = list[index];
  function arrow(direction: "prev" | "next", target?: Page) {
    const attrs = {
      className: "p9-button surface-button",
      "data-page-direction": direction,
      "aria-label": direction === "prev" ? "Previous" : "Next",
      title: target
        ? target.kind === "lesson"
          ? target.title
          : path.basename(target.file, ".html")
        : direction,
    };
    return target ? (
      <a {...attrs} href={relative(page.file, route(target.file))} />
    ) : (
      <button {...attrs} disabled />
    );
  }
  return (
    <nav className="blog-pagination" aria-label="Pagination">
      <span className="pagination-count">
        {page.kind === "directory"
          ? `Page ${index + 1} of ${list.length}`
          : `${index + 1} / ${list.length}`}
      </span>
      <div>
        {arrow("prev", list[index - 1])}
        {arrow("next", list[index + 1])}
      </div>
    </nav>
  );
}

export function renderPage({
  list,
  index,
  controls,
}: Navigation & { controls: string }) {
  const page = list[index];
  const { file, kind, title, related, body } = page;
  const playing = kind === "demo";
  const app = playing || kind === "demos" ? "Demos" : "Courses";
  const assets = relative(file, "assets");
  const courses = relative(file, "index.html"),
    demos = relative(file, demoIndex);
  const relatedHtml = related?.length
    ? renderToStaticMarkup(
        <section>
          <h2>配套演示</h2>
          <ul>
            {related.map((d) => (
              <li key={d.source}>
                <a href={relative(file, d.source)}>{d.title}</a>
              </li>
            ))}
          </ul>
        </section>,
      )
    : "";
  const footer =
    renderToStaticMarkup(<Pagination list={list} index={index} />) +
    (playing ? "" : controls);
  const html = renderToStaticMarkup(
    <html lang="zh-CN">
      <head>
        <meta charSet="utf-8" />
        <meta name="viewport" content="width=device-width,initial-scale=1" />
        <title>{title + " · D2L-x"}</title>
        <link rel="stylesheet" href={assets + "/desktop.css"} />
        <script src={assets + "/preferences.js"} />
      </head>
      <body
        data-app={app}
        data-window-title={playing ? "Demos · " + (page.caption ?? title) : app}
        data-courses={courses}
        data-demos={demos}
      >
        <div id="shell" />
        <main id="reader" className="blog-window">
          <Toolbar page={page} courses={courses} demos={demos} />
          {playing ? (
            <div
              className="blog-content"
              tabIndex={-1}
              dangerouslySetInnerHTML={{ __html: body }}
            />
          ) : (
            <div className="blog-content" tabIndex={-1}>
              <article
                className={
                  "blog-page " +
                  (kind === "lesson" ? "article-prose" : "directory")
                }
                dangerouslySetInnerHTML={{ __html: body + relatedHtml }}
              />
            </div>
          )}
          <footer
            className="reading-footer blog-footer"
            dangerouslySetInnerHTML={{ __html: footer }}
          />
        </main>
        <script defer src={assets + "/desktop.js"} />
        {page.mermaid && (
          <>
            <script defer src={assets + "/mermaid.min.js"} />
            <script defer src={assets + "/diagrams.js"} />
          </>
        )}
      </body>
    </html>,
  );
  return "<!doctype html>" + html;
}
