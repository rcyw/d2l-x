import path from "node:path/posix";
import { renderToStaticMarkup } from "react-dom/server";
import { sourceURL } from "../config.ts";
import { md } from "../markdown/parser.ts";

export function renderCredits(markdown: string) {
  const tokens = md.parse(markdown, {});
  for (const token of tokens)
    for (const child of token.children ?? []) {
      if (child.type !== "link_open") continue;
      const href = String(child.attrGet("href"));
      if (/^(?:[a-z]+:|#|\/\/)/i.test(href)) continue;
      child.attrSet(
        "href",
        href.startsWith("licenses/")
          ? "assets/" + path.basename(href)
          : sourceURL + "/blob/main/" + href,
      );
    }
  const body = md.renderer.render(tokens, md.options, {});
  return (
    "<!doctype html>" +
    renderToStaticMarkup(
      <html lang="zh-CN">
        <head>
          <meta charSet="utf-8" />
          <meta name="viewport" content="width=device-width,initial-scale=1" />
          <title>来源与署名 · D2L-x</title>
        </head>
        <body>
          <main>
            <a href="index.html">Courses</a>
            <div dangerouslySetInnerHTML={{ __html: body }} />
            <p>
              <a href="assets/d2l-zh-Apache-2.0.txt">Apache License 2.0</a>
            </p>
          </main>
        </body>
      </html>,
    )
  );
}
