import { renderToStaticMarkup } from "react-dom/server";
import path from "node:path/posix";
import GithubSlugger from "github-slugger";
import { md, type Token } from "./parser.ts";
import type { Document } from "../content/curriculum.ts";
import type { Destination } from "../content/routes.ts";

interface Section {
  index: number;
  id: string;
  label: string;
  tag: string;
}

export function render(doc: Document, destination: Destination) {
  // Heading IDs and rewritten links belong only to this rendering.
  const tokens = md.parse(doc.source, {});
  const mermaid = tokens.some(
    (token) => token.type === "fence" && token.info.trim() === "mermaid",
  );
  const body = renderTokensWithOutline(doc.file, tokens, destination);
  return { body, mermaid };
}

function renderTokensWithOutline(
  file: string,
  tokens: Token[],
  destination: Destination,
) {
  const slugger = new GithubSlugger();
  const sections: Section[] = [];
  for (const [index, token] of tokens.entries()) {
    if (token.type === "heading_open") {
      const text = tokens[index + 1]
        .children!.map((child) => child.content)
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
          destination(file, String(child.attrGet(attr)), attr === "src"),
        );
    }
  }
  const renderTokens = (tokens: Token[]) =>
    md.renderer.render(tokens, md.options, {});
  if (path.basename(file) === "README.md") return renderTokens(tokens);

  const manual = removeRedundantIndex(tokens, sections);
  const outline = sections.filter((section) => section !== manual);
  if (!outline.length) return renderTokens(tokens);
  const titleEnd =
    tokens.findIndex((t) => t.type === "heading_close" && t.tag === "h1") + 1;
  const body = renderTokens(tokens.slice(titleEnd));
  return (
    renderTokens(tokens.slice(0, titleEnd)) +
    renderToStaticMarkup(
      <div className="reading-layout has-outline">
        <details className="document-outline" id={manual?.id} open>
          <summary lang="en">Contents</summary>
          <nav aria-label="Contents">
            <ul role="list">
              {outline.map(({ id, label, tag }) => (
                <li
                  key={id}
                  className={tag === "h3" ? "outline-subheading" : undefined}
                >
                  <a href={"#" + encodeURIComponent(id)}>{label}</a>
                </li>
              ))}
            </ul>
          </nav>
        </details>
        <div
          className="reading-body"
          dangerouslySetInnerHTML={{ __html: body }}
        />
      </div>,
    )
  );
}

function removeRedundantIndex(tokens: Token[], sections: Section[]) {
  const candidate = sections.find((section) => section.label === "目录");
  if (!candidate || sections.length < 2) return;
  const targets = new Set(
    sections
      .filter((section) => section !== candidate)
      .map((section) => "#" + encodeURIComponent(section.id)),
  );
  const listStart = candidate.index + 3;
  const list = tokens[listStart];
  if (!["ordered_list_open", "bullet_list_open"].includes(list?.type)) return;
  const end = tokens.findIndex(
    (token, index) =>
      index > listStart && token.level === list.level && token.nesting === -1,
  );
  const entries = tokens.slice(listStart + 1, end);
  // Only replace a source index when every item links to a generated entry.
  const isIndex = entries.every((token) => {
    if (token.type !== "inline")
      return ["list_item", "paragraph", "ordered_list", "bullet_list"].includes(
        token.type.replace(/_(open|close)$/, ""),
      );
    const children = token.children!;
    return (
      children[0]?.type === "link_open" &&
      targets.has(String(children[0].attrGet("href"))) &&
      children.at(-1)?.type === "link_close" &&
      children.filter((child) => child.type === "link_open").length === 1
    );
  });
  if (end <= listStart || !isIndex) return;
  tokens.splice(
    candidate.index,
    end - candidate.index + 1 + Number(tokens[end + 1]?.type === "hr"),
  );
  return candidate;
}
