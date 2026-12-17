import { localLink } from "./paths.ts";
import fs from "node:fs";
import path from "node:path/posix";
import {
  courseGroups,
  entry,
  pageSize,
  read,
  root,
  supplements,
} from "../config.ts";
import { md, type Token } from "../markdown/parser.ts";

export interface Document {
  file: string;
  title: string;
  links: string[];
  source: string;
}
interface Group {
  title: string;
  chapters: string[];
}

function links(token: Token) {
  return (token.children ?? []).flatMap((child) =>
    child.type === "link_open" ? [String(child.attrGet("href"))] : [],
  );
}

export function document(file: string, source: string): Document {
  const tokens = md.parse(source, {});
  const heading = tokens.findIndex(
    (t) => t.type === "heading_open" && t.tag === "h1",
  );
  if (heading < 0) throw new Error(`${file}: missing H1`);
  const title = tokens[heading + 1].children!.map((c) => c.content).join("");
  return { file, title, links: tokens.flatMap(links), source };
}

export function groupsFrom(source: string, required = courseGroups) {
  const groups: Group[] = [];
  const seen = new Set<string>();
  let current: Group | undefined;
  const tokens = md.parse(source, {});
  for (const [i, token] of tokens.entries()) {
    if (
      token.type === "heading_open" &&
      token.level === 0 &&
      (token.tag === "h1" || token.tag === "h2")
    ) {
      current = undefined;
      const title = tokens[i + 1].content;
      if (token.tag === "h2" && required.includes(title)) {
        if (groups.some((g) => g.title === title))
          throw new Error(`${entry}: duplicate group ${title}`);
        current = { title, chapters: [] };
        groups.push(current);
      }
    } else if (current && token.type === "inline") {
      for (const file of links(token)) {
        if (!/^[\w-]+\/README\.md$/.test(file) || seen.has(file))
          throw new Error(`${entry}: invalid or duplicate chapter ${file}`);
        current.chapters.push(file);
        seen.add(file);
      }
    }
  }
  for (const name of required)
    if (!groups.find((g) => g.title === name)?.chapters.length)
      throw new Error(`${entry}: missing or empty course group ${name}`);
  return groups;
}

export function readingOrder(
  chapter: string,
  docs: ReadonlyMap<string, Document>,
) {
  const seen = new Set<string>();
  function visit(file: string) {
    const doc = docs.get(file);
    if (!doc || seen.has(file)) return;
    seen.add(file);
    // Only directory links determine order. Keep unlisted notes reachable.
    if (path.basename(file) === "README.md")
      for (const href of doc.links) {
        const local = localLink(file, href);
        if (local) visit(local.target);
      }
  }
  visit(chapter);
  for (const file of docs.keys()) visit(file);
  return [...seen];
}

export function paginate(groups: Group[], size = pageSize) {
  if (!Number.isSafeInteger(size) || size < 1)
    throw new Error("Invalid catalog page size");
  const chapters = groups.flatMap((g) => g.chapters);
  return Array.from({ length: Math.ceil(chapters.length / size) }, (_, i) => {
    const visible = new Set(chapters.slice(i * size, (i + 1) * size));
    return groups
      .map((g) => ({
        ...g,
        chapters: g.chapters.filter((f) => visible.has(f)),
      }))
      .filter((g) => g.chapters.length);
  });
}

export function loadCurriculum(groups = groupsFrom(read(entry))) {
  const docs = new Map<string, Document>();
  const order = new Map<string, string[]>();
  for (const chapter of groups.flatMap((g) => g.chapters)) {
    const dir = path.dirname(chapter);
    const files = fs
      .globSync(`${dir}/**/*.md`, { cwd: root })
      .map((f) => f.replaceAll("\\", "/"))
      .filter((f) => path.basename(f) !== "AGENTS.md")
      .sort();
    for (const [file, owner] of supplements)
      if (owner === chapter) files.push(file);
    const local = new Map<string, Document>();
    for (const file of files) {
      if (docs.has(file)) throw new Error(`Duplicate course document: ${file}`);
      const doc = document(file, read(file));
      local.set(file, doc);
      docs.set(file, doc);
    }
    if (!local.has(chapter)) throw new Error(`Missing chapter ${chapter}`);
    order.set(chapter, readingOrder(chapter, local));
  }
  for (const [file, owner] of supplements)
    if (!order.has(owner)) throw new Error(`${file}: missing chapter ${owner}`);
  return { docs, order, pages: paginate(groups) };
}
export type Curriculum = ReturnType<typeof loadCurriculum>;
