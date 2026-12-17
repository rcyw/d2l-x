import fs from "node:fs";
import path from "node:path/posix";
import {
  parse,
  serialize,
  serializeOuter,
  type DefaultTreeAdapterTypes as Tree,
} from "parse5";
import { read, root, demoIndex } from "../config.ts";
import { listScenes } from "../threejs/build.ts";
import type { Curriculum } from "./curriculum.ts";
import { route, relative, localLink } from "./paths.ts";

function elements(node: Tree.ParentNode, tag: string): Tree.Element[] {
  return node.childNodes.flatMap((child) => {
    if (!("tagName" in child)) return [];
    return child.tagName === tag ? [child] : elements(child, tag);
  });
}
function title(doc: Tree.Document, file: string) {
  const element = elements(doc, "title")[0];
  const text = element?.childNodes
    .map((n) => ("value" in n ? n.value : ""))
    .join("")
    .trim();
  if (!text) throw new Error(`${file}: missing title`);
  return text;
}
export function parseCatalog(html: string) {
  const doc = parse(html);
  const sections = elements(doc, "section");
  const cards = new Map<string, { caption?: string; lessons: string[] }>();
  for (const section of sections)
    for (const a of elements(section, "a")) {
      const attrs = Object.fromEntries(a.attrs.map((a) => [a.name, a.value]));
      if (!attrs.class?.split(/\s+/).includes("card")) continue;
      if (!/^[\w-]+\.html$/.test(attrs.href) || cards.has(attrs.href))
        throw new Error(`Invalid or duplicate demo card: ${attrs.href}`);
      const lessons =
        attrs["data-lessons"]?.trim().split(/\s+/).filter(Boolean) ?? [];
      if (new Set(lessons).size !== lessons.length)
        throw new Error(`Duplicate lesson on demo card: ${attrs.href}`);
      cards.set(attrs.href, {
        caption: attrs["data-caption"],
        lessons,
      });
    }
  return {
    title: title(doc, demoIndex),
    cards,
    sections: sections.map((s) => serializeOuter(s)).join(""),
  };
}

export function parseRunner(name: string, source: string) {
  const file = "interactive/" + name;
  const runner = "run/" + name;
  const doc = parse(source);
  for (const a of elements(doc, "a")) {
    const href = a.attrs.find((attr) => attr.name === "href");
    if (!href) continue;
    const local = localLink(file, href.value);
    if (!local) continue;
    const { target, suffix } = local;
    if (target !== demoIndex && !target.endsWith(".md")) continue;
    href.value = relative("interactive/" + runner, route(target)) + suffix;
    a.attrs = a.attrs.filter((attr) => attr.name !== "target");
    a.attrs.push({ name: "target", value: "_parent" });
  }
  return {
    file,
    title: title(doc, name),
    runner,
    html: serialize(doc),
  };
}

export interface Related {
  source: string;
  title: string;
}
export function loadDemos({ docs }: Curriculum) {
  const catalog = parseCatalog(read(demoIndex));
  const scenes = listScenes(docs);
  const names = fs
    .readdirSync(path.join(root, "interactive"))
    .filter((n) => n.endsWith(".html") && n !== "index.html")
    .sort();
  for (const name of names)
    if (!catalog.cards.has(name))
      throw new Error(`Missing catalog card: ${name}`);
  const runners = new Map<string, ReturnType<typeof parseRunner>>();
  for (const name of catalog.cards.keys()) {
    if (!names.includes(name)) throw new Error(`Unknown demo card: ${name}`);
    runners.set(name, parseRunner(name, read("interactive/" + name)));
  }
  const related = new Map<string, Related[]>();
  function add(file: string, demo: Related) {
    if (!docs.has(file))
      throw new Error(`Unknown lesson ${file} for ${demo.source}`);
    const list = related.get(file) ?? [];
    if (list.some((item) => item.source === demo.source))
      throw new Error(`Duplicate demo association: ${file} → ${demo.source}`);
    list.push(demo);
    related.set(file, list);
  }
  for (const scene of scenes)
    for (const { file, prompt, focus } of scene.lessons) {
      const query = focus ? "?focus=" + encodeURIComponent(focus) : "";
      add(file, {
        source: scene.file + query,
        title: scene.title + " · " + prompt,
      });
    }
  // Lesson links follow catalog order, while pagination keeps alphabetical order.
  for (const [name, card] of catalog.cards) {
    const runner = runners.get(name)!;
    for (const file of card.lessons)
      add(file, { source: runner.file, title: runner.title });
  }
  const items = [
    ...scenes.map((scene) => ({ ...scene, kind: "scene" as const })),
    ...names.map((name) => ({
      ...runners.get(name)!,
      kind: "standalone" as const,
      caption: catalog.cards.get(name)?.caption,
    })),
  ];
  return { items, related, catalog, scenes };
}
export type Demos = ReturnType<typeof loadDemos>;
