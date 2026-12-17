import path from "node:path/posix";
import fs from "node:fs";
import { root, sourceURL, demoIndex, entry } from "../config.ts";
import type { Curriculum } from "./curriculum.ts";
import type { Demos } from "./demos.ts";

import { relative, route, localLink } from "./paths.ts";
export type Destination = (
  file: string,
  href: string,
  image: boolean,
) => string;

export function createRoutes(course: Curriculum, demos: Demos) {
  const paths = new Map<string, string>();
  const outputs = new Set<string>(["attribution.html"]);
  const directories = course.pages.map((_, i) =>
    i === 0 ? "index.html" : `contents-${i + 1}.html`,
  );
  for (const file of [
    ...directories,
    ...course.docs.keys(),
    demoIndex,
    ...demos.items.map((d) => d.file),
  ]) {
    const url = route(file);
    if (outputs.has(url)) throw new Error(`Duplicate output route ${url}`);
    outputs.add(url);
    paths.set(file, url);
  }
  paths.set(entry, directories[0]);
  paths.set("interactive/README.md", demoIndex);
  paths.set("site/threejs/README.md", demoIndex + "#threejs");
  for (const scene of demos.scenes)
    paths.set(`site/threejs/${scene.id}/README.md`, scene.file);
  const assets = new Set<string>();
  const destination: Destination = (file, href, image) => {
    const local = localLink(file, href);
    if (!local) return href;
    const { target, suffix } = local;
    const url = paths.get(target);
    if (url) {
      const [page, defaultAnchor] = url.split("#");
      const anchor =
        defaultAnchor && !suffix.includes("#") ? "#" + defaultAnchor : "";
      return relative(file, page) + suffix + anchor;
    }
    if (!fs.existsSync(path.join(root, target)))
      throw new Error(file + " → " + href);
    if (image && /\.(svg|png|jpe?g|webp|gif)$/i.test(target)) {
      assets.add(target);
      return relative(file, target) + suffix;
    }
    const kind = fs.statSync(path.join(root, target)).isDirectory()
      ? "tree"
      : "blob";
    return `${sourceURL}/${kind}/main/${target.split("/").map(encodeURIComponent).join("/")}${suffix}`;
  };
  return { directories, assets, destination };
}
