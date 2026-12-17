import path from "node:path/posix";

export const route = (file: string) =>
  file.replace(/(^|\/)README\.md$/, "$1index.md").replace(/\.md$/, ".html");
export const relative = (file: string, dest: string) =>
  path.relative(path.dirname(route(file)), dest);

export function localLink(file: string, href: string) {
  if (!href || /^(?:[a-z][a-z\d+.-]*:|\/\/|#|\?)/i.test(href)) return;
  const [, raw, suffix] = href.match(/^([^?#]*)(.*)$/)!;
  let target: string;
  try {
    target = path.join(path.dirname(file), decodeURIComponent(raw));
  } catch {
    throw new Error(`Invalid URL encoding: ${file} → ${href}`);
  }

  if (target === ".." || target.startsWith("../") || target.includes("\\"))
    throw new Error(`Invalid repository path: ${file} → ${href}`);
  return { target, suffix };
}
