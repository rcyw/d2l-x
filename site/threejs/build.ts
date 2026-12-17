import { build } from "esbuild";
import fs from "node:fs";
import path from "node:path";

const directory = import.meta.dirname;

// Each folder owns its metadata and browser entry. Only the small catalog goes
// into the reader. Three.js and the scene styles stay inside the demo iframe.
export interface Lesson {
  file: string;
  prompt: string;
  focus?: string;
}
export interface Scene {
  id: string;
  title: string;
  description: string;
  lessons: Lesson[];
  file: string;
  preview: boolean;
}
export function listScenes(docs: ReadonlyMap<string, unknown>): Scene[] {
  return fs
    .globSync("*/demo.json", { cwd: directory })
    .sort()
    .map((file) => {
      const id = path.dirname(file);
      const {
        title,
        description,
        lessons = [],
      } = JSON.parse(fs.readFileSync(path.join(directory, file), "utf8"));
      if (
        !/^[a-z0-9]+(-[a-z0-9]+)*$/.test(id) ||
        typeof title !== "string" ||
        !title ||
        typeof description !== "string" ||
        !description ||
        !Array.isArray(lessons)
      )
        throw new Error(`Invalid Three.js demo in ${file}`);
      for (const lesson of lessons) {
        if (!docs.has(lesson.file))
          throw new Error(`${file} → unknown lesson ${lesson.file}`);
        if (
          typeof lesson.prompt !== "string" ||
          !lesson.prompt ||
          (lesson.focus !== undefined && typeof lesson.focus !== "string")
        )
          throw new Error(`${file} → missing prompt for ${lesson.file}`);
      }
      return {
        id,
        title,
        description,
        lessons,
        file: `interactive/threejs/${id}.html`,
        preview: fs.existsSync(path.join(directory, id, "preview.svg")),
      };
    });
}

export async function buildScenes(
  scenes: Scene[],
  demoDir: string,
  escape: (text: string) => string,
) {
  const outdir = path.join(demoDir, "threejs/run");
  await build({
    absWorkingDir: directory,
    entryPoints: scenes.map(({ id }) => ({ in: `${id}/main.tsx`, out: id })),
    outdir,
    bundle: true,
    jsx: "automatic",
    format: "esm",
    splitting: true,
    chunkNames: "chunks/[name]-[hash]",
    minify: true,
    define: { "process.env.NODE_ENV": '"production"' },
  });

  for (const { id, title, preview } of scenes) {
    if (preview)
      fs.copyFileSync(
        path.join(directory, id, "preview.svg"),
        path.join(outdir, `${id}.svg`),
      );
    const css = fs.existsSync(path.join(outdir, `${id}.css`))
      ? `<link rel="stylesheet" href="${id}.css">`
      : "";
    fs.writeFileSync(
      path.join(outdir, `${id}.html`),
      `<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>${escape(title)} · D2L-x</title>
<style>
* { box-sizing: border-box }
html, body, #root { margin: 0; width: 100%; height: 100% }
body { font: 14px system-ui; color-scheme: light dark }
#root > [role=status] { padding: 1rem }
</style>${css}</head>
<body><div id="root"><div role="status">Loading ${escape(title)}…<noscript> Enable JavaScript to run this demo.</noscript></div></div>
<script type="module" src="${id}.js" onerror="document.querySelector('#root').textContent='The demo could not load. Reload the page to try again.'"></script></body></html>`,
    );
  }
}
