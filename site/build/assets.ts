import { build as bundle } from "esbuild";
import fs from "node:fs";
import path from "node:path";
import { site, root } from "../config.ts";

export async function buildAssets(out: string, assets: Set<string>) {
  fs.mkdirSync(path.join(out, "assets"), { recursive: true });
  fs.copyFileSync(
    path.join(root, "LICENSE"),
    path.join(out, "assets/project-MIT.txt"),
  );
  for (const file of fs.globSync("licenses/*.txt", { cwd: root }))
    fs.copyFileSync(
      path.join(root, file),
      path.join(out, "assets", path.basename(file)),
    );
  for (const dependency of ["react", "react-dom"]) {
    fs.copyFileSync(
      path.join(site, "node_modules", dependency, "LICENSE"),
      path.join(out, "assets", dependency + "-LICENSE.txt"),
    );
  }
  fs.copyFileSync(
    path.join(site, "folder.svg"),
    path.join(out, "assets/folder.svg"),
  );
  for (const asset of assets) {
    fs.mkdirSync(path.dirname(path.join(out, asset)), { recursive: true });
    fs.copyFileSync(path.join(root, asset), path.join(out, asset));
  }
  await bundle({
    absWorkingDir: site,
    entryPoints: ["desktop.tsx"],
    bundle: true,
    jsx: "automatic",
    outfile: path.join(out, "assets/desktop.js"),
    minify: true,
    loader: { ".woff2": "file" },
    assetNames: "fonts/[name]-[hash]",
    define: { "process.env.NODE_ENV": '"production"' },
  });
  fs.copyFileSync(
    path.join(site, "vendor/desk/reading-preferences.js"),
    path.join(out, "assets/preferences.js"),
  );
  fs.copyFileSync(
    path.join(site, "diagrams.js"),
    path.join(out, "assets/diagrams.js"),
  );
  for (const name of [
    "LICENSE",
    "Inter-OFL.txt",
    "NotoSansSC-OFL.txt",
    "ChicagoKare-MIT.txt",
  ]) {
    fs.copyFileSync(
      path.join(site, "vendor/desk", name),
      path.join(out, "assets", "desk-" + name),
    );
  }
  for (const asset of ["dist/mermaid.min.js", "LICENSE", "THIRD_PARTY_NOTICES"])
    fs.copyFileSync(
      path.join(site, "node_modules/mermaid", asset),
      path.join(out, "assets", path.basename(asset)),
    );
}
