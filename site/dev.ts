import { fork, spawn } from "node:child_process";
import { once } from "node:events";
import path from "node:path";
import { watch } from "chokidar";
import { root, site, entry } from "./config.ts";

// Run in a fresh process so edits to the builder and JSX templates also take effect.
const inputs = [
  site,
  "interactive",
  "img",
  "licenses",
  "LICENSE",
  "ATTRIBUTION.md",
  entry,
].map((file) => path.resolve(root, file));
const watcher = watch(inputs, {
  ignoreInitial: true,
  ignored: (file) =>
    /^(?:node_modules$|dist$|\.build-)/.test(
      path.relative(site, file).split(path.sep)[0],
    ),
});
// The builder reports its inputs before reading them, including new chapters.
const watched = new Set(inputs);
function watchInputs(files: string[]) {
  for (const file of files) {
    const resolved = path.resolve(root, file);
    if (
      watched.has(resolved) ||
      watched.has(path.resolve(root, file.split("/")[0]))
    )
      continue;
    watched.add(resolved);
    watcher.add(resolved);
  }
}

let building = false;
let pending = false;
let server: ReturnType<typeof spawn> | undefined;
async function rebuild() {
  if (building) {
    pending = true;
    return;
  }
  building = true;
  try {
    const build = fork("build.ts", {
      execArgv: ["--import", "tsx"],
      cwd: site,
      stdio: "inherit",
    });
    build.on("message", watchInputs);
    const [code] = await once(build, "exit");
    if (code !== 0) {
      console.error("Build failed. Waiting for changes…");
    } else if (!server) {
      server = spawn(
        "python3",
        [
          "-m",
          "http.server",
          "4321",
          "--bind",
          "127.0.0.1",
          "--directory",
          "dist",
        ],
        { cwd: site, stdio: "inherit" },
      );
      server.on("exit", (code) => process.exit(code ?? 0));
      console.log("Preview http://127.0.0.1:4321/");
    }
  } catch (error) {
    console.error(error);
  } finally {
    building = false;
    if (pending) {
      pending = false;
      schedule();
    }
  }
}
let timer: NodeJS.Timeout;
function schedule() {
  clearTimeout(timer);
  timer = setTimeout(rebuild, 150);
}
watcher.on("all", schedule);
watcher.on("error", console.error);
for (const signal of ["SIGINT", "SIGTERM"])
  process.once(signal, () => {
    server?.kill();
    process.exit();
  });
await rebuild();
