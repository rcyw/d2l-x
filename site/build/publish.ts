import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { site } from "../config.ts";

// Build and check a sibling directory on the same filesystem before swapping it in.
export async function publish(
  dist: string,
  generate: (out: string) => Promise<void>,
) {
  const stage = fs.mkdtempSync(path.join(path.dirname(dist), ".build-"));
  const out = path.join(stage, "next");
  const previous = path.join(stage, "previous");
  try {
    fs.mkdirSync(out);
    await generate(out);
    const check = spawnSync(
      "python3",
      [path.join(site, "check-links.py"), out],
      {
        encoding: "utf8",
      },
    );
    if (check.error) throw check.error;
    if (check.status !== 0)
      throw new Error(check.stderr.trim() || "Link check failed");
    process.stdout.write(check.stdout);

    if (fs.existsSync(dist)) fs.renameSync(dist, previous);
    try {
      fs.renameSync(out, dist);
    } catch (error) {
      if (fs.existsSync(previous)) fs.renameSync(previous, dist);
      throw error;
    }
  } finally {
    // If rollback itself failed, keep the last good build for recovery.
    if (fs.existsSync(out) && fs.existsSync(previous)) {
      console.error(`Previous build retained at ${previous}`);
    } else {
      fs.rmSync(stage, { recursive: true, force: true });
    }
  }
}
