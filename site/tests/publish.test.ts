import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { publish } from "../build/publish.ts";

await test("failed generation or link validation preserves the last working preview", async (t) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "d2l-publish-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const dist = path.join(root, "dist");
  const home = path.join(dist, "index.html");
  const build = (html: string) =>
    publish(dist, async (out) => {
      fs.writeFileSync(path.join(out, "index.html"), html);
    });
  await build("<p>original</p>");
  await assert.rejects(
    publish(dist, async () => {
      throw new Error("broken template");
    }),
    /broken template/,
  );
  assert.equal(fs.readFileSync(home, "utf8"), "<p>original</p>");
  await assert.rejects(build('<a href="#missing">broken</a>'), /#missing/);
  assert.equal(fs.readFileSync(home, "utf8"), "<p>original</p>");
  await build('<p id="ok"><a href="#ok">new</a></p>');
  assert.match(fs.readFileSync(home, "utf8"), />new</);
  assert.deepEqual(fs.readdirSync(root), ["dist"]);
});
