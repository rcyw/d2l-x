import { publish } from "./build/publish.ts";
import path from "node:path";
import { site, entry, read, supplements } from "./config.ts";
import { groupsFrom, loadCurriculum } from "./content/curriculum.ts";
import { loadDemos } from "./content/demos.ts";
import { createRoutes } from "./content/routes.ts";
import { escape } from "./markdown/parser.ts";
import { buildScenes } from "./threejs/build.ts";
import { writePages } from "./build/pages.tsx";
import { buildAssets } from "./build/assets.ts";

const groups = groupsFrom(read(entry));
process.send?.([
  ...groups.flatMap((group) =>
    group.chapters.map((file) => path.dirname(file)),
  ),
  ...supplements.keys(),
]);
const course = loadCurriculum(groups);
const demos = loadDemos(course);
const routes = createRoutes(course, demos);
await publish(path.join(site, "dist"), async (out) => {
  writePages(out, course, demos, routes);
  process.send?.([...routes.assets]);
  await buildScenes(demos.scenes, path.join(out, "interactive"), escape);
  await buildAssets(out, routes.assets);
});
console.log(
  `Built ${course.docs.size} course documents, ${course.order.size} chapters, ${demos.items.length} demos, ${routes.assets.size} illustrations.`,
);
