import fs from "node:fs";
import path from "node:path";

export const site = import.meta.dirname;
export const root = path.dirname(site);
export const read = (file: string) =>
  fs.readFileSync(path.join(root, file), "utf8");
export const sourceURL = "https://github.com/rcyw/d2l-x";
export const entry = "index.md";
export const demoIndex = "interactive/index.html";
export const pageSize = 10;
export const courseGroups = ["阅读主线", "扩展专题"];
export const supplements = new Map([
  [
    "x/recurrent_neural_networks/rnn_shape_explanation.md",
    "recurrent-neural-networks/README.md",
  ],
]);
