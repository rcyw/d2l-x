declare module "markdown-it-texmath" {
  import type katex from "katex";
  import type { KatexOptions } from "katex";
  import type { MarkdownIt } from "markdown-it";
  const plugin: (
    md: MarkdownIt,
    options: {
      engine: typeof katex;
      delimiters: string[];
      katexOptions: KatexOptions;
    },
  ) => void;
  export default plugin;
}
