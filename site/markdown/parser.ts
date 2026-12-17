import MarkdownIt from "markdown-it";
import texmath from "markdown-it-texmath";
import katex from "katex";
export type Token = ReturnType<typeof md.parse>[number];
export const md = new MarkdownIt({ html: false }).use(texmath, {
  engine: katex,
  delimiters: ["dollars", "brackets"],
  katexOptions: { output: "mathml", strict: "ignore" },
});
export const escape = md.utils.escapeHtml;
const codeFence = md.renderer.rules.fence!;
md.renderer.rules.fence = (tokens, i, ...rest) => {
  const { info, content } = tokens[i];
  if (info.trim() === "mermaid")
    return '<pre class="mermaid">' + escape(content) + "</pre>\n";
  if (info.trim() === "math")
    return (
      "<section>" +
      katex.renderToString(content, {
        displayMode: true,
        output: "mathml",
        strict: "ignore",
      }) +
      "</section>\n"
    );
  return codeFence(tokens, i, ...rest);
};
