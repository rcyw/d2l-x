const diagrams = Array.from(document.querySelectorAll(".mermaid"), (node) => ({
  node,
  source: node.textContent,
}));
let queue = Promise.resolve();
function draw() {
  queue = queue.then(async () => {
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: "strict",
      theme:
        document.documentElement.dataset.readingTheme === "dark"
          ? "dark"
          : "default",
    });
    for (const [i, { node, source }] of diagrams.entries()) {
      try {
        const { svg } = await mermaid.render("diagram-" + i, source);
        node.innerHTML = svg;
      } catch {
        node.textContent = source;
      }
    }
  });
}
draw();
document.addEventListener("reading-preferences-change", draw);
