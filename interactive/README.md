# Interactive Visualizations

Standalone HTML demos for exploring deep learning concepts in the browser. Each file uses Three.js, MathJax, or vanilla JavaScript to provide interactive 3D surfaces, network diagrams, and step-by-step calculation walkthroughs.

## Demos

### Multilayer Perceptrons

- [neural-network-visualization.html](neural-network-visualization.html): Interactive forward-pass demo — adjust RGB and volume inputs, watch weights activate, and see a leaf-vs-flower classification result. ([notes](../multilayer-perceptrons/backpropagation-explanation.md))
- [neural-network-visualization-simple.html](neural-network-visualization-simple.html): Simplified variant without the RGB input panel.
- [backpropagation-explanation.html](backpropagation-explanation.html): 3D visualization of backpropagation through a simple two-layer network. ([notes](../multilayer-perceptrons/backpropagation-explanation.md))

### Optimization

- [gradient-descent-explained.html](gradient-descent-explained.html): Full teaching walkthrough — intuition, math, and an interactive 3D playground with learning-rate experiments. ([notes](../optimization/gradient-descent.md))
- [gradient-descent.html](gradient-descent.html): 3D surface with animated gradient descent trajectory and parameter controls. ([notes](../optimization/gradient-descent.md))
- [gradient-descent-no-views.html](gradient-descent-no-views.html): Same visualization with a simplified view-control layout.
- [contour-line.html](contour-line.html): Interactive contour-line explorer for common 2D functions (paraboloid, saddle, ellipsoid). ([notes](../optimization/contour-line.md))

### Math / Foundations

- [softmax-explanation.html](softmax-explanation.html): Interactive 3D visualization of the Softmax function with adjustable inputs. ([notes](../math/formula-expansions/softmax-and-logits.md))

### Large Language Models

- [transformer-vs-moe.html](transformer-vs-moe.html): Animated comparison of Transformer and Mixture-of-Experts architectures. ([notes](../large-language-models/transformer-vs-moe.md))
- [transformer-vs-moe-animator.html](transformer-vs-moe-animator.html): Hands-on token-routing story — sparse activation, expert specialization, and load balancing, with almost no text. ([notes](../large-language-models/transformer-vs-moe.md))
- [fsdp-vs-ddp-animator.html](fsdp-vs-ddp-animator.html): Animation-first comparison of DDP and FSDP forward/backward behavior with interactive controls. ([notes](../large-language-models/fsdp-training-guide.md))
