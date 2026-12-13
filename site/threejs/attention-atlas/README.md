# Attention Atlas

Compare the original Transformer base model with DeepSeek-V4.1-Flash. Open [the course demo](https://rcyw.github.io/d2l-x/interactive/threejs/attention-atlas.html) or follow the [local preview instructions](../README.md#preview). The catalog starts at the architecture overview. Links below the following lessons open a specific component.

| Lesson | Try this in the scene |
| --- | --- |
| [Transformer](../../../attention-mechanisms/transformer.md) | Select **Mask the future**. Compare the triangular set of visible keys with **Bidirectional self-attention**. |
| [Transformer and MoE](../../../large-language-models/transformer-vs-moe.md) | Step through **Route**, **Compute** and **Combine**. Identify the shared expert and compare the routed path with a dense feed-forward layer. |
| [Transformer inference](../../../large-language-models/transformer-inference-intro.md) | Inspect **Shared decoder global KV**. Close the module, switch between **Prefill** and **Decode**, and change **Context** to see the estimated global KV footprint. |

Select a block or use the component list. **Field notes** includes the paper references and the 40-layer schedule. **Guided tour** has seven stops. Choosing a computation step pauses playback. **Escape** returns to the overview. On narrow screens, use **View related module** to compare one mechanism at a time. Enable 3D gestures to orbit and turn them off to resume scrolling. **Expand** opens a separate tab at the lesson's starting point.

The schematic groups repeated layers and illustrates the computation with sample scores, token paths and routing choices. It runs without model weights. The global KV estimate uses 890 bytes per token and excludes local sliding-window caches, weights and other runtime memory. With reduced motion, advance the tour manually. If WebGL 2 is unavailable, the component list and field notes still work.

## Implementation and sources

[Architecture data](architecture.ts) defines the nodes, edges, layer schedule and tour. [Mechanisms](mechanisms.ts) supplies the three computation steps. [The scene](scene.tsx) renders the overview, and [module internals](module-internals.tsx) renders opened mechanisms. [Lesson metadata](demo.json) uses the node IDs for `?focus=` links.

The model descriptions and scene are adapted from [threejs-x-space](https://github.com/cofy-x/threejs-x-space/tree/1537b23a063d6486fb09d4840e48cca1cafa7e11/packages/experience-attention-atlas). Its [research notes](https://github.com/cofy-x/threejs-x-space/blob/1537b23a063d6486fb09d4840e48cca1cafa7e11/packages/experience-attention-atlas/RESEARCH.md) map the diagrams to [Attention Is All You Need](https://arxiv.org/abs/1706.03762) and the [DeepSeek-V4.1-Flash technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf). The reports remain with their publishers. See [credits](../../../ATTRIBUTION.md) and [MIT notices](../../../licenses/attention-atlas-MIT.txt).
