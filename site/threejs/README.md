# Three.js learning demos

The course site presents these demos in **Demos → Three.js**. [Attention Atlas](attention-atlas/README.md) is the first example. Each scene has its own browser entry and runs in a separate iframe so the canvas can fill the window without affecting the reading layout. Existing [standalone HTML demos](../../interactive/README.md) still work independently.

## Preview

Run `pnpm install --frozen-lockfile` and `pnpm dev` from the repository root. Open the [local catalog](http://127.0.0.1:4321/interactive/index.html#threejs) or [Attention Atlas](http://127.0.0.1:4321/interactive/threejs/attention-atlas.html). Run `pnpm build` again after edits and refresh the page. The static preview does not watch source files.

## Add a scene

Create a kebab-case folder under `site/threejs/`. For example, a folder named `vector-sum` produces `interactive/threejs/vector-sum.html`. The [scene builder](build.mjs) finds each folder containing `demo.json`. The [course builder](../build.mjs) uses that metadata for the catalog, pagination, source link, and lesson links.

1. Describe the demo in `demo.json`. Only `title` and `description` are required. Each optional lesson needs a repository-relative Markdown path and a short learning prompt. The build rejects unknown lessons. An optional `focus` value lets that lesson open a specific part of the scene.

   ```json
   {
     "title": "Vector Sum",
     "description": "Move two vectors and follow the tip of their sum.",
     "lessons": [
       {
         "file": "attention-mechanisms/transformer.md",
         "prompt": "观察残差连接中两个向量如何相加",
         "focus": "residual"
       }
     ]
   }
   ```

2. Add `main.tsx`. The runner provides a full-window `#root`. Mount a React component as in [the Atlas entry](attention-atlas/main.tsx), or attach a Three.js canvas directly. Import scene styles from the entry or component. Read the optional starting point with `new URLSearchParams(location.search).get("focus")` and provide a useful default. Each entry loads only on its own page. esbuild splits shared modules across entries.
3. Optionally add a lightweight `preview.svg` for the directory. Keep geometry, controls and teaching content in the scene folder. Use relative asset URLs so the page works under `/d2l-x/`. Record third-party material in [the credits](../../ATTRIBUTION.md) and include any required license text in [licenses](../../licenses/).
4. Describe the activity in the scene's `README.md`. A relative link to it from a chapter opens the interactive page on the course site and the guide on GitHub. Lesson links in the **配套演示** section are generated from `demo.json`.

## Check the result

Run `pnpm check` at the root. Try the catalog, the links in each associated lesson, and **Expand** in a desktop window and a narrow viewport. Check that the canvas resizes when the reader tiles both windows, that touch users can still scroll, and that the lesson remains understandable with reduced motion or unavailable WebGL.
