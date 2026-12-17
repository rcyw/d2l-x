import type { Curriculum } from "../content/curriculum.ts";
import type { Demos } from "../content/demos.ts";
import { route, relative } from "../content/paths.ts";
import { demoIndex } from "../config.ts";

export function Catalog({
  course,
  index,
}: {
  course: Curriculum;
  index: number;
}) {
  return (
    <>
      <h1>学习目录</h1>
      {course.pages[index].map((group) => (
        <section key={group.title}>
          <h2>{group.title}</h2>
          <ul className="catalog">
            {group.chapters.map((file) => {
              const doc = course.docs.get(file)!;
              const count = course.order.get(file)!.length - 1;
              return (
                <li key={file}>
                  <a href={route(file)}>
                    <img
                      loading="lazy"
                      className="folder"
                      src="assets/folder.svg"
                      alt=""
                    />
                    <strong className="post-preview-title">{doc.title}</strong>
                    <small>
                      {count
                        ? count + " 篇"
                        : doc.links.filter((h) => h.endsWith(".ipynb")).length +
                          " notebooks"}
                    </small>
                  </a>
                </li>
              );
            })}
          </ul>
        </section>
      ))}
    </>
  );
}
export function DemoCatalog({ demos }: { demos: Demos }) {
  return (
    <>
      <h1>交互演示</h1>
      <section id="threejs" lang="en">
        <h2>Three.js</h2>
        <div className="grid">
          {demos.scenes.map(({ id, file, title, description, preview }) => (
            <a
              key={id}
              className="card scene-card"
              href={relative(demoIndex, file)}
            >
              {preview && (
                <img
                  loading="lazy"
                  src={`threejs/run/${id}.svg`}
                  width="144"
                  height="82"
                  alt=""
                />
              )}
              <div>
                <h3>{title}</h3>
                <p>{description}</p>
              </div>
            </a>
          ))}
        </div>
      </section>
      <div dangerouslySetInnerHTML={{ __html: demos.catalog.sections }} />
    </>
  );
}
