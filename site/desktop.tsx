import { useLayoutEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Desktop } from "./vendor/desk/platinum/Desktop";
import type {
  DesktopAPI,
  DesktopViewport,
  AppWindowProps,
  Bounds,
} from "./vendor/desk/platinum/types";
import "./site.css";

const reader = document.querySelector<HTMLElement>("#reader")!;
const scroll = reader.querySelector<HTMLElement>(".blog-content")!;
const outline = reader.querySelector<HTMLDetailsElement>(".document-outline");
if (outline) {
  let narrow: boolean | undefined;
  new ResizeObserver(([entry]) => {
    if (!entry.contentRect.width) return;
    const next = entry.contentRect.width <= 730;
    if (next !== narrow) outline.open = !next;
    narrow = next;
  }).observe(scroll);
}
const primary = document.body.dataset.app!;
const windowTitle = document.body.dataset.windowTitle!;
const urls = {
  Courses: new URL(document.body.dataset.courses!, location.href),
  Demos: new URL(document.body.dataset.demos!, location.href),
};
type App = keyof typeof urls;
let api: DesktopAPI;
let secondaryURL = "";
let previous:
  | {
      bounds: Bounds;
      zoomed: boolean;
      top: number;
      anchor: HTMLElement | null;
      offset: number;
    }
  | undefined;

const split = () => innerWidth >= 1000;
let secondary: HTMLIFrameElement | null = null;

// Moving the reader into a desktop window reloads an existing iframe.
// Wait until it is in place before starting WebGL, and retain the lesson focus.
function loadScene() {
  const link = reader.querySelector<HTMLAnchorElement>("a[data-scene]");
  if (!link) return;
  link.search = location.search;
  reader.querySelector<HTMLIFrameElement>(".demo-runner")!.src = link.href;
}

function bounds(view: DesktopViewport, app: App): Bounds {
  const room =
    view.height - (view.menuHeight ?? 20) - (view.stripHeight ?? 24) - 28;
  if (previous && split() && app !== primary) {
    const half = Math.floor((view.width - 28) / 2);
    return { x: half + 16, y: 40, width: half, height: room - 8 };
  }
  const width = Math.min(1152, view.width - (view.width >= 1100 ? 176 : 132));
  const height = Math.min(reader.querySelector(".directory") ? 580 : 960, room);
  return {
    x: Math.round((view.width - width) / 2 - 18),
    y: (view.menuHeight ?? 20) + Math.max(8, Math.min(84, (room - height) / 2)),
    width,
    height,
  };
}

function launch(app: App, url?: string, anchor: HTMLElement | null = null) {
  if (app === primary) {
    if (url && new URL(url, location.href).href !== location.href)
      location.assign(url);
    else api.openApp(app);
    return;
  }
  if (!previous) {
    const win = api.windows.find((w) => w.appId === primary);
    if (win) {
      previous = {
        bounds: { x: win.x, y: win.y, width: win.width, height: win.height },
        zoomed: win.zoomed,
        top: scroll.scrollTop,
        anchor,
        offset: anchor?.getBoundingClientRect().top ?? 0,
      };
      if (split()) {
        api.setBounds(win.id, {
          x: 8,
          y: 40,
          width: Math.floor((innerWidth - 28) / 2),
          height: innerHeight - 80,
        });
        if (anchor)
          requestAnimationFrame(() => {
            if (previous)
              scroll.scrollTop +=
                anchor.getBoundingClientRect().top - previous.offset;
          });
      }
    }
  }
  secondaryURL = url || secondaryURL || urls[app].href;
  if (url && secondary) secondary.src = url;
  api.openApp(app);
}

function Content({ window: win, desktop }: AppWindowProps) {
  const host = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (win.appId === primary && win.title !== windowTitle)
      desktop.setTitle(win.id, windowTitle);
  }, [desktop, win.appId, win.id, win.title]);

  // Title updates must not remount the reader or reload the demo iframe.
  useLayoutEffect(() => {
    if (win.appId === primary) {
      host.current!.append(reader);
      loadScene();
      if (location.hash)
        requestAnimationFrame(() => {
          try {
            document
              .getElementById(decodeURIComponent(location.hash.slice(1)))
              ?.scrollIntoView();
          } catch {
            // Ignore malformed URL fragments and keep the reader open.
          }
        });
      return () => {
        reader.remove();
      };
    }
    const frame = host.current!.querySelector("iframe")!;
    secondary = frame;
    frame.src = secondaryURL || urls[win.appId as App].href;
    return () => {
      secondary = null;
    };
  }, [win.appId, win.id]);
  return (
    <div className="study-host" ref={host}>
      {win.appId !== primary && (
        <iframe
          title={win.appId}
          onPointerDown={() => desktop.focusWindow(win.id)}
        />
      )}
    </div>
  );
}

function StudyBookIcon() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 16 16"
      shapeRendering="crispEdges"
      aria-hidden="true"
    >
      <path fill="#292739" d="M3 1h11v10h-1v2h1v2H3v-1H2V2h1z" />
      <path fill="#665883" d="M3 2h10v8H4v1H3z" />
      <path fill="#afa3c4" d="M4 2h1v8H4z" />
      <path
        fill="#fff8e8"
        d="M6 3h1v1h1v1h1V4h1V3h1v2h-1v1H9v1h1v1h1v1h-2V8H8V7H7v1H6V7h1V6h1V5H7V4H6z"
      />
      <path fill="#fcf8e9" d="M4 11h8v2H4z" />
      <path fill="#bcb6ac" d="M4 13h8v1H4z" />
    </svg>
  );
}

function Shell() {
  const [strip, setStrip] = useState(() => {
    try {
      return localStorage.getItem("d2l-x:strip") !== "false";
    } catch {
      return true;
    }
  });
  const apps = (Object.keys(urls) as App[]).map((id) => ({
    id,
    title: id,
    icon: id === "Courses" ? ("papers" as const) : ("research" as const),
    component: Content,
    defaultBounds: (view: DesktopViewport) => bounds(view, id),
    onLaunch: () => launch(id),
    menu: () => [
      {
        id: "go",
        label: "Go",
        items: (Object.keys(urls) as App[]).map((name) => ({
          label: name,
          action: () => launch(name, urls[name].href),
        })),
      },
    ],
  }));
  return (
    <Desktop
      systemMenuIcon={<StudyBookIcon />}
      apps={apps}
      icons={apps.map((app) => ({
        id: app.id,
        appId: app.id,
        label: app.title,
        icon: app.icon,
        onOpen: app.onLaunch,
      }))}
      initialWindows={[{ appId: primary, title: windowTitle }]}
      controlStrip={strip}
      controlStripApps={["Courses", "Demos"]}
      onControlStripChange={(value) => {
        setStrip(value);
        try {
          localStorage.setItem("d2l-x:strip", String(value));
        } catch {
          // The in-memory preference still works when storage is unavailable.
        }
      }}
      onAbout={() =>
        api.dialog({
          title: "About D2L-x",
          message: (
            <>
              D2L-x · 深度学习课程与交互演示
              <br />
              <a
                href={new URL("attribution.html", urls.Courses).href}
                target="_blank"
                rel="noopener"
              >
                Credits ↗
              </a>
            </>
          ),
        })
      }
      onReady={(value) => {
        api = value;
        if (
          previous &&
          secondaryURL &&
          !api.windows.some((w) => w.appId !== primary)
        ) {
          const saved = previous;
          previous = undefined;
          secondaryURL = "";
          const win = api.windows.find((w) => w.appId === primary);
          if (win) {
            api.setBounds(win.id, saved.bounds, saved.zoomed);
            requestAnimationFrame(() => {
              scroll.scrollTop = saved.top;
              saved.anchor?.focus({ preventScroll: true });
            });
          }
        }
      }}
    />
  );
}
if (self === top) {
  const root = document.getElementById("shell")!;
  createRoot(root).render(<Shell />);
  document.addEventListener("click", (event) => {
    const a = (event.target as Element)?.closest<HTMLAnchorElement>("a[href]");
    if (
      !a ||
      a.target === "_blank" ||
      !api ||
      event.defaultPrevented ||
      event.button ||
      event.ctrlKey ||
      event.metaKey ||
      event.shiftKey ||
      event.altKey
    )
      return;
    const url = new URL(a.href);
    if (
      url.origin !== location.origin ||
      !url.pathname.startsWith(new URL("./", urls.Courses).pathname)
    )
      return;
    const app = url.pathname.startsWith(new URL("./", urls.Demos).pathname)
      ? "Demos"
      : "Courses";
    if (app !== primary) {
      event.preventDefault();
      launch(app, url.href, a);
    }
  });
  window.addEventListener("message", (event) => {
    if (
      event.origin !== location.origin ||
      event.source !== secondary?.contentWindow
    )
      return;
    const win = api.windows.find((w) => w.appId !== primary);
    if (!win) return;
    if (
      event.data?.type === "study-title" &&
      typeof event.data.title === "string"
    )
      api.setTitle(win.id, event.data.title);
    if (event.data === "study-focus" && api.activeWindowId !== win.id)
      api.focusWindow(win.id);
    if (event.data === "study-return") void api.closeWindow(win.id);
  });
} else {
  document.documentElement.classList.add("embedded");
  loadScene();
  parent.postMessage(
    { type: "study-title", title: windowTitle },
    location.origin,
  );
  const notify = (message: string) =>
    parent.postMessage(message, location.origin);
  document.addEventListener("pointerdown", () => notify("study-focus"), true);
  window.addEventListener("blur", () => {
    if (document.activeElement?.tagName === "IFRAME") notify("study-focus");
  });
  // The companion toolbar returns to the already-mounted reading window.
  const otherApp = reader.querySelector<HTMLAnchorElement>(
    primary === "Demos"
      ? ".blog-toolbar a:first-child"
      : ".blog-toolbar a:nth-child(2)",
  );
  otherApp?.addEventListener("click", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey)
      return;
    event.preventDefault();
    notify("study-return");
  });
}
