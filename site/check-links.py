"""Check the built reading site as served under the GitHub Pages project path."""

import argparse
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit


class Page(HTMLParser):
    def __init__(self, file):
        super().__init__()
        self.ids = set()
        self.links = []
        self.feed(file.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        for attr in ("href", "src"):
            if attrs.get(attr):
                self.links.append(attrs[attr])


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path, nargs="?", default=Path(__file__).parent / "dist")
root = parser.parse_args().directory
base = "/d2l-x/"
pages = {base + p.relative_to(root).as_posix(): Page(p) for p in root.rglob("*.html")}
if base + "index.html" not in pages:
    raise SystemExit("Build the course site first.")
errors = []
for source, page in pages.items():
    for href in page.links:
        url = urlsplit(urljoin(source, href))
        if url.scheme or url.netloc:
            continue
        path = unquote(url.path)
        if not path.startswith(base) or not (root / path[len(base):]).is_file():
            errors.append(f"{source} → {href}")
        elif url.fragment and path in pages and unquote(url.fragment) not in pages[path].ids:
            errors.append(f"{source} → {href}")
if errors:
    raise SystemExit("\n".join(errors))
print(f"Verified internal links, images and anchors on {len(pages)} pages.")
