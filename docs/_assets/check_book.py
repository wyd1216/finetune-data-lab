"""Validate the finished offline book without fetching any external links."""

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.links = []
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "a" and attrs.get("name"):
            self.ids.add(attrs["name"])
        for attribute in ("href", "src"):
            if attrs.get(attribute):
                self.links.append(attrs[attribute])


def check_book(root):
    if root.is_symlink():
        raise ValueError("Book output cannot be a symlink")
    root = root.resolve()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Symlink in book: {path.relative_to(root)}")
        if "rrg-samples" in path.relative_to(root).parts or path.name == "_rrg_examples.md":
            raise ValueError(f"Private preview in output: {path.relative_to(root)}")
    pages = {path: Page(path) for path in root.rglob("*.html")}
    errors = []
    for required in ("index.html", "references.html", "review.html"):
        if root / required not in pages:
            errors.append(f"Missing page: {required}")
    checked = 0
    for path, page in pages.items():
        for link in page.links:
            url = urlsplit(link)
            if url.scheme in {"http", "https", "mailto", "data", "tel"} or (not url.scheme and url.netloc):
                continue
            checked += 1
            dest = (path.parent / unquote(url.path)).resolve() if url.path else path
            if dest.is_relative_to(root) and dest.is_dir():
                dest /= "index.html"
            if url.scheme or not dest.is_relative_to(root) or not dest.is_file():
                errors.append(f"{path.relative_to(root)}: invalid local link {link}")
            elif url.fragment and dest in pages and unquote(url.fragment) not in pages[dest].ids:
                errors.append(f"{path.relative_to(root)}: missing anchor {link}")
    if errors:
        raise ValueError("\n".join(errors))
    print(f"Checked {checked} local references across {len(pages)} HTML pages.")


if __name__ == "__main__":
    check_book(Path(__file__).resolve().parents[1] / "_book")
