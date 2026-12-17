"""Render the original Markdown records as standalone, offline HTML after the book."""
from concurrent.futures import ThreadPoolExecutor
import os
import re
from pathlib import Path
import shutil
import subprocess


def main():
    assets = Path(__file__).resolve().parent
    root = assets.parent
    output = root / os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", "_book")
    cli = os.environ.get("QUARTO") or shutil.which("quarto")
    if not cli:
        cli = str(Path(os.environ["QUARTO_BIN_PATH"]) / "quarto")
    entries = sorted((root / "archive").glob("*/*.md"))
    index = (root / "references.qmd").read_text(encoding="utf-8")
    linked = re.findall(r"\]\((archive/[^)]+\.md)\)", index)
    if sorted(linked) != [article.relative_to(root).as_posix() for article in entries]:
        raise ValueError("Each archive article must appear exactly once in references.qmd")
    env = {**os.environ, "HANDBOOK_ARCHIVE": "1"}

    def render(article):
        relative = article.relative_to(root).with_suffix(".html")
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            cli, "pandoc", "--from=gfm+attributes", "--to=html5", "--standalone",
            "--template", str(assets / "archive-page.html"), "--lua-filter", str(assets / "archive-links.lua"),
            "--metadata", "pagetitle=" + article.read_text(encoding="utf-8").splitlines()[0].lstrip("# "),
            "--output", str(destination), str(article),
        ], check=True, env=env)

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(render, entries))
    shutil.copyfile(assets / "archive.css", output / "archive.css")
    print(f"Rendered {len(entries)} archive articles.")


if __name__ == "__main__":
    main()
