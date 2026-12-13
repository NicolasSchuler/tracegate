# /// script
# requires-python = ">=3.11"
# dependencies = ["zensical==0.1.6"]
# ///
"""Build the public TraceGate site from the navigation list, keeping private notes out."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path
from typing import TypeAlias
from urllib.parse import unquote, urlsplit

import tomllib

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "zensical.toml"
OUTPUT = ROOT / "build/docs/tracegate"
HOME = Path("docs/README.md")
PUBLIC_FILES = (
    "CITATION.cff",
    "LICENSE",
    "llms.txt",
    "llm.txt",
    "docs/tracegate.bib",
    "docs/assets/tracegate.css",
    "docs/assets/navigation.js",
    "docs/assets/gate.svg",
    "docs/assets/tracegate.svg",
    "docs/assets/disclosure.svg",
    "docs/assets/disclosure-small.svg",
    "docs/assets/attempts.svg",
    "docs/assets/two-pass.svg",
)


Navigation: TypeAlias = list[dict[str, "str | Navigation"]]


def navigation(items: Navigation) -> Iterator[Path]:
    """Yield the explicitly published Markdown files in navigation order."""
    for item in items:
        for value in item.values():
            if isinstance(value, list):
                yield from navigation(value)
            else:
                yield Path(value)


def site_markdown(page: Path, pages: dict[Path, Path], repo: str) -> str:
    """Resolve repository links while moving the documentation index to the site root."""

    def resolve(match: re.Match[str]) -> str:
        url = urlsplit(match[1])
        if url.scheme or url.netloc or not url.path:
            return match[0]
        target = Path(os.path.normpath(page.parent / unquote(url.path)))
        source = ROOT / target
        if not source.exists() or not source.resolve().is_relative_to(ROOT):
            raise ValueError(f"{page}: missing or invalid link to {target}")
        if target in pages or target.as_posix() in PUBLIC_FILES:
            link = Path(os.path.relpath(pages.get(target, target), pages[page].parent)).as_posix()
        else:
            # Link to source code on GitHub without putting repository trees in the site.
            kind = "tree" if source.is_dir() else "blob"
            link = f"{repo}/{kind}/main/{target.as_posix()}"
        return "](" + url._replace(path=link).geturl() + ")"

    return re.sub(r"\]\(([^\s()]+)\)", resolve, (ROOT / page).read_text(encoding="utf-8"))


class Links(HTMLParser):
    """Collect rendered targets and references, including those created by the theme."""

    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.urls: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for key, value in attrs:
            if key == "id" and value:
                self.ids.add(value)
            if key in {"href", "src"} and value:
                self.urls.add(value)


def check_rendered(site: Path, base_path: str) -> None:
    """Fail on broken internal links, fragments and assets before replacing the output."""
    pages: dict[Path, Links] = {}
    for page in site.rglob("*.html"):
        parser = Links()
        parser.feed(page.read_text(encoding="utf-8"))
        pages[page] = parser
    errors: list[str] = []
    for page, links in pages.items():
        for href in links.urls:
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            path = unquote(url.path)
            if path.startswith(base_path):
                target = (site / path.removeprefix(base_path)).resolve()
            else:
                target = (page.parent / path).resolve() if path else page
            if target.is_dir():
                target /= "index.html"
            if not target.is_file() or not target.is_relative_to(site):
                errors.append(f"{page.relative_to(site)}: missing {href}")
            elif (
                url.fragment and target in pages and unquote(url.fragment) not in pages[target].ids
            ):
                errors.append(f"{page.relative_to(site)}: no anchor for {href}")
    if errors:
        raise ValueError("\n".join(sorted(errors)))
    print(f"Checked internal links and anchors in {len(pages)} HTML files.")


def main() -> None:
    """Build in isolation so the output contains only selected public materials."""
    project = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["project"]
    pages = {HOME if p == Path("index.md") else p: p for p in navigation(project["nav"])}
    if (ROOT / "llm.txt").read_bytes() != (ROOT / "llms.txt").read_bytes():
        raise ValueError("Update llms.txt and copy it to llm.txt.")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent.parent) as tmp:
        stage = Path(tmp).resolve()
        source = stage / "docs"
        site = stage / "site"
        shutil.copyfile(CONFIG, stage / CONFIG.name)
        for name in PUBLIC_FILES:
            (source / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / name, source / name)
        for page, dest in pages.items():
            (source / dest).parent.mkdir(exist_ok=True, parents=True)
            (source / dest).write_text(
                site_markdown(page, pages, project["repo_url"]), encoding="utf-8"
            )
        subprocess.run(["zensical", "build", "--clean", "--strict"], cwd=stage, check=True)
        # Keep Markdown links usable from llms.txt without hosting source trees.
        raw_pages = {page: page for page in (*pages, Path("README.md"))}
        for page in raw_pages:
            (site / page).parent.mkdir(exist_ok=True, parents=True)
            (site / page).write_text(
                site_markdown(page, raw_pages, project["repo_url"]), encoding="utf-8"
            )
        check_rendered(site, urlsplit(str(project["site_url"])).path)
        if OUTPUT.exists():
            if not (OUTPUT / ".tracegate-docs").is_file():
                raise FileExistsError(f"Refusing to replace unrecognized directory {OUTPUT}")
            OUTPUT.rename(stage / "previous")
        (site / ".tracegate-docs").touch()
        site.rename(OUTPUT)
    print(f"Built {len(pages)} TraceGate pages in {OUTPUT.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
