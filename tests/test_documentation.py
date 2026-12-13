"""Check the documentation entry points without building a site or downloading data."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_agent_guidance_has_one_content_and_working_reading_paths() -> None:
    guide = (ROOT / "llms.txt").read_bytes()
    assert guide == (ROOT / "llm.txt").read_bytes()
    text = guide.decode()
    assert text.startswith("# TraceGate\n\n> ")
    links = [urlsplit(url) for url in re.findall(r"\]\(([^)]+)\)", text)]
    paths = {link.path for link in links if not link.scheme and not link.netloc}
    assert {"docs/first-snapshot.md", "docs/replication.md", "docs/architecture.md"} <= paths
    for target in paths:
        assert (ROOT / target).is_file(), target


def test_readme_local_links_images_and_fragments() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    urls = re.findall(r'\]\(([^)]+)\)|(?:src|srcset|href)="([^"]+)"', text)
    for markdown, html in urls:
        url = urlsplit(markdown or html)
        if url.scheme or url.netloc:
            continue
        target = ROOT / url.path
        assert target.is_file(), target
        if url.fragment:
            headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.MULTILINE)
            assert url.fragment in {
                re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings
            }, (target, url.fragment)


def test_papers_and_software_use_distinct_identifiers() -> None:
    citations = (ROOT / "docs/tracegate.bib").read_text(encoding="utf-8")
    guide = (ROOT / "docs/publications.md").read_text(encoding="utf-8")
    software = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    identifiers = re.findall(r"^\s*doi\s*=\s*\{([^}]+)\}", citations, re.MULTILINE)
    assert len(identifiers) == len(set(identifiers)) >= 3
    for identifier in identifiers:
        assert f"https://doi.org/{identifier}" in guide
    assert "doi: 10.5281/zenodo.21649732" in software
    assert "10.5281/zenodo.19678467" in guide
    assert "10.5281/zenodo.19678467" not in software


@pytest.mark.skipif(sys.version_info < (3, 11), reason="The site builder requires Python 3.11+")
def test_site_resolves_project_paths_and_rejects_broken_links(tmp_path: Path) -> None:
    from scripts.docs_site import check_rendered

    site = tmp_path / "site"
    guide = site / "guide"
    guide.mkdir(parents=True)
    (guide / "index.html").write_text('<h1 id="start">Guide</h1>', encoding="utf-8")
    (site / "404.html").write_text('<a href="/tracegate/guide/#start">Guide</a>', encoding="utf-8")
    index = site / "index.html"
    index.write_text('<a href="guide/#start">Guide</a>', encoding="utf-8")
    check_rendered(site, "/tracegate/")

    index.write_text('<a href="guide/#lost">Removed</a><img src="absent.svg">', encoding="utf-8")
    with pytest.raises(ValueError) as error:
        check_rendered(site, "/tracegate/")
    assert "no anchor for guide/#lost" in str(error.value)
    assert "missing absent.svg" in str(error.value)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="The site builder requires Python 3.11+")
def test_site_includes_guides_but_keeps_sources_and_notes_out() -> None:
    import tomllib

    from scripts.docs_site import CONFIG, HOME, PUBLIC_FILES, navigation, site_markdown

    config = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["project"]
    pages = {HOME if p == Path("index.md") else p: p for p in navigation(config["nav"])}
    text = (ROOT / "llms.txt").read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^:)]+\.md)\)", text)
    assert all(Path(path) in pages for path in targets)
    assert all(p.suffix == ".md" and not p.is_absolute() and ".." not in p.parts for p in pages)
    assert all("plans" not in p.parts and not re.match(r"\d{4}-", p.name) for p in pages)
    assert all((ROOT / path).is_file() for path in PUBLIC_FILES)
    example = site_markdown(Path("docs/glossary.md"), pages, config["repo_url"])
    assert "github.com/NicolasSchuler/tracegate/blob/main/src/llmdebug/" in example
    home = site_markdown(HOME, pages, config["repo_url"])
    assert "](docs/replication.md)" in home
    assert "](../demo/" not in home

    raw_pages = {page: page for page in (*pages, Path("README.md"))}
    raw_home = site_markdown(HOME, raw_pages, config["repo_url"])
    assert "](replication.md)" in raw_home
    assert "](../README.md)" in raw_home
    raw_glossary = site_markdown(Path("docs/glossary.md"), raw_pages, config["repo_url"])
    assert "github.com/NicolasSchuler/tracegate/blob/main/src/llmdebug/" in raw_glossary
