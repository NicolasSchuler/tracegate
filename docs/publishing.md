# Maintain the documentation

The Markdown files work in a checkout, on GitHub and on the
[Zensical](https://zensical.org/docs/) site. Edit the source once. The
build reads public pages from the navigation in `zensical.toml`, with
`docs/README.md` as the site home. The repository README introduces the
project separately.

## Preview a change

Install [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).
Run these commands from the repository root.

```bash
just docs-check
just docs-build
just docs-serve
```

Open [the local site](http://127.0.0.1:8000/tracegate/). The server binds to
the loopback interface and uses the same `/tracegate/` path as a project
site. It builds once at startup. Run `just docs-build` in a second terminal
and refresh to see later changes. Stop the server with Ctrl+C.

The site uses its own Python environment and `scripts/docs_site.py.lock`.
For an intentional documentation dependency update, edit the script metadata,
then run `uv lock --script scripts/docs_site.py` and review the lockfile.
The package and notebook lockfile stays separate.

## Add a page

1. Add a Markdown file, link to it from the relevant task in
   [the documentation index](README.md) and add its repository-relative
   path to the navigation in `zensical.toml`. Use normal relative Markdown
   links. Link to code in this repository using its actual path.
2. Keep private notes and experiment outputs outside the navigation.
   The build explicitly lists additional assets in `PUBLIC_FILES` in
   `scripts/docs_site.py`. It never needs a complete copy of the repository.
3. Edit `llms.txt` when a reading path or capability changes. Run
   `cp llms.txt llm.txt` to keep both entry points identical. The site
   includes a Markdown copy of each public page alongside the HTML. Links
   to files outside the site point to their source on GitHub.
4. For generated inventories, policy defaults or baseline flag tables, edit
   the source of the values, then run `just docs-sync` and inspect the diff.
5. Check prose and code examples on GitHub and in the local preview. Test
   navigation, search, keyboard focus, a narrow screen and both color schemes.
   Use [the replication guide](replication.md) for changes to reported counts.

## Check the result

- `just docs-check` checks generated sections and release metadata.
- `just docs-build` performs a clean build, checks links, anchors and assets
  in the rendered HTML, and replaces only the generated site directory.
- `uv run --locked python -m pytest -q tests/test_study_reproduction.py tests/test_documentation.py`
  checks the small synthetic archive and the public documentation contracts.
  These tests run without the research ZIP or a model.
- `uvx --from cffconvert==2.0.0 cffconvert --validate` validates `CITATION.cff`.

## Publish with GitHub Pages

A local build and the read-only CI check leave the public site unchanged.
The deployable directory is `build/docs/tracegate/`. Inspect its contents
before publishing. Do not upload the checkout or the parent `build/` directory.

When the maintainers choose to publish, configure **Settings → Pages →
Source → GitHub Actions**. Follow GitHub's
[custom Pages workflow](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)
to build a reviewed revision with `just docs-build`, upload only the
deployable directory as the Pages artifact, and deploy that artifact through
the `github-pages` environment. The deploy job requires `pages: write` and
`id-token: write`. Keep pull-request checks read-only.

After deployment, check the project path, search, the replication page and
both LLM files before switching repository links to the hosted site.
Update `site_url` if the project moves to a different address.
