# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pyyaml>=6.0",
#     "markdown>=3.5",
# ]
# ///
"""Build the PhysicsofLearning knowledge graph into a static site.

Usage:
    python KnowledgeGraph/build.py            # validate + build into KnowledgeGraph/site
    python KnowledgeGraph/build.py --check    # validate only
    python KnowledgeGraph/build.py --serve    # build, then serve site/ on localhost:8000

Each concept lives in concepts/<id>.yaml. Its content is either a Markdown file
(rendered to HTML) or a marimo notebook.

Notebooks are linked to molab (https://molab.marimo.io), which opens them straight
from the public GitHub repo, so the build never runs them. Add `export: static` or
`export: wasm` under a concept's `content:` to export that notebook into this site
instead (needs marimo and the notebook's dependencies).

Cross-references: in a concept page, an italic phrase (*Like This*) that matches a
concept's title, the part of its title before " (" or " — ", or one of its `aliases`
becomes a link to that concept. `--check` warns about italic names under a
"Where it shows up" heading that match no concept.

Node size in the graph grows with a concept's connections (plus a bump for
notebooks); set `size: <number>` in a concept's YAML to override it.

Papers live in papers.yaml: each has an id, title, authors, year, an optional url,
and `used_by`, the concepts it feeds into. The site shows them as an optional
outer ring of nodes ("include papers"); they never enter learning plans.
"""

from __future__ import annotations

import argparse
import functools
import html
import http.server
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import urllib.parse
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

import markdown
import yaml

ROOT = Path(__file__).resolve().parent  # KnowledgeGraph/
REPO = ROOT.parent
CONCEPTS_DIR = ROOT / "concepts"
PAPERS_FILE = ROOT / "papers.yaml"
TEMPLATE_DIR = ROOT / "site_template"
DEFAULT_OUT = ROOT / "site"

EDGE_TYPES = {"hard", "soft"}
EXPORT_MODES = {"wasm", "static"}
ALLOWED_KEYS = {"id", "title", "summary", "tags", "prerequisites", "content", "goals", "resources", "size", "aliases"}
PAPER_KEYS = {"id", "title", "authors", "year", "url", "used_by"}
MOLAB = "https://molab.marimo.io/github/"


class BuildError(Exception):
    pass


# --------------------------------------------------------------------------- #
# Loading & validation
# --------------------------------------------------------------------------- #
def load_concepts() -> dict[str, dict]:
    errors: list[str] = []
    concepts: dict[str, dict] = {}

    for path in sorted(CONCEPTS_DIR.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as e:
            errors.append(f"{path.name}: invalid YAML: {e}")
            continue

        cid = data.get("id")
        if cid != path.stem:
            errors.append(f"{path.name}: id '{cid}' must match filename '{path.stem}'")
            continue
        unknown = set(data) - ALLOWED_KEYS
        if unknown:
            errors.append(f"{cid}: unknown keys {sorted(unknown)}")
        if not data.get("title"):
            errors.append(f"{cid}: missing 'title'")

        data.setdefault("summary", "")
        data["tags"] = data.get("tags") or []
        data["prerequisites"] = data.get("prerequisites") or []
        data["goals"] = data.get("goals") or []
        data["resources"] = data.get("resources") or []
        data["content"] = data.get("content") or {}
        data["aliases"] = data.get("aliases") or []
        if not all(isinstance(a, str) and a.strip() for a in data["aliases"]):
            errors.append(f"{cid}: aliases must be a list of non-empty strings")

        for p in data["prerequisites"]:
            if not isinstance(p, dict) or "id" not in p:
                errors.append(f"{cid}: each prerequisite needs an 'id'")
                continue
            p.setdefault("type", "hard")
            p.setdefault("reason", "")
            if p["type"] not in EDGE_TYPES:
                errors.append(f"{cid}: prerequisite '{p['id']}' has type '{p['type']}', expected hard|soft")

        content = data["content"]
        kinds = [k for k in ("markdown", "notebook") if k in content]
        if len(kinds) > 1:
            errors.append(f"{cid}: content must have only one of 'markdown' or 'notebook'")
        for k in kinds:
            target = (ROOT / content[k]).resolve()
            if not target.is_file():
                errors.append(f"{cid}: content.{k} file not found: {content[k]}")
        if "export" in content and content["export"] not in EXPORT_MODES:
            errors.append(f"{cid}: content.export must be one of {sorted(EXPORT_MODES)}")
        if "export" in content and "notebook" not in content:
            errors.append(f"{cid}: content.export only applies to notebooks")
        size = data.get("size")
        if size is not None and (isinstance(size, bool) or not isinstance(size, (int, float)) or size <= 0):
            errors.append(f"{cid}: size must be a positive number, got {size!r}")

        concepts[cid] = data

    for cid, c in concepts.items():
        seen = set()
        for p in c["prerequisites"]:
            pid = p.get("id")
            if pid not in concepts:
                errors.append(f"{cid}: prerequisite '{pid}' does not exist")
            if pid == cid:
                errors.append(f"{cid}: lists itself as a prerequisite")
            if pid in seen:
                errors.append(f"{cid}: prerequisite '{pid}' listed twice")
            seen.add(pid)

    if errors:
        raise BuildError("\n".join(errors))

    graph = {cid: [p["id"] for p in c["prerequisites"]] for cid, c in concepts.items()}
    try:
        tuple(TopologicalSorter(graph).static_order())
    except CycleError as e:
        cycle = " -> ".join(e.args[1])
        raise BuildError(f"prerequisite cycle: {cycle}") from None

    return concepts


def load_papers(concepts: dict[str, dict]) -> list[dict]:
    if not PAPERS_FILE.is_file():
        return []
    try:
        data = yaml.safe_load(PAPERS_FILE.read_text(encoding="utf-8")) or []
    except yaml.YAMLError as e:
        raise BuildError(f"{PAPERS_FILE.name}: invalid YAML: {e}") from None
    if not isinstance(data, list):
        raise BuildError(f"{PAPERS_FILE.name}: must be a list of papers")

    errors: list[str] = []
    papers: list[dict] = []
    seen: set[str] = set()
    for i, p in enumerate(data):
        if not isinstance(p, dict) or not p.get("id"):
            errors.append(f"{PAPERS_FILE.name}: entry {i + 1} needs an 'id'")
            continue
        pid = p["id"]
        unknown = set(p) - PAPER_KEYS
        if unknown:
            errors.append(f"paper {pid}: unknown keys {sorted(unknown)}")
        if pid in seen:
            errors.append(f"paper {pid}: listed twice")
        if pid in concepts:
            errors.append(f"paper {pid}: id clashes with a concept")
        seen.add(pid)
        if not p.get("title"):
            errors.append(f"paper {pid}: missing 'title'")
        url = p.get("url")
        if url is not None and not isinstance(url, str):
            errors.append(f"paper {pid}: url must be a string")
        used_by = p.get("used_by") or []
        if not used_by:
            errors.append(f"paper {pid}: 'used_by' must list at least one concept")
        for cid in used_by:
            if cid not in concepts:
                errors.append(f"paper {pid}: used_by concept '{cid}' does not exist")
        if len(set(used_by)) != len(used_by):
            errors.append(f"paper {pid}: a concept is listed twice in used_by")
        authors, year = str(p.get("authors") or "").strip(), p.get("year")
        papers.append({
            "id": pid,
            "title": p.get("title", ""),
            "authors": authors,
            "year": year,
            "url": url,
            "label": " ".join(str(x) for x in (authors, year) if x) or p.get("title", pid),
            "used_by": list(used_by),
        })

    if errors:
        raise BuildError("\n".join(errors))
    return papers


# --------------------------------------------------------------------------- #
# Markdown rendering (math-safe)
# --------------------------------------------------------------------------- #
_MATH_RE = re.compile(r"(\$\$.+?\$\$|\$[^$\n]+?\$)", re.DOTALL)


def _norm(name: str) -> str:
    return " ".join(name.lower().split())


def concept_names(concepts: dict[str, dict]) -> dict[str, str]:
    """Map every name a page may use for a concept (normalized) to its id."""
    names: dict[str, str] = {}
    for cid, c in concepts.items():
        title = c["title"]
        for name in (title, title.split(" (")[0], title.split(" — ")[0], *c["aliases"]):
            names.setdefault(_norm(name), cid)
    return names


_EM_RE = re.compile(r"<em>(.+?)</em>")
_SHOWS_UP_RE = re.compile(r"^##+\s*Where it (?:shows up|goes next).*?$(.*?)(?=^#|\Z)", re.M | re.S | re.I)
_ITALIC_RE = re.compile(r"(?<![*\w])\*([^*\n]+?)\*(?![*\w])")


def check_crossrefs(concepts: dict[str, dict]) -> list[str]:
    """Italic names in 'Where it shows up' sections that match no concept."""
    names = concept_names(concepts)
    warnings = []
    for cid, c in concepts.items():
        if "markdown" not in c["content"]:
            continue
        text = (ROOT / c["content"]["markdown"]).read_text(encoding="utf-8")
        for section in _SHOWS_UP_RE.findall(text):
            for name in _ITALIC_RE.findall(section):
                if _norm(name) not in names:
                    warnings.append(f"{cid}: '*{name}*' under 'Where it shows up' matches no concept")
    return warnings


def render_markdown(text: str, links: dict[str, str] | None = None, self_id: str | None = None) -> str:
    """Render Markdown, shielding $...$ / $$...$$ so KaTeX sees the raw TeX.

    links maps normalized concept names to hrefs; matching <em> phrases become links.
    """
    stash: list[str] = []

    def _stash(m: re.Match) -> str:
        stash.append(m.group(0))
        return f"KGMATH{len(stash) - 1}KGMATH"

    shielded = _MATH_RE.sub(_stash, text)
    out = markdown.markdown(shielded, extensions=["fenced_code", "tables", "toc"])
    if links:
        def _link(m: re.Match) -> str:
            target = links.get(_norm(html.unescape(m.group(1))))
            if target is None or target[0] == self_id:
                return m.group(0)
            return f'<a class="xref" href="{html.escape(target[1])}">{m.group(0)}</a>'
        out = _EM_RE.sub(_link, out)
    return re.sub(r"KGMATH(\d+)KGMATH", lambda m: html.escape(stash[int(m.group(1))], quote=False), out)


PAGE_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.css">
<link rel="stylesheet" href="../style.css">
</head>
<body class="doc">
<nav class="doc-nav"><a href="../index.html#concept={id}">&larr; Back to graph</a></nav>
<article class="doc-body">
{body}
</article>
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/contrib/auto-render.min.js"></script>
<script>
renderMathInElement(document.body, {{
  delimiters: [
    {{left: "$$", right: "$$", display: true}},
    {{left: "$", right: "$", display: false}}
  ],
  throwOnError: false
}});
</script>
</body>
</html>
"""

PLACEHOLDER_TEMPLATE = """<h1>{title}</h1>
<p>This concept is covered by the marimo notebook <code>{rel}</code>, but it has not been exported into this site yet.</p>
<p>{source_link}</p>
<p>To include it, install marimo and rebuild:</p>
<pre><code>python KnowledgeGraph/build.py   # or: --marimo-cmd "uvx marimo"</code></pre>
<p>Or run it locally: <code>marimo edit "{rel}"</code></p>
"""


# --------------------------------------------------------------------------- #
# Notebook export
# --------------------------------------------------------------------------- #
def detect_marimo(cmd: str | None) -> list[str] | None:
    if cmd:
        return shlex.split(cmd)
    if shutil.which("marimo"):
        return ["marimo"]
    if importlib.util.find_spec("marimo"):
        return [sys.executable, "-m", "marimo"]
    if shutil.which("uvx"):
        return ["uvx", "marimo"]
    return None


@functools.cache
def github_repo() -> str | None:
    """'owner/repo' of the origin remote, if it is on GitHub."""
    try:
        url = subprocess.run(
            ["git", "-C", str(REPO), "remote", "get-url", "origin"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    m = re.match(r"(?:https://github\.com/|git@github\.com:)(.+?)(?:\.git)?/?$", url)
    return m.group(1) if m else None


def github_blob_base() -> str | None:
    repo = github_repo()
    return f"https://github.com/{repo}/blob/main/" if repo else None


def molab_base() -> str | None:
    repo = github_repo()
    return f"{MOLAB}{repo}/blob/main/" if repo else None


def node_size(c: dict, degree: int) -> float:
    """Scale factor for a node: the YAML `size` override, else grows with connections."""
    if c.get("size") is not None:
        return float(c["size"])
    scale = 1 + 0.08 * degree + (0.25 if "notebook" in c["content"] else 0)
    return round(min(scale, 1.8), 3)


def export_notebook(nb: Path, out_dir: Path, mode: str, marimo: list[str], sandbox: bool) -> bool:
    # Start clean so a failed export never leaves a half-written directory behind.
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    if mode == "wasm":
        cmd = [*marimo, "export", "html-wasm", str(nb), "-o", str(out_dir), "--mode", "run", "--force"]
    else:
        cmd = [*marimo, "export", "html", str(nb), "-o", str(out_dir / "index.html"), "--force"]
        if sandbox:
            cmd.append("--sandbox")
    print("  $", " ".join(shlex.quote(c) for c in cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not (out_dir / "index.html").exists():
        err = result.stderr.strip()
        print(f"  ! export failed ({result.returncode}):\n{err[-1500:]}", file=sys.stderr)
        if "uv must be installed" in err:
            print("  hint: html-wasm export needs uv on PATH (pip install uv)", file=sys.stderr)
        elif "ModuleNotFoundError" in err:
            print("  hint: static export runs the notebook; install its deps or pass --sandbox", file=sys.stderr)
        shutil.rmtree(out_dir, ignore_errors=True)
        return False
    (out_dir / "CLAUDE.md").unlink(missing_ok=True)  # marimo's AI-assistant file; not site content
    return True


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def build(concepts: dict[str, dict], papers: list[dict], out: Path, args: argparse.Namespace) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for item in TEMPLATE_DIR.iterdir():
        if item.is_file():
            shutil.copy2(item, out / item.name)

    def exported(c: dict) -> bool:
        return "notebook" in c["content"] and (args.static_notebooks or "export" in c["content"])

    gh_base, molab = github_blob_base(), molab_base()
    linked = [cid for cid, c in concepts.items() if "notebook" in c["content"] and not exported(c)]
    if linked and molab is None:
        raise BuildError("notebooks link to molab, which needs a GitHub 'origin' remote; "
                         f"add one or set content.export for: {', '.join(linked)}")

    marimo = None
    if not args.skip_notebooks and any(exported(c) for c in concepts.values()):
        marimo = detect_marimo(args.marimo_cmd)
        if marimo is None:
            print("! marimo not found; exported notebook concepts will get placeholder pages "
                  "(use --marimo-cmd to point at it)", file=sys.stderr)

    degree = {cid: 0 for cid in concepts}
    for cid, c in concepts.items():
        for p in c["prerequisites"]:
            degree[cid] += 1
            degree[p["id"]] += 1

    # Concept pages live in concepts/; markdown concepts link to their sibling page,
    # notebook (and content-less) concepts to the graph with that concept selected.
    links = {
        name: (cid, f"{cid}.html" if "markdown" in concepts[cid]["content"] else f"../index.html#concept={cid}")
        for name, cid in concept_names(concepts).items()
    }

    nodes, edges = [], []
    for cid, c in concepts.items():
        content = c["content"]
        href, kind, source, host = None, None, None, None
        core = False  # a notebook living in Core_Concepts/ sits at the centre of the graph

        if "markdown" in content:
            kind = "markdown"
            md_path = (ROOT / content["markdown"]).resolve()
            page = out / "concepts" / f"{cid}.html"
            page.parent.mkdir(parents=True, exist_ok=True)
            page.write_text(
                PAGE_TEMPLATE.format(title=html.escape(c["title"]), id=cid,
                                     body=render_markdown(md_path.read_text(encoding="utf-8"), links, cid)),
                encoding="utf-8",
            )
            href = f"concepts/{cid}.html"
            host = "local"

        elif "notebook" in content:
            kind = "notebook"
            nb = (ROOT / content["notebook"]).resolve()
            rel = nb.relative_to(REPO).as_posix()
            core = nb.relative_to(REPO).parts[0] == "Core_Concepts"
            if gh_base:
                source = gh_base + urllib.parse.quote(rel)
            nb_dir = out / "notebooks" / cid
            index = nb_dir / "index.html"

            if not exported(c):
                href = molab + urllib.parse.quote(rel)
                host = "molab"
                shutil.rmtree(nb_dir, ignore_errors=True)  # drop any earlier local export
                print(f"- {cid}: linked to molab")
                nodes.append(node_entry(c, cid, kind, href, source, host, node_size(c, degree[cid]), core))
                continue

            mode = "static" if args.static_notebooks else content["export"]
            href = f"notebooks/{cid}/index.html"
            host = "local"

            fresh = (index.exists() and index.stat().st_mtime >= nb.stat().st_mtime
                     and not (nb_dir / ".placeholder").exists())
            if fresh and not args.force:
                print(f"- {cid}: notebook up to date")
            elif marimo is not None:
                print(f"- {cid}: exporting {rel} ({mode})")
                ok = export_notebook(nb, nb_dir, mode, marimo, args.sandbox)
                if ok:
                    (nb_dir / ".placeholder").unlink(missing_ok=True)
                else:
                    write_placeholder(nb_dir, c, cid, rel, source)
            elif not index.exists() or (nb_dir / ".placeholder").exists():
                write_placeholder(nb_dir, c, cid, rel, source)

        nodes.append(node_entry(c, cid, kind, href, source, host, node_size(c, degree[cid]), core))

    for cid, c in concepts.items():
        for p in c["prerequisites"]:
            edges.append({"source": p["id"], "target": cid, "type": p["type"], "reason": p["reason"]})

    notebooks_dir = out / "notebooks"
    if notebooks_dir.is_dir() and not any(notebooks_dir.iterdir()):
        notebooks_dir.rmdir()

    # Papers are kept apart from nodes/edges so learning plans and concept sizes ignore them.
    paper_edges = [{"source": p["id"], "target": cid} for p in papers for cid in p["used_by"]]
    paper_nodes = [{k: v for k, v in p.items() if k != "used_by"} for p in papers]

    graph = {"nodes": nodes, "edges": edges, "papers": paper_nodes, "paperEdges": paper_edges}
    (out / "graph.json").write_text(json.dumps(graph, indent=2), encoding="utf-8")
    # Also as a script so index.html works when opened via file:// (no fetch needed).
    (out / "graph.js").write_text("window.KG_DATA = " + json.dumps(graph) + ";\n", encoding="utf-8")
    print(f"Built {len(nodes)} concepts, {len(edges)} edges, "
          f"{len(paper_nodes)} papers ({len(paper_edges)} paper edges) -> {out}")


def node_entry(c: dict, cid: str, kind: str | None, href: str | None,
               source: str | None, host: str | None, size: float, core: bool = False) -> dict:
    return {
        "id": cid,
        "title": c["title"],
        "summary": c["summary"],
        "tags": c["tags"],
        "goals": c["goals"],
        "resources": c["resources"],
        "kind": kind,
        "href": href,
        "source": source,
        "host": host,
        "size": size,
        "core": core,
    }


def write_placeholder(nb_dir: Path, c: dict, cid: str, rel: str, source: str | None) -> None:
    nb_dir.mkdir(parents=True, exist_ok=True)
    link = f'<a href="{html.escape(source)}">View the notebook source on GitHub</a>' if source else ""
    body = PLACEHOLDER_TEMPLATE.format(title=html.escape(c["title"]), rel=html.escape(rel), source_link=link)
    page = PAGE_TEMPLATE.format(title=html.escape(c["title"]), id=cid, body=body)
    # Notebook pages live one level deeper than concept pages.
    page = page.replace('href="../', 'href="../../')
    (nb_dir / "index.html").write_text(page, encoding="utf-8")
    (nb_dir / ".placeholder").touch()
    print(f"- {cid}: wrote placeholder page")


class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    """Tell the browser not to cache, so a rebuild shows up on a plain reload."""

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def serve(out: Path, port: int) -> None:
    handler = functools.partial(NoCacheHandler, directory=str(out))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        print(f"Serving {out} at http://localhost:{port}  (Ctrl+C to stop)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory (default: KnowledgeGraph/site)")
    ap.add_argument("--check", action="store_true", help="validate concepts only, don't build")
    ap.add_argument("--serve", action="store_true", help="serve the site after building")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--force", action="store_true", help="re-export exported notebooks even if up to date")
    ap.add_argument("--skip-notebooks", action="store_true",
                    help="don't run marimo for exported notebooks (placeholders only)")
    ap.add_argument("--static-notebooks", action="store_true",
                    help="export every notebook into the site as static HTML instead of linking to molab")
    ap.add_argument("--sandbox", action="store_true",
                    help="pass --sandbox to static exports (uses each notebook's PEP 723 deps via uv)")
    ap.add_argument("--marimo-cmd", help='command used to run marimo, e.g. "uvx marimo"')
    args = ap.parse_args()

    try:
        concepts = load_concepts()
        papers = load_papers(concepts)
    except BuildError as e:
        print(f"Knowledge graph is invalid:\n{e}", file=sys.stderr)
        sys.exit(1)
    print(f"OK: {len(concepts)} concepts, acyclic; {len(papers)} papers")
    for w in check_crossrefs(concepts):
        print(f"warning: {w}", file=sys.stderr)
    if args.check:
        return

    out = args.out.resolve()
    try:
        build(concepts, papers, out, args)
    except BuildError as e:
        print(f"Build failed: {e}", file=sys.stderr)
        sys.exit(1)
    if args.serve:
        serve(out, args.port)


if __name__ == "__main__":
    main()
