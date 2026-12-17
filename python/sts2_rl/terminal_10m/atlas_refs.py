"""Bundle the shared reference renderer. Keep private Steam assets separate."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "docs" / "refs"


def with_refs(template, out):
    overlay = out / "f5-local.js"
    scripts = '<script src="f5-local.js"></script>' if overlay.exists() else ""
    for path in (REFS / "refs.js", HERE / "atlas_refs.js"):
        scripts += f"<script>{path.read_text()}</script>"
    css = (REFS / "refs.css").read_text()
    return template.replace("<style>", f"<style>{css}</style>\n<style>", 1).replace(
        "<script>", scripts + "<script>", 1)
