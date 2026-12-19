"""Refresh the standalone HTML fallback from the public STSRefs sources only."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "docs" / "refs"


def refresh(html):
    for ext, anchor, content in (
        ("css", '<link rel="stylesheet" href="../../../docs/refs/refs.css">',
         '<style>\n' + (REFS / "refs.css").read_text() + '</style>'),
        ("js", '<script src="../../../docs/refs/refs.js"></script>',
         '<script>\nif (!window.STSRefs) {\n' + (REFS / "refs.js").read_text() + '\n}\n</script>'),
    ):
        begin = f"<!-- Generated public STSRefs {ext} fallback -->"
        end = f"<!-- End STSRefs {ext} fallback -->"
        if begin in html:
            html = html[:html.index(begin)] + html[html.index(end) + len(end):].removeprefix("\n")
        if html.count(anchor) != 1:
            raise ValueError(f"Missing or duplicated STSRefs {ext} link")
        html = html.replace(anchor, f"{anchor}\n{begin}\n{content}\n{end}")
    return html


if __name__ == "__main__":
    page = HERE / "index.html"
    page.write_text(refresh(page.read_text()))
