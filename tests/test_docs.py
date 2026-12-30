"""Runs every example in docs/ and checks the output shown below it.

After a change that moves the numbers: uv run python tests/test_docs.py
"""

import io
import re
from contextlib import redirect_stdout
from pathlib import Path

import pytest

import omnipower as op

PAGES = sorted((Path(__file__).parents[1] / "docs").glob("*.md"))
BLOCK = re.compile(r"(```python\n(.*?)```\n)(\n```text\n(.*?)```\n)?", re.S)


def with_real_output(page):
    names = {}

    def run(match):
        out = io.StringIO()
        with redirect_stdout(out):
            exec(match[2], names)
        return match[1] + (f"\n```text\n{out.getvalue()}```\n" if out.getvalue() else "")

    return BLOCK.sub(run, page.read_text(encoding="utf-8"))


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
def test_examples_print_what_the_page_shows(page):
    assert with_real_output(page) == page.read_text(encoding="utf-8")


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
def test_examples_fit_the_width_of_the_page(page):
    code = "".join(match[2] for match in BLOCK.finditer(page.read_text(encoding="utf-8")))
    assert [line for line in code.splitlines() if len(line) > 80] == []


def test_flowchart_names_real_functions_and_pages():
    docs = Path(__file__).parents[1] / "docs"
    chart = re.search(r"```mermaid\n(.*?)```", (docs / "index.md").read_text(encoding="utf-8"), re.S)[1]
    functions = set(re.findall(r"(?:from|plan|shrink|estimate)_\w+", chart))
    assert len(functions) == 8
    for name in functions:
        assert any(hasattr(place, name) for place in (op, op.RNASeq, op.Study)), name
    links = re.findall(r'click \w+ "([\w-]+)/#?([\w-]*)"', chart)
    assert len(links) == chart.count("click ")
    for page, section in links:
        headings = re.findall(r"^#+ (.*)", (docs / f"{page}.md").read_text(encoding="utf-8"), re.M)
        assert section in ["", *(re.sub(r"\W+", "-", h.lower()).strip("-") for h in headings)], (page, section)


if __name__ == "__main__":
    for page in PAGES:
        page.write_text(with_real_output(page), encoding="utf-8", newline="\n")
