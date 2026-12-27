"""Runs every example in guide/ and checks the output shown below it.

After a change that moves the numbers: uv run python tests/test_guide.py
"""

import inspect
import io
import re
from contextlib import redirect_stdout
from pathlib import Path

import pytest

import omnipower as op
from omnipower.comparison import comparison_design
from omnipower.questions import correlation_design

PAGES = sorted((Path(__file__).parents[1] / "guide").glob("*.md"))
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


def test_reference_names_everything():
    text = (PAGES[0].parent / "reference.md").read_text(encoding="utf-8")
    for design in (comparison_design, correlation_design):
        section = text.split(f"## plan_{design.__name__.removesuffix('_design')}")[1].split("\n## ")[0]
        for name, option in inspect.signature(design).parameters.items():
            assert option.kind is not option.KEYWORD_ONLY or f"`{name}`" in section, name
    for name in set(op.__all__) - {"CutoffResult"}:
        assert name in text, name


if __name__ == "__main__":
    for page in PAGES:
        page.write_text(with_real_output(page), encoding="utf-8")
