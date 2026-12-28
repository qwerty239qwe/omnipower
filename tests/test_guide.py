"""Runs every example in guide/ and checks the output shown below it.

After a change that moves the numbers: uv run python tests/test_guide.py
"""

import io
import re
from contextlib import redirect_stdout
from pathlib import Path

import pytest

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


if __name__ == "__main__":
    for page in PAGES:
        page.write_text(with_real_output(page), encoding="utf-8")
