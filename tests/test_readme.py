"""The README is short, its examples run and print what it shows, and its links lead somewhere."""

import io
import re
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

import omnipower as op

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
SITE = "https://omnipower.readthedocs.io/en/latest/"


def test_examples_print_what_it_shows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pd.DataFrame(np.random.default_rng(0).negative_binomial(3, .03, (20, 40))).add_prefix("G").to_csv("counts.csv")
    examples = re.findall(r"```python\n(.*?)```\n(?:\n```text\n(.*?)```)?", README, re.S)
    assert sum(bool(shown) for _, shown in examples) >= 2
    names = {}
    for code, shown in examples:
        out = io.StringIO()
        with redirect_stdout(out):
            exec(code, names)
        start = shown.removesuffix("...\n")      # the rest was cut
        assert out.getvalue().startswith(start) if start != shown else shown in ("", out.getvalue())
    assert (tmp_path / "power.png").exists()


def test_is_short_and_leads_to_the_guide():
    assert len(README.splitlines()) <= 120
    links = re.findall(r"\]\(([^)]+)\)", README)
    assert all(link.startswith("https://") for link in links)       # PyPI shows the README without the other files
    pages = {link.removeprefix(SITE) for link in links if link.startswith(SITE)}
    assert {"first-plan/", "limits/", "img/protein-power.svg"} <= pages
    for page in pages:
        assert (ROOT / "docs" / page).exists() or (ROOT / f"docs/{page[:-1]}.md").exists(), page


def test_quoted_numbers_are_current():
    accuracy = " ".join((ROOT / "docs/accuracy.md").read_text(encoding="utf-8").split())
    for page in (README, (ROOT / "docs/index.md").read_text(encoding="utf-8")):
        text = " ".join(page.split())
        average, comparisons = re.search(r"([\d.]+) percentage points on average.*?(\d+) comparisons", text).groups()
        assert f"Over {comparisons} comparisons, the average error was {average} percentage points" in accuracy
        assert f"{len(op.list_references())} public datasets" in text
