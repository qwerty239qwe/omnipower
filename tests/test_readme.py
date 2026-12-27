import re
from pathlib import Path

import numpy as np
import pandas as pd


def test_examples_run():
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", readme, re.S)
    assert len(blocks) >= 5
    rng = np.random.default_rng(0)
    names = {"taxa_table": pd.DataFrame(rng.negative_binomial(2, .05, (30, 25))),
             "mets_table": pd.DataFrame(rng.lognormal(size=(30, 40))),
             "gene_table": pd.DataFrame(rng.negative_binomial(2, .05, (30, 12)), columns=[
                 "IFIT1", "ISG15", "MX1", "CDK1", "CCNB1", "MKI67", *"ABCDEF"]),
             "cell_table": rng.poisson(1, (200, 30)), "donor": np.repeat(np.arange(10), 20),
             "groups": ["case", "control"] * 15,
             "repeat_table": pd.DataFrame(rng.lognormal(size=(30, 40))),
             "visit": ["after", "before"] * 15, "person": np.repeat(np.arange(15), 2)}
    for block in blocks:
        exec(block, names)
    assert 95 <= names["people"]("underlying") <= 110
    assert 45 <= names["people"]("observed") <= 55
