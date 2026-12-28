import os
import sys

import pytest

os.environ["MPLBACKEND"] = "Agg"        # charts open no windows


@pytest.fixture(autouse=True)
def no_charts_left():
    yield
    if "matplotlib.pyplot" in sys.modules:
        sys.modules["matplotlib.pyplot"].close("all")
