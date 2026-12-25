import time

import numpy as np
import pandas as pd
import pytest

from omnipower import LogNormal, Normal, plan_correlation

RNG = np.random.default_rng


def correlated(n, p, r, rng):
    return np.sqrt(r) * rng.standard_normal((n, 1)) + np.sqrt(1 - r) * rng.standard_normal((n, p))


def test_recovers_parameters():
    z = RNG(0).standard_normal((5000, 3))
    a = Normal.from_pilot(z * [1, 2, 3] + [10, 20, 30])
    assert a.sd == pytest.approx([1, 2, 3], rel=.05) and a.mean == pytest.approx([10, 20, 30], rel=.05)
    cv = np.array([.3, .6, 1.2])
    b = LogNormal.from_pilot(7 * np.exp(np.sqrt(np.log1p(cv**2)) * z))
    assert b.cv == pytest.approx(cv, rel=.07)


def test_groups_are_removed():
    z = RNG(0).standard_normal((400, 2))
    groups = np.repeat(["case", "control"], 200)
    shifted = z + 5 * (groups == "case")[:, None]
    clean, raw = Normal.from_pilot(shifted, groups=groups), Normal.from_pilot(shifted)
    assert clean.sd == pytest.approx([1, 1], rel=.1) and (raw.sd > 2).all()
    assert abs(clean.correlation([0])[1, 0]) < .15 and raw.correlation([0])[1, 0] > .5


def test_correlation_survives():
    layer = Normal.from_pilot(correlated(2000, 5, .6, RNG(0)))
    off = ~np.eye(5, dtype=bool)
    assert np.abs(layer.correlation(np.arange(5))[off] - .6).max() < .06
    drawn = np.corrcoef(layer.normals(200_000, RNG(1)).T)
    assert np.abs(drawn - layer.correlation(np.arange(5))).max() < .01


def test_small_pilots_are_shrunk():
    z = RNG(0).standard_normal((10, 50))
    off = ~np.eye(50, dtype=bool)
    ours = Normal.from_pilot(z).correlation(np.arange(50))[off]
    assert np.sqrt((ours**2).mean()) < .5 * np.sqrt((np.corrcoef(z.T)[off]**2).mean())


def test_pandas_tables():
    z = RNG(0).standard_normal((30, 2))
    x = Normal.from_pilot(pd.DataFrame(z, columns=["IL6", "TNF"]),
                          groups=pd.Series(["a", "b"] * 15))
    y = LogNormal.from_pilot(pd.DataFrame(np.exp(z), columns=["m1", "m2"]))
    study = plan_correlation(x, y, pairs={("IL6", "m2"): .5})
    assert study.estimate_power(30, simulations=20).by_cutoff[None].n_targets == 1
    assert Normal(features=pd.Index(["a", "b"])).ids == ("a", "b")


def test_far_more_features_than_samples():
    start = time.perf_counter()
    layer = Normal.from_pilot(RNG(0).standard_normal((20, 2000)))
    layer.normals(100, RNG(1))
    assert time.perf_counter() - start < 5


GOOD = np.exp(RNG(0).standard_normal((12, 3)))


def table(**changes):
    t = pd.DataFrame(GOOD, columns=["a", "b", "c"])
    return t.assign(**changes)


@pytest.mark.parametrize("cls, args, message", [
    (Normal, (table(b=np.nan),), "missing.*: column.* b"),
    (Normal, (table(b=.1),), "no variation.*: column.* b"),
    (LogNormal, (table(b=.1),), "no variation.*: column.* b"),
    (LogNormal, (table(c=0),), "above zero.*: column.* c"),
    (Normal, (table(c="x"),), "only numbers"),
    (Normal, (GOOD[:3],), "at least 4 samples"),
    (Normal, (GOOD[:, 0],), "samples x features"),
    (Normal, (GOOD, ["a"] * 5), "one label per sample"),
    (Normal, (GOOD, ["a"] * 11 + ["lonely"]), "'lonely' has only one")])
def test_errors(cls, args, message):
    with pytest.raises(ValueError, match=message):
        cls.from_pilot(*args)
