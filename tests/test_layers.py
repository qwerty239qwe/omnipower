import numpy as np
import pytest

from omnipower.layers import LogNormal, Normal


def test_features_count_and_ids():
    assert Normal(features=12).n_features == 12
    assert Normal(features=12).ids is None
    assert Normal(features=["a", "b"]).ids == ("a", "b")
    assert LogNormal(cv=[0.3, 0.6]).n_features == 2


def test_array_like_ids_become_plain_strings():
    ids = Normal(features=np.array(["a", "b"])).ids
    assert ids == ("a", "b") and all(type(i) is str for i in ids)


def test_lognormal_has_requested_cv():
    z = np.random.default_rng(0).standard_normal((200_000, 1))
    x = LogNormal(cv=0.6).sample(z)
    assert (x > 0).all() and abs(x.std() / x.mean() - 0.6) < 0.02


def test_normal_scales():
    assert Normal(mean=5, sd=2).sample(np.array([[1.0]]))[0, 0] == 7


@pytest.mark.parametrize("make", [
    lambda: Normal(sd=0), lambda: LogNormal(cv=-1), lambda: Normal(mean=np.nan),
    lambda: Normal(features=0), lambda: Normal(features=["a", "a"]),
    lambda: Normal(features="abc"), lambda: Normal(features=2.5),
    lambda: Normal(sd=[1, 2], features=3)])
def test_bad_layers(make):
    with pytest.raises(ValueError):
        make()
