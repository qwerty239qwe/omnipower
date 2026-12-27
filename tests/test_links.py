import numpy as np
import pytest

from omnipower import LogNormal, Normal, plan_correlation
from omnipower.questions import latent
from omnipower.simulation import draw

RNG = np.random.default_rng


def normals(design, n=200_000):
    """Correlations of the simulated normals, x features first, and the links."""
    population, _, chosen = design.truth(RNG(1))
    shape = design.x.n_features, design.y.n_features
    return np.corrcoef(np.hstack(population.draw(n, RNG(0))).T), chosen.reshape(shape)


def test_old_answers_are_unchanged():
    a, b = LogNormal(cv=.6, features=30), Normal(features=40)
    studies = [
        plan_correlation(a, b, rho=.5),
        plan_correlation(b, a, rho=-.5, partner_fraction=.2, reliability=(.8, .9),
                         effect_scale="underlying"),
        plan_correlation(a, b, pairs={("X1", "Y2"): .6, ("X3", "Y1"): -.4}, correction="holm")]
    got = [s.estimate_power(40, simulations=50, seed=4) for s in studies]
    assert [(r.power, r.fdr, r.fwer) for r in got] == pytest.approx(
        np.array([(.16, .03, .04), (.2 / 3, .25 / 3, .1), (.18, .02, .02)]))


@pytest.mark.parametrize("sizes", [(1, 20), (20, 1)])
def test_one_feature_with_ten_partners(sizes):
    d = plan_correlation(*(Normal(features=k) for k in sizes), rho=.4, partners=10).design
    r, chosen = normals(d)
    p = sizes[0]
    assert chosen.sum() == d.n_targets() == 10
    assert np.abs(r[:p, p:] - latent(.4) * chosen).max() < .01
    # Partners follow the same feature, so they correlate with each other; others do not.
    many = chosen.ravel()
    within = r[1:, 1:] if p == 1 else r[:20, :20]
    want = np.where(np.outer(many, many), latent(.4)**2, 0)
    assert np.abs((within - want)[~np.eye(20, dtype=bool)]).max() < .01


def test_shared_partners_keep_every_link_exact():
    d = plan_correlation(Normal(features=10), Normal(features=30), rho=.4, partner_fraction=.8,
                         partners=9).design
    r, chosen = normals(d)
    assert chosen.sum() == 72 and set(chosen.sum(0)) == {2, 3}      # dealt evenly
    assert np.abs(r[:10, 10:] - latent(.4) * chosen).max() < .01


def test_named_links_may_share_partners():
    pairs = {("X1", "Y1"): .5, ("X1", "Y2"): -.4, ("X2", "Y1"): .3, ("X3", "Y3"): .6}
    r, _ = normals(plan_correlation(Normal(features=4), Normal(features=4), pairs=pairs).design)
    want = np.zeros((4, 4))
    for (a, b), rho in pairs.items():
        want[int(a[1]) - 1, int(b[1]) - 1] = latent(rho)
    assert np.abs(r[:4, 4:] - want).max() < .01


def test_swapping_layers_changes_nothing():
    a, b = Normal(), Normal(features=40)
    x, y = (plan_correlation(*layers, rho=.5, partners=5).estimate_power(50)
            for layers in ((a, b), (b, a)))
    assert x.power == pytest.approx(y.power, abs=.03)


def test_impossible_links():
    a = Normal(features=5)
    pairs = {(f"X{i}", f"Y{j}"): .8 for i in range(1, 6) for j in range(1, 6)}
    with pytest.raises(ValueError, match="cannot all exist together"):
        plan_correlation(a, a, pairs=pairs)
    with pytest.raises(ValueError, match="cannot all exist together"):
        plan_correlation(a, a, rho=.8, partner_fraction=1, partners=5)


def test_more_partners_need_fewer_people():
    a, b = Normal(), Normal(features=100)
    few, many = (plan_correlation(a, b, rho=.4, partners=k).estimate_power(70, simulations=400)
                 for k in (1, 20))
    assert many.power > few.power + .15


def test_the_one_partner_assumption_is_reported():
    a, b = Normal(), Normal(features=50)
    r = plan_correlation(a, b, rho=.6).estimate_sample_size(simulations=200)
    assert any("one partner" in note and "With 10 each" in note for note in r.notes)
    r = plan_correlation(a, b, rho=.6, partners=2).estimate_sample_size(simulations=50)
    assert not any("one partner" in note for note in r.notes)


def test_draw_marks_the_chosen_links():
    d = plan_correlation(Normal(), Normal(features=6), rho=.4, partners=3).design
    *_, null, effect, chosen = draw(d, 20, RNG(0), RNG(1))
    assert (chosen == ~null).all() and set(effect[chosen]) == {.4}


def test_old_pilot_and_count_answers_are_unchanged():
    from omnipower import Counts
    r = np.random.default_rng(3)
    shared = r.standard_normal((30, 1))
    table = np.exp(shared * .6 + r.standard_normal((30, 20)) * .6)
    pilot = plan_correlation(LogNormal.from_pilot(table), Normal(features=15), rho=.6,
                             partner_fraction=.2, partners=3)
    counts = plan_correlation(Counts(mean=40, dispersion=.4, features=12),
                              LogNormal(cv=.5, features=10), rho=.6, effect_scale="underlying",
                              partner_fraction=.3)
    got = [s.estimate_power(50, simulations=200, seed=4) for s in (pilot, counts)]
    assert [(g.power, g.fdr) for g in got] == pytest.approx(
        np.array([(.8988888888888888, .06122736985236986), (.8633333333333333, .04566666666666666)]))
    found = plan_correlation(Normal(), Normal(features=5)).estimate_detectable_effect(
        40, simulations=200)
    assert (found.effect, found.power) == pytest.approx((.53462109375, .805))
