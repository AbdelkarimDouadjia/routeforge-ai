import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import m3_external
    return m3_external


def test_finite_bounds(study):
    assert study.sample_interval(2, 5, 3, []) == (.4, 1)
    assert study.sample_interval(2, 5, 3, [0, .5, 1]) == (.7, .7)
    assert study.direction(.5, .9) == 0
    assert study.direction(.1, .49) == -1
    with pytest.raises(ValueError):
        study.sample_interval(0, 5, 1, [1, 1])


def test_missing_losses_and_refusal(study):
    d = study.evidence(np.zeros(50), np.random.default_rng(4))
    assert d["refused"][0] == d["bounds"][0]
    assert d["missing"][1] == d["refused"][1] == 24
    assert d["missing"][0][1] < .5


def test_menu_never_uses_counterfactual_updates(study):
    q = np.array([[1., .1], [.2, 0.], [1., 1.]])
    def choose():
        return study.menu(q, np.ones_like(q), [0], [1, 2], np.zeros_like(q))
    before = choose()
    q[1, 1] = 100
    after = choose()
    for key in ("fixed", "cheap", "greedy", "ridge"):
        np.testing.assert_array_equal(before[key], after[key])
    assert after["oracle"][0] == 1


def test_screen(study):
    from m3_screen import overlap
    target = {1: " ONE  two", 2: "a b c d e f g h i j"}
    assert overlap(target, [(None, "one Two"), (None, "a b c d e f g h i k")]) == {1, 2}
