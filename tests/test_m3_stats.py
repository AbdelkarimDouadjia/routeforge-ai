import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import m3_stats
    return m3_stats


def test_population_sanity_and_finite_uncertainty(study):
    assert .35 / (.35+.1*.65) == pytest.approx(.84337349)
    assert (.35-.5, 1-.065-.5) == pytest.approx((-.15, .435))
    y = np.r_[np.ones(350), np.zeros(65), np.full(585, np.nan)]
    lo, hi = study.marginal(y, .05)
    assert lo < .35 and hi > .935
    assert study.cp(0, 0, .0125) == (0., 1.)
    assert study.inversion_check() == 141


def test_indistinguishable_reports(study):
    a, b, c = [study.generate(case, 7, study.CONFIG) for case in study.CASES[:3]]
    for x in (b, c):
        for i in (0, 1, 2):
            np.testing.assert_array_equal(a[i], x[i])
        assert a[4] == -x[4]
    np.testing.assert_array_equal(a[3], 1-b[3])
    np.testing.assert_array_equal(a[3], c[3])


def test_recheck_all_rows_and_charge_failed_requests(study):
    cfg = dict(study.CONFIG, repeats=3)
    out = study.simulate(cfg)
    for case in out.values():
        for r in case["methods"].values():
            assert r["favor"] + r["retain"] + r["abstain"] == cfg["repeats"]
            assert r["answers"] <= r["requests"]
    assert out["inverted_harm"]["methods"]["missing_only"]["requests"] == 0
    assert out["inverted_harm"]["methods"]["all_rows"]["requests"] == 1500
    refused = out["refused_harm"]["methods"]["missing_only"]
    assert refused["answers"] == 0 and refused["mean_fee_usd"] == pytest.approx(.1)


def test_no_responses_do_not_force_decision(study):
    b = np.tile([0., 1.], 1000)
    y = np.full(len(b), np.nan)
    results = list(study.methods([1], b, y, y, study.CONFIG, None))
    for method, _, sign, _, _, _ in results:
        if method != "always_retain":
            assert sign == 0
