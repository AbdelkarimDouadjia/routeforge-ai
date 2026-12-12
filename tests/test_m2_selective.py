import sys
from pathlib import Path
import numpy as np
import pytest
from routeforge.evaluation.selective import audit


def check(b,c,**kwargs):
    opts = dict(budget=0,rng=np.random.default_rng(42), adjudicate=None,
                independent=True, trusted=True, shifted=False,hurdle=0.)
    return audit(b,c,**(opts|kwargs))


def test_opposite_hidden_worlds_are_observationally_identical():
    b = np.full(1000,.5)
    c = np.r_[np.ones(350),np.zeros(65),np.full(585,np.nan)]
    estimate = check(b,c)
    assert estimate.lower <= -.15 and estimate.upper >= .435
    assert estimate.recommendation == "insufficient_support"
    for hidden, decision in [(0,"retain_baseline"), (1,"favor_challenger")]:
        result = check(b,c,budget=585,adjudicate=lambda ids:(np.zeros(len(ids)),np.full(len(ids),hidden)))
        assert result.recommendation == decision
        assert result.responses == result.initial_missing == 585


def test_audit_cannot_silently_drop_unanswered_or_override_known_scores():
    missing = np.full(1000,np.nan)
    e = check(np.full(1000,.5),missing,budget=1000,fee=.1,
              adjudicate=lambda ids:(np.zeros(1000),np.where(ids<400,1.,np.nan)))
    assert e.recommendation=="unresolved_feedback"
    assert e.requests==1000 and e.responses==400 and e.cost==100
    assert e.lower <= -.1 and e.upper >= .5


def test_shift_clusters_untrusted_and_comparison_penalty():
    b,c = np.zeros(500),np.ones(500)
    for reason in (dict(shifted=True),dict(independent=False),dict(trusted=False)):
        assert check(b,c,**reason).lower == -1
    assert check(b,c,comparisons=10).lower < check(b,c).lower
    assert check(b,c,hurdle=.95).recommendation=="collect_more"
    with pytest.raises(ValueError):
        check(b,c*2)


def test_partial_or_double_missing_census_matches_complete():
    rng = np.random.default_rng(33)
    b,c = rng.random((2,500))
    ref = check(b,c)
    e = check(np.where(b>.4,b,np.nan),np.where(c<.3,c,np.nan),
              budget=500,adjudicate=lambda ids:(b[ids],c[ids]))
    assert (e.lower,e.upper)==pytest.approx((ref.lower,ref.upper))


def test_pilot_sees_only_delivered_selected_outcomes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from m2_value import pilot
    a = np.zeros(1000,dtype=int)
    for policy in ("uniform","mixed","disagreement"):
        seen = []
        def reveal(ids,actions):
            seen.extend(zip(ids,actions))
            return actions.astype(float)
        choices,switch,requested,delivered,_,h = pilot(a,a+1,.25,policy,88,reveal,delay=50)
        assert requested==50 and len(seen)==delivered
        assert all(i<h-50 and choices[i]==p for i,p in seen)
        assert switch and (choices[h:]==1).all()
        assert not pilot(a,a+1,.25,policy,88,reveal,response=0)[1]
