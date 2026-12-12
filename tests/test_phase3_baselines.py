"""Causality and accounting checks for the developmental replay."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def replay_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import phase3_baselines
    return phase3_baselines


def test_pilot_cannot_see_unchosen_or_future_outcomes(replay_module):
    pilot = replay_module.pilot
    base = np.zeros(100, dtype=int)
    other = np.ones(100, dtype=int)
    other[::2] = 0
    rewards = np.tile([0., 1.], (100, 1))
    actions, probes, switched = pilot(base, other, rewards, 40, 42)
    assert switched
    np.testing.assert_array_equal(probes, np.arange(1, 40, 2))
    np.testing.assert_array_equal(actions[40:], other[40:])
    hidden = np.full_like(rewards, np.nan)
    hidden[probes, actions[probes]] = rewards[probes, actions[probes]]
    replay, _, switched = pilot(base, other, hidden, 40, 42)
    assert switched
    np.testing.assert_array_equal(replay, actions)


@pytest.mark.parametrize("horizon", [0, 1, 20])
def test_no_comparable_evidence_keeps_incumbent(horizon, replay_module):
    pilot = replay_module.pilot
    base = np.zeros(20, dtype=int)
    actions, probes, switched = pilot(base, base, np.ones((20, 2)), horizon, 0)
    assert not switched and probes.size == 0
    np.testing.assert_array_equal(actions, base)
    _, _, switched = pilot(base, 1-base, np.ones((20, 2)), horizon, 0)
    assert not switched


def test_pilot_cost_counts_each_probe_once_and_includes_exploration(replay_module):
    costs = np.array([[.001, .002], [.001, .004]])
    stream = SimpleNamespace(performance=np.ones_like(costs), cost=costs, name="rb_stream")
    result = replay_module.summarize(stream, costs, .8-.2*costs/.001, np.array([1, 0]),
                                     np.zeros(2, int), [0], .2, .001)
    assert result["latency_p95_s"] is None
    assert result["probe_delta_sum"] == pytest.approx(-.2)
    assert result["cash_savings_vs_price"] == pytest.approx(-.001)
    fee = next(row for row in result["fees"] if row["per_label"] == .001)
    assert fee["total_usd"] == pytest.approx(.004)
    assert fee["net_utility"] == pytest.approx(.4)
