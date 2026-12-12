"""Regression coverage for the paired option diagnostic. No live model required."""
from pathlib import Path

import pytest


@pytest.fixture
def score(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m3_local_score
    return m3_local_score


def test_reversal_checks_content_and_balance(score):
    originals = score.run.prior.cases()
    tasks = score.run.design()["tasks"]
    assert len({c["id"] for c in tasks}) == len(tasks) == 24
    for group in ("math", "python", "fr", "ar"):
        subset = [c for c in tasks if c["group"] == group]
        mirrors = [c for c in subset if c["id"] < 32]
        assert sorted(c["expected"] for c in mirrors) == list("AABB")
        assert sum(type(c["expected"]) is int for c in subset) == 2
        for c in mirrors:
            original = originals[c["id"]]
            assert original["group"] == group and original["expected"] != c["expected"]
            stem, a, b = original["prompt"].rsplit("\n", 2)
            assert c["prompt"] == stem+"\nA: "+b[3:]+"\nB: "+a[3:]


def test_strict_grading(score):
    for text in ("true", "42.0", '"42"', "42 words", "42\n0", "", None):
        assert score.decode(text, True) is None
    assert score.decode("42", True) == 42
    assert score.decode('"B"', False) == "B"
    assert score.decode('B', False) is None
    assert score.decode('"B" because', False) is None


def test_portfolio_keeps_tied_failures(score):
    p = score.portfolio([(1, 0), (0, 1), (0, 0), (1, 1)])
    assert p["gap"] == 1 and p["oracle"] == 3 and p["totals"] == [2, 2]
    assert p["tied_pass"] == p["tied_fail"] == 1 and p["unique"] == [1, 1]


def test_duplicate_matrix_rejected(score, tmp_path):
    path = tmp_path/"answers.jsonl"
    path.write_text('{"id":2,"model":"qwen2.5:0.5b"}\n'*2, "utf8")
    with pytest.raises(ValueError, match="Missing or repeated"):
        score.read_matrix(path, [2])
