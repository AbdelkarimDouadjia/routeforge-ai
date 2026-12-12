import io
import json
from pathlib import Path

import pytest


@pytest.fixture
def local(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import phase3_local
    return phase3_local


def test_local_cases_are_distinct_and_exact(local):
    cases = local.tasks()
    assert len(set(c["prompt"] for c in cases)) == len(cases) == 60
    assert local.grade(" 125\n", "125")
    assert not local.grade("1250", "125")
    expected = {"id": 1, "qty": 2}
    assert local.grade('{"qty":2,"id":1}', expected)
    for bad in ['{"id":true,"qty":2}', '{"id":1,"id":1,"qty":2}', '{"id":1}',
                '{"id":1,"qty":2,"x":1}', 'Here: {"id":1,"qty":2}', '[["id",1],["qty",2]]']:
        assert not local.grade(bad, expected)


def test_local_stream_must_finish(local, monkeypatch):
    head = dict(message=dict(content="42"), done=False)
    end = dict(message=dict(content=""), done=True, eval_count=2)
    lines = [head]
    monkeypatch.setattr(local, "request", lambda *_: io.BytesIO(
        "\n".join(map(json.dumps, lines)).encode()))
    with pytest.raises(RuntimeError, match="Incomplete"):
        local.generate("mock", "test")
    lines.append(end)
    row = local.generate("mock", "test")
    assert row["answer"] == "42" and row["output_tokens"] == 2
    assert 0 <= row["ttft_ms"] <= row["latency_ms"]


def test_local_replay_selection_precedes_observation(local, tmp_path):
    cases = local.tasks()
    (tmp_path / "manifest.json").write_text(json.dumps({"tasks": cases}))
    rows = [dict(id=c["id"], model=m, answer="", correct=False, latency_ms=20)
            for c in cases for m in local.MODELS]
    path = tmp_path / "answers.jsonl"

    def replay():
        path.write_text("\n".join(map(json.dumps, rows)))
        return local.summarize(tmp_path)["replay"]

    baseline = replay()
    assert baseline["online"]["n"] == 40
    # Giving the unchosen arm perfect feedback cannot change online decisions.
    for d in baseline["online"]["decisions"]:
        other = 1 - local.MODELS.index(d["model"])
        row = rows[d["id"] * 2 + other]
        expected = cases[d["id"]]["expected"]
        row.update(correct=True, answer=expected if isinstance(expected, str) else json.dumps(expected))
    changed = replay()
    assert changed["online"]["decisions"] == baseline["online"]["decisions"]
    assert sum(changed[m]["correct"] for m in local.MODELS) == 40
    rows.append(rows[0])
    with pytest.raises(ValueError, match="one answer"):
        replay()
