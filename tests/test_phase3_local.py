import io
import json

import pytest

from scripts import phase3_local as local


def test_local_cases_are_distinct_and_exact():
    cases = local.tasks()
    assert len(set(c["prompt"] for c in cases)) == len(cases) == 60
    assert local.grade(" 125\n", "125")
    assert not local.grade("1250", "125")
    expected = {"id": 1, "qty": 2}
    assert local.grade('{"qty":2,"id":1}', expected)
    for bad in ['{"id":true,"qty":2}', '{"id":1,"id":1,"qty":2}', '{"id":1}',
                '{"id":1,"qty":2,"x":1}', 'Here: {"id":1,"qty":2}', '[["id",1],["qty",2]]']:
        assert not local.grade(bad, expected)


def test_local_stream_must_finish(monkeypatch):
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
