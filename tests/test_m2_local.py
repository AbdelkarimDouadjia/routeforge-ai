import json
from pathlib import Path

import pytest


@pytest.fixture
def local(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m2_local
    return m2_local


def test_choices_distinct_counterbalanced_and_strict(local):
    tasks = local.cases()
    assert len(tasks) == len(set(row["prompt"] for row in tasks)) == 32
    for group in ("math", "python", "fr", "ar"):
        labels = sorted(t["expected"] for t in tasks if t["group"] == group)
        assert labels == list("AAAABBBB")
    for bad in ["A", '"C"', "[]", '{"answer": "A"}', '"A" because ...', 'true']:
        assert local.decode(bad) is None
    assert local.decode(' "A" ') == "A"


def test_online_never_requests_unchosen_action(local):
    tasks = local.cases()
    groups = [row["group"] for row in tasks]
    log = []

    def observation(i, model):
        assert len(log) == i
        log.append((i, model))
        return i % 2 == 0

    trace = local.replay("online", groups, observation)
    assert len(log) == 32 and len(trace) == 24
    assert len([r for r in trace if r["correct"]]) == sum(r["id"] % 2 == 0 for r in trace)
    assert {(r["id"], r["model"]) for r in trace} <= set(log)
    selected = {(i, model): i % 2 == 0 for i, model in log}
    # Attempting to inspect the other arm would now raise a KeyError.
    assert trace == local.replay("online", groups, lambda i, model: selected[i, model])


def test_local_report_validates_source_cells(local, tmp_path):
    cfg = dict(options=local.OPTIONS, schema=local.SCHEMA, tasks=local.cases(), shuffle=413)
    info = dict(config=cfg, config_sha256=local.digest(cfg), models=[{"name": m} for m in local.MODELS])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(info))
    rows = [dict(id=t["id"], model=model, batch=j if t["id"] < 16 else 3-j,
                 latency_ms=7, answer=json.dumps(t["expected"]))
            for j, model in enumerate(local.MODELS) for t in cfg["tasks"]]

    def run():
        (tmp_path / "answers.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return local.analyze(tmp_path)

    assert run()["paired"]["oracle"] == 24
    assert run()["replay"]["online"]["correct"] == 24
    rows[0]["error"] = "timeout"
    assert run()["live"][local.MODELS[0]]["correct"] == 31
    rows.append(rows[0])
    with pytest.raises(ValueError, match="one answer"):
        run()
    rows.pop()
    rows[-1]["batch"] = 0
    with pytest.raises(ValueError, match="batch"):
        run()
    info["config_sha256"] = "invalid"
    manifest.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="settings"):
        run()
