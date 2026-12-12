"""Audit local outcomes with a separate strict JSON evaluator, no model access."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

if __package__:
    from . import m3_local as run
else:
    import m3_local as run

MODELS = run.prior.MODELS


def decode(text, numeric):
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return None
    if numeric:
        return value if type(value) is int else None
    return value if isinstance(value, str) and value in ("A", "B") else None


def read_matrix(path, ids):
    rows = [json.loads(line) for line in path.read_text("utf8").splitlines()]
    matrix = {(r["id"], r["model"]): r for r in rows}
    keys = {(i, m) for i in ids for m in MODELS}
    if set(matrix) != keys or len(rows) != len(keys):
        raise ValueError("Missing or repeated question/model pair")
    for (i, _), row in matrix.items():
        row["prediction"] = (None if "error" in row or row.get("reason") != "stop"
                             else decode(row.get("answer"), i >= 32))
    return matrix


def portfolio(scores):
    """Report counts, preserving tied failures separately from tied successes."""
    totals = [sum(x) for x in zip(*scores, strict=True)]
    oracle = sum(max(r) for r in scores)
    return dict(n=len(scores), totals=totals, oracle=oracle, gap=oracle-max(totals),
                unique=[scores.count((1, 0)), scores.count((0, 1))],
                tied_pass=scores.count((1, 1)), tied_fail=scores.count((0, 0)))


def regrade_replay(tasks, previous):
    """Reconstruct M2 traces from selected grades without calling its router."""
    traces = {}
    for mode in ("online", "frozen"):
        counts = {}
        trace = []
        for i, task in enumerate(tasks):
            arms = counts.setdefault(task["group"], [[], []])
            calibrate = not all(arms)
            if calibrate:
                arm = arms.index([])
            else:
                means = [(1 + sum(x))/(2 + len(x)) for x in arms]
                arm = int(means[1] > means[0])
            correct = previous[i, MODELS[arm]]["prediction"] == task["expected"]
            if calibrate or mode == "online":
                arms[arm].append(correct)
            if not calibrate:
                trace.append(dict(id=i, model=MODELS[arm], correct=correct))
        traces[mode] = trace
    return traces


def analyze(folder):
    archive = run.ARCHIVE
    old = json.loads((archive/"manifest.json").read_text("utf8"))
    info = json.loads((folder/"manifest.json").read_text("utf8"))
    cfg = run.design()
    if (cfg != info["config"] or info["config_sha256"] != run.prior.digest(cfg)
            or old["config"]["options"] != cfg["options"]
            or old["config"]["schema"] != cfg["choices"]
            or old["config"]["tasks"] != run.prior.cases()
            or info["ollama"] != old["ollama"]):
        raise ValueError("Incompatible generation design")
    for record in (old, info):
        if [m["name"] for m in record["models"]] != list(MODELS):
            raise ValueError("Changed model order")
    if [m["digest"] for m in info["models"]] != [m["digest"] for m in old["models"]]:
        raise ValueError("Changed model digest")
    for source in (run.__file__, run.prior.__file__, run.prior.old.__file__):
        if run.fingerprint(source) != info["sources"][Path(source).name]:
            raise ValueError("Changed collection source")
    for path, digest in info["inputs"].items():
        if run.fingerprint(path) != digest:
            raise ValueError(f"Changed input {path}")

    cases = {c["id"]: c for c in cfg["tasks"]}
    orig = old["config"]["tasks"]
    previous = read_matrix(archive/"answers.jsonl", range(len(orig)))
    current = read_matrix(folder/"answers.jsonl", cases)
    pairs = [i for i in cases if i < 32]
    numeric = [i for i in cases if i >= 32]

    def original(i):
        return tuple(int(previous[i, m]["prediction"] == orig[i]["expected"]) for m in MODELS)

    def fresh(i):
        return tuple(int(current[i, m]["prediction"] == cases[i]["expected"]) for m in MODELS)

    result = dict(answers_sha256=run.fingerprint(folder/"answers.jsonl"),
                  manifest_sha256=run.fingerprint(folder/"manifest.json"),
                  evaluator_sha256=run.fingerprint(__file__), models=list(MODELS),
                  m2_all=portfolio([original(i) for i in range(len(orig))]),
                  m2_paired=portfolio([original(i) for i in pairs]),
                  reversed=portfolio([fresh(i) for i in pairs]),
                  both_orders_correct=portfolio([tuple(x*y for x,y in zip(original(i), fresh(i)))
                                                 for i in pairs]),
                  numeric=portfolio([fresh(i) for i in numeric]), by_model={})
    traces = regrade_replay(orig, previous)
    saved = json.loads((archive/"report.json").read_text("utf8"))
    for mode, trace in traces.items():
        if trace != saved["replay"][mode]["decisions"]:
            raise ValueError(f"{mode} M2 decisions differ")
    result["m2_suffix"] = portfolio([original(r["id"]) for r in traces["online"]])
    result["m2_correct"] = {m: sum(r["correct"] for r in tr) for m, tr in traces.items()}
    # One arm for both orders of each question. Scores here are half-points.
    paired = [tuple(x+y for x,y in zip(original(i), fresh(i))) for i in pairs]
    result["same_arm_for_both"] = dict(denominator=len(pairs)*2,
                                       totals=list(map(sum, zip(*paired))),
                                       oracle=sum(max(x) for x in paired))
    for model in MODELS:
        counts = Counter((previous[i,model]["prediction"] or "?") +
                         (current[i,model]["prediction"] or "?") for i in pairs)
        rows = [current[i,model] for i in cases]
        timed = [r for r in rows if r.get("eval_ns") and r.get("output_tokens")]
        ttft = [r["ttft_ms"] for r in rows if r.get("ttft_ms") is not None]
        result["by_model"][model] = dict(
            transitions=dict(counts), same_content=counts["AB"]+counts["BA"],
            previous_B=sum(previous[i,model]["prediction"] == "B" for i in range(len(orig))),
            reversed_B=sum(current[i,model]["prediction"] == "B" for i in pairs),
            errors=sum("error" in r for r in rows), invalid=sum(r["prediction"] is None for r in rows),
            median_ttft_ms=median(ttft) if ttft else None,
            latency_ms=median(r["latency_ms"] for r in rows),
            total_ms=sum(r["latency_ms"] for r in rows),
            decode_tokens_s=(1e9*sum(r["output_tokens"] for r in timed)/sum(r["eval_ns"] for r in timed)
                             if timed else None),
            memory_samples=[r["resident"] for r in rows if "resident" in r],
            correct_by_group={g: [sum(current[i,model]["prediction"] == cases[i]["expected"]
                                      for i in ids if cases[i]["group"] == g) for ids in (pairs, numeric)]
                              for g in sorted({c["group"] for c in cases.values()})})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = analyze(args.folder)
    report = args.folder/"report.json"
    if args.save:
        with report.open("x", encoding="utf8") as out:
            json.dump(result, out, indent=2)
    elif result != json.loads(report.read_text("utf8")):
        raise ValueError("Recorded results differ from regrade")
    print(json.dumps(result, indent=2))
