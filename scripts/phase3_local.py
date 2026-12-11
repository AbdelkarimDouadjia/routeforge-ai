"""Collect matched live answers from installed Ollama models. No pulls or cloud calls."""

import argparse
import hashlib
import json
import platform
import random
import statistics
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

MODELS = ("qwen2.5:0.5b", "qwen2.5:1.5b")
OPTIONS = dict(num_thread=2, num_gpu=0, num_ctx=1024, num_predict=24, temperature=0, seed=41)
URL = "http://127.0.0.1:11434/api/"


def tasks():
    cases = []
    for i in range(12):
        x, y = 12 + i, 3 + i % 4
        cases.extend([
            ("inventory", f"A shop receives {x} boxes of {y} bulbs and sells {i+5} bulbs. "
             "How many bulbs remain? Reply with only the integer.", str(x*y - i - 5)),
            ("python", f"What does Python print? Output only the integer.\n"
             f"print(sum(range({i}, {x}, {y})))", str(sum(range(i, x, y)))),
            ("json", f"Invoice {704+i} lists {x} units at USD {y} each. Extract invoice "
             "number and quantity as integer fields id and qty. Return only a JSON object.",
             {"id": 704+i, "qty": x}),
            ("fr", f"Train 42, départ prévu à {x}h00, retard de {y*5} minutes. "
             "Répondez uniquement avec la nouvelle heure de départ au format HH:MM.",
             f"{x}:{y*5:02}"),
            ("ar", f"رقم الطلب {157+i} ورقم الشحنة {803-i}. ما رقم "
             + ("الشحنة" if i % 2 else "الطلب") + "؟ أجب بالأرقام 0-9 فقط.",
             str(803-i if i % 2 else 157+i)),
        ])
    random.Random(41).shuffle(cases)
    return [dict(id=i, group=g, prompt=p, expected=e) for i, (g, p, e) in enumerate(cases)]


def grade(answer, expected):
    if isinstance(expected, str):
        return answer.strip() == expected
    try:
        pairs = json.loads(answer, object_pairs_hook=list)
    except ValueError:
        return False
    return (isinstance(pairs, list) and len(pairs) == len(expected)
            and all(isinstance(pair, tuple) and type(pair[1]) is int for pair in pairs)
            and dict(pairs) == expected)


def request(endpoint, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(URL + endpoint, data, {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=60)


def get(endpoint):
    with request(endpoint) as response:
        return json.load(response)


def generate(model, prompt):
    start = time.perf_counter()
    answer, first = "", None
    with request("chat", dict(model=model, messages=[dict(role="user", content=prompt)],
                              options=OPTIONS, stream=True, keep_alive="2m")) as stream:
        for line in stream:
            event = json.loads(line)
            if "error" in event:
                raise RuntimeError(event["error"])
            answer += event["message"]["content"]
            if answer and first is None:
                first = round(1000 * (time.perf_counter() - start), 2)
            if event["done"]:
                return dict(answer=answer, ttft_ms=first, reason=event.get("done_reason"),
                            latency_ms=round(1000 * (time.perf_counter() - start), 2),
                            input_tokens=event.get("prompt_eval_count"),
                            output_tokens=event.get("eval_count"), eval_ns=event.get("eval_duration"),
                            load_ns=event.get("load_duration"))
    raise RuntimeError("Incomplete Ollama response")


def collect(folder):
    installed = {m["name"]: m for m in get("tags")["models"]}
    cases = tasks()
    info = dict(utc=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                python=platform.python_version(), ollama=get("version"), options=OPTIONS,
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                models=[installed[m] for m in MODELS], tasks=cases)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), "utf8")
    with (folder / "answers.jsonl").open("x", encoding="utf8") as out:
        for model in MODELS:
            for case in cases:
                start = time.perf_counter()
                try:
                    row = generate(model, case["prompt"])
                    row["correct"] = grade(row["answer"], case["expected"])
                except (OSError, RuntimeError, ValueError) as exc:
                    row = dict(error=type(exc).__name__, correct=False,
                               latency_ms=round(1000 * (time.perf_counter() - start), 2))
                row.update(model=model, id=case["id"])
                if case["id"] == 0:
                    row["resident"] = [dict(size=m["size"], vram=m["size_vram"])
                                       for m in get("ps")["models"] if m["name"] == model]
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                if case["id"] % 10 == 0:
                    print(model, case["id"], row.get("error", row["latency_ms"]), flush=True)


def summarize(folder):
    """Regrade live traces, then compare policies on a shared post-calibration suffix."""
    manifest = json.loads((folder / "manifest.json").read_text("utf8"))
    cases = manifest["tasks"]
    # Git may normalize CRLF on checkout. Hash the LF representation everywhere.
    raw = (folder / "answers.jsonl").read_text("utf8").encode("utf8")
    rows = [json.loads(line) for line in raw.splitlines()]
    matrix = {(r["id"], r["model"]): r for r in rows}
    if (cases != tasks() or len(matrix) != len(rows)
            or set(matrix) != {(c["id"], m) for c in cases for m in MODELS}):
        raise ValueError("Need one answer per model per canonical case")
    for (i, _), row in matrix.items():
        if row["correct"] != ("error" not in row and grade(row["answer"], cases[i]["expected"])):
            raise ValueError("Stored grade does not match verifier")
    result = {"answers_lf_sha256": hashlib.sha256(raw).hexdigest(),
              "analysis_lf_sha256": hashlib.sha256(Path(__file__).read_text("utf8").encode()).hexdigest(),
              "live": {}, "replay": {}}
    for model in MODELS:
        batch = [r for r in rows if r["model"] == model]
        measured = [r for r in batch if r.get("eval_ns") and r.get("output_tokens")]
        first = [r["ttft_ms"] for r in batch if r.get("ttft_ms") is not None]
        result["live"][model] = dict(
            n=len(batch), correct=sum(r["correct"] for r in batch),
            correct_per_group={
                group: sum(r["correct"] for r in batch if cases[r["id"]]["group"] == group)
                for group in sorted({c["group"] for c in cases})
            },
            errors=sum("error" in r for r in batch),
            length_stops=sum(r.get("reason") == "length" for r in batch),
            median_latency_ms=statistics.median(r["latency_ms"] for r in batch),
            median_ttft_ms=statistics.median(first) if first else None,
            decode_tokens_s=(round(1e9 * sum(r["output_tokens"] for r in measured)
                                   / sum(r["eval_ns"] for r in measured), 2) if measured else None),
        )
    for name in (*MODELS, "frozen", "online"):
        counts = {}
        decisions = []
        overhead = []
        for case in cases:
            i = case["id"]
            start = time.perf_counter_ns()
            # Group denotes the known task interface, never the expected answer.
            stats = counts.setdefault(case["group"], [[0, 0], [0, 0]])
            seen = sum(n for _, n in stats)
            if seen < 4:
                arm = seen % 2
            elif name in MODELS:
                arm = MODELS.index(name)
            else:
                arm = max(range(2), key=lambda k: (stats[k][0]+1)/(stats[k][1]+2))
            elapsed = time.perf_counter_ns() - start
            row = matrix[i, MODELS[arm]]
            if seen < 4 or name == "online":
                stats[arm][0] += int(row["correct"])
                stats[arm][1] += 1
            if seen >= 4:
                overhead.append(elapsed)
                decisions.append(dict(id=i, model=MODELS[arm], correct=row["correct"]))
        result["replay"][name] = dict(
            n=len(decisions), correct=sum(d["correct"] for d in decisions),
            median_decision_ns=statistics.median(overhead),
            total_observed_ms=round(sum(matrix[d["id"], d["model"]]["latency_ms"]
                                        for d in decisions), 2),
            decisions=decisions,
        )
    # Upper bound under these observed outputs, never a deployable policy.
    ids = [d["id"] for d in result["replay"]["online"]["decisions"]]
    result["suffix_oracle_correct"] = sum(
        any(matrix[i, m]["correct"] for m in MODELS) for i in ids
    )
    online = result["replay"]["online"]["decisions"]
    frozen = result["replay"]["frozen"]["decisions"]
    result["paired_online_vs_frozen"] = dict(
        differing_choices=sum(a["model"] != b["model"] for a, b in zip(online, frozen, strict=True)),
        wins=sum(a["correct"] > b["correct"] for a, b in zip(online, frozen, strict=True)),
        losses=sum(a["correct"] < b["correct"] for a, b in zip(online, frozen, strict=True)),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--replay", action="store_true", help="Only analyze existing live answers")
    args = parser.parse_args()
    if not args.replay:
        collect(args.folder)
    report = summarize(args.folder)
    with (args.folder / "report.json").open("x", encoding="utf8") as output:
        json.dump(report, output, indent=2)
