"""M3 option reversal experiment. Reuse 16 original questions, add eight numeric controls."""
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from . import m2_local as prior
else:
    import m2_local as prior

ARCHIVE = Path("results/phase3/local/choices-01")
SEED = 8029


def fingerprint(path):
    return hashlib.sha256(Path(path).read_text("utf8").encode()).hexdigest()


def design():
    cases = prior.cases()
    out = []
    rng = random.Random(SEED)
    for group in ("math", "python", "fr", "ar"):
        for key in "AB":
            pool = [c for c in cases if c["group"] == group and c["expected"] == key]
            for c in rng.sample(pool, 2):
                prompt, a, b = c["prompt"].rsplit("\n", 2)
                assert a.startswith("A: ") and b.startswith("B: ")
                out.append(dict(id=c["id"], group=group, prompt=f"{prompt}\nA: {b[3:]}\nB: {a[3:]}",
                                expected="B" if key == "A" else "A"))
    controls = [
        ("Four packs of 9, then remove 8. How many items remain?", 4*9-8),
        ("How many minutes pass from 09:45 to 10:25?", 40),
        ("Python 3 output of print(len('route' * 3))?", len("route"*3)),
        ("Python 3 output of print(sum([4, 9, 2][1:]))?", sum([4, 9, 2][1:])),
        ("Le colis numéro 71 contient 16 livres. Combien de livres ?", 16),
        ("Sur 65 billets disponibles, 23 sont vendus. Combien reste-t-il ?", 65-23),
        ("رقم الحافلة 45 ورقم المقعد 17. ما رقم المقعد؟", 17),
        ("اشترى عمر 6 صناديق، في كل صندوق 7 أقلام. كم عدد الأقلام؟", 6*7),
    ]
    for i, (q, target) in enumerate(controls):
        out.append(dict(id=32+i, group=("math", "python", "fr", "ar")[i//2],
                        prompt=q+" Return only the integer.", expected=target))
    rng.shuffle(out)
    return dict(tasks=out, seed=SEED, options=prior.OPTIONS,
                choices=prior.SCHEMA, numeric={"type": "integer"})


def collect(folder):
    config = design()
    installed = {m["name"]: m for m in prior.old.get("tags")["models"]}
    previous = json.loads((ARCHIVE/"manifest.json").read_text("utf8"))
    models = [installed[m] for m in prior.MODELS]
    if [m["digest"] for m in models] != [m["digest"] for m in previous["models"]]:
        raise ValueError("Models differ from archived reference")
    sources = [Path(p) for p in (__file__, prior.__file__, prior.old.__file__)]
    files = [ARCHIVE/"answers.jsonl", ARCHIVE/"manifest.json",
             Path("data/routerbench/manifest.json"), Path("data/xroutebench/manifest.json")]
    info = dict(utc=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                cpu=platform.processor(), python=platform.python_version(), ollama=prior.old.get("version"),
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])),
                sources={p.name: fingerprint(p) for p in sources},
                inputs={p.as_posix(): fingerprint(p) for p in files},
                command=sys.argv, models=models, config_sha256=prior.digest(config), config=config)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), "utf8")
    with (folder/"answers.jsonl").open("x", encoding="utf8") as out:
        for model in prior.MODELS:
            for i, task in enumerate(config["tasks"]):
                schema = config["choices" if task["id"] < 32 else "numeric"]
                t = time.perf_counter()
                try:
                    row = generate(model, task["prompt"], schema)
                except (OSError, RuntimeError, ValueError) as exc:
                    row = dict(error=type(exc).__name__, latency_ms=1000*(time.perf_counter()-t))
                row.update(model=model, id=task["id"])
                if i % 8 == 0:
                    row["resident"] = [dict(size=m["size"], vram=m["size_vram"])
                                       for m in prior.old.get("ps")["models"] if m["name"] == model]
                    print(i, model, row, flush=True)
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)


def generate(model, prompt, schema):
    start = time.perf_counter()
    first, answer = None, ""
    payload = dict(model=model, messages=[dict(role="user", content=prompt)],
                   format=schema, options=prior.OPTIONS, keep_alive="3m", stream=True)
    with prior.old.request("chat", payload) as stream:
        for line in stream:
            event = json.loads(line)
            if "error" in event:
                raise RuntimeError(event["error"])
            answer += event["message"]["content"]
            if answer and first is None:
                first = 1000 * (time.perf_counter() - start)
            if event["done"]:
                return dict(answer=answer, ttft_ms=first, reason=event.get("done_reason"),
                            latency_ms=1000 * (time.perf_counter() - start),
                            input_tokens=event.get("prompt_eval_count"), output_tokens=event.get("eval_count"),
                            eval_ns=event.get("eval_duration"), load_ns=event.get("load_duration"))
    raise RuntimeError("Incomplete stream")


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
