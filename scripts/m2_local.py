"""M2 CPU diagnostic. Matched binary tasks and isolated selected-action replay."""
import argparse
import hashlib
import json
import platform
import random
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from . import phase3_local as old
else:
    import phase3_local as old

MODELS = old.MODELS
OPTIONS = dict(num_thread=2, num_gpu=0, num_ctx=1024, num_predict=12, temperature=0, seed=413)
SCHEMA = {"type": "string", "enum": ["A", "B"]}


def cases():
    # Each tuple is a distinct question with the correct option written first.
    questions = {
        "math": [
            ("Half of 18 plus 4 equals?", "13", "11"),
            ("Which is larger?", "0.61", "0.509"),
            ("A 20% discount on 80 leaves what price?", "64", "60"),
            ("The perimeter of a square of side 7 is?", "28", "49"),
            ("How many complete groups of 4 fit in 19?", "4", "5"),
            ("At 60 km/h, distance in 30 minutes?", "30 km", "120 km"),
            ("Median of 1, 2, 12?", "2", "5"),
            ("Next prime after 23?", "29", "25"),
        ],
        "python": [
            ("Python 3 output: print('abc'[::-1])", "cba", "abc"),
            ("Python: which creates an empty set?", "set()", "{}"),
            ("Python 3 output: print(7//2)", "3", "3.5"),
            ("Python 3 output: print(len({1,1,2}))", "2", "3"),
            ("Python 3 output: print(bool('False'))", "True", "False"),
            ("Python: which call mutates list x in place?", "x.sort()", "sorted(x)"),
            ("Python 3 output: print(list(range(3))[1])", "1", "2"),
            ("Python 3: which expression raises ZeroDivisionError?", "1%0", "0%1"),
        ],
        "fr": [
            ("Je demande le remboursement de ma commande. Quelle catégorie ?", "retour", "livraison"),
            ("Mon colis est en retard. Quel problème ?", "livraison", "paiement"),
            ("Le café est fermé sauf le mardi. Quel jour est-il ouvert ?", "mardi", "jeudi"),
            ("Le service était excellent. Quel sentiment ?", "positif", "négatif"),
            ("La facture est déjà réglée. Est-elle payée ?", "oui", "non"),
            ("Le train arrive avant midi. Quelle heure est possible ?", "11h", "13h"),
            ("La voiture rouge suit le bus bleu. Quelle est la couleur du bus ?", "bleu", "rouge"),
            ("Je ne suis pas satisfait de ce produit. Quel avis ?", "défavorable", "favorable"),
        ],
        "ar": [
            ("اسم العميل علي واسم البائع كريم. من البائع؟", "كريم", "علي"),
            ("الرحلة من تونس إلى روما. ما الوجهة؟", "روما", "تونس"),
            ("ثمن الكتاب 20 وثمن القلم 5. كم ثمن القلم؟", "5", "20"),
            ("موعد الاجتماع يوم الأحد لا السبت. متى الاجتماع؟", "الأحد", "السبت"),
            ("رقم الغرفة 23 ورقم الطابق 2. ما رقم الغرفة؟", "23", "2"),
            ("ولد سامي في مصر ويعيش في المغرب. أين يعيش؟", "المغرب", "مصر"),
            ("القميص أبيض والحذاء أسود. ما لون القميص؟", "أبيض", "أسود"),
            ("ترسل منى رسالة إلى ليلى. من المرسلة؟", "منى", "ليلى"),
        ],
    }
    rng = random.Random(413)
    out = []
    for group, items in questions.items():
        labels = list("ABABABAB")
        rng.shuffle(labels)
        for label, (q, yes, no) in zip(labels, items, strict=True):
            a, b = (yes, no) if label == "A" else (no, yes)
            prompt = f"Choose the correct option. Answer with a JSON string, either \"A\" or \"B\".\n{q}\nA: {a}\nB: {b}"
            out.append(dict(group=group, prompt=prompt, expected=label))
    rng.shuffle(out)
    return [dict(id=i, **row) for i, row in enumerate(out)]


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def generate(model, prompt):
    start = time.perf_counter()
    first, answer = None, ""
    with old.request("chat", dict(model=model, messages=[dict(role="user", content=prompt)],
                                  format=SCHEMA, options=OPTIONS, keep_alive="3m", stream=True)) as stream:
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


def collect(folder):
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    installed = {m["name"]: m for m in old.get("tags")["models"]}
    settings = dict(options=OPTIONS, schema=SCHEMA, tasks=cases(), shuffle=413)
    info = dict(utc=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                cpu=platform.processor(), python=platform.python_version(), ollama=old.get("version"),
                revision=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")),
                sources={p.name: hashlib.sha256(p.read_text("utf8").encode()).hexdigest()
                         for p in (Path(__file__), Path(old.__file__))},
                models=[installed[m] for m in MODELS], config_sha256=digest(settings), config=settings)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), "utf8")
    with (folder / "answers.jsonl").open("x", encoding="utf8") as out:
        for batch, model in enumerate((*MODELS, *reversed(MODELS))):
            start = (batch // 2) * 16
            for case in settings["tasks"][start:start + 16]:
                t = time.perf_counter()
                try:
                    row = generate(model, case["prompt"])
                except (OSError, RuntimeError, ValueError) as exc:
                    row = dict(error=type(exc).__name__, latency_ms=1000*(time.perf_counter()-t))
                row.update(model=model, id=case["id"], batch=batch)
                if case["id"] == start:
                    row["resident"] = [dict(size=m["size"], vram=m["size_vram"])
                                       for m in old.get("ps")["models"] if m["name"] == model]
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                if case["id"] % 8 == 0:
                    print(batch, case["id"], row, flush=True)


def decode(answer):
    try:
        label = json.loads(answer)
    except ValueError:
        return None
    return label if label in ("A", "B") else None


class Router:
    """Only receives interface IDs and selected-arm grades."""
    def __init__(self, mode):
        self.mode = mode
        self.counts = {}

    def choose(self, group):
        stats = self.counts.setdefault(group, [[0, 0], [0, 0]])
        seen = sum(n for _, n in stats)
        if seen < 2:
            return seen, True
        if self.mode in MODELS:
            return MODELS.index(self.mode), False
        return max(range(2), key=lambda k: (stats[k][0]+1)/(stats[k][1]+2)), False

    def observe(self, group, arm, correct):
        values = self.counts[group][arm]
        values[0] += int(correct)
        values[1] += 1


def replay(mode, groups, outcome):
    router = Router(mode)
    trace = []
    for i, group in enumerate(groups):
        arm, calibration = router.choose(group)
        model = MODELS[arm]
        correct = outcome(i, model)
        if calibration or mode == "online":
            router.observe(group, arm, correct)
        if not calibration:
            trace.append(dict(id=i, model=model, correct=correct))
    return trace


def analyze(folder):
    manifest = json.loads((folder / "manifest.json").read_text("utf8"))
    canonical = cases()
    expected = dict(options=OPTIONS, schema=SCHEMA, tasks=canonical, shuffle=413)
    if (manifest["config"] != expected or manifest["config_sha256"] != digest(expected)
            or [m["name"] for m in manifest["models"]] != list(MODELS)):
        raise ValueError("Incompatible tasks, settings or model order")
    raw = (folder / "answers.jsonl").read_text("utf8")
    rows = [json.loads(line) for line in raw.splitlines()]
    matrix = {(r["id"], r["model"]): r for r in rows}
    keys = {(c["id"], m) for c in canonical for m in MODELS}
    if set(matrix) != keys or len(rows) != len(keys):
        raise ValueError("Need one answer per question and model")
    groups = [c["group"] for c in canonical]
    for (i, model), row in matrix.items():
        if row["batch"] != (MODELS.index(model) if i < 16 else 3-MODELS.index(model)):
            raise ValueError("Unexpected batch")
        row["label"] = decode(row.get("answer", "")) if "error" not in row else None
        row["correct"] = row["label"] == canonical[i]["expected"]
    report = dict(answers_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                  manifest_sha256=digest(manifest),
                  evaluator_sha256=hashlib.sha256(Path(__file__).read_text("utf8").encode()).hexdigest(),
                  live={}, replay={})
    for model in MODELS:
        batch = [r for r in rows if r["model"] == model]
        measured = [r for r in batch if r.get("eval_ns") and r.get("output_tokens")]
        first = [r["ttft_ms"] for r in batch if r.get("ttft_ms") is not None]
        report["live"][model] = dict(
            correct=sum(r["correct"] for r in batch),
            choices={k: sum(r["label"] == k for r in batch) for k in ("A", "B")},
            correct_by_group={g: sum(r["correct"] for r in batch if groups[r["id"]] == g)
                              for g in sorted(set(groups))},
            errors=sum("error" in r for r in batch),
            invalid=sum(r["label"] is None for r in batch),
            length_stops=sum(r.get("reason") == "length" for r in batch),
            median_ttft_ms=statistics.median(first) if first else None,
            median_latency_ms=statistics.median(r["latency_ms"] for r in batch),
            total_ms=sum(r["latency_ms"] for r in batch),
            decode_tokens_s=(1e9 * sum(r["output_tokens"] for r in measured)
                             / sum(r["eval_ns"] for r in measured)) if measured else None,
            resident_samples=[r["resident"] for r in batch if "resident" in r])
    for name in (*MODELS, "frozen", "online"):
        trace = replay(name, groups, lambda i, model: matrix[i, model]["correct"])
        report["replay"][name] = dict(n=len(trace), correct=sum(row["correct"] for row in trace),
            decisions=trace, observed_ms=sum(matrix[r["id"], r["model"]]["latency_ms"] for r in trace))
    online = report["replay"]["online"]["decisions"]
    frozen = report["replay"]["frozen"]["decisions"]
    report["paired"] = dict(
        switches=sum(a["model"] != b["model"] for a, b in zip(online, frozen, strict=True)),
        wins=sum(a["correct"] > b["correct"] for a, b in zip(online, frozen, strict=True)),
        losses=sum(a["correct"] < b["correct"] for a, b in zip(online, frozen, strict=True)),
        oracle=sum(any(matrix[row["id"], m]["correct"] for m in MODELS) for row in online),
        disagreement=sum(matrix[r["id"], MODELS[0]]["correct"] != matrix[r["id"], MODELS[1]]["correct"]
                         for r in online))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if not args.replay:
        collect(args.folder)
    report = analyze(args.folder)
    with (args.folder / "report.json").open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2)
