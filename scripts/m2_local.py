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
