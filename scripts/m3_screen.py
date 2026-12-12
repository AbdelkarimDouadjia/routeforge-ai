"""Outcome-blind prompt and coverage screen for the October ARB matrix."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata
from urllib.request import urlopen

import pandas as pd

REV = "fd62968b8c7ef21206098c19ac4f8d3db867c044"
ROOT = Path(".venv/m3-arb")
HASHES = {
    "matrix.csv": "56d7a5c0a586364c8a0c0d5d737d0a4fde2a311a806b93beee38300e668ba28c",
    "questions.csv": "c09fff8818218333bb5773e5f96754b41a312c8aa733972cb68f6be024afccb2",
    "pool.json": "86c83dcbab072a912a1f61f79c76f32d394fad4e2ecccdbc0c80c2a5b40f67a8",
}


def tables():
    ROOT.mkdir(exist_ok=True)
    for name, digest in HASHES.items():
        path = ROOT/name
        if not path.exists():
            url = f"https://huggingface.co/datasets/AutoBench/router-benchmark-2026-10/resolve/{REV}/{name}"
            with urlopen(url, timeout=60) as response:
                data = response.read(3_000_000)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(name)
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    q = pd.read_csv(ROOT/"questions.csv").set_index("prompt_id", verify_integrity=True)
    m = pd.read_csv(ROOT/"matrix.csv").query("source=='original'")
    models = json.loads((ROOT/"pool.json").read_text("utf8"))["answer_models"]
    if (len(q) != 252 or len(m) != 5040 or len(models) != 20 or set(m.model) != set(models)
            or set(m.prompt_id) != set(q.index) or m.duplicated(["prompt_id", "model"]).any()):
        raise ValueError("Unexpected panel")
    return q, m, models


def normalize(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def shingles(s):
    words = re.findall(r"\w+", s)
    return set(zip(words, words[1:], words[2:], words[3:], words[4:]))


def overlap(target, reference):
    index = defaultdict(set)
    exact = defaultdict(set)
    grams = {}
    for key, text in target.items():
        text = normalize(text)
        exact[text].add(key)
        grams[key] = shingles(text)
        for g in grams[key]:
            index[g].add(key)
    matches = set()
    for key, text in reference:
        text = normalize(text)
        matches.update(exact.get(text, set()) - {key})
        gs = shingles(text)
        candidates = {i for g in gs for i in index.get(g, ()) if i != key}
        for i in candidates:
            shared = len(gs & grams[i])
            if shared >= 4 and shared >= .5 * min(len(gs), len(grams[i])):
                matches.add(i)
    return matches


def development():
    from routeforge.data.routerbench import load_routerbench, verify_routerbench_manifest
    from routeforge.data.xroutebench import load_xroutebench, verify_manifest
    from m3_local import design
    for name, load, verify in [("routerbench", load_routerbench, verify_routerbench_manifest),
                               ("xroutebench", load_xroutebench, verify_manifest)]:
        path = Path("data")/name
        if not verify(path)["valid"]:
            raise ValueError(name)
        b = load(path)
        yield name, [q for ds in (b.warm_train, b.warm_val, b.build_stream()[0], b.frozen_test)
                     for q in ds.queries]
    for path in ["results/v0.3/local/pilot", "results/phase3/local/choices-01"]:
        d = json.loads((Path(path)/"manifest.json").read_text("utf8"))
        yield path, [item["prompt"] for item in d.get("config", d)["tasks"]]
    yield "m3_local", [item["prompt"] for item in design()["tasks"]]


def screen():
    q, m, _ = tables()
    valid = (m.score.notna() & m.cost.notna() & (m.n_judges >= 8)).groupby(m.prompt_id).all()
    target = q.question.to_dict()
    excluded = overlap(target, target.items())
    report = {"within": len(excluded), "input": len(q), "complete": int(valid.sum())}
    for name, prompts in development():
        found = overlap(target, ((None, text) for text in prompts))
        report[name] = [len(prompts), len(found)]
        excluded.update(found)
    ids = [i for i in q.index if valid[i] and i not in excluded]
    report["ids"] = ids
    report["domains"] = q.loc[ids].ddc_domain.str[0].value_counts().to_dict()
    return report


if __name__ == "__main__":
    report = screen()
    with Path(sys.argv[1]).open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
    print({k: v for k, v in report.items() if k != "ids"})
