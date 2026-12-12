"""Verify original comparison, frozen inputs, registered screens and cost identities."""
import hashlib
import json
import subprocess
from pathlib import Path
import math
from statistics import mean

from scipy.stats import binom

ROOT = Path("results/phase3")
# Milestone 2 commit whose tracked files match every frozen input digest. Later
# releases may edit some of those files (for example the package version), so
# frozen inputs are read from this revision when the working tree has moved on.
# Digests must still match exactly; no other bytes are accepted.
SOURCE_REVISION = "d09f9cbd859c1ba822805586b826de9a70cd0419"
moved_inputs = set()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def matches(raw, digest):
    data = raw.replace(b"\r\n", b"\n")
    variants = [raw, data, data.replace(b"\n", b"\r\n")]
    # PowerShell here-string with LF body and a final Windows newline.
    if data.endswith(b"\n"):
        variants.append(data[:-1] + b"\r\n")
    return digest in {hashlib.sha256(b).hexdigest() for b in variants}


def recorded_bytes(path):
    """Bytes of a frozen input at the recorded Milestone 2 revision, or b"" without Git history."""
    try:
        out = subprocess.run(["git", "show", f"{SOURCE_REVISION}:{path}"],
                             capture_output=True, check=False)
    except OSError:
        return b""
    return out.stdout if out.returncode == 0 else b""


def verify():
    require(read(ROOT/"reproduction/original.json")["report"] == read("results/v0.3/monitor.json"),
            "Historical stress simulation mismatch")
    lock = read("docs/research/m2_lock.json")
    for run in ("registered-01", "selective-dev-02", "value-02", "information-01"):
        meta = read(ROOT/run/"manifest.json")
        cfg = json.dumps(meta["config"], sort_keys=True).encode()
        require(hashlib.sha256(cfg).hexdigest()==meta["config_sha256"], "Config mismatch")
        inputs = list(meta["hashes"].items()) + list(lock.items())
        if run == "information-01":
            inputs.append(("scripts/m2_value.py", meta["config"]["pilot_source"]))
        for path, digest in inputs:
            if matches(Path(path).read_bytes(), digest):
                continue
            require(matches(recorded_bytes(path), digest), f"{run} changed input {path}")
            moved_inputs.add(path)
    sim = read(ROOT/"registered-01/result.json")
    require(set(sim)=={"selective_harm","random_gain","policy_null","bad_audit"}, "Missing stress cases")
    for case, report in sim.items():
        cell = report["budgets"]["0.25"]
        counts = cell["decisions"]
        require(sum(counts.values())==500 and cell["mean_requests"]==500, "Incomplete replication")
        lo, hi = cell["simultaneous_one_sided"]
        k = counts.get("favor_challenger", 0)
        require(all(isinstance(x, int) and x >= 0 for x in counts.values()), "Invalid counts")
        require(math.isclose(binom.sf(k-1, 500, lo), .05/4) if k else lo == 0,
                "Incorrect lower binomial limit")
        require(math.isclose(binom.cdf(k, 500, hi), .05/4) if k < 500 else hi == 1,
                "Incorrect upper binomial limit")
        require(math.isclose(cell["mean_cost"], .0002*cell["mean_requests"]),
                "Missing audit fees")
        passed = lo > .5 if case=="random_gain" else hi < .05
        print(case, counts, "screen", passed, "covered",cell["covered"])
        require(passed, f"Failed registered screen for {case}")
    values = read(ROOT/"value-02/result.json")
    control = read(ROOT/"information-01/result.json")
    require(control.keys() == values.keys(), "Missing matched control")
    require(set(values)=={"xroutebench","routerbench"}, "Missing dataset")
    for name, run in values.items():
        matched = {}
        keys = set()
        for r in control[name]:
            key = r["mode"], r["seed"], r["rate"], r["method"]
            require(key not in keys, "Duplicate matched trial")
            keys.add(key)
            group = r["mode"], r["seed"], r["switched"]
            execution = r["quality"], r["usd"], r["utility"]
            require(matched.setdefault(group, execution) == execution, "Unmatched execution")
            require(0 <= r["informative"] <= r["delivered"] == r["requested"], "Invalid control labels")
            for fee, net in zip((0, .0002, .001, .005), r["net"], strict=True):
                expected = r["utility"] - .2*fee*r["requested"]/run["n"]/run["scale"]
                require(math.isclose(net, expected, abs_tol=1e-12), "Control fee mismatch")
        require(keys == {(r["mode"], r["seed"], r["rate"], r["strategy"])
                         for r in run["trials"]} and len(keys) == 210, "Missing control")
        rows = run["trials"]
        require(len({(r["strategy"],r["seed"],r["mode"],r["rate"],r["delay"],r["response"])
                     for r in rows})==len(rows)==300, "Missing or duplicate comparison")
        fixed = run["static"]["price_aware_fixed"]
        for r in rows:
            require(0<=r["informative"]<=r["delivered"]<=r["requested"],"Invalid label flow")
            require(math.isclose(fixed+r["probe_delta"]+r["switch_delta"],r["utility"],abs_tol=1e-12),
                    "Exploration and switch effects do not reconcile")
            for fee, net in zip((0,.0002,.001,.005),r["net"],strict=True):
                require(math.isclose(net,r["utility"]-.2*fee*r["requested"]/run["n"]/run["scale"],
                                     abs_tol=1e-12),"Fee accounting mismatch")
        prior = read(Path("results/v0.3/baselines")/(name+".json"))
        for key, utility in run["static"].items():
            require(math.isclose(prior["settings"][0]["static"][key]["utility"],utility,abs_tol=1e-10),
                    "Static control mismatch")
        print(name,run["disagreements"],"disagreements")
        for mode in ("blocks","interleaved"):
            for method in ("uniform","mixed","disagreement"):
                group = [r for r in rows if r["strategy"]==method and r["mode"]==mode]
                def score(rate, delay=0, response=1.):
                    sample = [r for r in group if (r["rate"],r["delay"],r["response"])==(rate,delay,response)]
                    return [round(mean(r[k] for r in sample),6)
                            for k in ("requested","informative","switch","probe_delta","switch_delta","utility")
                            ]+[round(mean(r["net"][1] for r in sample),6)]
                print(mode, method,score(.25), [score(rate)[-1] for rate in (0,.01,.05,.1,.25,.5,1.)],
                      [score(.25,d,p)[-1] for d,p in ((50,1.),(0,.5),(50,.5))])


if __name__ == "__main__":
    verify()
    if moved_inputs:
        print(f"Frozen inputs verified at recorded revision {SOURCE_REVISION[:7]}; "
              f"working tree later changed {len(moved_inputs)}: {', '.join(sorted(moved_inputs))}")
