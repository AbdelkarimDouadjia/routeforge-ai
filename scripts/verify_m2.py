"""Verify original comparison, frozen inputs, registered screens and cost identities."""
import hashlib
import json
from pathlib import Path
import math
from statistics import mean

ROOT = Path("results/phase3")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify():
    require(read(ROOT/"reproduction/original.json")["report"] == read("results/v0.3/monitor.json"),
            "Historical stress simulation mismatch")
    lock = read("docs/research/m2_lock.json")
    for run in ("registered-01", "selective-dev-02", "value-02"):
        meta = read(ROOT/run/"manifest.json")
        cfg = json.dumps(meta["config"], sort_keys=True).encode()
        require(hashlib.sha256(cfg).hexdigest()==meta["config_sha256"], "Config mismatch")
        for path, digest in {**meta["hashes"], **lock}.items():
            data = Path(path).read_bytes().replace(b"\r\n", b"\n")
            require(digest in {hashlib.sha256(b).hexdigest() for b in (data,data.replace(b"\n",b"\r\n"))},
                    f"{run} changed input {path}")
    sim = read(ROOT/"registered-01/result.json")
    require(set(sim)=={"selective_harm","random_gain","policy_null","bad_audit"}, "Missing stress cases")
    for case, report in sim.items():
        cell = report["budgets"]["0.25"]
        counts = cell["decisions"]
        require(sum(counts.values())==500 and cell["mean_requests"]==500, "Incomplete replication")
        lo, hi = cell["simultaneous_one_sided"]
        passed = lo > .5 if case=="random_gain" else hi < .05
        print(case, counts, "screen", passed, "covered",cell["covered"])
    values = read(ROOT/"value-02/result.json")
    require(set(values)=={"xroutebench","routerbench"}, "Missing dataset")
    for name, run in values.items():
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
