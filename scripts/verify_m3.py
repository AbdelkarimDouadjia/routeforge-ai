"""Recompute the evidence used by the local release. Does not launch serving."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from m3_local_score import analyze
from m3_external import LOCK, fingerprint

ROOT = Path("results/phase3")


def load(path):
    return path.read_text("utf8")


def read(path):
    return json.loads(load(path))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def recompute_archived():
    """Compare evaluation functions without issuing a new Git-bound study receipt."""
    from m3_screen import ROOT as cache, screen
    # The locked screen caches downloads under .venv/m3-arb and creates only the
    # last directory. Installs without a project .venv (CI) need the parent.
    cache.mkdir(parents=True, exist_ok=True)
    from m3_external import evaluate
    from m3_sensitivity import run
    from m3_stats import CONFIG, inversion_check, simulate
    import stress_monitor

    def statistics():
        return dict(historical_stress=stress_monitor.run(),
                    dev_inversion_crossings=inversion_check(), comparative=simulate(CONFIG))

    cases = [
        ("screen", screen, "m3-arb/screen.json"),
        ("external", evaluate, "m3-arb/first/result.json"),
        ("sensitivity", run, "m3-arb/sensitivity/result.json"),
        ("stats", statistics, "m3-stats-01/result.json"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for name, compute, expected in cases:
            out = Path(tmp) / (name + ".json")
            out.write_text(json.dumps(compute(), allow_nan=False), encoding="utf8")
            saved = read(ROOT/expected)
            if name == "sensitivity":
                saved = saved["result"]
            require(read(out) == saved, f"Reproduction differs for {name}")
            print(name, "reproduced", flush=True)


def verify(recompute=False):
    first = ROOT/"m3-arb/first"
    receipt = read(first/"receipt.json")
    require(receipt["lock"] == read(LOCK) == fingerprint(), "Frozen inputs differ")
    require(hashlib.sha256(load(first/"result.json").encode()).hexdigest() == receipt["sha256"],
            "External receipt differs")
    r = read(first/"result.json")
    comps = r["comparisons"]
    for row in comps.values():
        for stats in row["trials"].values():
            require(sum(stats[x] for x in ["favor", "retain", "abstain"]) == 500, "Incomplete tapes")
        if row["audit"]["share"] > .5:
            require(row["trials"]["bounds"]["favor"] == 500, "One-sided masking identity failed")
    require(r["success"] is False and r["joint_covered"] == 500, "Unexpected primary")
    folder = ROOT/"m3-local-01"
    require(analyze(folder) == read(folder/"report.json"), "Local regrade differs")
    s = read(ROOT/"m3-stats-01/result.json")
    require(s["historical_stress"] == read(Path("results/v0.3/monitor.json"))
            and s["dev_inversion_crossings"] == 141, "Historical mismatch")
    v = read(ROOT/"value-02/result.json")
    for name, result in read(ROOT/"m3-headroom-01/result.json").items():
        controls = v[name]["static"]
        for key, value in controls.items():
            require(abs(result["controls"][key]["utility"]-value) < 1e-10, "Control differs")
        paired = {}
        for row in v[name]["trials"]:
            if row["rate"] and row["response"] == 1 and not row["delay"]:
                key = f'{row["mode"]}/{row["strategy"]}/{row["rate"]}'
                paired.setdefault(key, []).append(row["net"][1]-max(controls.values()))
        require(paired == result["paired_deltas"] and len(paired) == 36, "Paired replay differs")
        require(max(paired, key=lambda x: sum(paired[x])) == result["hindsight_winner"], "Winner differs")
    print("Release receipts, negative screen, local regrade and paired comparisons verified.")
    if recompute:
        recompute_archived()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true")
    verify(parser.parse_args().recompute)
