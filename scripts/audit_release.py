"""Descriptive release checks on an already disclosed matrix. No policy fitting."""
import json
from pathlib import Path
import math
import numpy as np
from m3_screen import tables

BASE = Path("results/phase3")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads((BASE/path).read_text("utf8"))


def audit():
    q, original, models = tables()
    import pandas as pd
    from m3_screen import ROOT
    full = pd.read_csv(ROOT/"matrix.csv")
    fill = full[full.source == "fill_7_4"]
    check(len(full) == 5428 and len(fill) == 388 and not set(fill.model).intersection(models),
          "Unexpected supplementary portfolio")
    retained = read("m3-arb/screen.json")["ids"]
    keep = q.index.isin(retained)
    scored = (original.score.notna() & original.cost.notna() & (original.n_judges >= 8))
    eligible = scored.groupby(original.prompt_id).all()
    check(len(retained) == keep.sum() == 198 and eligible.sum() == 199
          and eligible.loc[retained].all(), "Eligibility")
    groups = {}
    for key, mask in [("retained", keep), ("excluded", ~keep)]:
        rows = q[mask]
        cells = original[original.prompt_id.isin(rows.index)]
        groups[key] = dict(n=len(rows), chars=rows.question.str.len().mean(),
                           difficult=int(rows.difficulty.isin(["a difficult", "a very difficult"]).sum()),
                           score_cells=int(cells.score.count()), score=cells.score.mean(),
                           usd_per_cell=cells.cost.mean())
    report = read("m3-arb/first/result.json")
    q = q.loc[retained]
    sets = [q.index[q.ddc_domain.str[0].isin(list(c))] for c in ("013", "4567", "89A")]
    check(list(map(len, sets)) == [51, 73, 74] and len(set().union(*sets)) == 198, "Split")
    scores = original.pivot(index="prompt_id", columns="model", values="score")[models]
    costs = original.pivot(index="prompt_id", columns="model", values="cost")[models]
    warm, audit_ids, transfer = sets
    fixed = scores.loc[warm].mean().idxmax()
    cheap = costs.loc[warm].mean().idxmin()
    paired = {}
    for key, ids in [("audit", audit_ids), ("transfer", transfer)]:
        x = scores.loc[ids]
        d = x[fixed]-x[cheap]
        paired[key] = dict(wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                           losses=int((d < 0).sum()), mean_difference=d.mean(),
                           paired_sd=d.std(), headroom=x.max(axis=1).mean()-x.mean().max())
        check(math.isclose(paired[key]["headroom"], report[key]["headroom"]), "Hindsight")
        check(math.isclose(d.mean(), report["comparisons"]["fixed-cheap"][key]["diff"]), "Contrast")
        for policy, arm in [("fixed", fixed), ("cheap", cheap)]:
            check(math.isclose(costs.loc[ids, arm].sum(), report[key]["results"][policy]["usd"]), "Cost")
    transfer_cost = report["transfer"]["results"]
    ratio = transfer_cost["greedy"]["usd"]/transfer_cost["fixed"]["usd"]
    n = sum(len(v["trials"]) for v in read("value-02/result.json").values())
    m = sum(map(len, read("information-01/result.json").values()))
    check((n, m) == (600, 420), "Replay count")
    for x, y in ((.35/(.35+.65*.1), .8433734939759036), (.35+.585-.5, .435)):
        check(np.isclose(x, y), "Selection arithmetic")
    return dict(external=groups, paired=paired, transfer_greedy_cost_ratio=ratio, development_cells=n+m)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
