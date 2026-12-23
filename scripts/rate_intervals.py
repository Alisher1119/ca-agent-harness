"""Exact (Clopper-Pearson) 95% intervals for the detection rates in detection_rates.csv.

The rate of a variant is the share of its n recorded sessions flagged, averaged over the detector seeds.
The interval treats the n sessions as the sample, with k = rate * n flagged (non-integer k is allowed in the
beta form of the Clopper-Pearson interval). Output: detection_rates_binom.csv next to each input file
(results/, results/llm_v1/, results/llm_os_v1/). Pooled rows (task = "all", and agent = "all" for the LLM runs)
add the sessions of the pooled cells, which are disjoint.
"""
from pathlib import Path
import pandas as pd
from scipy.stats import beta

root = Path(__file__).resolve().parents[1]
DROP_AGENTS = {"ollama:qwen3:14b"}          # superseded by oai:qwen4; not pooled


def cp(k, n):
    return (0.0 if k <= 0 else float(beta.ppf(0.025, k, n - k + 1)), 1.0 if k >= n else float(beta.ppf(0.975, k + 1, n - k)))


def row(key, op, n, k, seeds):
    lo, hi = cp(k, n)
    return dict(**key, operating_point=op, n_sessions=n, n_seeds=seeds, rate=round(k / n, 4), k_mean=round(k, 2),
                cp_low=round(lo, 4), cp_high=round(hi, 4))


def intervals(path):
    r = pd.read_csv(path)
    llm = "agent" in r.columns
    keys = ["model", "task"] + (["agent"] if llm else []) + ["input", "pacing", "typing"]
    rows = []
    for _, x in r.iterrows():
        for col in ("det@5%FPR", "det@1%FPR"):
            rows.append(row({c: x[c] for c in keys}, col.split("@")[1], int(x["n_sessions"]), float(x[col]) * int(x["n_sessions"]),
                            int(x["n_seeds"])))
    cells = pd.DataFrame(rows)
    if llm:
        cells = cells[~cells.agent.isin(DROP_AGENTS)]
        pools = [(["model", "agent", "input"], dict(task="all")), (["model", "task", "input"], dict(agent="all")),
                 (["model", "input"], dict(task="all", agent="all"))]
    else:   # pooled over all variants of one model, input and operating point (sessions are disjoint across variants)
        pools = [(["model", "input"], dict(task="all", pacing="all", typing="all"))]
    for by, fill in pools:
        for vals, g in cells.groupby(by + ["operating_point"]):
            key = {c: g[c].iloc[0] for c in keys}; key.update(fill)
            rows.append(row(key, vals[-1], int(g.n_sessions.sum()), float(g.k_mean.sum()), int(g.n_seeds.iloc[0])))
    out = pd.DataFrame(rows)
    out.to_csv(path.with_name("detection_rates_binom.csv"), index=False)
    return out


for d in ("", "llm_v1", "llm_os_v1"):
    out = intervals(root / "results" / d / "detection_rates.csv")
    print(d or "results", len(out), "rows")
