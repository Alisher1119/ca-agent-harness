"""Exact (Clopper-Pearson) 95% intervals for the detection rates in results/detection_rates.csv.

The rate of a variant is the share of its n recorded sessions flagged, averaged over the detector seeds.
The interval treats the n sessions as the sample, with k = rate * n flagged (non-integer k is allowed in the
beta form of the Clopper-Pearson interval). Output: results/detection_rates_binom.csv.
"""
from pathlib import Path
import pandas as pd
from scipy.stats import beta

root = Path(__file__).resolve().parents[1]
r = pd.read_csv(root / "results" / "detection_rates.csv")
rows = []
for _, x in r.iterrows():
    n = int(x["n_sessions"])
    for col in ("det@5%FPR", "det@1%FPR"):
        k = float(x[col]) * n
        lo = 0.0 if k <= 0 else beta.ppf(0.025, k, n - k + 1)
        hi = 1.0 if k >= n else beta.ppf(0.975, k + 1, n - k)
        rows.append(dict(model=x["model"], task=x["task"], input=x["input"], pacing=x["pacing"], typing=x["typing"],
                         operating_point=col.split("@")[1], n_sessions=n, n_seeds=int(x["n_seeds"]),
                         rate=round(float(x[col]), 4), k_mean=round(k, 2), cp_low=round(lo, 4), cp_high=round(hi, 4)))
# pooled over all variants of one model, input and operating point (sessions are disjoint across variants)
for (m, inp, op), g in pd.DataFrame(rows).groupby(["model", "input", "operating_point"]):
    n, k = int(g.n_sessions.sum()), float(g.k_mean.sum())
    rows.append(dict(model=m, task="all", input=inp, pacing="all", typing="all", operating_point=op, n_sessions=n,
                     n_seeds=int(g.n_seeds.iloc[0]), rate=round(k / n, 4), k_mean=round(k, 2),
                     cp_low=round(0.0 if k <= 0 else beta.ppf(0.025, k, n - k + 1), 4),
                     cp_high=round(beta.ppf(0.975, k + 1, n - k), 4)))
out = pd.DataFrame(rows)
out.to_csv(root / "results" / "detection_rates_binom.csv", index=False)
print(out[(out.model == "naive") & (out.input == "cdp") & (out.operating_point == "5%FPR")].to_string(index=False))
