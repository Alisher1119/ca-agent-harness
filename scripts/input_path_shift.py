"""Which features differ between the two input paths of the harness (automation interface, CDP, against OS input events)?

swap_test.py and swap_llm_scroll.py ask which feature group makes CDP input detectable by substituting it. This script
compares the recorded values directly, feature by feature, for the agents recorded with both paths: the scripted agent
(same seeds, tasks and variants through both paths), Claude Opus 5.5 and Qwen4.

Per feature and agent set:
  median_cdp / median_os, missing_cdp / missing_os (share of sessions in which the feature is undefined);
  auc: probability that the value of an OS session is larger than that of a CDP session of the same stratum
       (task, and variant for the scripted agent), ties counted as one half, missing values ranked below all others;
       strata are pooled by their numbers of pairs. 0.5 = no shift, 0 or 1 = the two paths do not overlap;
  separation = |2 * auc - 1|.
If the continuous-auth repository is given, the median of the FP-Agent participants is added for reference.
Nothing is trained. Output: results/input_path_shift.csv (all features and sets), printed: the features that separate the
two paths in every agent set.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_detectors import load_detector_code  # noqa: E402

root = Path(__file__).resolve().parents[1]
ca_root = Path(sys.argv[1] if len(sys.argv) > 1 else r"E:\research\continuous-auth")
g, full = load_detector_code(ca_root)
ALL_COLS, GROUPS = g["ALL_COLS"], g["GROUPS"]
GROUP_OF = {c: k for k, cols in GROUPS.items() for c in cols}
HUM = full[full.is_agent == 0]

S = pd.read_csv(root / "results" / "harness_features.csv")
S["stratum"] = S.task + " / " + S.pacing + " waits / " + S.typing
L = pd.concat([pd.read_csv(root / "results" / d / "harness_features.csv") for d in ("llm_v1", "llm_os_v1")], ignore_index=True)
L = L.drop_duplicates("file"); L["stratum"] = L.task
SETS = {"Scripted agent": S, "Claude Opus 5.5": L[L.agent == "api:claude-opus-5-5"], "Qwen4": L[L.agent == "oai:qwen4"]}


def auc_os_above_cdp(d: pd.DataFrame, col: str) -> float:
    """Stratified P(OS > CDP) + 0.5 P(equal); a missing value is ranked below every recorded value."""
    num = den = 0.0
    for _, s in d.groupby("stratum"):
        a = s.loc[s.input == "os", col].to_numpy(float); b = s.loc[s.input == "cdp", col].to_numpy(float)
        if len(a) == 0 or len(b) == 0:
            continue
        a = np.where(np.isnan(a), -np.inf, a); b = np.where(np.isnan(b), -np.inf, b)
        num += (a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum(); den += len(a) * len(b)
    return num / den if den else np.nan


rows = []
for name, d in SETS.items():
    cdp, osi = d[d.input == "cdp"], d[d.input == "os"]
    assert len(cdp) and len(osi), name
    print(f"{name}: {len(cdp)} CDP and {len(osi)} OS sessions, strata: {sorted(d.stratum.unique())}")
    for c in ALL_COLS:
        auc = auc_os_above_cdp(d, c)
        rows.append(dict(agent_set=name, feature=c, group=GROUP_OF[c], n_cdp=len(cdp), n_os=len(osi),
                         median_cdp=cdp[c].median(), median_os=osi[c].median(), missing_cdp=cdp[c].isna().mean(),
                         missing_os=osi[c].isna().mean(), auc=auc, separation=abs(2 * auc - 1),
                         human_median=HUM[c].median(), human_missing=HUM[c].isna().mean()))
out = pd.DataFrame(rows)
out.to_csv(root / "results" / "input_path_shift.csv", index=False)

sep = out.pivot(index="feature", columns="agent_set", values="separation")[list(SETS)]
sep["min"] = sep.min(axis=1); sep["group"] = [GROUP_OF[c] for c in sep.index]
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print("\nFeatures per group with separation >= 0.8 in every agent set / in at least one / number of features")
print(pd.DataFrame({"every set": sep[sep["min"] >= 0.8].groupby("group").size(),
                    "at least one": sep[sep[list(SETS)].max(axis=1) >= 0.8].groupby("group").size(),
                    "features": sep.groupby("group").size()}).fillna(0).astype(int).to_string())
top = sep.sort_values("min", ascending=False).head(20)
med = out.pivot(index="feature", columns="agent_set", values=["median_cdp", "median_os"])
print("\nTwenty features with the largest separation in the weakest agent set (medians CDP -> OS)")
for f, r in top.iterrows():
    cells = "  ".join(f"{s}: {med.loc[f, ('median_cdp', s)]:.3g} -> {med.loc[f, ('median_os', s)]:.3g} ({r[s]:.2f})" for s in SETS)
    print(f"{f:28s} {r['group']:7s} human {HUM[f].median():.3g} | {cells}")
print("\nMean separation per group and agent set")
print(out.groupby(["group", "agent_set"]).separation.mean().unstack()[list(SETS)].round(2).to_string())
