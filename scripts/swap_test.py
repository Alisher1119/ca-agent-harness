"""Swap test: is the fill-typing jump in hardened detection due to pacing or to keyboard features?

Matched pairs = same task and trial (same seed) in HL-CDP-llm (keystroke typing) and HL-CDP-llm-fill.
For each pair, feature groups (the notebook's own GROUPS["pacing"] / GROUPS["keys"]) are copied from the
partner session, and the result is rescored with the same naive/hardened models, seeds and held-out-human
thresholds as score_detectors.py:

  fill  | as recorded          keys  | as recorded
  fill  | pacing <- keys       keys  | pacing <- fill
  fill  | keyboard <- keys     keys  | keyboard <- fill
  fill  | both <- keys         keys  | both <- fill

Needs results/harness_features.csv from score_detectors.py. Writes results/swap_test.csv (per cell) and
results/swap_scores.csv (per session x seed x model).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_features import exec_defs, load_notebook_code  # noqa: E402
from score_detectors import CONFIG_CELL, FPRS, HELPERS_CELL, SECTION8_CELL, ci95, exec_section8_defs  # noqa: E402

KEYS_LABEL, FILL_LABEL = "HL-CDP-llm", "HL-CDP-llm-fill"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ca-root", default=r"E:\research\continuous-auth")
    ap.add_argument("--features", default="results/harness_features.csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    ca_root, out = Path(a.ca_root), Path(a.out)

    g = load_notebook_code(ca_root)
    cells = json.loads((ca_root / "agent_detection_experiments.ipynb").read_text(encoding="utf-8"))["cells"]
    exec_defs("".join(cells[CONFIG_CELL]["source"]), g)
    exec_defs("".join(cells[HELPERS_CELL]["source"]), g)
    full = pd.read_csv(ca_root / "results" / "features_full.csv")
    g["FP_COLS"] = [c for c in full if c.startswith("fp_")]
    g["MF_COLS"] = [c for c in full if c.startswith("mf_")]
    exec_section8_defs("".join(cells[SECTION8_CELL]["source"]), g)
    make_xgb, transplant, ATTACKS, ALL_COLS, GROUPS = g["make_xgb"], g["transplant"], g["ATTACKS"], g["ALL_COLS"], g["GROUPS"]
    n_seeds = g["N_SEEDS"]

    H = pd.read_csv(a.features)
    K = H[H.label == KEYS_LABEL].set_index(["task", "trial"]).sort_index()
    F = H[H.label == FILL_LABEL].set_index(["task", "trial"]).sort_index()
    pairs = K.index.intersection(F.index)
    K, F = K.loc[pairs], F.loc[pairs]
    print(f"{len(pairs)} matched pairs:", pd.Series([p[0] for p in pairs]).value_counts().to_dict())
    swaps = {"as recorded": [], "pacing from partner": ["pacing"], "keyboard from partner": ["keys"],
             "pacing+keyboard from partner": ["pacing", "keys"]}
    variants = []  # (typing, swap name, DataFrame)
    for typing, own, partner in [("fill", F, K), ("keys", K, F)]:
        for name, grps in swaps.items():
            X = own.copy()
            for grp in grps:
                X[GROUPS[grp]] = partner[GROUPS[grp]].to_numpy()
            variants.append((typing, name, X.reset_index()))

    from sklearn.model_selection import GroupShuffleSplit
    hum, agents = full[full.is_agent == 0], full[full.is_agent == 1]
    rows, t0 = [], time.time()
    for seed in range(n_seeds):  # identical to score_detectors.py
        rng = np.random.default_rng(seed)
        i, j = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(hum, groups=hum.user))
        Htr, Hte = hum.iloc[i], hum.iloc[j]
        tr = pd.concat([Htr, agents])
        m_naive = make_xgb(tr.is_agent.values).fit(tr[ALL_COLS].to_numpy(float), tr.is_agent.values)
        aug = [transplant(agents, Htr, grp, rng) for k, grp in ATTACKS.items() if k not in ("none", "everything")]
        tr2 = pd.concat([Htr, agents] + aug)
        m_hard = make_xgb(tr2.is_agent.values).fit(tr2[ALL_COLS].to_numpy(float), tr2.is_agent.values)
        for model, m in [("naive", m_naive), ("hardened", m_hard)]:
            sh = m.predict_proba(Hte[ALL_COLS].to_numpy(float))[:, 1]
            thr = {f: float(np.quantile(sh, 1 - f)) for f in FPRS}
            for typing, name, X in variants:
                s = m.predict_proba(X[ALL_COLS].to_numpy(float))[:, 1]
                for k in range(len(X)):
                    rows.append(dict(model=model, seed=seed, typing=typing, swap=name, task=X.task[k], trial=X.trial[k],
                                     score=float(s[k]), **{f"det_{int(f * 100)}": int(s[k] >= thr[f]) for f in FPRS}))
        print(f"  seed {seed}: done ({time.time() - t0:.0f}s)", flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(out / "swap_scores.csv", index=False)

    per_seed = S.groupby(["model", "task", "typing", "swap", "seed"])[[f"det_{int(f * 100)}" for f in FPRS]].mean().reset_index()
    res = []
    for key, d in per_seed.groupby(["model", "task", "typing", "swap"], sort=False):
        row = dict(zip(["model", "task", "typing", "swap"], key), n_pairs=sum(p[0] == key[1] for p in pairs))
        for f in FPRS:
            c = f"det_{int(f * 100)}"
            lo, hi = ci95(d[c])
            row[f"det@{int(f * 100)}%FPR"] = round(float(d[c].mean()), 3)
            row[f"ci95@{int(f * 100)}%FPR"] = f"[{lo:.3f}, {hi:.3f}]"
        res.append(row)
    R = pd.DataFrame(res)
    order = {n: i for i, n in enumerate(swaps)}
    R = R.sort_values(["model", "task", "typing", "swap"], key=lambda c: c.map(order) if c.name == "swap" else
                      (c.map({"naive": 0, "hardened": 1}) if c.name == "model" else c), ascending=[True, True, True, True])
    R.to_csv(out / "swap_test.csv", index=False)
    pd.set_option("display.width", 200)
    print(R.to_string(index=False))


if __name__ == "__main__":
    main()
