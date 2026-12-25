"""Alternatives to substitution-augmented training on the harness recordings.

Same protocol, seeds and models as score_detectors.py (naive, hardened, pacing-aware must reproduce the
detector_scores.csv of each result folder; checked at the end), plus detectors that need no substituted copies:

  one detector per group, maximum / mean   four standard detectors (mouse, scroll, keys, pacing), scores combined
  group masking                            real sessions + copies of all training sessions in which the groups of each
                                           training substitution of the hardened detector are set to missing
  group masking, with pacing sets          the same with the seven group sets of the pacing-aware variant
  pacing features only                     standard detector on the three pacing features
  standard without the mouse group         standard detector without the 43 mouse features

The features are read from harness_features.csv of results/, results/llm_v1/ and results/llm_os_v1/ (written by
score_detectors.py); nothing is recorded or featurised here. Finished seeds are kept in a partial file, so a rerun
continues after an interruption.

    python scripts/score_baselines.py

Outputs in results/baselines/: baseline_scores.csv (session x seed x model), baseline_rates.csv (per cell and pooled,
mean over seeds, exact binomial interval over the sessions as in rate_intervals.py).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_detectors import CELL, FPRS, build_models, load_detector_code  # noqa: E402
from rate_intervals_cp import cp  # noqa: E402

SETS = {"scripted": "", "llm_v1": "llm_v1", "llm_os_v1": "llm_os_v1"}
DROP_AGENTS = {"ollama:qwen3:14b"}
REPRO = ("naive", "hardened", "pacing-aware")


class Fitted:
    def __init__(self, make, tr, cols):
        self.cols = cols
        self.m = make(tr.is_agent.values).fit(tr[cols].to_numpy(float), tr.is_agent.values)

    def score(self, X):
        return self.m.predict_proba(X[self.cols].to_numpy(float))[:, 1]


class Combined:
    def __init__(self, parts, how):
        self.parts, self.how = parts, how

    def score(self, X):
        return getattr(np, self.how)([p.score(X) for p in self.parts], axis=0)


class Wrapped:  # a model of build_models on all columns
    def __init__(self, m, cols):
        self.m, self.cols = m, cols

    def score(self, X):
        return self.m.predict_proba(X[self.cols].to_numpy(float))[:, 1]


def masked_copies(tr, sets, groups):
    out = []
    for s in sets:
        m = tr.copy()
        m[sum((groups[x] for x in s), [])] = np.nan
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ca-root", default=r"E:\research\continuous-auth")
    ap.add_argument("--seeds", type=int, default=None)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = root / "results" / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    g, full = load_detector_code(Path(a.ca_root))
    ALL, GROUPS, TRAIN_AUG, mk = g["ALL_COLS"], g["GROUPS"], g["TRAIN_AUG"], g["make_xgb"]
    n_seeds = a.seeds or g["N_SEEDS"]
    no_mouse = [c for c in ALL if c not in set(GROUPS["mouse"])]

    H = []
    for name, d in SETS.items():
        h = pd.read_csv(root / "results" / d / "harness_features.csv")
        h["set"] = name
        if "agent" not in h:
            h["agent"] = "script"
        H.append(h[~h.agent.isin(DROP_AGENTS)])
    H = pd.concat(H, ignore_index=True)
    print(len(H), "sessions:", H.groupby("set").size().to_dict(), "| seeds:", n_seeds, flush=True)

    from sklearn.model_selection import GroupShuffleSplit
    hum, agents = full[full.is_agent == 0], full[full.is_agent == 1]
    part = out / "baseline_scores.partial.csv"
    S = pd.read_csv(part) if part.exists() else pd.DataFrame()
    done = set(S.seed.unique()) if len(S) else set()
    print("seeds already done:", sorted(done), flush=True)
    t0 = time.time()
    for seed in range(n_seeds):
        if seed in done:
            continue
        rng = np.random.default_rng(seed)
        i, j = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(hum, groups=hum.user))
        Htr, Hte = hum.iloc[i], hum.iloc[j]
        models = {k: Wrapped(m, ALL) for k, m in build_models(g, Htr, agents, rng).items()}
        tr = pd.concat([Htr, agents])
        per = [Fitted(mk, tr, GROUPS[x]) for x in GROUPS]
        models.update({
            "one detector per group, maximum": Combined(per, "max"),
            "one detector per group, mean": Combined(per, "mean"),
            "group masking": Fitted(mk, pd.concat([tr] + masked_copies(tr, TRAIN_AUG["hardened"], GROUPS)), ALL),
            "group masking, with pacing sets": Fitted(mk, pd.concat([tr] + masked_copies(tr, TRAIN_AUG["hardened + pacing"], GROUPS)), ALL),
            "pacing features only": per[list(GROUPS).index("pacing")],
            "standard without the mouse group": Fitted(mk, tr, no_mouse),
        })
        rows = []
        for name, m in models.items():
            sh, sa = m.score(Hte), m.score(H)
            thr = {f: float(np.quantile(sh, 1 - f)) for f in FPRS}
            d = H[["set", "file"] + CELL].copy()
            d["model"], d["seed"], d["score"] = name, seed, sa
            for f in FPRS:
                d[f"det_{int(f * 100)}fpr"] = (sa >= thr[f]).astype(int)
            rows.append(d)
        S = pd.concat([S] + rows, ignore_index=True)
        S.to_csv(part, index=False)
        print(f"  seed {seed}: done ({time.time() - t0:.0f}s)", flush=True)
    S = S[S.seed < n_seeds]
    S.to_csv(out / "baseline_scores.csv", index=False)
    part.unlink(missing_ok=True)

    # reproduction of score_detectors.py
    worst = 0
    for name, d in SETS.items():
        ref = pd.read_csv(root / "results" / d / "detector_scores.csv")
        c = S[(S.set == name) & S.model.isin(REPRO)].merge(ref[ref.seed < n_seeds], on=["model", "seed", "file"], suffixes=("", "_ref"))
        dif = int((c.det_5fpr != c.det_5fpr_ref).sum() + (c.det_1fpr != c.det_1fpr_ref).sum())
        worst += dif
        print(f"{name}: rows compared {len(c)}, decisions that differ from detector_scores.csv: {dif}, max |score difference| {float((c.score - c.score_ref).abs().max()):.2e}")
    print("REPRODUCTION", "exact" if worst == 0 else "DIFFERS")

    # rates: per cell, and pooled over tasks (and over agents for the LLM sets)
    rates = []
    pools = [(["set"] + CELL, {}), (["set", "agent", "input"], dict(task="all", pacing="all", typing="all")),
             (["set", "input"], dict(task="all", agent="all", pacing="all", typing="all"))]
    for by, fill in pools:
        for key, d in S.groupby(["model"] + by, sort=False):
            n = d.file.nunique()
            row = dict(zip(["model"] + by, key), **fill, n_sessions=n, n_seeds=d.seed.nunique())
            for f in FPRS:
                col = f"det_{int(f * 100)}fpr"
                r = float(d.groupby("seed")[col].mean().mean())
                lo, hi = cp(r * n, n)
                row[f"det@{int(f * 100)}%FPR"], row[f"cp_low@{int(f * 100)}%"], row[f"cp_high@{int(f * 100)}%"] = round(r, 4), round(lo, 4), round(hi, 4)
            rates.append(row)
    R = pd.DataFrame(rates)
    R = R[["model", "set", "task", "agent", "input", "pacing", "typing"] + [c for c in R if c not in ("model", "set", *CELL)]]
    R.to_csv(out / "baseline_rates.csv", index=False)
    pd.set_option("display.width", 250)
    p = R[R.task == "all"].pivot_table(index=["set", "agent", "input"], columns="model", values="det@5%FPR", sort=False)
    print((p * 100).round(1).to_string())


if __name__ == "__main__":
    main()
