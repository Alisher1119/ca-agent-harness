"""Which features make input sent through the automation interface (CDP) detectable by the pacing-aware detector?

swap_test.py --mode input shows it for the scripted agent on matched pairs: the scroll group. This script applies the
same substitution to the LLM sessions, which have no matched partner: the scroll features of a session are replaced by
those of a randomly drawn scripted-agent session of the same task recorded with the other input path
(CDP session <- OS donor, OS session <- CDP donor). The scripted sessions with human-like waits are included as a check.
Subsets of the scroll group are swapped as well.

Models, seeds and held-out-human thresholds are those of score_detectors.py. Rates are means over seeds; cp_low/cp_high
is the exact binomial 95% interval with the n sessions as the sample (as in rate_intervals.py).
Output: results/swap_llm_scroll.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_detectors import FPRS, build_models, load_detector_code  # noqa: E402

root = Path(__file__).resolve().parents[1]
ca_root = Path(sys.argv[1] if len(sys.argv) > 1 else r"E:\research\continuous-auth")
AGENTS = {"api:claude-opus-5-5": "Claude Opus 5.5", "ollama:gemma3:12b": "Gemma 3 12B", "oai:qwen4": "Qwen4"}

g, full = load_detector_code(ca_root)
ALL_COLS, GROUPS, n_seeds = g["ALL_COLS"], g["GROUPS"], g["N_SEEDS"]
SCROLL = list(GROUPS["scroll"])
STEP = [c for c in SCROLL if c in ("fp_26", "fp_27", "fp_28", "fp_29", "mf_scroll_quant_frac", "mf_scroll_unique_ratio")]
RATE = [c for c in SCROLL if c in ("fp_30", "fp_31", "fp_32", "fp_33")]
REST = [c for c in SCROLL if c not in STEP + RATE]
SWAPS = {"as recorded": [], "scroll group (14)": SCROLL, "fp_26-29, scroll_quant_frac, scroll_unique_ratio (6)": STEP,
         "fp_30-33 (4)": RATE, "other scroll features (4)": REST, "mouse group": list(GROUPS["mouse"]),
         "keyboard group": list(GROUPS["keys"])}

S = pd.read_csv(root / "results" / "harness_features.csv")                     # scripted agent (donors and check)
S["who"] = "Scripted, " + S.pacing + " waits, " + S.typing
L = pd.concat([pd.read_csv(root / "results" / d / "harness_features.csv") for d in ("llm_v1", "llm_os_v1")], ignore_index=True)
L = L[L.agent.isin(AGENTS)].drop_duplicates("file"); L["who"] = L.agent.map(AGENTS)
P = pd.concat([L, S[(S.pacing == "human") & (S.typing == "keys")]], ignore_index=True)   # probes
print(P.groupby(["who", "input", "task"]).size().unstack().to_string())

hum, agents = full[full.is_agent == 0], full[full.is_agent == 1]
rows, t0 = [], time.time()
for seed in range(n_seeds):                                                     # identical to score_detectors.py
    rng = np.random.default_rng(seed)
    i, j = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(hum, groups=hum.user))
    Htr, Hte = hum.iloc[i], hum.iloc[j]
    models = build_models(g, Htr, agents, rng)
    rng_d = np.random.default_rng(30_000 + seed)                                # donors: own generator
    variants = {}
    for name, cols in SWAPS.items():
        X = P.copy()
        if cols:
            for (inp, task), idx in P.groupby(["input", "task"]).groups.items():
                D = S[(S.input == ("os" if inp == "cdp" else "cdp")) & (S.task == task)]
                X.loc[idx, cols] = D.iloc[rng_d.integers(0, len(D), len(idx))][cols].to_numpy()
        variants[name] = X
    for model, m in models.items():
        sh = m.predict_proba(Hte[ALL_COLS].to_numpy(float))[:, 1]
        thr = {f: float(np.quantile(sh, 1 - f)) for f in FPRS}
        for name, X in variants.items():
            s = m.predict_proba(X[ALL_COLS].to_numpy(float))[:, 1]
            for f in FPRS:
                d = X.assign(det=(s >= thr[f]).astype(int))
                for by, lab in ((["who", "input", "task"], None), (["who", "input"], "all")):
                    for k, v in d.groupby(by).det.agg(["mean", "size"]).iterrows():
                        k = k if lab is None else (*k, lab)
                        rows.append(dict(model=model, seed=seed, who=k[0], input=k[1], task=k[2], swap=name,
                                         operating_point=f"{int(f * 100)}%FPR", n_sessions=int(v["size"]), det=float(v["mean"])))
    print(f"  seed {seed}: done ({time.time() - t0:.0f}s)", flush=True)

R = pd.DataFrame(rows)
grp = ["model", "who", "input", "task", "swap", "operating_point"]
out = R.groupby(grp, sort=False).agg(n_sessions=("n_sessions", "first"), n_seeds=("seed", "nunique"), rate=("det", "mean"),
                                     seed_min=("det", "min"), seed_max=("det", "max")).reset_index()
k, n = out.rate * out.n_sessions, out.n_sessions
out["cp_low"] = np.where(k <= 0, 0.0, beta.ppf(0.025, k.clip(lower=1e-12), n - k + 1))
out["cp_high"] = np.where(k >= n, 1.0, beta.ppf(0.975, k + 1, (n - k).clip(lower=1e-12)))
out.round(4).to_csv(root / "results" / "swap_llm_scroll.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
v = out[(out.model == "pacing-aware") & (out.operating_point == "5%FPR")]
print(v.pivot_table(index=["who", "input", "task"], columns="swap", values="rate", sort=False).mul(100).round(1).to_string())
