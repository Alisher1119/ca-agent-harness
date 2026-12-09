"""Swap tests: copy one feature set between matched sessions and rescore, to see which features drive detection.

--mode typing (default): pairs = same task and trial (same seed) in HL-CDP-llm (keystrokes) vs HL-CDP-llm-fill.
    Swapped sets: the notebook's GROUPS["pacing"], GROUPS["keys"], and both.
    Output: results/swap_test.csv, results/swap_scores.csv
--mode input: pairs = same task, pacing, typing and trial (same seed) recorded with CDP input
    (recordings/cdp_v1, cdp_fill_v1) and OS input (recordings/os_v1).
    Swapped sets: the notebook's GROUPS["mouse"]; the ten recorder/synthetic-input features (ARTEFACT =
    RECORDER + SYNTHETIC, read from continuous-auth robustness_checks.ipynb); both.
    Output: results/swap_input_test.csv, results/swap_input_scores.csv

Each side is rescored with the same naive / hardened / pacing-aware models, seeds and held-out-human thresholds
as score_detectors.py. Needs results/harness_features.csv from score_detectors.py.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_detectors import FPRS, MODEL_ORDER, build_models, ci95, load_detector_code  # noqa: E402


def artefact_features(ca_root: Path) -> list[str]:
    """RECORDER + SYNTHETIC as defined in continuous-auth robustness_checks.ipynb (read, never edited)."""
    nb = json.loads((ca_root / "robustness_checks.ipynb").read_text(encoding="utf-8"))
    g = {}
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        for n in ast.parse("".join(c["source"])).body:
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("RECORDER", "SYNTHETIC", "ARTEFACT")
                                                 for t in n.targets):
                exec(ast.unparse(n), g)
    feats = g["RECORDER"] + g["SYNTHETIC"]
    assert len(feats) == 10, feats
    return feats


def pairs_typing(H):
    K = H[H.label == "HL-CDP-llm"].assign(side="keys")
    F = H[H.label == "HL-CDP-llm-fill"].assign(side="fill")
    return K, F, ["task", "trial"]


def pairs_input(H):
    src = H.file.str.replace("\\", "/", regex=False)
    C = H[src.str.contains("/recordings/cdp_v1/|/recordings/cdp_fill_v1/")].assign(side="cdp")
    O = H[src.str.contains("/recordings/os_v1/")].assign(side="os")
    return C, O, ["task", "pacing", "typing", "trial"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["typing", "input"], default="typing")
    ap.add_argument("--ca-root", default=r"E:\research\continuous-auth")
    ap.add_argument("--features", default="results/harness_features.csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    ca_root, out = Path(a.ca_root), Path(a.out)

    g, full = load_detector_code(ca_root)
    ALL_COLS, GROUPS = g["ALL_COLS"], g["GROUPS"]
    n_seeds = g["N_SEEDS"]

    H = pd.read_csv(a.features)
    if a.mode == "typing":
        A, B, key = pairs_typing(H)
        swaps = {"as recorded": [], "pacing from partner": GROUPS["pacing"], "keyboard from partner": GROUPS["keys"],
                 "pacing+keyboard from partner": GROUPS["pacing"] + GROUPS["keys"]}
        stem = "swap"
    else:
        A, B, key = pairs_input(H)
        art = artefact_features(ca_root)
        print("recorder/synthetic features:", art)
        swaps = {"as recorded": [], "mouse group from partner": GROUPS["mouse"],
                 "recorder/synthetic (10) from partner": art,
                 "mouse+recorder/synthetic from partner": sorted(set(GROUPS["mouse"]) | set(art)),
                 # diagnostics: CDP wheel deltas are fixed at 100 px, OS deltas vary
                 "scroll group from partner": GROUPS["scroll"],
                 "keyboard group from partner": GROUPS["keys"],
                 "mouse+scroll from partner": GROUPS["mouse"] + GROUPS["scroll"]}
        stem = "swap_input"
    A, B = A.set_index(key).sort_index(), B.set_index(key).sort_index()
    idx = A.index.intersection(B.index)
    assert idx.is_unique, "duplicate sessions for one pair key"
    A, B = A.loc[idx], B.loc[idx]
    print(f"{len(idx)} matched pairs:", pd.Series(list(idx)).map(lambda p: " ".join(map(str, p[:-1]))).value_counts().to_dict())

    variants = []  # (side, swap name, DataFrame)
    for own, partner in [(A, B), (B, A)]:
        for name, cols in swaps.items():
            X = own.copy()
            if cols:
                X[cols] = partner[cols].to_numpy()
            variants.append((own.side.iloc[0], name, X.reset_index()))

    from sklearn.model_selection import GroupShuffleSplit
    hum, agents = full[full.is_agent == 0], full[full.is_agent == 1]
    cell = [k for k in key if k != "trial"]
    rows, t0 = [], time.time()
    for seed in range(n_seeds):  # identical to score_detectors.py
        rng = np.random.default_rng(seed)
        i, j = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(hum, groups=hum.user))
        Htr, Hte = hum.iloc[i], hum.iloc[j]
        for model, m in build_models(g, Htr, agents, rng).items():
            sh = m.predict_proba(Hte[ALL_COLS].to_numpy(float))[:, 1]
            thr = {f: float(np.quantile(sh, 1 - f)) for f in FPRS}
            for side, name, X in variants:
                s = m.predict_proba(X[ALL_COLS].to_numpy(float))[:, 1]
                for k in range(len(X)):
                    rows.append(dict(model=model, seed=seed, side=side, swap=name, **{c: X[c][k] for c in key},
                                     score=float(s[k]), **{f"det_{int(f * 100)}": int(s[k] >= thr[f]) for f in FPRS}))
        print(f"  seed {seed}: done ({time.time() - t0:.0f}s)", flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(out / f"{stem}_scores.csv", index=False)

    grp = ["model"] + cell + ["side", "swap"]
    per_seed = S.groupby(grp + ["seed"]).agg(n=("score", "size"), **{f"det_{int(f * 100)}": (f"det_{int(f * 100)}", "mean") for f in FPRS}).reset_index()
    res = []
    for k, d in per_seed.groupby(grp, sort=False):
        row = dict(zip(grp, k), n_pairs=int(d.n.iloc[0]))
        for f in FPRS:
            c = f"det_{int(f * 100)}"
            lo, hi = ci95(d[c])
            row[f"det@{int(f * 100)}%FPR"] = round(float(d[c].mean()), 3)
            row[f"ci95@{int(f * 100)}%FPR"] = f"[{lo:.3f}, {hi:.3f}]"
        res.append(row)
    R = pd.DataFrame(res)
    order = {n: i for i, n in enumerate(swaps)}
    R = R.sort_values(grp, key=lambda c: c.map(order) if c.name == "swap" else (c.map(MODEL_ORDER) if c.name == "model" else c))
    R.to_csv(out / f"{stem}_test.csv", index=False)
    pd.set_option("display.width", 220)
    print(R.to_string(index=False))


if __name__ == "__main__":
    main()
