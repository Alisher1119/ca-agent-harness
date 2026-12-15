"""Score harness recordings with the continuous-auth naive, hardened and pacing-aware detectors.

Detectors are built with the notebook's OWN code (make_xgb, GROUPS, ATTACKS, transplant; read from
agent_detection_experiments.ipynb at run time, never edited) and the same protocol as its section 8:

  for seed in range(N_SEEDS):
      split FP-Agent humans 70/30 by user (GroupShuffleSplit(random_state=seed)) -> Htr, Hte
      naive    = make_xgb on Htr + all FP-Agent agents
      hardened = same + training agents with mouse / mouse+scroll / mouse+scroll+keys transplanted from Htr
      pacing-aware = section 15's "hardened + pacing": TRAIN_AUG adds pacing; mouse+pacing;
                 mouse+keys+pacing; scroll+keys+pacing (7 group sets; read from the notebook)
      threshold = quantile of held-out human (Hte) scores at 1 - FPR   (FPR = 5% and 1%)
      detection rate of a cell = share of its harness sessions scoring >= threshold

All seven FP-Agent agents are in training (the harness agent is unseen by construction), unlike section 8's
leave-one-agent-out. Seed CIs cover model/split variability only, not the small number of sessions per cell
(n is reported with every cell).

    python scripts/score_detectors.py "recordings/sample/*/*.json" "recordings/cdp_v1/*/*.json"

Inputs: <ca-root>/results/features_full.csv (read only). Outputs in results/ of this repo:
  harness_features.csv, detector_scores.csv (per session x seed x model), detection_rates.csv (per cell).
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
from check_features import exec_defs, load_notebook_code  # noqa: E402

FPRS = (0.05, 0.01)
CELL = ["task", "agent", "input", "pacing", "typing"]
PACING_FEATS = ["mf_gap_log_med", "mf_gap_cv", "mf_gap_think_band_frac"]
SECTION8_CELL, HELPERS_CELL, CONFIG_CELL, PACING_CELL = 29, 14, 3, 45
MODEL_ORDER = {"naive": 0, "hardened": 1, "pacing-aware": 2}
TRAIN_AUG_NAMES = {"hardened": "hardened", "hardened + pacing": "pacing-aware"}  # notebook name -> ours


def load_detector_code(ca_root: Path):
    """Notebook functions + settings: feature code, make_xgb, GROUPS/transplant (s8), TRAIN_AUG (s15)."""
    g = load_notebook_code(ca_root)
    cells = json.loads((ca_root / "agent_detection_experiments.ipynb").read_text(encoding="utf-8"))["cells"]
    exec_defs("".join(cells[CONFIG_CELL]["source"]), g)          # N_SEEDS, RANDOM_STATE, ...
    exec_defs("".join(cells[HELPERS_CELL]["source"]), g)         # make_xgb, ...
    full = pd.read_csv(ca_root / "results" / "features_full.csv")
    g["FP_COLS"] = [c for c in full if c.startswith("fp_")]
    g["MF_COLS"] = [c for c in full if c.startswith("mf_")]
    exec_section8_defs("".join(cells[SECTION8_CELL]["source"]), g)
    exec_section8_defs("".join(cells[PACING_CELL]["source"]), g)  # PACING_ATTACKS, TRAIN_AUG
    assert set(g["TRAIN_AUG"]) == set(TRAIN_AUG_NAMES), g["TRAIN_AUG"].keys()
    return g, full


def build_models(g, Htr, Atr, rng):
    """naive + one model per notebook TRAIN_AUG entry, transplants drawn in the notebook's order (s15)."""
    make_xgb, transplant, cols = g["make_xgb"], g["transplant"], g["ALL_COLS"]
    sets = {"naive": pd.concat([Htr, Atr])}
    for name, groups in g["TRAIN_AUG"].items():
        sets[TRAIN_AUG_NAMES[name]] = pd.concat([Htr, Atr] + [transplant(Atr, Htr, grp, rng) for grp in groups])
    return {k: make_xgb(tr.is_agent.values).fit(tr[cols].to_numpy(float), tr.is_agent.values) for k, tr in sets.items()}


def exec_section8_defs(src: str, g: dict) -> None:
    """Run cell 29's definitions (fp lambda, GROUPS, ALL_COLS, ATTACKS, transplant, ...) but not the experiment."""
    for n in ast.parse(src).body:
        if isinstance(n, ast.Expr):  # prints/displays of the experiment output
            continue
        names = {x.id for x in ast.walk(n) if isinstance(x, ast.Name)}
        if names & {"df", "hum_res", "OUT_DIR", "display"} and not isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            continue
        exec(ast.unparse(n), g)


def session_files(patterns):
    import glob
    files = sorted({Path(p).resolve() for pat in patterns for p in glob.glob(pat) if not p.endswith(".meta.json")})
    keep, meta = [], {}
    for f in files:
        m = f.with_name(f.stem + ".meta.json")
        info = json.loads(m.read_text(encoding="utf-8")) if m.exists() else {}
        if info.get("status", "ok") != "ok":
            print("skip (status not ok):", f.name)
            continue
        keep.append(f)
        meta[f] = info
    return keep, meta


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    from scipy.stats import t
    h = t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return max(0.0, x.mean() - h), min(1.0, x.mean() + h)


def sanity(g, full, hum, n_seeds, out):
    """Positive control: same models, thresholds and seeds, but one FP-Agent agent held out of training and
    scored (leave-one-agent-out, no transplant). Should reproduce ~100% detection."""
    from sklearn.model_selection import GroupShuffleSplit
    cols_all = g["ALL_COLS"]
    rows, t0 = [], time.time()
    names = sorted(full.loc[full.is_agent == 1, "label"].unique())
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        i, j = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(hum, groups=hum.user))
        Htr, Hte = hum.iloc[i], hum.iloc[j]
        for held in names:
            Atr, Ate = full[(full.is_agent == 1) & (full.label != held)], full[full.label == held]
            for name, m in build_models(g, Htr, Atr, rng).items():
                sh = m.predict_proba(Hte[cols_all].to_numpy(float))[:, 1]
                sa = m.predict_proba(Ate[cols_all].to_numpy(float))[:, 1]
                rows.append(dict(model=name, seed=seed, held_out_agent=held, n=len(sa),
                                 **{f"det@{int(f * 100)}%FPR": float((sa >= np.quantile(sh, 1 - f)).mean()) for f in FPRS}))
        print(f"  sanity seed {seed}: done ({time.time() - t0:.0f}s)", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(out / "sanity_heldout_agents.csv", index=False)
    cols = [f"det@{int(f * 100)}%FPR" for f in FPRS]
    per_seed = D.groupby(["model", "seed"])[cols].mean()   # mean over held-out agents, per seed
    summ = per_seed.groupby("model").agg(["mean", lambda x: "[%.3f, %.3f]" % ci95(x)])
    print("Sanity, held-out FP-Agent agents (mean over agents, then seeds):")
    print(summ.round(3).to_string())
    print(D.groupby(["model", "held_out_agent"])[cols].mean().round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ca-root", default=r"E:\research\continuous-auth")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=None, help="default: the notebook's N_SEEDS")
    ap.add_argument("--sanity", action="store_true",
                    help="also: leave-one-FP-Agent-agent-out detection with the same models/thresholds "
                         "(results/sanity_heldout_agents.csv)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ca_root = Path(a.ca_root)

    # ---- notebook code
    g, full = load_detector_code(ca_root)
    ALL_COLS = g["ALL_COLS"]
    n_seeds = a.seeds or g["N_SEEDS"]
    print(f"notebook code loaded: {len(ALL_COLS)} features, N_SEEDS={n_seeds}, "
          f"training augmentation: {g['TRAIN_AUG']}")

    # ---- harness sessions -> features (notebook's load_sessions + build_features)
    files, meta = session_files(a.files)
    rows = []
    for f in files:
        s = g["load_sessions"]([f])
        assert len(s) == 1, f
        feats = g["build_features"](s)
        info = meta[f]
        feats["input"], feats["pacing"] = info.get("input", "?"), info.get("pacing", "?")
        feats["typing"] = info.get("typing", "keys")
        feats["agent"] = info.get("llm_backend") or "script"
        feats["seed_session"], feats["file"] = info.get("seed"), str(f)
        rows.append(feats)
    H = pd.concat(rows, ignore_index=True)
    H.to_csv(out / "harness_features.csv", index=False)
    print(f"{len(H)} harness sessions:", H.groupby(CELL).size().to_dict())
    XH = H[ALL_COLS].to_numpy(float)

    # ---- detectors, section-8 protocol, all FP-Agent agents in training
    from sklearn.model_selection import GroupShuffleSplit
    hum, agents = full[full.is_agent == 0], full[full.is_agent == 1]
    score_rows, t0 = [], time.time()
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        i, j = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(hum, groups=hum.user))
        Htr, Hte = hum.iloc[i], hum.iloc[j]
        for name, m in build_models(g, Htr, agents, rng).items():
            sh = m.predict_proba(Hte[ALL_COLS].to_numpy(float))[:, 1]
            thr = {fpr: float(np.quantile(sh, 1 - fpr)) for fpr in FPRS}
            sa = m.predict_proba(XH)[:, 1]
            for k in range(len(H)):
                score_rows.append(dict(model=name, seed=seed, file=H.file[k], task=H.task[k], agent=H.agent[k], input=H["input"][k],
                                       pacing=H.pacing[k], typing=H.typing[k], score=float(sa[k]), n_heldout_humans=len(sh),
                                       **{f"thr_{int(f * 100)}fpr": thr[f] for f in FPRS},
                                       **{f"det_{int(f * 100)}fpr": int(sa[k] >= thr[f]) for f in FPRS}))
        print(f"  seed {seed}: done ({time.time() - t0:.0f}s)", flush=True)
    S = pd.DataFrame(score_rows)
    S.to_csv(out / "detector_scores.csv", index=False)

    # ---- per-cell detection rates: mean over seeds of the per-seed share detected, t-based 95% CI over seeds
    rates = []
    per_seed = S.groupby(["model"] + CELL + ["seed"]).agg(
        n=("score", "size"), **{f"r{int(f * 100)}": (f"det_{int(f * 100)}fpr", "mean") for f in FPRS},
        med_score=("score", "median")).reset_index()
    pmed = H.groupby(CELL)[PACING_FEATS].median()
    for key, d in per_seed.groupby(["model"] + CELL):
        row = dict(zip(["model"] + CELL, key), n_sessions=int(d.n.iloc[0]), n_seeds=len(d),
                   median_score=round(float(d.med_score.mean()), 3))
        for f in FPRS:
            col = f"r{int(f * 100)}"
            lo, hi = ci95(d[col])
            row[f"det@{int(f * 100)}%FPR"] = round(float(d[col].mean()), 3)
            row[f"ci95@{int(f * 100)}%FPR"] = f"[{lo:.3f}, {hi:.3f}]"
        row.update({f"med_{c[3:]}": round(float(pmed.loc[key[1:], c]), 3) for c in PACING_FEATS})
        rates.append(row)
    R = pd.DataFrame(rates).sort_values(["model"] + CELL, key=lambda c: c.map(MODEL_ORDER).fillna(c) if c.name == "model" else c)
    R.to_csv(out / "detection_rates.csv", index=False)
    pd.set_option("display.width", 220)
    print(R.to_string(index=False))
    if a.sanity:
        sanity(g, full, hum, n_seeds, out)
    print(f"wrote {out / 'detection_rates.csv'}, {out / 'detector_scores.csv'}, {out / 'harness_features.csv'}")


if __name__ == "__main__":
    main()
