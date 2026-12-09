"""Load harness recordings with the continuous-auth notebook's OWN code and print the 84 features.

The functions (load_sessions, fp_features, motor_features, build_features) are taken from
`agent_detection_experiments.ipynb` at run time (only def/class/import statements are executed; the notebook
is read, never edited), so the recordings are featurised exactly as FP-Agent sessions are.

    python scripts/check_features.py recordings/HL-OS-human/*.json [--ca-root E:/research/continuous-auth]

Writes recordings/features_check.csv and compares key motor features with the FP-Agent medians in
<ca-root>/results/features_full.csv (human vs agent).
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import sys
from pathlib import Path

CELLS_FULL = [4]          # imports + FP-Agent featurizer setup (run as is)
CELLS_DEFS = [6, 8, 10, 11]  # Session/load_sessions, fp_features, motor_features, truncate/build_features
KEY = ["mf_has_mouse", "mf_mm_dt_cv", "mf_mm_dt_mode_frac", "mf_mm_straight_med", "mf_mm_submoves_med",
       "mf_fitts_rho", "mf_click_teleport_frac", "mf_click_hold_med", "mf_key_hold_med", "mf_key_ik_med",
       "mf_gap_log_med", "mf_gap_cv", "mf_gap_think_band_frac", "mf_idle_motion_frac", "mf_scroll_quant_frac"]


def exec_defs(src: str, g: dict) -> None:
    """Run only def/class/import statements and UPPERCASE constants of a cell (no experiment code)."""
    for n in ast.parse(src).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
            exec(ast.unparse(n), g)
        elif isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in n.targets):
            try:
                exec(ast.unparse(n), g)
            except NameError:  # constants computed from experiment data (e.g. FP_COLS from df): not needed
                pass


def load_notebook_code(ca_root: Path) -> dict:
    nb = json.loads((ca_root / "agent_detection_experiments.ipynb").read_text(encoding="utf-8"))
    cells = nb["cells"]
    import types
    mod = types.ModuleType("nbcode")      # dataclasses need a real module in sys.modules
    sys.modules["nbcode"] = mod
    g = mod.__dict__
    g["display"] = print
    exec("from pathlib import Path\nimport os, sys, warnings, time\n"
         "FPAGENT_REPO = Path('fp-agent'); HUMAN_LABEL = 'Human'; RANDOM_STATE = 42", g)
    cwd = os.getcwd()
    os.chdir(ca_root)  # the notebook resolves fp-agent/ relative to the project root
    try:
        for i in CELLS_FULL:
            exec("".join(cells[i]["source"]), g)
        for i in CELLS_DEFS:
            exec_defs("".join(cells[i]["source"]), g)
    finally:
        os.chdir(cwd)
    for name in ("load_sessions", "fp_features", "motor_features", "build_features"):
        assert name in g, f"{name} not found in the notebook"
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ca-root", default=r"E:\research\continuous-auth")
    ap.add_argument("--out", default="recordings/features_check.csv")
    ap.add_argument("--all", action="store_true", help="also load aborted/contaminated sessions")
    a = ap.parse_args()
    files = sorted({Path(p) for f in a.files for p in glob.glob(f)} - {Path(p) for f in a.files for p in glob.glob(f) if p.endswith(".meta.json")})
    files = [f.resolve() for f in files]
    if not a.all:  # only clean sessions: status ok in the meta file (not aborted / contaminated)
        def ok(f):
            m = f.with_name(f.stem + ".meta.json")
            return not m.exists() or json.loads(m.read_text(encoding="utf-8")).get("status", "ok") == "ok"
        skipped = [f.name for f in files if not ok(f)]
        files = [f for f in files if ok(f)]
        if skipped:
            print("skipped (status not ok):", skipped)
    ca_root = Path(a.ca_root)
    g = load_notebook_code(ca_root)
    import pandas as pd
    sessions = g["load_sessions"](files)
    print(f"{len(sessions)} sessions loaded from {len(files)} files")
    df = g["build_features"](sessions)
    fp_cols = [c for c in df if c.startswith("fp_")]
    mf_cols = [c for c in df if c.startswith("mf_")]
    print(f"{len(fp_cols)} FP-Agent + {len(mf_cols)} motor features; FP featurizer errors: {g['FP_ERRORS'] or 'none'}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    ref = ca_root / "results" / "features_full.csv"
    pd.set_option("display.width", 200)
    tab = df.set_index(df.label + "/" + df.task + "#" + df.trial.astype(str))[KEY].T
    if ref.exists():
        full = pd.read_csv(ref, usecols=["label"] + KEY)
        tab.insert(0, "FP-Agent agents (median)", full[full.label != "Human"][KEY].median())
        tab.insert(0, "FP-Agent humans (median)", full[full.label == "Human"][KEY].median())
    print(tab.round(3).to_string())
    print(f"wrote {a.out}")


if __name__ == "__main__":
    sys.exit(main())
