"""Task success and step latency per LLM agent from recordings/<dir>/LLM-*/*.meta.json -> <out>/task_success.csv."""
import argparse, glob, json, statistics as st
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--rec", default="recordings/llm_v1")
ap.add_argument("--out", default="results/llm_v1")
ap.add_argument("--skip", nargs="*", default=[], help="skip agent folders whose name contains any of these")
a = ap.parse_args()
rows = []
for f in sorted(glob.glob(f"{a.rec}/LLM-*/*.meta.json")):
    if any(k in Path(f).parent.name for k in a.skip):
        continue
    m = json.load(open(f, encoding="utf-8"))
    if m.get("status") != "ok":
        continue
    r = m.get("llm") or {}
    task = Path(f).name.split("_")[0]
    o = r.get("outcome") or {}
    ok = (o.get("cart_items", 0) >= 3 and bool(o.get("cart_open"))) if task == "Shopping" else o.get("replies", 0) >= 5
    lat = [s["latency"] for s in r.get("steps", []) if s.get("latency") is not None]
    rows.append(dict(agent=m.get("llm_backend") or r.get("backend"), task=task, success=int(ok), done=int(bool(r.get("done"))),
                     n_steps=r.get("n_steps"), errors=r.get("errors"), med_step_latency_s=st.median(lat) if lat else None))
D = pd.DataFrame(rows)
T = D.groupby(["agent", "task"]).agg(n=("success", "size"), success=("success", "sum"), done=("done", "sum"),
                                     med_steps=("n_steps", "median"), errors=("errors", "sum"),
                                     med_step_latency_s=("med_step_latency_s", "median")).reset_index()
Path(a.out).mkdir(parents=True, exist_ok=True)
T.to_csv(Path(a.out) / "task_success.csv", index=False)
print(T.to_string(index=False))
