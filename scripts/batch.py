"""Record a grid of sessions with fixed seeds; resumable, with one retry for aborted/contaminated trials.

    python scripts/batch.py --input cdp --tasks shop forums --pacings human llm --trials 10 --out recordings/cdp_v1

Seed of a trial = 100000*task_id + 10000*pacing_id + 100*input_id + trial (ids below), so every cell is
reproducible. --typing fill reuses the keys seeds (matched trials; the random streams diverge after the first
text field, because fill draws no typing times). Progress goes to <out>/batch_log.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.run import record  # noqa: E402

TASK_ID = {"shop": 1, "forums": 2, "flights": 3}
PACING_ID = {"human": 1, "llm": 2, "none": 3}
INPUT_ID = {"cdp": 1, "os": 2}


def done_ok(out: Path, label: str, task_name: str, trial: int) -> bool:
    for m in (out / label).glob(f"{task_name}_{trial:03d}_*.meta.json"):
        if json.loads(m.read_text(encoding="utf-8")).get("status") == "ok":
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", choices=sorted(INPUT_ID), default="cdp")
    ap.add_argument("--tasks", nargs="+", default=["shop", "forums"])
    ap.add_argument("--pacings", nargs="+", default=["human", "llm"])
    ap.add_argument("--typing", choices=["keys", "fill"], default="keys")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed-input", choices=sorted(INPUT_ID), default=None,
                    help="use the seeds of this input path (e.g. --input os --seed-input cdp = matched to CDP runs)")
    ap.add_argument("--out", default="recordings/cdp_v1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from harness.tasks import TASKS
    log = (out / "batch_log.jsonl").open("a", encoding="utf-8")
    t_start = time.time()
    for task in a.tasks:
        for pacing in a.pacings:
            label = f"HL-{a.input.upper()}-{pacing}" + ("-fill" if a.typing == "fill" else "")
            for trial in range(1, a.trials + 1):
                if done_ok(out, label, TASKS[task].TASK_NAME, trial):
                    continue
                seed = 100000 * TASK_ID[task] + 10000 * PACING_ID[pacing] + 100 * INPUT_ID[a.seed_input or a.input] + trial
                for attempt in (1, 2):
                    t0 = time.time()
                    try:
                        r = record(task, a.input, pacing, trial, seed, label, a.port, out, None, typing=a.typing)
                    except Exception as e:  # browser failed to start etc.
                        r = {"ok": False, "status": "error", "error": f"{type(e).__name__}: {e}"}
                    rec = dict(task=task, pacing=pacing, trial=trial, seed=seed, attempt=attempt,
                               secs=round(time.time() - t0, 1), **{k: r.get(k) for k in ("status", "path", "n_event_frames", "error")})
                    log.write(json.dumps(rec) + "\n"); log.flush()
                    print(json.dumps(rec), flush=True)
                    if r.get("status") == "ok":
                        break
    print(f"batch finished in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
