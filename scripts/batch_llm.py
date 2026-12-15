"""Record LLM-agent sessions (harness/llm_agent.py) over backends x tasks x trials; resumable, one retry per trial.

    python scripts/batch_llm.py --backends ollama:gemma3:12b api:claude-opus-5-5 --tasks shop forums --trials 10 --out recordings/llm_v1

A backend is <kind>:<model> with kind ollama | claude | api. Seed of a trial = 500000 + 100000*task_id +
1000*backend_index + 100*input_id + trial; the seed drives the motor model only (the model's choices are its own).
Progress goes to <out>/batch_log.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.llm_agent import make_backend  # noqa: E402
from harness.run import record  # noqa: E402
from harness.tasks import TASKS  # noqa: E402

TASK_ID = {"shop": 1, "forums": 2}
INPUT_ID = {"cdp": 1, "os": 2}


def done_ok(out: Path, label: str, task_name: str, trial: int) -> bool:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
    for m in (out / safe).glob(f"{task_name}_{trial:03d}_*.meta.json"):
        if json.loads(m.read_text(encoding="utf-8")).get("status") == "ok":
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", nargs="+", default=["ollama:gemma3:12b"])
    ap.add_argument("--input", choices=sorted(INPUT_ID), default="cdp")
    ap.add_argument("--tasks", nargs="+", default=["shop", "forums"])
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--out", default="recordings/llm_v1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "batch_log.jsonl").open("a", encoding="utf-8")
    t_start = time.time()
    for b_idx, spec in enumerate(a.backends):
        kind, _, model = spec.partition(":")
        be = make_backend(kind, model or None)
        label = f"LLM-{a.input.upper()}-{be.name.replace(':', '-').replace('/', '-')}"
        for task in a.tasks:
            for trial in range(1, a.trials + 1):
                if done_ok(out, label, TASKS[task].TASK_NAME, trial):
                    continue
                seed = 500000 + 100000 * TASK_ID[task] + 1000 * b_idx + 100 * INPUT_ID[a.input] + trial
                for attempt in (1, 2):
                    t0 = time.time()
                    try:
                        r = record(task, a.input, "none", trial, seed, label, a.port, out, None,
                                   agent="llm", llm_backend=be)
                    except Exception as e:  # browser failed to start etc.
                        r = {"ok": False, "status": "error", "error": f"{type(e).__name__}: {e}"}
                    rec = dict(backend=be.name, task=task, trial=trial, seed=seed, attempt=attempt,
                               secs=round(time.time() - t0, 1),
                               **{k: r.get(k) for k in ("status", "path", "n_event_frames", "error")})
                    log.write(json.dumps(rec) + "\n"); log.flush()
                    print(json.dumps(rec), flush=True)
                    if r.get("status") == "ok":
                        break
    print(f"batch finished in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
