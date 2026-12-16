"""Record sessions of the scripted human-like agent (or of you, --input manual) on the local honey site.

    python -m harness.run --task shop --input os  --pacing human --trials 1
    python -m harness.run --task shop --input cdp --pacing llm   --trials 5 --seed 100
    python -m harness.run --task shop --input manual --label Human --user alisher   # you do the task

--input os takes over the real mouse and keyboard while it runs. Do not touch them; to stop, move the mouse
(failsafe) or switch to another window. Output: recordings/<label>/<Task>_<trial>_<time>.json (+ .meta.json).
"""
from __future__ import annotations

import argparse
import json
import platform
import threading
import time
import traceback
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

from . import humanize as hz
from .driver import CDPInput, Driver, ScreenMap
from .input_os import Abort
from .server import VERSION, serve
from .tasks import TASKS

TITLE = "Agentic AI News"  # honey-site page title, used to check the browser window has focus


def _post(port, path, obj=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(obj or {}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    return json.loads(urllib.request.urlopen(req, timeout=10).read())


def record(task: str, inp: str, pacing: str, trial: int, seed: int, label: str | None, port: int,
           out: Path, site: Path | None, window=(60, 40, 1280, 900), user: str | None = None,
           typing: str = "keys", agent: str = "script", llm_backend=None):
    mod = TASKS[task]
    if agent == "llm":
        label = label or f"LLM-{inp.upper()}-{llm_backend.name.replace(':', '-').replace('/', '-')}"
    label = label or f"HL-{inp.upper()}-{pacing}"
    httpd, _ = serve(port, site, out) if site else serve(port, out_dir=out)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{port}/{VERSION}"
        x, y, w, h = window
        result = None
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", headless=False,
                                         args=[f"--window-position={x},{y}", f"--window-size={w},{h}"])
            ctx = browser.new_context(viewport=None)
            page = ctx.new_page()
            page.goto(base + mod.START)
            page.wait_for_load_state("load"); page.wait_for_selector("#content > *", timeout=15000)
            backend, smap, cal, guard = None, None, None, None
            if inp != "manual":  # count real (non-injected) mouse/keyboard input: it would contaminate the session
                from .input_os import ForeignInputGuard
                guard = ForeignInputGuard(marker=TITLE).start()
            if inp == "os":
                from .input_os import OSInput, focus_window
                backend = OSInput(window_marker=TITLE)
                backend.guard = guard
                if not focus_window(TITLE):
                    raise Abort("could not bring the browser window to the front")
                smap = ScreenMap(page, backend)
                cal = smap.calibrate()
            elif inp == "cdp":
                backend = CDPInput(page)
            # task name as FP-Agent stores it; for humans the 2nd token is the user id (see load_sessions)
            task_name = mod.TASK_NAME + (f" {user}" if user else "")
            info = dict(label=label, task=task_name, trial=trial, input=inp, pacing=pacing, typing=typing, seed=seed,
                        harness_task=task, start_url=mod.START, browser=browser.version, os=platform.platform(),
                        window=list(window), calibration_err=cal,
                        motor_params=vars(hz.MotorParams()), key_params={k: v for k, v in vars(hz.KeyParams()).items() if k != "neighbours"},
                        pacing_preset=hz.PACING.get(pacing), agent=agent,
                        llm_backend=llm_backend.name if llm_backend else None)
            time.sleep(0.8)                      # let calibration events flush before the session starts
            if guard:
                guard.reset()
            _post(port, "/__harness/begin", info)
            page.goto(base + mod.START)          # fresh page = fresh performance.now(), as an agent opening the URL
            page.wait_for_load_state("load"); page.wait_for_selector("#content > *", timeout=15000)
            status, err, log, llm = "ok", None, [], None
            try:
                if inp == "manual":
                    input(f"Do the '{task}' task in the browser window, then press Enter here... ")
                else:
                    d = Driver(page, backend, pacing=pacing, seed=seed, screen_map=smap, typing=typing)
                    d.place_cursor()
                    t0 = time.time()
                    if agent == "llm":
                        from . import llm_agent
                        llm = llm_agent.run(d, task, llm_backend)
                        print(f"  llm: done={llm['done']} steps={llm['n_steps']} errors={llm['errors']} outcome={llm['outcome']}")
                    else:
                        mod.run(d)
                    log = d.log
                    print(f"  task done in {time.time() - t0:.1f}s")
            except Exception as e:  # keep what was recorded, mark it
                status, err = "aborted", f"{type(e).__name__}: {e}"
                traceback.print_exc()
            page.wait_for_timeout(1200)          # recorder flushes every 500 ms
            foreign = dict(mouse=guard.mouse, keys=guard.keys, on_browser=guard.on_target) if guard else None
            if guard:
                guard.stop()
                # OS input: any real input contaminates (it shares the cursor). CDP input: only real input that
                # reached the browser window (pointer over it, or keys while it had focus) does.
                touched = guard.count if inp == "os" else guard.on_target
                if touched and status == "ok":
                    status = "contaminated"      # a person's input may be in the recording: not agent data
            result = _post(port, "/__harness/end", dict(status=status, error=err, actions=log, foreign_input=foreign,
                                                        llm=llm))
            result["status"] = status
            if backend:
                backend.close()
            ctx.close(); browser.close()

    finally:  # always free the port, also when the browser or page load failed
        httpd.shutdown(); httpd.server_close()
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=sorted(TASKS), default="shop")
    ap.add_argument("--input", choices=["os", "cdp", "manual"], default="os")
    ap.add_argument("--pacing", choices=sorted(hz.PACING), default="human")
    ap.add_argument("--typing", choices=["keys", "fill"], default="keys",
                    help="fill: text fields set at once without keystrokes, as FP-Agent agents do")
    ap.add_argument("--agent", choices=["script", "llm"], default="script",
                    help="llm: a language model chooses every action (see harness/llm_agent.py)")
    ap.add_argument("--backend", choices=["ollama", "claude", "api", "oai"], default="ollama", help="llm agent backend (oai: OpenAI-compatible server at OAI_BASE_URL)")
    ap.add_argument("--model", default=None, help="llm model (ollama tag, claude alias, or API model id)")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--first-trial", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0, help="seed of the first trial; trial k uses seed+k")
    ap.add_argument("--label", default=None, help="class label in the output (default HL-<INPUT>-<pacing>)")
    ap.add_argument("--user", default=None, help="manual mode: user id stored as FP-Agent does for humans")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out", default="recordings")
    ap.add_argument("--site", default=None, help="honey_site folder (default: the continuous-auth fp-agent clone)")
    a = ap.parse_args()
    backend = None
    if a.agent == "llm":
        from .llm_agent import make_backend
        backend = make_backend(a.backend, a.model)
    for k in range(a.trials):
        trial = a.first_trial + k
        r = record(a.task, a.input, a.pacing, trial, a.seed + k, a.label, a.port, Path(a.out),
                   Path(a.site) if a.site else None, user=a.user, typing=a.typing,
                   agent=a.agent, llm_backend=backend)
        print(f"trial {trial}: {r}")
        if r and r.get("ok") is False:
            break


if __name__ == "__main__":
    main()
