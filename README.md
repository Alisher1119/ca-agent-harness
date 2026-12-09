# ca-agent-harness

Records **human-like AI agents** on a local copy of the FP-Agent honey site, with FP-Agent's own recorder, so the
feature-level "transplant" attacks in [continuous-auth](https://github.com/Alisher1119/continuous-auth)
(§8, §11–13, §15) can be checked against recorded sessions.

Research code for testing behavioural detectors of browser agents and continuous authentication. The
human-like input code is a detector-evasion method: use it only on pages you control.

## What it does

| Part | File | Notes |
|---|---|---|
| Local site + recorder | `harness/server.py` | Serves the FP-Agent honey site from an existing `fp-agent` clone (not copied: that repo has no licence file) under `http://127.0.0.1:8765/harness001/`. The page's `js/script.js` is FP-Agent's recorder, **unchanged**; the server keeps its `/mm` batches. Binds to localhost only. |
| Motor/timing models | `harness/humanize.py` | Fitts movement time, minimum-jerk velocity, curved path, over/undershoot + 1–2 corrective submovements, smoothed tremor, ~125 Hz report rate with jitter; log-normal key hold / inter-key times, word pauses, typos fixed with Backspace; think-time presets. |
| Driver | `harness/driver.py` | think / move / click / type / wheel-scroll / native `<select>` (mouse opens it, arrow keys + Enter choose). DOM is only **read** (element boxes); no `element.click()`, no value setting. |
| OS input | `harness/input_os.py` | Windows `SendInput`: moves the real cursor, real virtual-key codes. Calibrates page→screen pixels with real cursor moves (error 0 px in the samples). |
| CDP input | `CDPInput` in `driver.py` | The same planned paths and timings sent through Playwright `page.mouse` / `page.keyboard` (CDP `Input.dispatch*Event`). |
| Tasks | `harness/tasks/` | `shop` (FP-Agent "Shopping") and `forums` (FP-Agent "Forums"), following FP-Agent's prompts. `flights` is not done yet. |
| Feature check | `scripts/check_features.py` | Loads recordings with the continuous-auth notebook's **own** `load_sessions`, `fp_features`, `motor_features` and `build_features` (read from `agent_detection_experiments.ipynb` at run time, never edited) and prints key features next to the FP-Agent human/agent medians. |

### Safety
OS-input runs take over the mouse and keyboard. A run stops (`Abort`) when:
- the browser window is not in front (so keys never go to another app);
- the cursor was moved by someone else, or is in the top-left screen corner;
- a low-level hook sees **real (non-injected) mouse or keyboard input**. That session is saved with
  `status: "contaminated"` or `"aborted"`, and `check_features.py` skips it unless you pass `--all`.

## Setup (Windows)
Shared venv `E:\research\.shared\venv` has everything (`playwright`, `ijson`, `orjson`, numpy, pandas, xgboost).
The browser is the installed Google Chrome (`channel="chrome"`), so `playwright install` is not needed.
Elsewhere: `pip install -r requirements.txt`.

## Use
Run from the repo root with the shared venv's python:

```powershell
# scripted human-like agent, real cursor (do not touch mouse/keyboard while it runs)
E:\research\.shared\venv\Scripts\python.exe -m harness.run --task shop --input os --pacing human --trials 10 --seed 100

# same paths through CDP (the browser window can stay in the background)
E:\research\.shared\venv\Scripts\python.exe -m harness.run --task forums --input cdp --pacing llm --trials 10 --seed 100

# yourself, as a same-machine human control (user id goes where FP-Agent's loader expects it)
E:\research\.shared\venv\Scripts\python.exe -m harness.run --task shop --input manual --label Human --user u01

# features, with the notebook's own code
E:\research\.shared\venv\Scripts\python.exe scripts\check_features.py "recordings/HL-OS-human/*.json"
```

Options: `--pacing none|llm|human` (think time between steps: 0.05 s; 5 s like an LLM agent's inference pauses;
0.6 s log-normal like a person), `--label` (default `HL-<INPUT>-<pacing>`), `--seed` (trial *k* uses
`seed + k`), `--site` (another honey_site folder), `--out`.

## Output
`recordings/<label>/<Task>_<trial>_<time>.json` in FP-Agent **raw** format:

```json
{"HL-OS-human": [{"behavioral_data": [{"req_body": "{\"sourcePage\": ..., \"eventFrames\": [[\"mm\", sel, x, y, t], ...]}"}],
                  "source": {"task_name": "Shopping", "trial_index": 1}}]}
```

The continuous-auth notebook reads it unchanged: put the files (or a merged file) next to the FP-Agent raw JSON in
`data/raw/`, or point `DATA_FILES` at them. Fingerprint posts (`/fp`) are counted, not stored.
`<...>.meta.json` holds the input path, pacing, seed, Chrome version, window, calibration error, model
parameters, the action log, `status` and the count of real-device events seen during the run.

## Sample (`recordings/sample/`, 2026-12-08)
Four clean sessions, scripted agent with human pacing: {Shopping, Forums} × {OS, CDP}. All 50 FP-Agent and 34
motor features compute without errors (`features_check.csv`). One session per cell, so these are **not
results**, only a check that the pipeline works. What they show so far:
- The same planned paths give different sampling features depending on the input path: `mf_mm_dt_cv` is
  0.07–0.12 with CDP (FP-Agent agents: 0.11) and 0.78–0.80 with OS input (FP-Agent humans: 0.63). This bears on
  the recorder/platform-confound threat in continuous-auth's CLAUDE.md.
- CDP paths show 5.5–7 submovements per stroke (humans: 2) and OS paths 2–2.5. Chrome merges OS mouse moves into
  frames; CDP events arrive one by one with round-trip timing noise.
- Click/key holds (80–115 ms) and inter-key times (150–190 ms) are close to the FP-Agent human medians by
  design (default parameters, not fitted).

## Calibration / to do
- Model parameters are documented defaults, not fitted. Next: fit them (and the `human`/`llm` pacing presets)
  to FP-Agent human sessions, keeping the held-out humans for testing.
- `flights` task (date picker, multi-step form).
- LLM computer-use agent (Claude screenshot → action loop) with its actions run through this humanizer, plus an
  un-humanized control. Uses API credits: needs the PI's OK before any run.
- Same-machine human control sessions (`--input manual`), so humans and agents share recorder, browser and OS.
- Scale: 3 tasks × 2 input paths × 3 pacing modes × 10 trials. OS runs need the PC unattended (or a VM).
