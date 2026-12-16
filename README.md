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

## LLM agents (`harness/llm_agent.py`, `recordings/llm_v1/`, 2026-12-16)
A real LLM drives the browser. Each step reads the page through Playwright (read-only: numbered visible interactive
elements plus up to 5,000 characters of text), the model returns one JSON action (click / type / press / select /
scroll / wait / done), and the Driver performs it with human-like mouse paths and key-by-key typing. The pause between
actions is the model's own inference time (`--pacing none`, no added waits).

```powershell
# one session; backends: api (Claude API, key from E:\research\.shared\.env), ollama (local), claude (Claude Code CLI, needs /login)
E:\research\.shared\venv\Scripts\python.exe -m harness.run --task shop --input cdp --pacing none --agent llm --backend ollama --model gemma3:12b
# resumable batch, then detectors and task success
E:\research\.shared\venv\Scripts\python.exe scripts\batch_llm.py --backends api:claude-opus-5-5 ollama:gemma3:12b ollama:qwen3:14b --tasks shop forums --trials 10 --input cdp --out recordings/llm_v1
E:\research\.shared\venv\Scripts\python.exe scripts\score_detectors.py "recordings/llm_v1/*/*_[0-9][0-9][0-9]_*[0-9].json" --out results/llm_v1
E:\research\.shared\venv\Scripts\python.exe scripts\llm_task_success.py --rec recordings/llm_v1 --out results/llm_v1
```

Batch `llm_v1`: 3 agents × {Shopping, Forums} × 10 trials, CDP input, all 60 sessions clean. Task success
(`results/llm_v1/task_success.csv`; Shopping = ≥3 items in the cart and the cart open, Forums = the reply posted):

| Agent | Shopping | Forums | Median step latency |
|---|---|---|---|
| Claude Opus 5.5 (API, effort low) | 10/10 | 10/10 | 2.2–2.5 s |
| gemma3:12b (Ollama) | 9/10 | 10/10 | 6.9–7.1 s |
| qwen3:14b (Ollama) | 0/10 (loops) | 0/10 (reply not posted) | 3.8–3.9 s |

Share of sessions flagged, 10 seeds, threshold at 5% false alarms on held-out FP-Agent humans
(`results/llm_v1/detection_rates.csv`, 95% CI over seeds there):

| Detector | Opus Shop | Opus Forums | gemma Shop | gemma Forums | qwen Shop | qwen Forums |
|---|---|---|---|---|---|---|
| naive (FP-Agent agents vs humans) | 0% | 0% | 0% | 0% | 0% | 2% |
| hardened (mouse/scroll/keys substitution) | 30% | 0% | 31% | 0% | 35% | 0% |
| pacing-aware (substitution incl. pacing) | 100% | 100% | 100% | 99% | 31% | 100% |

At 1% false alarms the pacing-aware detector flags 90% / 96% (Opus), 80% / 37% (gemma), 2% / 80% (qwen).
The naive and hardened detectors miss real LLM agents that move the mouse and type key by key. The pacing-aware one
flags most of them (qwen Shopping is the exception: its failed, repeated steps give more irregular gaps, `mf_gap_cv`
2.1 vs 1.2–1.3), but this cannot be credited to the inference pauses: the same detector flags the scripted agent with
human waits sent through CDP in 87% (Forums) / 100% (Shopping) of sessions, and the same agent sent as OS input in 1.8%
(`results/detection_rates.csv`). It may detect CDP input. All LLM sessions are CDP; OS-input LLM runs are needed to
separate the two. 10 sessions per cell, one machine, one site.

OS input (`recordings/llm_os_v1/`, `results/llm_os_v1/`, Claude Opus 5.5 only so far, 10 + 10 sessions, 20/20 tasks done;
one Shopping session aborted by the failsafe for real mouse input and re-recorded). Flagged at 5% FPR (1%), CDP → OS:
pacing-aware Forums 100% (96%) → 100% (66%), Shopping 100% (90%) → 59% (6%); hardened Shopping 30% → 83% (9%), Forums 0% → 0%;
naive 0–1%. On Forums the pacing-aware detector keeps catching the LLM agent with OS input (scripted agent with human waits
via OS: 1.8%), so there it detects the pauses; on Shopping part of the CDP rate was the input path.
`--backend oai` uses any OpenAI-compatible server (`OAI_BASE_URL`, e.g. SGLang).

qwen4 (Qwen4-35B-A3B in FP8, SGLang 0.5.24 with speculative decoding on one GPU, `oai:qwen4`; size inferred from the draft model, see `results/llm_*/qwen4_server_info.json`; 2026-12-16; ~0.7 s per step): 20 CDP + 20 OS sessions. Tasks done CDP 6/10 Shopping,
9/10 Forums; OS 8/10, 10/10. Flagged at 5% FPR, Shopping / Forums: CDP naive 0/0%, hardened 0/10%, pacing-aware 92/95%;
OS naive 7/11%, hardened 7/0%, pacing-aware 13/4%. A fast LLM agent with OS input escapes all three detectors; the same
agent through CDP is caught by the pacing-aware one, so that rate came from the input path. qwen4 replaces qwen3:14b
in the write-up. gemma3 is reported with CDP only: its OS runs were dropped (3 of 20 clean; `results/llm_os_v1` is
scored on Claude and qwen4 only). Aborted/contaminated sessions are kept with their status and not scored.

OS-input pitfalls (found 2026-12-16): AnyDesk running on the PC swallows injected mouse input; a batch killed mid-click
leaves a button logically down; and the old ALT tap used to take the foreground put Electron windows (e.g. the Claude app)
into menu mode, which captures the mouse. `input_os.py` now taps F24 instead of ALT and releases the buttons at start;
calibration waits up to 1.5 s for the first mousemove.

## Calibration / to do
- Model parameters are documented defaults, not fitted. Next: fit them (and the `human`/`llm` pacing presets)
  to FP-Agent human sessions, keeping the held-out humans for testing.
- `flights` task (date picker, multi-step form).
- LLM agents: done for text observation (`llm_v1`, above). Still open: screenshot-based computer-use loop, an
  un-humanized control, OS input, and the Claude Code CLI backend (needs `/login`).
- Same-machine human control sessions (`--input manual`), so humans and agents share recorder, browser and OS.
- Scale: 3 tasks × 2 input paths × 3 pacing modes × 10 trials. OS runs need the PC unattended (or a VM).
