"""Human-like motor and timing models (no I/O here; the backends in input_os.py / input_cdp.py send the events).

Pointer: Fitts-law movement time, minimum-jerk velocity profile, slight path curvature, primary submovement that
over/undershoots, then 0-2 corrective submovements, small tremor; points are sampled at a mouse-like report rate
with jitter. Typing: log-normal key hold and inter-key times, word-boundary pauses, rare typos fixed with Backspace.
Pacing: think-time presets between high-level steps.

All distances are CSS pixels of the page viewport; all times are seconds.
Parameter values are documented defaults, not fitted to any dataset (see README, "Calibration").
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class MotorParams:
    fitts_a: float = 0.10          # s
    fitts_b: float = 0.13          # s/bit
    mt_sigma: float = 0.15         # log-normal noise on movement time
    report_hz: float = 125.0       # typical USB mouse report rate
    report_jitter: float = 0.15    # relative jitter of the report interval
    curvature_sd: float = 0.06     # perpendicular bulge, fraction of distance
    endpoint_sd: float = 0.045     # primary-movement endpoint error, fraction of distance (along the path)
    endpoint_perp_sd: float = 0.02
    undershoot_bias: float = -0.03  # humans tend to undershoot slightly
    tremor_px: float = 0.35
    p_extra_correction: float = 0.25


@dataclass
class KeyParams:
    hold_med: float = 0.095        # s  (FP-Agent humans: median key hold ~93 ms)
    hold_sigma: float = 0.30
    ik_med: float = 0.165          # s  keydown-to-keydown (FP-Agent humans: ~169 ms)
    ik_sigma: float = 0.45
    word_pause_med: float = 0.12   # extra pause after a space
    p_typo: float = 0.03
    neighbours: dict = field(default_factory=lambda: {
        c: n for row in ("qwertyuiop", "asdfghjkl", "zxcvbnm") for i, c in enumerate(row)
        for n in [row[max(i - 1, 0)] + row[min(i + 1, len(row) - 1)]]})


@dataclass
class ClickParams:
    hold_med: float = 0.095        # s  (FP-Agent humans: median click hold ~92 ms)
    hold_sigma: float = 0.30
    settle_med: float = 0.12       # dwell between arriving and pressing
    settle_sigma: float = 0.5


# Think-time between high-level steps (read the page, decide). Log-normal: (median s, sigma).
PACING = {
    "none":  (0.05, 0.3),   # scripted bot, no deliberation
    "llm":   (5.0, 0.5),    # LLM agent: most gaps fall in the 1.5-20 s "inference band"
    "human": (0.6, 0.7),    # human: short, variable pauses, few in the inference band
}


def lognorm(rng: np.random.Generator, med: float, sigma: float) -> float:
    return float(med * math.exp(sigma * rng.standard_normal()))


def min_jerk(tau: np.ndarray) -> np.ndarray:
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def _segment(rng, p0, p1, T, mp: MotorParams, curved=True):
    """One minimum-jerk submovement from p0 to p1 lasting T s. Returns (times, xy) excluding p0."""
    dt_nom = 1.0 / mp.report_hz
    ts, t = [], 0.0
    while True:
        t += dt_nom * (1 + mp.report_jitter * rng.standard_normal())
        if t >= T:
            break
        ts.append(t)
    ts.append(T)
    ts = np.asarray(ts)
    s = min_jerk(ts / T)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    xy = p0 + s[:, None] * d
    if curved:
        L = np.hypot(*d)
        if L > 1:
            perp = np.array([-d[1], d[0]]) / L
            bulge = rng.normal(0, mp.curvature_sd) * L
            xy += (np.sin(np.pi * s) * bulge)[:, None] * perp
    if len(xy) > 2:  # low-frequency tremor (smoothed noise), zero at both ends
        noise = rng.normal(0, mp.tremor_px, size=(len(xy) + 6, 2))
        k = np.ones(7) / 7 * np.sqrt(7)
        noise = np.column_stack([np.convolve(noise[:, j], k, mode="valid") for j in range(2)])[:len(xy)]
        xy += noise * np.sin(np.pi * s)[:, None]
    return ts, xy


def plan_move(rng: np.random.Generator, start, target, width: float, mp: MotorParams = MotorParams()):
    """Pointer path from start to target (target width `width` px). Returns list of (t_offset_s, x, y)."""
    start, target = np.asarray(start, float), np.asarray(target, float)
    D = float(np.hypot(*(target - start)))
    if D < 1:
        return []
    ID = math.log2(D / max(width, 4.0) + 1)
    T = max(0.08, (mp.fitts_a + mp.fitts_b * ID) * math.exp(mp.mt_sigma * rng.standard_normal()))
    u = (target - start) / D
    perp = np.array([-u[1], u[0]])
    along = D * (1 + mp.undershoot_bias + rng.normal(0, mp.endpoint_sd))
    aim = start + u * along + perp * rng.normal(0, mp.endpoint_perp_sd * D)
    pts, t0 = [], 0.0
    ts, xy = _segment(rng, start, aim, T * 0.85, mp)
    pts += [(t0 + t, x, y) for t, (x, y) in zip(ts, xy)]
    t0 += ts[-1]
    cur = aim
    n_corr = 1 + int(rng.random() < mp.p_extra_correction)
    for k in range(n_corr):
        err = float(np.hypot(*(target - cur)))
        if err < max(1.5, width * 0.15) and k > 0:
            break
        # the last correction lands on target; an earlier one lands closer, not exactly
        goal = target if k == n_corr - 1 else target + rng.normal(0, max(1.0, err * 0.3), 2)
        t0 += lognorm(rng, 0.05, 0.4)  # brief pause before correcting
        Tc = max(0.06, (mp.fitts_a * 0.6 + mp.fitts_b * 0.6 * math.log2(err / max(width, 4) + 1))
                 * math.exp(0.2 * rng.standard_normal()))
        ts, xy = _segment(rng, cur, goal, Tc, mp, curved=False)
        pts += [(t0 + t, x, y) for t, (x, y) in zip(ts, xy)]
        t0 += ts[-1]
        cur = goal
    return pts


def aim_point(rng, box: dict) -> tuple[float, float]:
    """Where a human aims inside a bounding box {x,y,width,height}: near the centre, Gaussian."""
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    x = cx + np.clip(rng.normal(0, box["width"] / 7), -box["width"] * 0.35, box["width"] * 0.35)
    y = cy + np.clip(rng.normal(0, box["height"] / 7), -box["height"] * 0.35, box["height"] * 0.35)
    return float(x), float(y)


def plan_typing(rng: np.random.Generator, text: str, kp: KeyParams = KeyParams()):
    """Key events for `text`. Returns list of (t_offset_s, 'down'|'up', key)."""
    ev, t = [], 0.0
    seq = []
    for ch in text:
        low = ch.lower()
        if low in kp.neighbours and rng.random() < kp.p_typo:
            wrong = kp.neighbours[low][int(rng.integers(0, 2))]
            seq += [(wrong, "typo"), ("Backspace", "fix")]
        seq.append((ch, "ok"))
    for i, (k, why) in enumerate(seq):
        hold = lognorm(rng, kp.hold_med, kp.hold_sigma)
        ev.append((t, "down", k))
        ev.append((t + hold, "up", k))
        gap = lognorm(rng, kp.ik_med, kp.ik_sigma)
        if k == " ":
            gap += lognorm(rng, kp.word_pause_med, 0.6)
        if why == "typo":
            gap += lognorm(rng, 0.25, 0.4)  # notice the error
        nxt = seq[i + 1][0] if i + 1 < len(seq) else None
        # rollover allowed (next key down before this one is up), except when the same key repeats
        t += max(gap, hold + 0.01 if nxt is not None and nxt.lower() == k.lower() else hold * 0.4)
    ev.sort(key=lambda e: e[0])
    return ev


def think_time(rng, pacing: str) -> float:
    med, sigma = PACING[pacing]
    return lognorm(rng, med, sigma)
