"""High-level human-like driver: think, move, click, type, scroll, choose from a <select>.

The page DOM is only *read* through Playwright (element boxes, scroll position). Input goes through one backend:
  - OSInput  (input_os.py): Windows SendInput, real cursor. Page coords -> physical screen via ScreenMap.
  - CDPInput (below): Playwright page.mouse / page.keyboard, i.e. CDP Input.dispatch*Event.
Both get exactly the same planned trajectories and timings, so differences in the recordings come from the
input path only.
"""
from __future__ import annotations

import time

import numpy as np

from . import humanize as hz
from .input_os import Abort, precise_sleep_until

MM_LISTENER = ("window.__hmm=null;window.addEventListener('mousemove',e=>{window.__hmm=[e.clientX,e.clientY]},"
               "{capture:true,passive:true});")


class CDPInput:
    name = "cdp"
    KEYMAP = {" ": "Space"}

    def __init__(self, page):
        self.page = page

    def move(self, x, y, check=True):
        self.page.mouse.move(x, y)

    def button(self, down):
        (self.page.mouse.down if down else self.page.mouse.up)()

    def wheel(self, notches):
        self.page.mouse.wheel(0, 100 * notches)

    def key(self, key, down):
        k = self.KEYMAP.get(key, key)
        (self.page.keyboard.down if down else self.page.keyboard.up)(k)

    def close(self):
        pass


class ScreenMap:
    """Maps page client coordinates (CSS px) to physical screen pixels; calibrated with real cursor moves."""

    def __init__(self, page, osin):
        self.page, self.osin = page, osin
        m = page.evaluate("({sx:screenX,sy:screenY,ow:outerWidth,oh:outerHeight,iw:innerWidth,ih:innerHeight,dpr:devicePixelRatio})")
        self.dpr = m["dpr"]
        border = (m["ow"] - m["iw"]) / 2
        self.ox = m["sx"] + border
        self.oy = m["sy"] + (m["oh"] - m["ih"]) - border
        self.iw, self.ih = m["iw"], m["ih"]

    def __call__(self, x, y):
        return (self.ox + x) * self.dpr, (self.oy + y) * self.dpr

    def calibrate(self, rounds=3):
        """Move the real cursor to predicted points and correct the offset from what the page reports."""
        self.page.evaluate(MM_LISTENER)
        errs = []
        for _ in range(rounds):
            for cx, cy in [(self.iw * 0.3, self.ih * 0.4), (self.iw * 0.6, self.ih * 0.6)]:
                self.page.evaluate("window.__hmm=null")
                self.osin.move(*self(cx, cy), check=False)
                time.sleep(0.05)
                got, t_end = None, time.time() + 1.5  # the page can be slow to see the first moves (window just shown)
                while not got and time.time() < t_end:
                    self.osin.move(*self(cx + 1, cy + 1), check=False)  # a second move guarantees a mousemove
                    time.sleep(0.15)
                    got = self.page.evaluate("window.__hmm")
                    if not got:
                        self.osin.move(*self(cx, cy), check=False)
                        time.sleep(0.05)
                if not got:
                    raise Abort("calibration: page saw no mousemove (is the browser window visible?)")
                ex, ey = got[0] - (cx + 1), got[1] - (cy + 1)
                errs.append((ex, ey))
                self.ox -= ex; self.oy -= ey
        last = errs[-2:]
        if max(abs(e) for xy in last for e in xy) > 1.5:
            raise Abort(f"calibration did not converge: {errs}")
        return errs


class Driver:
    def __init__(self, page, backend, pacing="human", seed=0, screen_map=None, typing="keys"):
        self.page, self.inp = page, backend
        self.rng = np.random.default_rng(seed)
        self.pacing = pacing
        self.typing = typing  # "keys": human-like keystrokes; "fill": value set at once, no key events
        self.map = screen_map or (lambda x, y: (x, y))
        vp = page.evaluate("({w:innerWidth,h:innerHeight})")
        self.vw, self.vh = vp["w"], vp["h"]
        self.pos = (self.vw * self.rng.uniform(0.3, 0.7), self.vh * self.rng.uniform(0.3, 0.7))
        self.log = []  # high-level actions, for the meta file

    # ---- low level
    def _play_path(self, pts):
        t0 = time.perf_counter()
        for t, x, y in pts:
            precise_sleep_until(t0 + t)
            self.inp.move(*self.map(x, y))
        if pts:
            self.pos = (pts[-1][1], pts[-1][2])

    def _sleep(self, s):
        precise_sleep_until(time.perf_counter() + s)

    def place_cursor(self):
        """Put the cursor at its start position (before recording)."""
        self.inp.move(*self.map(*self.pos), check=False)

    # ---- actions
    def think(self, scale=1.0):
        """Deliberation pause. With human pacing the hand sometimes drifts a little while reading."""
        t = hz.think_time(self.rng, self.pacing) * scale
        self.log.append(("think", round(t, 3)))
        if self.pacing == "human" and t > 0.8 and self.rng.random() < 0.5:
            t_drift = min(t * 0.5, 0.6)
            self._sleep((t - t_drift) * self.rng.random())
            d = self.rng.normal(0, 25, 2)
            tgt = (float(np.clip(self.pos[0] + d[0], 5, self.vw - 5)), float(np.clip(self.pos[1] + d[1], 5, self.vh - 5)))
            pts = hz.plan_move(self.rng, self.pos, tgt, 40)
            self._play_path(pts)
            self._sleep(max(0.0, t - t_drift - (pts[-1][0] if pts else 0)))
        else:
            self._sleep(t)

    def box(self, selector, nth=0):
        loc = self.page.locator(selector).nth(nth)
        loc.wait_for(state="visible", timeout=15000)
        return loc, loc.bounding_box()

    def scroll_into_view(self, selector, nth=0, margin=80):
        """Wheel-scroll until the element is visible (fully inside the viewport, with `margin` if it moved)."""
        for k in range(60):
            _, b = self.box(selector, nth)
            m = margin if k else 0          # already visible at the start: no scrolling needed
            if b["y"] >= m and b["y"] + b["height"] <= self.vh - m:
                return b
            direction = 1 if b["y"] + b["height"] > self.vh - m else -1
            y_before = self.page.evaluate("scrollY")
            # a burst of wheel notches, then a short look
            need = abs((b["y"] + b["height"] / 2) - self.vh / 2) / 100
            n = int(max(1, min(need + self.rng.integers(-1, 2), 6)))
            for _ in range(n):
                self.inp.wheel(direction)
                self._sleep(hz.lognorm(self.rng, 0.06, 0.4))
            self._sleep(hz.lognorm(self.rng, 0.35, 0.5))
            if self.page.evaluate("scrollY") == y_before:   # cannot scroll further (top/bottom, fixed element)
                _, b = self.box(selector, nth)
                if b["y"] + b["height"] > 0 and b["y"] < self.vh:
                    return b
                raise Abort(f"{selector} is off screen and the page does not scroll")
        raise Abort(f"could not scroll {selector} into view")

    def move_to(self, selector, nth=0):
        b = self.scroll_into_view(selector, nth)
        tgt = hz.aim_point(self.rng, b)
        self._play_path(hz.plan_move(self.rng, self.pos, tgt, min(b["width"], b["height"])))
        return b

    def click(self, selector, nth=0, what=None):
        self.move_to(selector, nth)
        self._sleep(hz.lognorm(self.rng, hz.ClickParams.settle_med, hz.ClickParams.settle_sigma))
        self.inp.button(True)
        self._sleep(hz.lognorm(self.rng, hz.ClickParams.hold_med, hz.ClickParams.hold_sigma))
        self.inp.button(False)
        self.log.append(("click", what or selector, nth))

    def type(self, text):
        if self.typing == "fill":
            # as Playwright fill() / FP-Agent agents: CDP Input.insertText into the focused field ->
            # one `input` event (insertText), no keydown/keyup
            self.page.keyboard.insert_text(text)
            self.log.append(("fill", len(text)))
            return
        ev = hz.plan_typing(self.rng, text)
        t0 = time.perf_counter()
        for t, kind, key in ev:
            precise_sleep_until(t0 + t)
            self.inp.key(key, kind == "down")
        self.log.append(("type", len(text)))

    def press(self, key):
        self.inp.key(key, True)
        self._sleep(hz.lognorm(self.rng, hz.KeyParams.hold_med, hz.KeyParams.hold_sigma))
        self.inp.key(key, False)

    def choose(self, select_selector, option_value):
        """Open a native <select> with the mouse, then move to the option with arrow keys and Enter."""
        cur, want = self.page.eval_on_selector(
            select_selector, "(s,v)=>[s.selectedIndex,[...s.options].findIndex(o=>o.value===v)]", option_value)
        self.click(select_selector)
        self._sleep(hz.lognorm(self.rng, 0.5, 0.4))
        key = "ArrowDown" if want > cur else "ArrowUp"
        for _ in range(abs(want - cur)):
            self.press(key)
            self._sleep(hz.lognorm(self.rng, 0.18, 0.4))
        self.press("Enter")
        self.log.append(("choose", select_selector, option_value))
