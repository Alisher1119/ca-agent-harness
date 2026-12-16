"""OS-level input on Windows: SendInput moves the real cursor and presses real (virtual) keys.

The browser sees ordinary OS input (the same path as a USB mouse/keyboard, apart from the LLMHF_INJECTED flag
that Windows sets and pages cannot read). No CDP Input.* call is made.

Safety: every action first checks that (a) the foreground window title contains `window_marker` and (b) nobody
else moved the mouse (cursor still within `failsafe_px` of where we last put it). Otherwise it raises Abort.
Moving the mouse to the top-left screen corner also aborts.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import time

user32 = ctypes.WinDLL("user32", use_last_error=True)
winmm = ctypes.WinDLL("winmm")

INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
MOUSEEVENTF_MOVE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x0001, 0x0002, 0x0004
MOUSEEVENTF_WHEEL, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_VIRTUALDESK = 0x0800, 0x8000, 0x4000
KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE, KEYEVENTF_EXTENDEDKEY = 0x0002, 0x0008, 0x0001
ULONG_PTR = ctypes.c_size_t

NAMED_VK = {"Backspace": 0x08, "Tab": 0x09, "Enter": 0x0D, "Shift": 0x10, "Escape": 0x1B, " ": 0x20,
            "Space": 0x20, "PageUp": 0x21, "PageDown": 0x22, "End": 0x23, "Home": 0x24, "ArrowLeft": 0x25,
            "ArrowUp": 0x26, "ArrowRight": 0x27, "ArrowDown": 0x28, "Delete": 0x2E}
EXTENDED = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2E}


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD), ("dwFlags", wt.DWORD),
                ("time", wt.DWORD), ("dwExtraInfo", ULONG_PTR)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD), ("time", wt.DWORD),
                ("dwExtraInfo", ULONG_PTR)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wt.DWORD), ("wParamL", wt.WORD), ("wParamH", wt.WORD)]


class _U(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wt.DWORD), ("u", _U)]


class Abort(RuntimeError):
    pass


def set_dpi_aware():
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # per-monitor v2
    except Exception:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)


def precise_sleep_until(t_target: float):
    while True:
        d = t_target - time.perf_counter()
        if d <= 0:
            return
        if d > 0.003:
            time.sleep(d - 0.002)


def foreground_title() -> str:
    h = user32.GetForegroundWindow()
    n = user32.GetWindowTextLengthW(h)
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(h, buf, n + 1)
    return buf.value


def cursor_pos() -> tuple[int, int]:
    p = wt.POINT()
    user32.GetCursorPos(ctypes.byref(p))
    return p.x, p.y


class ForeignInputGuard:
    """Low-level mouse/keyboard hooks that count input NOT injected by SendInput/CDP (i.e. a real person).

    Windows marks injected events with LLMHF_INJECTED / LLKHF_INJECTED; anything without the flag came from a
    physical device. A session with foreign input is not a clean agent recording: OSInput aborts on it and
    run.py stores the counts in the meta file. CDP input does not pass through these hooks at all.
    """
    WH_KEYBOARD_LL, WH_MOUSE_LL, WM_QUIT = 13, 14, 0x0012

    class _MSLL(ctypes.Structure):
        _fields_ = [("pt", wt.POINT), ("mouseData", wt.DWORD), ("flags", wt.DWORD), ("time", wt.DWORD), ("extra", ULONG_PTR)]

    class _KBLL(ctypes.Structure):
        _fields_ = [("vk", wt.DWORD), ("scan", wt.DWORD), ("flags", wt.DWORD), ("time", wt.DWORD), ("extra", ULONG_PTR)]

    def __init__(self, marker: str | None = None):
        """marker: title text of the harness browser window. Foreign events that reach that window
        (pointer over it, or keys while it has focus) are also counted in `on_target`."""
        import threading
        set_dpi_aware()
        self.marker = marker
        self.mouse = 0
        self.keys = 0
        self.on_target = 0
        self._tid = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    @property
    def count(self):
        return self.mouse + self.keys

    def reset(self):
        self.mouse = self.keys = self.on_target = 0

    def _title_at(self, pt) -> str:
        h = user32.GetAncestor(user32.WindowFromPoint(pt), 2)  # GA_ROOT
        n = user32.GetWindowTextLengthW(h)
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(h, buf, n + 1)
        return buf.value

    def start(self):
        self._thread.start()
        self._ready.wait(5)
        return self

    def _loop(self):
        kernel32 = ctypes.WinDLL("kernel32")
        LRESULT = ctypes.c_ssize_t
        HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wt.WPARAM, wt.LPARAM)
        user32.CallNextHookEx.argtypes = [wt.HHOOK, ctypes.c_int, wt.WPARAM, wt.LPARAM]
        user32.CallNextHookEx.restype = LRESULT
        user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wt.HINSTANCE, wt.DWORD]
        user32.SetWindowsHookExW.restype = wt.HHOOK
        user32.WindowFromPoint.argtypes = [wt.POINT]
        user32.WindowFromPoint.restype = wt.HWND
        user32.GetAncestor.argtypes = [wt.HWND, ctypes.c_uint]
        user32.GetAncestor.restype = wt.HWND

        def on_mouse(code, wp, lp):
            if code == 0:
                ev = ctypes.cast(lp, ctypes.POINTER(self._MSLL))[0]
                if not ev.flags & 0x1:
                    self.mouse += 1
                    if self.marker and self.marker in self._title_at(ev.pt):
                        self.on_target += 1
            return user32.CallNextHookEx(None, code, wp, lp)

        def on_key(code, wp, lp):
            if code == 0 and not (ctypes.cast(lp, ctypes.POINTER(self._KBLL))[0].flags & 0x10):
                self.keys += 1
                if self.marker and self.marker in foreground_title():
                    self.on_target += 1
            return user32.CallNextHookEx(None, code, wp, lp)

        self._procs = (HOOKPROC(on_mouse), HOOKPROC(on_key))  # keep references alive
        hm = user32.SetWindowsHookExW(self.WH_MOUSE_LL, self._procs[0], None, 0)
        hk = user32.SetWindowsHookExW(self.WH_KEYBOARD_LL, self._procs[1], None, 0)
        self._tid = kernel32.GetCurrentThreadId()
        self._ready.set()
        msg = wt.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            pass
        user32.UnhookWindowsHookEx(hm); user32.UnhookWindowsHookEx(hk)

    def stop(self):
        if self._tid:
            user32.PostThreadMessageW(self._tid, self.WM_QUIT, 0, 0)


def focus_window(marker: str) -> bool:
    """Bring the top-level window whose title contains `marker` to the front."""
    found = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(h, _):
        n = user32.GetWindowTextLengthW(h)
        if n and user32.IsWindowVisible(h):
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(h, buf, n + 1)
            if marker in buf.value:
                found.append(h)
        return True

    user32.EnumWindows(cb, 0)
    if not found:
        return False
    # a key tap lets this process take the foreground (Windows foreground-lock rule). F24 (0x87), not ALT: a lone ALT
    # puts the current foreground window (e.g. an Electron app) into menu mode, which captures all mouse input.
    alt = [INPUT(INPUT_KEYBOARD, _U(ki=KEYBDINPUT(0x87, 0, f, 0, 0))) for f in (0, KEYEVENTF_KEYUP)]
    user32.SendInput(2, (INPUT * 2)(*alt), ctypes.sizeof(INPUT))
    user32.ShowWindow(found[0], 9)  # SW_RESTORE
    user32.SetForegroundWindow(found[0])
    time.sleep(0.3)
    return marker in foreground_title()


class OSInput:
    """Physical-pixel input. Callers convert page (CSS) coordinates with a ScreenMap first."""

    name = "os"

    def __init__(self, window_marker: str, failsafe_px: int = 40):
        set_dpi_aware()
        winmm.timeBeginPeriod(1)
        # release any button left logically down by a run that was killed mid-click (it would capture all mouse input)
        for flag in (0x0004, 0x0010, 0x0040):  # LEFTUP, RIGHTUP, MIDDLEUP
            user32.mouse_event(flag, 0, 0, 0, 0)
        self.marker = window_marker
        self.failsafe_px = failsafe_px
        self.last: tuple[int, int] | None = None
        self.vx = user32.GetSystemMetrics(76); self.vy = user32.GetSystemMetrics(77)   # virtual desktop
        self.vw = user32.GetSystemMetrics(78); self.vh = user32.GetSystemMetrics(79)
        self.check_focus = True

    # ---- safety
    guard: "ForeignInputGuard | None" = None

    def _check(self, need_focus=True):
        if self.guard is not None and self.guard.count:
            raise Abort(f"failsafe: real mouse/keyboard input during the run "
                        f"({self.guard.mouse} mouse, {self.guard.keys} key events)")
        x, y = cursor_pos()
        if (x, y) == (self.vx, self.vy):
            raise Abort("failsafe: cursor in top-left corner")
        if self.last is not None and abs(x - self.last[0]) + abs(y - self.last[1]) > self.failsafe_px:
            raise Abort(f"failsafe: mouse moved by someone else ({self.last} -> {(x, y)})")
        if need_focus and self.check_focus and self.marker not in foreground_title():
            raise Abort(f"failsafe: foreground window is '{foreground_title()}', not the harness browser")

    def _send(self, *inputs):
        arr = (INPUT * len(inputs))(*inputs)
        if user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT)) != len(inputs):
            raise Abort(f"SendInput blocked (error {ctypes.get_last_error()}); is an elevated window in front?")

    # ---- mouse
    def move(self, x: float, y: float, check=True):
        if check:
            self._check(need_focus=False)
        xi, yi = int(round(x)), int(round(y))
        nx = int(round((xi - self.vx) * 65535 / max(self.vw - 1, 1)))
        ny = int(round((yi - self.vy) * 65535 / max(self.vh - 1, 1)))
        self._send(INPUT(INPUT_MOUSE, _U(mi=MOUSEINPUT(nx, ny, 0, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, 0, 0))))
        self.last = (xi, yi)

    def button(self, down: bool):
        self._check()
        self._send(INPUT(INPUT_MOUSE, _U(mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTDOWN if down else MOUSEEVENTF_LEFTUP, 0, 0))))

    def wheel(self, notches: int):
        """notches > 0 scrolls down."""
        self._check()
        self._send(INPUT(INPUT_MOUSE, _U(mi=MOUSEINPUT(0, 0, ctypes.c_uint32(-120 * notches).value, MOUSEEVENTF_WHEEL, 0, 0))))

    # ---- keyboard
    @staticmethod
    def _vk(key: str) -> tuple[int, bool]:
        if key in NAMED_VK:
            return NAMED_VK[key], False
        r = user32.VkKeyScanW(ctypes.c_wchar(key))
        if r == -1:
            raise ValueError(f"no virtual key for {key!r}")
        return r & 0xFF, bool(r & 0x100)

    def _key_input(self, vk: int, up: bool) -> INPUT:
        scan = user32.MapVirtualKeyW(vk, 0)
        flags = (KEYEVENTF_KEYUP if up else 0) | (KEYEVENTF_EXTENDEDKEY if vk in EXTENDED else 0)
        return INPUT(INPUT_KEYBOARD, _U(ki=KEYBDINPUT(vk, scan, flags, 0, 0)))

    def key(self, key: str, down: bool):
        self._check()
        vk, shift = self._vk(key)
        if down:
            if shift:
                self._send(self._key_input(0x10, False))
            self._send(self._key_input(vk, False))
        else:
            self._send(self._key_input(vk, True))
            if shift:
                self._send(self._key_input(0x10, True))

    def close(self):
        winmm.timeEndPeriod(1)
