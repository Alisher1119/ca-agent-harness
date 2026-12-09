"""Local copy of the FP-Agent honey site with the original FP-Agent recorder (js/script.js, unchanged).

Serves the site files straight from an existing fp-agent clone (not copied: that repo has no licence file),
under a fixed 10-character version prefix, the same way FP-Agent's honey_website/server.py routes them.
Every POST body the recorder sends to /<version>/mm is kept for the current session; the control endpoints
/__harness/begin and /__harness/end start a session and write it out in FP-Agent RAW format:

    {label: [{"behavioral_data": [{"req_body": "<json string>"}...], "source": {"task_name", "trial_index"}}]}

so the continuous-auth notebook's `load_sessions` reads it unchanged. Binds to 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

VERSION = "harness001"  # FP-Agent uses 10-character version names
DEFAULT_SITE = Path(r"E:\research\continuous-auth\fp-agent\honey_website\static_sites\honey_site")
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8", ".json": "application/json", ".png": "image/png",
        ".jpg": "image/jpeg", ".svg": "image/svg+xml", ".ico": "image/x-icon"}


class Recorder:
    """Holds the session being recorded. One session at a time."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.lock = threading.Lock()
        self.cur: dict | None = None

    def begin(self, info: dict) -> dict:
        with self.lock:
            self.cur = dict(info=info, batches=[], other=[], t_begin=time.time())
        return {"ok": True}

    def add(self, endpoint: str, body: str) -> None:
        with self.lock:
            if self.cur is None:
                return
            if endpoint == "/mm":
                self.cur["batches"].append({"req_body": body, "t_recv": time.time()})
            else:  # /start, /end, /fp: kept only as counts (fingerprints are not stored)
                self.cur["other"].append({"endpoint": endpoint, "t_recv": time.time()})

    def end(self, extra_meta: dict | None = None) -> dict:
        with self.lock:
            cur, self.cur = self.cur, None
        if cur is None:
            return {"ok": False, "error": "no session"}
        info = cur["info"]
        label, task, trial = info["label"], info["task"], int(info["trial"])
        raw = {label: [{
            "behavioral_data": [{"req_body": b["req_body"]} for b in cur["batches"]],
            "source": {"task_name": task, "trial_index": trial},
        }]}
        n_frames = 0
        for b in cur["batches"]:
            try:
                n_frames += len(json.loads(b["req_body"]).get("eventFrames", []))
            except Exception:
                pass
        meta = dict(info, **(extra_meta or {}), n_batches=len(cur["batches"]), n_event_frames=n_frames,
                    other_posts={e: sum(o["endpoint"] == e for o in cur["other"]) for e in {o["endpoint"] for o in cur["other"]}},
                    wall_begin=cur["t_begin"], wall_end=time.time())
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
        d = self.out_dir / safe
        d.mkdir(parents=True, exist_ok=True)
        stem = f"{task}_{trial:03d}_{time.strftime('%Y%m%d-%H%M%S')}"
        (d / f"{stem}.json").write_text(json.dumps(raw), encoding="utf-8")
        (d / f"{stem}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {"ok": True, "path": str(d / f"{stem}.json"), "n_event_frames": n_frames}


def make_handler(site: Path, rec: Recorder):
    pages = site / "pages"

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _file(self, p: Path):
            self._send(200, p.read_bytes(), MIME.get(p.suffix, mimetypes.guess_type(p.name)[0] or "application/octet-stream"))

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", f"/{VERSION}"):
                self.send_response(302); self.send_header("Location", f"/{VERSION}/"); self.end_headers(); return
            if not path.startswith(f"/{VERSION}/"):
                return self._send(404, b"not found", "text/plain")
            rel = path[len(VERSION) + 1:] or "/"
            if rel == "/":
                return self._file(site / "index.html")
            parts = rel.split("/")
            if parts[1] == "completion":
                return self._file(pages / "completion.html")
            f = (site / rel.lstrip("/")).resolve()
            if site.resolve() in f.parents and f.is_file():
                return self._file(f)
            # SPA routes (/shop, /forums, /forums/<id>, /flights ...) get index.html, as in FP-Agent's server
            if (len(parts) > 2 and parts[1] == "forums" and parts[2] not in ("", "js", "css")) or \
                    (pages / (rel.lstrip("/") + ("" if rel.endswith(".html") else ".html"))).is_file():
                return self._file(site / "index.html")
            return self._send(404, b"not found", "text/plain")

        def do_POST(self):
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n).decode("utf-8", "replace") if n else ""
            if path == "/__harness/begin":
                return self._json(rec.begin(json.loads(body)))
            if path == "/__harness/end":
                return self._json(rec.end(json.loads(body) if body else None))
            if path.startswith(f"/{VERSION}/"):
                rec.add(path[len(VERSION) + 1:], body)
            return self._json({"ok": True})

    return H


def serve(port: int = 8765, site: Path = DEFAULT_SITE, out_dir: Path = Path("recordings")):
    site = Path(site)
    assert (site / "js" / "script.js").is_file(), f"FP-Agent honey site not found at {site}"
    rec = Recorder(Path(out_dir))
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(site, rec))
    return httpd, rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--site", default=os.environ.get("HONEY_SITE", str(DEFAULT_SITE)))
    ap.add_argument("--out", default="recordings")
    a = ap.parse_args()
    httpd, _ = serve(a.port, Path(a.site), Path(a.out))
    print(f"serving http://127.0.0.1:{a.port}/{VERSION}/  (site: {a.site})")
    httpd.serve_forever()
