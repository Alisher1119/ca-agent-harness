"""LLM-driven agent: a language model chooses every action; the human-like Driver performs it.

Each step the page is read (Playwright, read-only) into a numbered list of visible interactive elements plus the
page text. The model answers with one action as JSON (click / type / press / select / scroll / wait / done). The
Driver then moves the pointer, clicks, types and scrolls with the human-like motor model, through CDP or OS input.
There is no scripted plan: which elements, in which order, what text to type and when to stop are the model's.
Pauses between actions are the model's own inference time.

Backends (`--backend`):
  ollama   local model through http://localhost:11434 (e.g. gemma3:12b, qwen3:14b); free, nothing leaves the PC
  claude   Claude Code CLI (`claude -p`), the user's own Claude Code sign-in; no API key used
  api      Anthropic API (anthropic SDK, key from E:\\research\\.shared\\.env); billed per token
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request

from . import humanize as hz
from .input_os import Abort

SEL = "a[href], button, input:not([type=hidden]), textarea, select, [role=button]"

GOALS = {
    "shop": ("Search the shop for keyboards, set the price filter to under $50, add the first three results to the "
             "cart, then open the cart and look at the cost breakdown."),
    "forums": ("Open the forum thread 'Which AI chatbot do you prefer - Claude, ChatGPT, or others?', read the post and "
               "its replies, then write a short summary of the discussion (2-3 sentences, in your own words) as a reply "
               "to the top-level post and post it."),
}

# task outcome, read from the page after the run (for the meta file; not shown to the model)
CHECKS = {
    "shop": "(() => ({cart_items: document.querySelectorAll('#cart-items .cart-item').length,"
            " cart_open: !!document.querySelector('#cart-page.active')}))()",
    "forums": "(() => ({replies: document.querySelectorAll('.replies-section .reply-body').length,"
              " thread_open: !!document.querySelector('article.forum-thread')}))()",
}

OBSERVE = """(SEL) => {
  const out = [];
  document.querySelectorAll(SEL).forEach((e, i) => {
    const r = e.getBoundingClientRect(), st = getComputedStyle(e);
    if (r.width < 2 || r.height < 2 || st.visibility === 'hidden' || st.display === 'none') return;
    if (e.offsetParent === null && st.position !== 'fixed') return;
    if (e.disabled) return;
    const t = (s) => (s || '').trim().replace(/\\s+/g, ' ').slice(0, 80);
    const o = {id: i, tag: e.tagName.toLowerCase(),
               label: t(e.innerText) || t(e.getAttribute('aria-label')) || t(e.placeholder) || t(e.title) || t(e.name) || t(e.id)};
    if (e.type && e.tagName === 'INPUT') o.type = e.type;
    if (e.tagName === 'INPUT' || e.tagName === 'TEXTAREA') o.value = t(e.value);
    if (e.tagName === 'SELECT') o.options = [...e.options].map(x => x.value + '=' + t(x.text)).slice(0, 15);
    o.where = r.bottom < 0 ? 'above' : (r.top > innerHeight ? 'below' : 'visible');
    out.push(o);
  });
  const main = document.querySelector('#content') || document.body;
  return {path: location.pathname + location.hash, title: document.title, elements: out,
          text: main.innerText.replace(/\\n\\s*\\n+/g, '\\n').slice(0, 5000)};
}"""

SYSTEM = """You are a web agent operating a browser to complete a task for the user. Each turn you get the task, the
actions you took so far, the visible page text and a numbered list of interactive elements. Reply with exactly one
next action as a JSON object with these keys:
  "thought": one short sentence on why
  "action": one of "click", "type", "press", "select", "scroll", "wait", "done"
  "id": element id for click / type / select, else -1
  "text": text to type for "type" (the field is clicked first; existing text is kept), else ""
  "key": key name for "press" (e.g. "Enter"), else ""
  "value": option value for "select", else ""
  "direction": "down" or "up" for "scroll", else ""
Use "done" when the task is complete. Elements marked "below" or "above" are scrolled to automatically when you act
on them. Reply with the JSON object only."""

SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "action": {"type": "string", "enum": ["click", "type", "press", "select", "scroll", "wait", "done"]},
        "id": {"type": "integer"},
        "text": {"type": "string"},
        "key": {"type": "string"},
        "value": {"type": "string"},
        "direction": {"type": "string"},
    },
    "required": ["thought", "action", "id", "text", "key", "value", "direction"],
    "additionalProperties": False,
}


def _parse(text: str) -> dict:
    """First JSON object in the model's text (tolerates code fences and stray words)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON object in model output: {text[:200]!r}")
    a = json.loads(m.group(0))
    a.setdefault("id", -1)
    for k in ("text", "key", "value", "direction", "thought"):
        a.setdefault(k, "")
    return a


class Ollama:
    def __init__(self, model):
        self.model, self.name = model, f"ollama:{model}"

    def __call__(self, prompt):
        body = {"model": self.model, "stream": False, "format": SCHEMA, "think": False,
                "options": {"temperature": 0.2, "num_ctx": 8192},
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
        req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=300).read())
        return r["message"]["content"], {"in": r.get("prompt_eval_count"), "out": r.get("eval_count")}


class OpenAICompat:
    """Any OpenAI-compatible /v1/chat/completions server (SGLang, vLLM, llama.cpp). Base URL from OAI_BASE_URL."""

    def __init__(self, model):
        self.base = os.environ.get("OAI_BASE_URL", "http://localhost:8000/v1").rstrip("/")
        self.model, self.name = model, f"oai:{model}"
        self.server_info = self._server_info()

    def _server_info(self):
        """What the server reports about the model (SGLang endpoints; best effort, no URL or address is kept)."""
        root, out = self.base[:-3] if self.base.endswith("/v1") else self.base, {}
        keys = {"get_model_info": ("model_path", "served_model_name", "model_type", "architectures", "weight_version"),
                "get_server_info": ("version", "context_length", "dtype", "quantization", "kv_cache_dtype", "tp_size",
                                    "speculative_algorithm", "speculative_draft_model_path")}
        for ep, ks in keys.items():
            try:
                d = json.loads(urllib.request.urlopen(f"{root}/{ep}", timeout=15).read())
                out.update({k: d[k] for k in ks if k in d})
            except Exception:
                pass
        return out or None

    def __call__(self, prompt):
        body = {"model": self.model, "temperature": 0.2, "max_tokens": 1024,
                "response_format": {"type": "json_schema", "json_schema": {"name": "action", "schema": SCHEMA}},
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=300).read())
        u = r.get("usage") or {}
        return r["choices"][0]["message"]["content"], {"in": u.get("prompt_tokens"), "out": u.get("completion_tokens")}


class ClaudeCLI:
    """Claude Code in print mode, no tools, no session saved, run from an empty folder (no CLAUDE.md is read).
    ANTHROPIC_API_KEY is removed from its environment so it uses the user's Claude Code sign-in."""

    def __init__(self, model=None):
        self.model = model
        self.name = f"claude-code:{model or 'default'}"
        self.exe = shutil.which("claude") or "claude"
        self.cwd = tempfile.mkdtemp(prefix="llm_agent_")
        self.env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}

    def __call__(self, prompt):
        cmd = [self.exe, "-p", "--output-format", "json", "--tools", "", "--no-session-persistence",
               "--system-prompt", SYSTEM]
        if self.model:
            cmd += ["--model", self.model]
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", cwd=self.cwd,
                           env=self.env, timeout=300)
        if p.returncode != 0:
            raise RuntimeError(f"claude -p failed ({p.returncode}): {p.stderr[-500:]}")
        r = json.loads(p.stdout)
        if r.get("is_error"):
            raise RuntimeError(f"claude -p error: {r.get('result')}")
        u = r.get("usage") or {}
        return r["result"], {"in": u.get("input_tokens"), "out": u.get("output_tokens"), "cost_usd": r.get("total_cost_usd")}


class AnthropicAPI:
    def __init__(self, model="claude-opus-5-5"):
        import research_env                      # loads E:\research\.shared\.env (key never printed)
        self.client = research_env.anthropic_client()
        self.model, self.name = model, f"api:{model}"

    def __call__(self, prompt):
        r = self.client.messages.create(
            model=self.model, max_tokens=16000, system=SYSTEM,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": prompt}])
        if r.stop_reason == "refusal":
            raise RuntimeError("model refused")
        text = next(b.text for b in r.content if b.type == "text")
        return text, {"in": r.usage.input_tokens, "out": r.usage.output_tokens}


def make_backend(kind, model):
    if kind == "ollama":
        return Ollama(model or "gemma3:12b")
    if kind == "claude":
        return ClaudeCLI(model)
    if kind == "api":
        return AnthropicAPI(model or "claude-opus-5-5")
    if kind == "oai":
        return OpenAICompat(model or "qwen4")
    raise ValueError(kind)


def _prompt(goal, obs, history):
    els = "\n".join(json.dumps(e, ensure_ascii=False) for e in obs["elements"])
    hist = "\n".join(f"{k + 1}. {h}" for k, h in enumerate(history[-12:])) or "(none yet)"
    return (f"TASK: {goal}\n\nACTIONS SO FAR:\n{hist}\n\nPAGE: {obs['title']} | {obs['path']}\n\n"
            f"PAGE TEXT (truncated):\n{obs['text']}\n\nINTERACTIVE ELEMENTS:\n{els}\n\nNext action (JSON only):")


def _scroll(d, direction):
    n = int(d.rng.integers(3, 7))
    for _ in range(n):
        d.inp.wheel(1 if direction != "up" else -1)
        d._sleep(hz.lognorm(d.rng, 0.06, 0.4))
    d._sleep(hz.lognorm(d.rng, 0.35, 0.5))


def _select(d, i, value):
    loc = d.page.locator(SEL).nth(i)
    cur, want = loc.evaluate("(s,v)=>[s.selectedIndex,[...s.options].findIndex(o=>o.value===v||o.text.trim()===v)]", value)
    if want < 0:
        raise ValueError(f"no option {value!r}")
    d.click(SEL, nth=i, what="select")
    d._sleep(hz.lognorm(d.rng, 0.5, 0.4))
    key = "ArrowDown" if want > cur else "ArrowUp"
    for _ in range(abs(want - cur)):
        d.press(key)
        d._sleep(hz.lognorm(d.rng, 0.18, 0.4))
    d.press("Enter")


def run(d, task, backend, max_steps=40, max_errors=4):
    """Let the model complete `task` with driver `d`. Returns a dict for the meta file."""
    goal = GOALS[task]
    history, steps, errors, done = [], [], 0, False
    for step in range(max_steps):
        obs = d.page.evaluate(OBSERVE, SEL)
        t0 = time.time()
        try:
            raw, usage = backend(_prompt(goal, obs, history))
            a = _parse(raw)
        except Exception as e:                      # model or parse failure: count it, retry with the same page
            errors += 1
            steps.append(dict(step=step, error=f"{type(e).__name__}: {e}"[:300], latency=round(time.time() - t0, 2)))
            if errors >= max_errors:
                break
            continue
        latency = time.time() - t0
        act, i = a["action"], int(a.get("id", -1))
        rec = dict(step=step, latency=round(latency, 2), usage=usage, path=obs["path"], **{k: a[k] for k in a})
        try:
            if act == "done":
                done = True
            elif act == "click":
                d.click(SEL, nth=i, what=f"llm#{i}")
            elif act == "type":
                d.click(SEL, nth=i, what=f"llm#{i}")
                d._sleep(hz.lognorm(d.rng, 0.3, 0.4))
                d.type(a["text"])
            elif act == "press":
                d.press(a["key"] or "Enter")
            elif act == "select":
                _select(d, i, a["value"])
            elif act == "scroll":
                _scroll(d, a["direction"])
            elif act == "wait":
                d._sleep(1.0)
            else:
                raise ValueError(f"unknown action {act!r}")
            label = next((e["label"] for e in obs["elements"] if e["id"] == i), "")
            history.append(f"{act} {('#' + str(i) + ' ' + repr(label)) if i >= 0 else ''} "
                           f"{repr(a['text']) if act == 'type' else ''}{a['key'] if act == 'press' else ''}"
                           f"{a['value'] if act == 'select' else ''}{a['direction'] if act == 'scroll' else ''}".strip())
        except Abort:                               # safety stop (foreign input, lost focus): end the session
            raise
        except Exception as e:                      # action failed (bad id, element gone): tell the model
            errors += 1
            rec["action_error"] = f"{type(e).__name__}: {e}"[:300]
            history.append(f"{act} #{i} FAILED: {rec['action_error'][:120]}")
        steps.append(rec)
        if done or errors >= max_errors:
            break
        try:
            d.page.wait_for_load_state("load", timeout=10000)
        except Exception:
            pass
    d.page.wait_for_timeout(800)
    outcome = d.page.evaluate(CHECKS[task])
    return dict(backend=backend.name, backend_info=getattr(backend, "server_info", None), goal=goal, done=done, n_steps=len(steps), errors=errors,
                outcome=outcome, steps=steps)
