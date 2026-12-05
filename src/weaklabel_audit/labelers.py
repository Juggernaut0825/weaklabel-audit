"""Step 1: ask an LLM for four-state labels through an OpenAI-compatible chat endpoint.

Works with any server that implements POST {base_url}/chat/completions (hosted providers,
gateways, or a model served inside your own network). Uses only the standard library.

Report text leaves this machine when `base_url` is not a local address. The caller has to
allow that explicitly (`allow_remote=True`); nothing is sent otherwise.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

from . import core

SYSTEM = """You label {domain}. For each finding return exactly one status:
- "present": the report states the finding is present (including mild, small, trace, borderline, chronic).
- "absent": the report explicitly or implicitly says it is not present.
- "uncertain": the report hedges (possible, may represent, cannot exclude, questionable, versus, suspicious for, likely).
- "unmentioned": the report does not address this finding at all.
Also return the sentence you relied on as "evidence", trimmed to at most 120 characters ("" if unmentioned).
Reply with JSON only, no prose."""

LOCAL = ("localhost", "127.0.0.1", "::1")


def is_local(base_url):
    h = urlparse(base_url).hostname or ""
    return h in LOCAL or h.endswith(".localhost")


def user_prompt(findings, report):
    schema = ", ".join(f'"{k}": {{"status": "...", "evidence": "..."}}' for k in findings)
    defs = "\n".join(f"- {k}: {v}" for k, v in findings.items())
    return f"Findings to label:\n{defs}\n\nReport:\n{report}\n\nReturn JSON of the form {{{schema}}}"


def parse(txt, findings):
    """Model reply -> {finding: state}, or None when it is not usable JSON."""
    if not txt:
        return None
    try:
        j = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
    except ValueError:
        return None
    if not isinstance(j, dict):
        return None
    return {f: core.normalise_state(j.get(f)) for f in findings}


def _call(base_url, key, model, system, user, timeout, retries, json_mode):
    body = {"model": model, "temperature": 0, "max_tokens": 1600,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    hdr = {"Content-Type": "application/json"}
    if key:
        hdr["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(), headers=hdr, method="POST")
    err = "retries exhausted"
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"], None
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}"
            if e.code not in (408, 429) and e.code < 500:
                break
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as e:
            err = type(e).__name__
        time.sleep(min(2 ** i, 20))
    return None, err


def label_reports(d, name, model, base_url, api_key_env="OPENAI_API_KEY", allow_remote=False,
                  workers=4, limit=None, timeout=90, retries=4, json_mode=True):
    """Label every report not yet labelled by `name`; resumable. Registers the labeler."""
    cfg = core.load_project(d)
    if not is_local(base_url) and not allow_remote:
        raise PermissionError(
            f"{urlparse(base_url).hostname} is not a local address: labelling would send report text "
            "off this machine. Confirm the reports are de-identified and that you are allowed to "
            "send them there, then pass allow_remote=True.")
    key = os.environ.get(api_key_env, "")
    if not key and not is_local(base_url):
        raise RuntimeError(f"environment variable {api_key_env} is not set")
    text = core._texts(d)
    os.makedirs(os.path.join(d, "labels"), exist_ok=True)
    path = os.path.join(d, "labels", f"{name}.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    j = json.loads(line)
                    if j.get("labels"):
                        done.add(j["report_id"])
    todo = [r for r in text if r not in done][: limit or None]
    system = SYSTEM.format(domain=cfg.get("domain", "clinical reports"))
    ok = bad = 0
    errors = {}
    lock = threading.Lock()

    def work(rid):
        txt, err = _call(base_url, key, model, system, user_prompt(cfg["findings"], text[rid]),
                         timeout, retries, json_mode)
        return rid, parse(txt, cfg["findings"]), err

    with open(path, "a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(work, r) for r in todo]):
            rid, labels, err = fut.result()
            with lock:
                fh.write(json.dumps({"report_id": rid, "model": model, "labels": labels}) + "\n")
                fh.flush()
                ok += labels is not None
                bad += labels is None
                if labels is None:
                    errors[err or "unparsed reply"] = errors.get(err or "unparsed reply", 0) + 1
    if name not in cfg["labelers"]:
        cfg["labelers"].append(name)
        core.write_json(os.path.join(d, "project.json"), cfg)
    return dict(labeler=name, model=model, already_done=len(done), labelled_now=ok, failed_now=bad,
                failure_reasons=errors, remaining=len(text) - len(done) - ok, labelers=cfg["labelers"])
