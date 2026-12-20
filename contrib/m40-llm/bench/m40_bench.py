#!/usr/bin/env python3
"""Benchmark client for the Tesla M40 Qwen4 setup. Talks to a running llama-server.

  m40_bench.py widths N          five kinds of text, 260 tokens each; N = the server's --spec-draft-n-max
  m40_bench.py len    N SIZE...  long prompt + question, 350 tokens (the "2,926 / 8,652 tokens" rows use SIZE 3000 and 9000)
  m40_bench.py rep    N SIZE...  long prompt only, 160 tokens (the "2,901 / 8,627 tokens" rows use SIZE 3000 and 9000)
  m40_bench.py prefill SIZE...   reading speed only

Greedy sampling and no prompt cache, so the same build and settings give the same text. The 8-character value after
each result is the start of the SHA-1 of the generated text: if it changes, the output changed.
Environment: LLAMA_HOST (127.0.0.1), LLAMA_PORT (8092), LLAMA_API_KEY (optional), LLAMA_MODEL (qwen4-35b-a3b).
"""
import hashlib
import http.client
import json
import os
import sys

HOST = os.environ.get("LLAMA_HOST", "127.0.0.1")
PORT = int(os.environ.get("LLAMA_PORT", "8092"))
KEY = os.environ.get("LLAMA_API_KEY", "")
MODEL = os.environ.get("LLAMA_MODEL", "qwen4-35b-a3b")

SRC = "\n".join(f'''def handler_{i}(request, store):
    """Return record {i} from the store."""
    key = f"record:{{request.user_id}}:{i}"
    value = store.get(key)
    if value is None:
        raise KeyError(key)
    return {{"id": {i}, "value": value, "cached": True}}
''' for i in range(6))
PROMPTS = {
    "code": "Write a Python class for an LRU cache with type hints, then a small unittest suite for it. Code only.",
    "prose": "Explain how a heat pump works, in about 300 words.",
    "json": "Output only JSON: an array of 12 fictional employees with id, name, email, department, salary and start_date.",
    "math": "Solve step by step: a tank fills in 6 h by pipe A and 4 h by pipe B, and drains in 12 h by pipe C. All open, how long to fill? Then generalise the formula.",
    "edit": "Rename the parameter `store` to `cache` everywhere and return the complete file, code only:\n\n" + SRC,
}
QUESTION = "\n\nWhat is the vault passphrase in the note above? Then explain in 200 words how a lighthouse works."


def filler(tokens):
    n = int(tokens / 27)
    lines = [
        f"Entry {i:06d}: station {(i*7919)%997} reported level {(i*104729)%10007} and status {['ok','idle','busy'][i%3]}."
        for i in range(n)
    ]
    lines.insert(n // 2, "IMPORTANT NOTE: the vault passphrase is cobalt-heron-5193.")
    return "\n".join(lines)


def ask(content, n):
    headers = {"Content-Type": "application/json"}
    if KEY:
        headers["Authorization"] = "Bearer " + KEY
    c = http.client.HTTPConnection(HOST, PORT, timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps({
        "model": MODEL, "messages": [{"role": "user", "content": content}],
        "max_tokens": n, "temperature": 0, "cache_prompt": False}), headers)
    r = c.getresponse()
    body = r.read().decode("utf-8", "replace")
    if r.status != 200:
        sys.exit(f"server error {r.status}: {body[:300]}")
    d = json.loads(body)
    m, t = d["choices"][0]["message"], d.get("timings", {})
    text = (m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")
    return {
        "text": text, "hash": hashlib.sha1(text.encode()).hexdigest()[:8],
        "ptok": d["usage"]["prompt_tokens"], "ctok": d["usage"]["completion_tokens"],
        "prefill": t.get("prompt_per_second", 0), "decode": t.get("predicted_per_second", 0),
        "draft": t.get("draft_n") or 0, "accepted": t.get("draft_n_accepted") or 0,
    }


def step_ms(r, drafts):
    steps = r["draft"] / drafts if drafts and r["draft"] else r["ctok"]
    return 1000 * r["ctok"] / r["decode"] / steps if r["decode"] and steps else 0


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("widths", "len", "rep", "prefill"):
        sys.exit(__doc__)
    mode, args = sys.argv[1], [int(x) for x in sys.argv[2:]]
    ask("Say ready.", 16)
    if mode == "prefill":
        for size in args:
            r = ask(filler(size), 1)
            print(f"prefill | {r['ptok']} tokens | {r['prefill']:.1f} tok/s", flush=True)
        return
    drafts = args[0]
    if mode == "widths":
        rows = []
        for name, prompt in PROMPTS.items():
            r = ask(prompt, 260)
            rows.append(r)
            print(f"{name:5} | {r['decode']:5.1f} tok/s | {step_ms(r, drafts):5.1f} ms/step | "
                  f"accepted {r['accepted']}/{r['draft']} | {r['hash']}", flush=True)
        print(f"mean  | {sum(r['decode'] for r in rows)/len(rows):5.1f} tok/s | "
              f"{sum(step_ms(r, drafts) for r in rows)/len(rows):5.1f} ms/step")
        return
    for size in args[1:]:
        text = filler(size)
        r = ask([{"type": "text", "text": text + QUESTION}], 350) if mode == "len" else ask(text, 160)
        found = f" | passphrase {'found' if 'cobalt-heron-5193' in r['text'] else 'MISSED'}" if mode == "len" else ""
        print(f"{mode} | {r['ptok']} tokens | prefill {r['prefill']:.1f} tok/s | decode {r['decode']:.1f} tok/s | "
              f"{step_ms(r, drafts):.2f} ms/step | {r['hash']}{found}", flush=True)


if __name__ == "__main__":
    main()
