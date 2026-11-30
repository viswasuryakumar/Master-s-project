"""LLM client: Responses-style HTTP API with retries, plus an on-disk cache and an offline client for tests.

complete(system, user) returns (text, usage). The same request shape is used by web/backend/app.py.
Do not send logs containing secrets to a hosted provider; the window text is sent as-is (truncated per line).
"""
import hashlib
import json
import time
from pathlib import Path

import requests


class LLMError(RuntimeError):
    pass


def _extract(data):
    """Pull the text out of a Responses-style payload."""
    if isinstance(data.get("output_text"), str) and data["output_text"]:
        text = data["output_text"]
    else:
        parts = []
        for item in data.get("output", []) or []:
            for c in item.get("content", []) or []:
                if c.get("type") in ("output_text", "text") and c.get("text"):
                    parts.append(c["text"])
        text = "".join(parts)
    if not text:
        raise LLMError("empty LLM response")
    return text, data.get("usage", {}) or {}


class LLMClient:
    def __init__(self, settings):
        if not settings.api_key:
            raise LLMError("OPENAI_API_KEY is not set. Put it in .env (see .env.example).")
        if not settings.model:
            raise LLMError("OPENAI_MODEL is not set. Put it in .env (see .env.example).")
        self.s = settings

    def complete(self, system, user, max_output_tokens=900):
        url = self.s.base_url.rstrip("/") + "/responses"
        body = {"model": self.s.model, "instructions": system, "input": user,
                "max_output_tokens": max_output_tokens, "store": False}
        headers = {"Authorization": "Bearer " + self.s.api_key, "Content-Type": "application/json"}
        last = None
        for attempt in range(self.s.max_retries + 1):
            try:
                r = requests.post(url, headers=headers, json=body, timeout=self.s.timeout_s)
            except requests.RequestException as e:
                last = e
            else:
                if r.status_code == 200:
                    return _extract(r.json())
                if r.status_code not in (408, 409, 429) and r.status_code < 500:
                    raise LLMError(f"LLM request failed ({r.status_code}): {r.text[:300]}")
                last = LLMError(f"HTTP {r.status_code}")
            time.sleep(min(2 ** attempt, 20))
        raise LLMError(f"LLM request failed after retries: {last}")


class CachedClient:
    """Wraps a client and stores every answer in a JSON-lines file, so re-runs cost nothing and are repeatable."""

    def __init__(self, client, path, model_tag=""):
        self.client, self.path, self.tag = client, Path(path), model_tag
        self.store = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.store[rec["key"]] = (rec["text"], rec["usage"])
        self.calls = self.hits = 0

    def complete(self, system, user, max_output_tokens=900):
        key = hashlib.sha256(json.dumps([self.tag, system, user], ensure_ascii=False).encode()).hexdigest()
        if key in self.store:
            self.hits += 1
            return self.store[key]
        text, usage = self.client.complete(system, user, max_output_tokens)
        self.calls += 1
        self.store[key] = (text, usage)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps({"key": key, "text": text, "usage": usage}) + "\n")
        return text, usage


class ScriptedLLM:
    """Offline client for tests: returns preset answers (a list used in order, or a function of the prompt)."""

    def __init__(self, answers):
        self.answers, self.i, self.prompts = answers, 0, []

    def complete(self, system, user, max_output_tokens=900):
        self.prompts.append((system, user))
        if callable(self.answers):
            return self.answers(system, user), {}
        text = self.answers[min(self.i, len(self.answers) - 1)]
        self.i += 1
        if isinstance(text, Exception):
            raise text
        return text, {}
