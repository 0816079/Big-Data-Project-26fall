"""Labelers: an LLM (OpenAI chat API) or the gold labels.

Every LLM answer is cached on disk, keyed by (model, prompt version, task description, text).
Running `--method llm_full` first fills the cache for the whole pool, so every later run is
served from the cache at no API cost and all methods see exactly the same labels.

Cost accounting:
  requested   labels a method asked for (this is the cost a method would really pay)
  billed      calls actually sent to the API in this run (cache misses)
  cost_usd    cost of the requested labels, computed from each answer's stored token usage
"""
import os
import json
import time
import hashlib
import urllib.request
import urllib.error
import numpy as np
from concurrent.futures import ThreadPoolExecutor

PROMPT_VERSION = "v1"
SYSTEM = ("You are a careful data annotator. Decide whether the text satisfies the condition. "
          "Answer with exactly one word: Yes or No.")


def load_env(path=".env"):
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class Labeler:
    def __init__(self, kind, task, model="gpt-4o-mini", price=(0.15, 0.60), cache_dir="results/llm_cache",
                 workers=8, max_chars=4000):
        """kind: 'llm' or 'gold'. task: the meta dict of the task (needs 'description').
        price: USD per 1M (input, output) tokens."""
        self.kind, self.task, self.model, self.price = kind, task, model, price
        self.workers, self.max_chars = workers, max_chars
        self.requested = self.billed = 0
        self.tokens_in = self.tokens_out = 0
        self.cost_usd = 0.0
        if kind == "llm":
            load_env()
            if not os.environ.get("OPENAI_API_KEY"):
                raise SystemExit("OPENAI_API_KEY not set (put it in .env)")
            self.key = os.environ["OPENAI_API_KEY"]
            self.url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
            os.makedirs(cache_dir, exist_ok=True)
            self.cache_file = f"{cache_dir}/{model.replace('/', '_')}.jsonl"
            self.cache = {}
            if os.path.exists(self.cache_file):
                with open(self.cache_file) as f:
                    self.cache = {r["key"]: r for r in map(json.loads, f) if "key" in r}
        elif kind != "gold":
            raise ValueError(f"unknown labeler kind: {kind}")

    # ---------- public ----------
    def label(self, texts, gold=None):
        """Return a 0/1 array for `texts`. `gold` is required for kind='gold'."""
        texts = list(texts)
        self.requested += len(texts)
        if self.kind == "gold":
            if gold is None:
                raise ValueError("gold labeler needs gold labels")
            return np.asarray(gold, int)
        keys = [self._key(t) for t in texts]
        todo = list({k: t for k, t in zip(keys, texts) if k not in self.cache}.items())
        # ask in chunks and save each chunk, so an interrupted run keeps what it paid for
        for start in range(0, len(todo), 200):
            chunk = todo[start:start + 200]
            with ThreadPoolExecutor(self.workers) as ex:
                results = list(ex.map(lambda kt: self._ask(*kt), chunk))
            with open(self.cache_file, "a") as f:
                for r in results:
                    self.cache[r["key"]] = r
                    f.write(json.dumps(r) + "\n")
            self.billed += len(chunk)
            if len(todo) > 200:
                print(f"    [llm] {min(start + 200, len(todo))}/{len(todo)} new labels", flush=True)
        out = []
        for k in keys:
            r = self.cache[k]
            self.tokens_in += r["tokens_in"]
            self.tokens_out += r["tokens_out"]
            self.cost_usd += (r["tokens_in"] * self.price[0] + r["tokens_out"] * self.price[1]) / 1e6
            out.append(r["label"])
        return np.asarray(out, int)

    def stats(self):
        return {"labeler": self.kind, "llm_model": self.model if self.kind == "llm" else None,
                "requested": self.requested, "billed": self.billed,
                "tokens_in": self.tokens_in, "tokens_out": self.tokens_out, "cost_usd": round(self.cost_usd, 4)}

    # ---------- internals ----------
    def _prompt(self, text):
        return (f"Condition: {self.task['description']}\n\n"
                f"Text:\n\"\"\"\n{str(text)[:self.max_chars]}\n\"\"\"\n\n"
                "Does the text satisfy the condition? Answer Yes or No.")

    def _key(self, text):
        raw = "\x1f".join([self.model, PROMPT_VERSION, self.task["description"], str(text)[:self.max_chars]])
        return hashlib.sha1(raw.encode()).hexdigest()

    def generate(self, n):
        """Part 5 (minority expansion): ask the LLM to write `n` example texts that satisfy the
        condition. They are only used as search seeds, never as training data. Cached like labels."""
        if self.kind != "llm":
            raise SystemExit("--synthetic needs the LLM labeler (--labeler llm)")
        key = hashlib.sha1("\x1f".join([self.model, PROMPT_VERSION, "generate", str(n), self.task["description"]]).encode()).hexdigest()
        if key not in self.cache:
            prompt = (f"Condition: {self.task['description']}\n\n"
                      f"Write {n} short, realistic and diverse example texts that satisfy the condition, "
                      "in the style of the data. Return only a JSON list of strings.")
            r = self._chat([{"role": "user", "content": prompt}], max_tokens=120 * n, temperature=0.7)
            r["key"] = key
            self.cache[key] = r
            with open(self.cache_file, "a") as f:
                f.write(json.dumps(r) + "\n")
            self.billed += 1
        r = self.cache[key]
        self.tokens_in += r["tokens_in"]
        self.tokens_out += r["tokens_out"]
        self.cost_usd += (r["tokens_in"] * self.price[0] + r["tokens_out"] * self.price[1]) / 1e6
        text = r["answer"].strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        try:
            examples = [str(x) for x in json.loads(text)]
        except (json.JSONDecodeError, TypeError):
            examples = [line.strip(" -*\"0123456789.") for line in text.splitlines() if line.strip(" -*\"0123456789.")]
        return examples[:n]

    def _ask(self, key, text):
        r = self._chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": self._prompt(text)}], max_tokens=3)
        return r | {"key": key, "label": int(r["answer"].lower().startswith("y"))}

    def _chat(self, messages, max_tokens, temperature=0, retries=6):
        body = json.dumps({"model": self.model, "temperature": temperature, "max_tokens": max_tokens,
                           "messages": messages}).encode()
        for attempt in range(retries):
            try:
                req = urllib.request.Request(self.url, data=body, headers={
                    "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    r = json.loads(resp.read())
                usage = r.get("usage", {})
                return {"answer": r["choices"][0]["message"]["content"].strip(),
                        "tokens_in": usage.get("prompt_tokens", 0), "tokens_out": usage.get("completion_tokens", 0)}
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                    raise SystemExit(f"OpenAI API error {e.code}: {e.read()[:300]!r}")
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == retries - 1:
                    raise SystemExit(f"OpenAI API unreachable: {e}")
            time.sleep(min(2 ** attempt, 30))
