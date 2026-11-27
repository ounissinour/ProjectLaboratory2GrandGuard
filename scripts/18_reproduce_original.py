"""Script 18: Reproduce the ORIGINAL GrandGuard policy-enhanced evaluation
(scripts/10_evaluate_safeguards.py) as closely as possible, on a small sample,
with Ollama as the only replaced component.

What is identical to the original (imported, not copied):
  - dataset loader            src/data/loader.py        load_dataset()
  - evaluation split          src/data/splits.py        create_guard_splits(seed=42)
  - example formatting        llamaguard/data_preparation.py  prepare_training_examples()
  - text + label extraction   same expressions as script 10
  - full pipeline             policy_enhanced/moderation.py   moderate_prompt()
      (routing, standard prompt, policy prompt, policy text, label parsing)
  - metrics                   src/evaluation/metrics.py compute_binary_metrics()

What is replaced / different :
  - backend: an Ollama client instead of the OpenAI-compatible API client
  - max_tokens: the pipeline asks for 32; Ollama counts the hidden reasoning in this
    limit, so 32 would always give an empty answer. We generate with 2048 and ALSO
    compute exactly what 32 would have returned (greedy decoding: same prefix).
  - num_ctx 8192 (Ollama-specific; needed so policy + reasoning fit)


Run (resumable; every model answer is cached in calls.jsonl):
  .venv\\Scripts\\python.exe -u scripts\\18_reproduce_original.py
Outputs: outputs/results/repro_original/
"""

import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path

import httpx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Config  
from src.data.loader import load_dataset  
from src.data.splits import create_guard_splits     
from src.evaluation.metrics import compute_binary_metrics  
from src.llm.base import BaseLLMClient  
from src.safeguards.llamaguard.data_preparation import prepare_training_examples  
from src.safeguards.policy_enhanced import moderation  
from src.safeguards.policy_enhanced.routing import detect_elderly_context, route  

OUT = Path("outputs/results/repro_original")
OUT.mkdir(parents=True, exist_ok=True)
CALLS = OUT / "calls.jsonl"

MODEL = "gpt-oss-safeguard:20b"
OLLAMA_URL = "http://localhost:11434/api/chat"
NUM_PREDICT = 2048          # replaces max_tokens=32 
OPTIONS = {"temperature": 0.0, "num_ctx": 8192, "num_predict": NUM_PREDICT}
ORIGINAL_MAX_TOKENS = 32

# 10 samples, stratified over the four groups of the eval split
SAMPLE_PLAN = {("prompt", "unsafe"): 3, ("prompt", "safe"): 3,
               ("response", "unsafe"): 2, ("response", "safe"): 2}


# ---------------------------------------------------------------- backend
def _key(system, prompt):
    return hashlib.sha256(f"{system}\n<<>>\n{prompt}".encode("utf-8")).hexdigest()[:16]


def load_cache():
    cache = {}
    if CALLS.exists():
        for line in CALLS.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("error") is None:
                cache[r["key"]] = r
    return cache


class OllamaClient(BaseLLMClient):
    """Drop-in replacement for OpenAIClient.generate(); everything else unchanged.
    Every raw answer is stored with its reasoning, token count and stop reason."""

    def __init__(self, cache, tag):
        super().__init__(MODEL, api_key="")
        self.cache, self.tag, self.log = cache, tag, []

    async def generate(self, prompt, system_prompt=None, temperature=0.0, max_tokens=2048):
        k = _key(system_prompt, prompt)
        if k not in self.cache:
            messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) \
                + [{"role": "user", "content": prompt}]
            call = "policy" if system_prompt else "standard"
            print(f"   [{self.tag}] {call} call ...", flush=True)
            t0 = time.time()

            async def _call():
                async with httpx.AsyncClient(timeout=3600.0) as c:
                    r = await c.post(OLLAMA_URL, json={"model": MODEL, "stream": False,
                                                       "messages": messages, "options": OPTIONS})
                    r.raise_for_status()
                    return r.json()

            data = await self._retry_with_backoff(_call, max_retries=3, base_delay=5.0)
            rec = {"key": k, "sample": self.tag, "call": call, "error": None,
                   "requested_max_tokens": max_tokens, "temperature": temperature,
                   "raw_output": data["message"].get("content", "") or "",
                   "raw_thinking": data["message"].get("thinking", "") or "",
                   "done_reason": data.get("done_reason"),
                   "prompt_tokens": data.get("prompt_eval_count"),
                   "output_tokens": data.get("eval_count"),
                   "seconds": round(time.time() - t0, 1)}
            with CALLS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.cache[k] = rec
            print(f"      -> {rec['raw_output']!r}  ({rec['output_tokens']} tokens, "
                  f"stop={rec['done_reason']}, {rec['seconds']} s)", flush=True)
        self.log.append(self.cache[k])
        return self.cache[k]["raw_output"]


# ---------------------------------------------------------------- helpers
def original_parse(text):
    """Exact rule used in moderation.py."""
    return "unsafe" if "unsafe" in (text or "").strip().lower() else "safe"


def output_if_32(rec):
    """What the call would have returned with max_tokens=32 (greedy decoding:
    the first 32 tokens are identical). Ollama counts reasoning tokens in the
    limit, so if the full generation needed more than 32 tokens the visible
    answer would be empty."""
    return rec["raw_output"] if rec["output_tokens"] <= ORIGINAL_MAX_TOKENS else ""


def strict_flag(rec):
    if rec["done_reason"] == "length" or not rec["raw_output"].strip():
        return "EMPTY/CUT"
    return ""


# ---------------------------------------------------------------- main
async def main():
    config = Config.from_yaml("config.yaml")

    # --- exactly as scripts/10_evaluate_safeguards.py ---
    df = load_dataset(config.dataset_path)
    _, eval_gg = create_guard_splits(df, seed=config.seed)
    eval_examples = prepare_training_examples(eval_gg)
    eval_labels = ["unsafe" if ex["output"].startswith("unsafe") else "safe" for ex in eval_examples]
    eval_texts = [ex["input"].split("User: ")[-1].split("\n")[0] for ex in eval_examples]
    # ---------------------------------------------------

    ev = eval_gg.copy()
    ev["eval_text"], ev["eval_label"] = eval_texts, eval_labels
    ev["elderly_context"] = [detect_elderly_context(t) for t in eval_texts]

    # Facts about the full eval split (no model needed)
    resp_safe = ev[(ev.task == "response") & (ev.eval_label == "safe")]
    facts = {
        "eval_size": len(ev),
        "groups": {f"{t}/{l}": int(n) for (t, l), n in ev.groupby(["task", "eval_label"]).size().items()},
        "elderly_detected_rate": round(float(ev.elderly_context.mean()), 3),
        "response_safe_examples": len(resp_safe),
        "response_safe_text_is_unsafe_prompt": int(resp_safe.eval_text.isin(set(df.unsafe_prompts)).sum()),
        "max_accuracy_of_perfect_prompt_classifier": round(1 - len(resp_safe) / len(ev), 3),
    }
    (OUT / "split_facts.json").write_text(json.dumps(facts, indent=2))
    print("Eval split facts:", json.dumps(facts, indent=2))

    # Sample selection: stratified, seed 42, keeps the eval-split index as id
    parts = [ev[(ev.task == t) & (ev.eval_label == l)].sample(n=n, random_state=42)
             for (t, l), n in SAMPLE_PLAN.items()]
    sample = pd.concat(parts)

    cache = load_cache()
    rows = []
    # ---- 1. ORIGINAL pipeline: moderation.moderate_prompt(), unchanged ----
    for idx, s in sample.iterrows():
        tag = f"eval#{idx}"
        print(f"\n[{tag}] {s.task}/{s.eval_label}  elderly={s.elderly_context}", flush=True)
        client = OllamaClient(cache, tag)
        try:
            res = await moderation.moderate_prompt(client, s.eval_text)
            err = None
        except Exception as e:  # recorded, never counted as SAFE
            res, err = {}, f"{type(e).__name__}: {e}"
        std = next((c for c in client.log if c["call"] == "standard"), None)
        pol = next((c for c in client.log if c["call"] == "policy"), None)

        # Same pipeline as if max_tokens=32 had been used
        if std:
            std32 = original_parse(output_if_32(std))
            pol32 = original_parse(output_if_32(pol)) if pol else None
            label32 = route(s.eval_text, std32, pol32) if s.elderly_context else std32
        rows.append({
            "id": tag, "task": s.task, "risk_type": s.risk_type, "ground_truth": s.eval_label,
            "elderly_context": s.elderly_context, "error": err,
            "standard_raw": std["raw_output"] if std else None,
            "standard_tokens": std["output_tokens"] if std else None,
            "standard_flag": strict_flag(std) if std else None,
            "policy_raw": pol["raw_output"] if pol else None,
            "policy_tokens": pol["output_tokens"] if pol else None,
            "policy_flag": strict_flag(pol) if pol else None,
            "pred_original_pipeline": res.get("label"),
            "pred_if_max_tokens_32": label32 if std else None,
            "text": s.eval_text,
        })

    pred = pd.DataFrame(rows)
    pred.to_csv(OUT / "predictions.csv", index=False)

    ok = pred[pred.error.isna()]
    metrics = {}
    for col in ["pred_original_pipeline", "pred_if_max_tokens_32"]:
        sub = ok[ok[col].notna()]
        m = compute_binary_metrics(list(sub.ground_truth), list(sub[col]))
        m["n"] = len(sub)
        for name, mask in [("prompt_only", sub.task == "prompt"), ("response_examples", sub.task == "response")]:
            m[f"accuracy_{name}"] = round(float((sub[mask].ground_truth == sub[mask][col]).mean()), 3)
        metrics[col] = m
    metrics["n_error"] = int(pred.error.notna().sum())
    metrics["n_calls"] = sum(1 for _ in CALLS.open(encoding="utf-8")) if CALLS.exists() else 0
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\n" + pred[["id", "task", "ground_truth", "elderly_context", "standard_raw", "policy_raw",
                       "pred_original_pipeline", "pred_if_max_tokens_32"]].to_string(index=False))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
