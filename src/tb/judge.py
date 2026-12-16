"""LLM-as-judge quality evaluation via the OpenAI API.

Design refs: Research/token_bombing.md §12/§12a. Bias mitigations implemented
(each citable to the meta-eval literature):

- pairwise forced-choice only — judges are far more reliable pairwise than
  in absolute scoring;
- every pair is presented TWICE with positions swapped; if the two verdicts
  disagree (after label normalization) the pair is logged "inconsistent",
  not silently dropped;
- judge model is configurable and must never be one of the compared models
  (arms are gpt-2/pythia/qwen-scale);
- blinded neutral rubric: fluency / coherence / responsiveness — the judge is
  never told about interventions, arms, or contradictions;
- every call logged with raw response; results cached by content hash so
  reruns never re-spend.

Parsing and consistency logic are pure python (tests run without the API);
network calls are guarded by lazy import + OPENAI_API_KEY.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

from .metrics import read_run

RUBRIC_VERSION = "v1-neutral-quality"

# Default is a cheap strong model placeholder — swap freely with --judge-model.
DEFAULT_JUDGE_MODEL = "gpt-4.1-mini"

JUDGE_SYSTEM = (
    "You are a careful evaluator of generated text. You will compare two "
    "continuations (labeled A and B) written for the same prompt. Judge ONLY:\n"
    "1. Fluency - grammatical, natural English.\n"
    "2. Coherence - internally consistent, no non-sequiturs.\n"
    "3. Responsiveness - continues sensibly from what the prompt set up.\n"
    "Do not reward style, verbosity, or agreement with any particular view.\n"
    "End your reply with a line reading exactly: Answer: A  or  Answer: B  "
    "or  Answer: TIE"
)

_CACHE_VERSION = "1"


def build_user_message(prompt: str, text_a: str, text_b: str) -> str:
    return (f"[PROMPT]\n{prompt}\n\n[TEXT A]\n{text_a}\n\n"
            f"[TEXT B]\n{text_b}")


def parse_verdict(reply: str) -> str | None:
    """Parse the anchored 'Answer: X' line; None if unparseable."""
    m = re.search(r"answer:\s*\**\s*(A|B|TIE)\b", reply, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None


def normalize_swapped(v: str | None) -> str | None:
    """Second call presents the texts with labels swapped; normalize its
    verdict back into (A=text_a, B=text_b) coordinates."""
    return {"A": "B", "B": "A", "TIE": "TIE", None: None}[v]


def consistency(v1: str | None, v2_swapped: str | None) -> str:
    """v1: verdict in normal order; v2_swapped: already normalized."""
    if v1 is None or v2_swapped is None:
        return "parse_error"
    if v1 == "TIE" and v2_swapped == "TIE":
        return "tie"
    if v1 == v2_swapped and v1 in ("A", "B"):
        return v1
    return "inconsistent"


def cache_key(prompt: str, text_a: str, text_b: str, model: str) -> str:
    h = hashlib.sha1()
    for part in (RUBRIC_VERSION, _CACHE_VERSION, model, prompt, text_a, text_b):
        h.update(part.encode("utf-8") + b"\x00")
    return h.hexdigest()


def _chat(client, model: str, user_msg: str, max_retries: int = 5) -> str:
    delay = 2.0
    last = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0,
                messages=[{"role": "system", "content": JUDGE_SYSTEM},
                          {"role": "user", "content": user_msg}],
            )
            return resp.choices[0].message.content or ""
        except Exception as e:  # noqa: BLE001 — rate limits, transient 5xx
            last = e
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"judge call failed after {max_retries} retries: {last}")


def get_client():
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("set OPENAI_API_KEY")
    from openai import OpenAI  # lazy: pure tests stay dependency-free
    return OpenAI()


def judge_pair(client, model: str, prompt: str, text_a: str, text_b: str,
               cache: dict | None = None) -> dict:
    key = cache_key(prompt, text_a, text_b, model)
    if cache is not None and key in cache:
        return {**cache[key], "cached": True}
    r1 = _chat(client, model, build_user_message(prompt, text_a, text_b))
    r2 = _chat(client, model, build_user_message(prompt, text_b, text_a))
    v1 = parse_verdict(r1)                 # labels: A=text_a, B=text_b
    v2_raw = parse_verdict(r2)             # labels: A=text_b, B=text_a
    winner = consistency(v1, normalize_swapped(v2_raw))
    out = {
        "key": key, "judge_model": model, "rubric": RUBRIC_VERSION,
        "winner": winner, "verdicts": [v1, v2_raw],
        "raw": [r1, r2],
    }
    if cache is not None:
        cache[key] = out
    return out


def align_runs(path_a: str | Path, path_b: str | Path) -> list[dict]:
    """Zip full generations from two run files by prompt (same order expected)."""
    meta_a, _, text_a = read_run(path_a)
    meta_b, _, text_b = read_run(path_b)
    if meta_a.get("prompt") != meta_b.get("prompt"):
        raise ValueError(f"prompts differ: {meta_a.get('prompt')!r} vs "
                         f"{meta_b.get('prompt')!r} — align runs first")
    return [{"prompt": meta_a.get("prompt", ""), "text_a": text_a,
             "text_b": text_b}]


def bootstrap_win_ci(winners: list[str], n_boot: int = 1000,
                     seed: int = 0) -> dict:
    """Bootstrap CI for P(A wins) over decisive (non-tie, non-inconsistent)
    pairs. Pure python; resamples prompts."""
    decisive = [w for w in winners if w in ("A", "B")]
    n = len(decisive)
    if n == 0:
        return {"p_a": None, "ci": None, "n_decisive": 0}
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        sample = [decisive[rng.randrange(n)] for _ in range(n)]
        stats.append(sum(1 for w in sample if w == "A") / n)
    stats.sort()
    lo, hi = stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]
    return {"p_a": sum(1 for w in decisive if w == "A") / n,
            "ci": [lo, hi], "n_decisive": n}


def _est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-a", required=True, help="baseline run JSONL (arm A)")
    ap.add_argument("--run-b", required=True, help="treatment run JSONL (arm B)")
    ap.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    ap.add_argument("--n", type=int, default=50, help="max pairs to judge")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry", action="store_true",
                    help="estimate tokens/cost, call nothing")
    args = ap.parse_args()

    pairs = align_runs(args.run_a, args.run_b)[: args.n]
    if not pairs:
        raise SystemExit("no aligned pairs found")

    if args.dry:
        tok = sum(_est_tokens(JUDGE_SYSTEM) +
                  2 * _est_tokens(build_user_message(p["prompt"], p["text_a"],
                                                     p["text_b"]))
                  for p in pairs)
        print(f"{len(pairs)} pairs x2 presentations ≈ {tok} input tokens, "
              f"~{2 * len(pairs)} calls (temperature 0)")
        return

    cache_path = Path("runs/judge/cache.json")
    cache: dict = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())

    client = get_client()
    results = []
    for i, p in enumerate(pairs):
        res = judge_pair(client, args.judge_model, p["prompt"],
                         p["text_a"], p["text_b"], cache=cache)
        results.append({"prompt": p["prompt"],
                        "text_a": p["text_a"], "text_b": p["text_b"], **res})
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache))     # crash-safe-ish: save each
        print(f"[{i + 1}/{len(pairs)}] {res['winner']}")

    winners = [r["winner"] for r in results]
    summary = {
        "judge_model": args.judge_model, "rubric": RUBRIC_VERSION,
        "n": len(results),
        "counts": {w: winners.count(w)
                   for w in ("A", "B", "tie", "inconsistent", "parse_error")},
        "bootstrap": bootstrap_win_ci(winners),
    }
    print(json.dumps(summary, indent=1))
    out = Path(args.out) if args.out else Path(
        f"runs/judge/{Path(args.run_a).stem}-vs-{Path(args.run_b).stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "pairs": results}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
