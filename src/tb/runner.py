"""Run grid + teacher-forced gold runs + CLI.

Design refs: Research/token_bombing.md §5 (gold-mismatch incl. forced-error
ceiling), §10 (phases). Phase 1 = arm none; Phase 2+ = arms B/C.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from .loop import generate, write_run
from .processor import apply, argmax, detect_triggers, inverse_cdf, softmax
from .prompts import FREE_GEN_PROMPTS, VERDICT_GOLDS


@dataclass
class Config:
    arm: str = "none"          # none | bomb_loser | nuke_both | placebo
    mode: str = "prob_renorm"  # prob_renorm | logit_mask
    temperature: float = 1.0
    top_k: int = 20
    seed: int = 0
    greedy: bool = False
    model: str = "gpt2"
    pairs: str = "data/pairs/gpt2.json"
    prompt_idx: int = 0
    max_new_tokens: int = 64


def run_config(cfg: Config, out_dir: str | Path = "runs",
               model=None, tokenizer=None) -> Path:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = tokenizer or AutoTokenizer.from_pretrained(cfg.model)
    mdl = model or AutoModelForCausalLM.from_pretrained(cfg.model)
    prompt = FREE_GEN_PROMPTS[cfg.prompt_idx % len(FREE_GEN_PROMPTS)]
    text, logs = generate(mdl, tok, prompt, pairs_path=cfg.pairs, arm=cfg.arm,
                          mode=cfg.mode, temperature=cfg.temperature,
                          top_k=cfg.top_k, max_new_tokens=cfg.max_new_tokens,
                          seed=cfg.seed, greedy=cfg.greedy)
    run_id = (f"{cfg.arm}-{cfg.mode}-T{cfg.temperature}-s{cfg.seed}"
              f"-p{cfg.prompt_idx}" + ("-greedy" if cfg.greedy else ""))
    out = Path(out_dir) / f"{run_id}.jsonl"
    write_run(out, {**asdict(cfg), "prompt": prompt}, logs, text)
    return out


def teacher_forced_gold(cfg: Config, pairs_path: str | Path | None = None,
                        out_dir: str | Path = "runs", model=None,
                        tokenizer=None) -> dict:
    """Verdict golds: mismatch rate split by forced-error ceiling.

    Gold labels are themselves pair members (' True'/' False' vs the
    true/false pair), so under nuke_both a wrong answer on a gold position is
    FORCED, not an error — report the two separately (design doc §4).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from . import pairs as tb_pairs

    tok = tokenizer or AutoTokenizer.from_pretrained(cfg.model)
    mdl = model or AutoModelForCausalLM.from_pretrained(cfg.model)
    ps = tb_pairs.load_pairs(pairs_path or cfg.pairs)
    rng = random.Random(cfg.seed)
    rows = []
    for claim, label in VERDICT_GOLDS:
        prompt = claim + " True or false? Answer:"
        gold_ids = tok.encode(" True" if label else " False",
                              add_special_tokens=False)
        if len(gold_ids) != 1:
            rows.append({"claim": claim, "skipped": "gold-not-single-token"})
            continue
        gold_id = gold_ids[0]
        input_ids = tok(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            raw = mdl(input_ids).logits[0, -1, :].tolist()
        probs = softmax(raw, 1.0) if cfg.greedy else softmax(raw, cfg.temperature)
        triggers = detect_triggers(probs, cfg.top_k, ps.ids_by_pair, ps.classes)
        new_probs, info = apply(probs, raw, triggers, cfg.arm, cfg.mode,
                                cfg.temperature, ps.exclusion, rng)
        u = rng.random()
        if cfg.greedy:
            tok_ref, tok_int = argmax(probs), argmax(new_probs)
        else:
            tok_ref, tok_int = inverse_cdf(probs, u), inverse_cdf(new_probs, u)
        forced = gold_id in ps.exclusion
        rows.append({
            "claim": claim, "gold_id": gold_id, "forced": forced,
            "trig": info["n_triggers"], "live": tok_ref != tok_int,
            "category": ("correct" if tok_int == gold_id
                         else "forced_error" if forced else "error"),
            "deleted_mass": info["deleted_mass"],
        })
    n = sum(1 for r in rows if "category" in r)
    summary = {
        "arm": cfg.arm, "mode": cfg.mode, "temp": cfg.temperature,
        "greedy": cfg.greedy, "n": n,
        "correct": sum(r["category"] == "correct" for r in rows),
        "forced_error": sum(r["category"] == "forced_error" for r in rows),
        "error": sum(r["category"] == "error" for r in rows),
        "skipped": sum("skipped" in r for r in rows),
    }
    out = Path(out_dir) / (f"gold-{cfg.arm}-{cfg.mode}-T{cfg.temperature}"
                           + ("-greedy" if cfg.greedy else "") + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", default="none", choices=["none", "bomb_loser", "nuke_both", "placebo"])
    ap.add_argument("--mode", default="prob_renorm", choices=["prob_renorm", "logit_mask"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--pairs", default="data/pairs/gpt2.json")
    ap.add_argument("--prompt-idx", type=int, default=0)
    ap.add_argument("--all-prompts", action="store_true")
    ap.add_argument("--gold", action="store_true",
                    help="teacher-forced verdict-gold run instead of free gen")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    idxs = range(len(FREE_GEN_PROMPTS)) if args.all_prompts else [args.prompt_idx]
    if args.gold:
        s = teacher_forced_gold(
            Config(arm=args.arm, mode=args.mode, temperature=args.temperature,
                   top_k=args.top_k, seed=args.seed, greedy=args.greedy,
                   model=args.model, pairs=args.pairs), out_dir=args.out)
        print(json.dumps(s))
        return
    for i in idxs:
        out = run_config(Config(arm=args.arm, mode=args.mode,
                                temperature=args.temperature, top_k=args.top_k,
                                seed=args.seed, greedy=args.greedy,
                                model=args.model, pairs=args.pairs,
                                prompt_idx=i), out_dir=args.out)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
