"""Sampling loop with single-u counterfactual logging. Torch lives here only.

Design refs: Research/token_bombing.md §2 (greedy/sampling), §3 (arms),
§5 (measurements), §10 (single-u trick, temperature order).

Temperature order is fixed by design: trigger detection and intervention
operate on the POST-temperature distribution (coin-flip density is a claim
about the sampling distribution). logit_mask mode then re-derives the
distribution from masked raw logits at the same temperature.

The single-u counterfactual: draw ONE uniform per step, invert both the
reference and intervened CDFs. live = (tok_ref != tok_int) is then an exact
per-step counterfactual, not an across-run average.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from . import pairs as tb_pairs
from .processor import (apply, argmax, detect_triggers, inverse_cdf, js_div,
                        kl_div, softmax)

HEDGES = {"possibly", "perhaps", "maybe", "arguably", "unclear", "debatable",
          "sometimes", "often", "apparently", "seems", "uncertain"}


def generate(model, tokenizer, prompt: str, *, pairs_path: str | Path,
             arm: str = "none", mode: str = "prob_renorm", temperature: float = 1.0,
             top_k: int = 20, max_new_tokens: int = 64, seed: int = 0,
             greedy: bool = False) -> tuple[str, list[dict]]:
    import torch  # local import: pure-python tests stay torch-free

    ps = tb_pairs.load_pairs(pairs_path)
    model.eval()
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    rng = random.Random(seed)
    logs: list[dict] = []
    eos = tokenizer.eos_token_id

    for pos in range(max_new_tokens):
        with torch.no_grad():
            logits = model(input_ids).logits[0, -1, :]
        raw = logits.tolist()
        probs = softmax(raw, 1.0) if greedy else softmax(raw, temperature)

        triggers = detect_triggers(probs, top_k, ps.ids_by_pair, ps.classes)
        new_probs, info = apply(probs, raw, triggers, arm, mode, temperature,
                                ps.exclusion, rng)

        u = rng.random()
        if greedy:
            tok_ref, tok_int = argmax(probs), argmax(new_probs)
        else:
            tok_ref, tok_int = inverse_cdf(probs, u), inverse_cdf(new_probs, u)

        logs.append({
            "pos": pos,
            "arm": arm, "mode": mode, "temp": temperature, "greedy": greedy,
            "top_k_ids": sorted(range(len(probs)),
                                key=lambda i: -probs[i])[:top_k],
            "n_triggers": info["n_triggers"],
            "triggers": [t.pair_id for t in triggers],
            "trigger_detail": [{"pair_id": t.pair_id, "class": t.pair_class,
                                "p_winner": t.p_winner, "p_loser": t.p_loser,
                                "delta": t.p_winner - t.p_loser}
                               for t in triggers],
            "masked": info["masked"],
            "bomb_log": info["bomb_log"],
            "deleted_mass": info["deleted_mass"],
            "kl_int_ref": kl_div(new_probs, probs),
            "js": js_div(new_probs, probs),
            "u": u,
            "tok_ref": tok_ref,
            "tok_int": tok_int,
            "live": tok_ref != tok_int,
            "tok_str": tokenizer.decode([tok_int]),
        })

        input_ids = torch.cat([input_ids,
                               torch.tensor([[tok_int]], dtype=input_ids.dtype)],
                              dim=1)
        if tok_int == eos:
            break

    text = tokenizer.decode(input_ids[0, len(tokenizer(prompt,
                       return_tensors="pt").input_ids[0]):, :])
    return text, logs


def hedge_rate(text: str) -> float:
    """Fraction of generated words that are hedges (v1 string scan)."""
    words = [w.strip(".,;:!?\"'").lower() for w in text.split()]
    if not words:
        return 0.0
    return sum(w in HEDGES for w in words) / len(words)


def write_run(out_path: str | Path, meta: dict, logs: list[dict],
              text: str) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.write(json.dumps({"type": "meta", **meta}) + "\n")
        for step in logs:
            f.write(json.dumps({"type": "step", **step}) + "\n")
        f.write(json.dumps({"type": "text", "text": text,
                            "hedge_rate": hedge_rate(text)}) + "\n")
