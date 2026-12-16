"""Trigger detection + arms + renormalization modes. PURE PYTHON (no torch).

Design refs: Research/token_bombing.md §3 (arms), §4 (renormalization as a
condition), §5 (metrics inputs). loop.py bridges tensors -> lists.

Renormalization modes (the (G)I-DLE operationalization):
  "prob_renorm" — intervene on the post-temperature distribution, then
      renormalize the allowed mass exactly (KL-min solution on the allowed set).
  "logit_mask"  — mask raw logits (-1e30 cap, not -inf: keeps pure-python tests
      finite), then re-apply temperature + softmax. The naive practitioner path;
      temperature amplification after masking can diverge from prob_renorm.

Expect the two modes to differ only in Arm C, where deleted mass is dominant
(prediction pre-registered in design doc §6).
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass

NEG = -1e30  # finite stand-in for -inf; keep tests/JSON logs finite

ARMS = ("none", "bomb_loser", "nuke_both", "placebo")
MODES = ("prob_renorm", "logit_mask")


@dataclass(frozen=True)
class Trigger:
    pair_id: str
    pair_class: str
    winner_id: int
    loser_id: int
    p_winner: float
    p_loser: float


def softmax(raw: list[float], temperature: float = 1.0) -> list[float]:
    if temperature <= 0:
        raise ValueError("temperature must be > 0; use greedy path instead")
    m = max(raw)
    exps = [math.exp((x - m) / temperature) for x in raw]
    z = sum(exps)
    return [e / z for e in exps]


def detect_triggers(probs: list[float], k: int,
                    ids_by_pair: dict[str, tuple[int, int]],
                    classes: dict[str, str]) -> list[Trigger]:
    """Both members of a pair inside the top-k of the *sampling* distribution."""
    top = set(heapq.nlargest(k, range(len(probs)), key=lambda i: probs[i]))
    out = []
    for pid, (ia, ib) in ids_by_pair.items():
        if ia in top and ib in top:
            pa, pb = probs[ia], probs[ib]
            w, l = (ia, ib) if pa >= pb else (ib, ia)
            out.append(Trigger(pid, classes[pid], w, l, max(pa, pb), min(pa, pb)))
    return out


def _masked_ids(triggers: list[Trigger], arm: str, probs: list[float],
                top_ids: list[int], exclusion: set[int], rng: random.Random
                ) -> tuple[list[int], list[dict]]:
    masked: list[int] = []
    info: list[dict] = []
    for t in triggers:
        if arm == "bomb_loser":
            masked.append(t.loser_id)
            info.append({"pair_id": t.pair_id, "action": "bomb_loser",
                         "bomb_id": t.loser_id})
        elif arm == "nuke_both":
            masked += [t.winner_id, t.loser_id]
            info.append({"pair_id": t.pair_id, "action": "nuke_both",
                         "bomb_id": t.winner_id, "bomb2_id": t.loser_id})
        elif arm == "placebo":
            # bomb the non-pair top-k token with prob closest to the loser's
            cands = [i for i in top_ids if i not in exclusion and i != t.winner_id]
            if not cands:
                info.append({"pair_id": t.pair_id, "action": "placebo_skipped"})
                continue
            bomb = min(cands, key=lambda i: abs(probs[i] - t.p_loser))
            masked.append(bomb)
            info.append({"pair_id": t.pair_id, "action": "placebo",
                         "bomb_id": bomb, "proxy_for_loser": t.loser_id})
    return masked, info


def apply(probs: list[float], raw: list[float], triggers: list[Trigger], arm: str,
          mode: str, temperature: float, exclusion: set[int], rng: random.Random,
          top_ids: list[int] | None = None) -> tuple[list[float], dict]:
    """Return (new_probs, info). probs = post-temperature sampling distribution;
    raw = pre-temperature logits (needed for logit_mask mode only)."""
    if arm not in ARMS or mode not in MODES:
        raise ValueError(f"arm={arm} mode={mode}")
    if top_ids is None:
        top_ids = heapq.nlargest(len(probs), range(len(probs)), key=lambda i: probs[i])
    if arm == "none" or not triggers:
        return list(probs), {"n_triggers": len(triggers), "masked": [],
                             "deleted_mass": 0.0, "bomb_log": []}
    masked, bomb_log = _masked_ids(triggers, arm, probs, top_ids, exclusion, rng)
    mset = set(masked)

    if mode == "prob_renorm":
        deleted = sum(probs[i] for i in mset)
        remaining = 1.0 - deleted
        if remaining <= 0:
            raise ValueError("mask deleted the entire distribution")
        new = [0.0 if i in mset else probs[i] / remaining for i in range(len(probs))]
    else:  # logit_mask: mask raw logits, then temperature + softmax again
        capped = [NEG if i in mset else x for i, x in enumerate(raw)]
        new = softmax(capped, temperature)
        deleted = sum(probs[i] for i in mset)

    return new, {"n_triggers": len(triggers), "masked": sorted(mset),
                 "deleted_mass": deleted, "bomb_log": bomb_log}


def inverse_cdf(probs: list[float], u: float) -> int:
    """Sampling by inverse CDF; caller draws ONE u for both reference and
    intervened distributions (single-u counterfactual, design doc §10)."""
    c = 0.0
    for i, p in enumerate(probs):
        c += p
        if c >= u:
            return i
    return len(probs) - 1


def argmax(probs: list[float]) -> int:
    best, bi = -1.0, 0
    for i, p in enumerate(probs):
        if p > best:
            best, bi = p, i
    return bi


def kl_div(p_int: list[float], p_ref: list[float]) -> float:
    """KL(p_int || p_ref). Finite under masking (p_int=0 terms skipped); the
    reverse direction is infinite by construction — see design doc §10."""
    s = 0.0
    for pi, pr in zip(p_int, p_ref):
        if pi > 0.0:
            s += pi * math.log(pi / pr) if pr > 0 else float("inf")
    return s


def js_div(p: list[float], q: list[float]) -> float:
    m = [(a + b) / 2 for a, b in zip(p, q)]
    return 0.5 * kl_div(p, m) + 0.5 * kl_div(q, m)


def _selftest() -> None:
    rng = random.Random(0)
    raw = [rng.gauss(0, 1) for _ in range(200)]
    probs = softmax(raw, 1.0)
    ids_by_pair = {"x/y": (3, 7)}
    classes = {"x/y": "test"}
    for i in (3, 7):
        raw[i] += 4.0
    probs = softmax(raw, 1.0)
    trigs = detect_triggers(probs, 20, ids_by_pair, classes)
    assert len(trigs) == 1 and {trigs[0].winner_id, trigs[0].loser_id} == {3, 7}
    for mode in MODES:
        new, info = apply(probs, raw, trigs, "bomb_loser", mode, 1.0, set(), rng)
        assert abs(sum(new) - 1.0) < 1e-9, mode
        assert new[info["masked"][0]] == 0.0
    u = rng.random()
    a = inverse_cdf(probs, u)
    assert 0 <= a < len(probs)
    print("processor selftest OK")


if __name__ == "__main__":
    _selftest()
