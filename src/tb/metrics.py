"""Metrics over JSONL run logs. PURE PYTHON (dicts in, dicts out).

Design refs: Research/token_bombing.md §5.
"""

from __future__ import annotations

import json
from pathlib import Path


def read_run(path: str | Path) -> tuple[dict, list[dict], str]:
    meta: dict = {}
    steps: list[dict] = []
    text = ""
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if row["type"] == "meta":
            meta = row
        elif row["type"] == "step":
            steps.append(row)
        elif row["type"] == "text":
            text = row["text"]
    return meta, steps, text


def trigger_rate_per_1k(steps: list[dict]) -> float:
    """Trigger events (steps with >=1 trigger) per 1000 generated tokens."""
    n = len(steps)
    if n == 0:
        return 0.0
    return 1000.0 * sum(1 for s in steps if s["n_triggers"] > 0) / n


def trigger_rate_by_class(steps: list[dict]) -> dict[str, float]:
    counts: dict[str, int] = {}
    for s in steps:
        for d in s["trigger_detail"]:
            counts[d["class"]] = counts.get(d["class"], 0) + 1
    return counts


def coin_flip_density(steps: list[dict]) -> list[float]:
    """p(winner) - p(loser) at every trigger. Small deltas = genuine ambivalence."""
    return [d["delta"] for s in steps for d in s["trigger_detail"]]


def live_shadow(steps: list[dict]) -> dict[str, float]:
    n = len(steps)
    if n == 0:
        return {"live": 0.0, "shadow": 0.0}
    live = sum(1 for s in steps if s["live"])
    return {"live": live / n, "shadow": (n - live) / n}


def mean_deleted_mass(steps: list[dict]) -> float:
    n = len(steps)
    return sum(s["deleted_mass"] for s in steps) / n if n else 0.0


def mean_kl(steps: list[dict]) -> float:
    n = len(steps)
    return sum(s["kl_int_ref"] for s in steps) / n if n else 0.0


def whack_a_mole_curve(steps: list[dict], bins: int = 8) -> list[float]:
    """Trigger events per position bin — decay under repeated bombing means the
    both-sides mass was shallow; flat/rising means suppression relocates it."""
    if not steps:
        return [0.0] * bins
    n = len(steps)
    out = [0] * bins
    for s in steps:
        if s["n_triggers"] > 0:
            out[min(bins - 1, s["pos"] * bins // n)] += 1
    per = [c / (n / bins) for c in out]  # events per token within bin
    return per


def hedge_rate(text: str, hedge_words: set[str]) -> float:
    words = [w.strip(".,;:!?\"'").lower() for w in text.split()]
    if not words:
        return 0.0
    return sum(w in hedge_words for w in words) / len(words)


def summarize_run(path: str | Path) -> dict:
    meta, steps, text = read_run(path)
    return {
        "path": str(path),
        "meta": {k: meta.get(k) for k in ("arm", "mode", "temp", "greedy")},
        "trigger_rate_per_1k": trigger_rate_per_1k(steps),
        "triggers_by_class": trigger_rate_by_class(steps),
        "live_shadow": live_shadow(steps),
        "mean_deleted_mass": mean_deleted_mass(steps),
        "mean_kl_int_ref": mean_kl(steps),
        "whack_a_mole": whack_a_mole_curve(steps),
    }
