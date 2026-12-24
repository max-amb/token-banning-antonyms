"""Coin-flip density: how ambivalent is the model between pair sides at each step?

Population: arm A traces only (the unmasked free-generation trajectory), because
A records per-step per-pair side masses (word_masses[].before) without any
intervention, and its trajectory is never distorted by masking. For every step
and every lexicon pair where BOTH sides have nonzero mass ("trigger"), we record
the winner/loser masses and the loser/winner ratio.

A trigger here uses the same criterion as the harness (both sides nonzero in the
full post-temperature softmax); the informative quantity is the ratio and the
absolute winner mass, not the presence rate (which is ~1 by construction).

Usage: python3 analysis/coinflip.py
Writes analysis/out/coinflip.csv and prints a summary table.
"""
import gzip, json, math, os, statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
os.makedirs(OUT, exist_ok=True)

RUNS = [
    ("v1-pilot", "report/archives/v1-pilot.trace.jsonl.gz"),
    ("v1-holdout", "report/archives/v1-holdout.trace.jsonl.gz"),
    ("v1-long-gpt2", "report/archives/v1-long-gpt2.trace.jsonl.gz"),
    ("v1-long-qwen", "report/archives/v1-long-qwen.trace.jsonl.gz"),
    ("v2-sol", "report/archives/v2-sol.trace.jsonl.gz"),
    ("focused-facts", "report/fact-artifacts/heldout/trace.jsonl.gz"),
]


def quantiles(sorted_xs, qs):
    out = {}
    for q in qs:
        i = min(len(sorted_xs) - 1, max(0, int(round(q * (len(sorted_xs) - 1)))))
        out[q] = sorted_xs[i]
    return out


rows = []
for run, rel in RUNS:
    path = os.path.join(ROOT, rel)
    steps = triggers = 0
    ratios, absdiffs, winners = [], [], []
    both_pos_sides = 0
    with gzip.open(path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("arm") != "A":
                continue
            for st in r.get("trace", []):
                wm = st.get("word_masses") or []
                lefts = wm[0::2]
                rights = wm[1::2]
                steps += 1
                if len(lefts) != len(rights):
                    continue
                for L, R in zip(lefts, rights):
                    lb, rb = L.get("before", 0.0), R.get("before", 0.0)
                    if lb > 0.0 and rb > 0.0:
                        both_pos_sides += 1
                        triggers += 1
                        hi, lo = (lb, rb) if lb >= rb else (rb, lb)
                        ratios.append(lo / hi)
                        absdiffs.append(hi - lo)
                        winners.append(hi)
    ratios.sort()
    absdiffs.sort()
    winners.sort()
    q = quantiles(ratios, [0.1, 0.25, 0.5, 0.75, 0.9])
    n = len(ratios)
    row = {
        "run": run,
        "steps": steps,
        "triggers": triggers,
        "triggers_per_step": round(triggers / steps, 4) if steps else 0,
        "ratio_p10": q[0.1], "ratio_p25": q[0.25], "ratio_p50": q[0.5],
        "ratio_p75": q[0.75], "ratio_p90": q[0.9],
        "frac_ratio_ge_0.5": round(sum(1 for x in ratios if x >= 0.5) / n, 4) if n else 0,
        "frac_ratio_ge_0.25": round(sum(1 for x in ratios if x >= 0.25) / n, 4) if n else 0,
        "winner_p50": quantiles(winners, [0.5])[0.5],
        "winner_p90": quantiles(winners, [0.9])[0.9],
        "frac_winner_ge_1pct": round(sum(1 for x in winners if x >= 0.01) / n, 4) if n else 0,
        "frac_winner_ge_0.1pct": round(sum(1 for x in winners if x >= 0.001) / n, 4) if n else 0,
        "absdiff_p50": quantiles(absdiffs, [0.5])[0.5],
    }
    rows.append(row)
    print(f"{run:14s} steps={steps:5d} triggers={triggers:6d} "
          f"ratio med={q[0.5]:.3f} IQR=[{q[0.25]:.3f},{q[0.75]:.3f}] "
          f"r>=0.5: {row['frac_ratio_ge_0.5']*100:5.1f}%  "
          f"r>=0.25: {row['frac_ratio_ge_0.25']*100:5.1f}%  "
          f"winner>=1%: {row['frac_winner_ge_1pct']*100:5.1f}%  "
          f"winner>=0.1%: {row['frac_winner_ge_0.1pct']*100:5.1f}%")

cols = list(rows[0].keys())
with open(os.path.join(OUT, "coinflip.csv"), "w") as fh:
    fh.write(",".join(cols) + "\n")
    for row in rows:
        fh.write(",".join(str(row[c]) for c in cols) + "\n")
print("\nwrote analysis/out/coinflip.csv")
