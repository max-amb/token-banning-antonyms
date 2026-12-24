"""Whack-a-mole decay: lexicon mass as a function of generation position.

Two questions from the design notes (Research/token_bombing.md §5):
  1. Does the both-sides mass decay over a free generation (shallow) or persist
     (the model keeps returning to polarity words)?  -> arm A, metric "before".
  2. Under repeated bombing (arm C), does the trajectory regenerate pair mass at
     later positions (relocation / whack-a-mole) or does suppression thin it?
     -> arm C, metrics "before" (mass on C's own trajectory pre-mask) and
        "removed" (dose actually delivered at that position).

Usage: python3 analysis/whackamole.py
Writes analysis/out/whackamole.csv and prints bucket means.
"""
import gzip, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
os.makedirs(OUT, exist_ok=True)

# cap-96 runs give enough positions to see a profile; focused (cap 20) included
# separately for completeness.
RUNS = [
    ("v1-long-gpt2", "report/archives/v1-long-gpt2.trace.jsonl.gz", 8),
    ("v1-long-qwen", "report/archives/v1-long-qwen.trace.jsonl.gz", 8),
    ("v2-sol", "report/archives/v2-sol.trace.jsonl.gz", 8),
    ("focused-facts", "report/fact-artifacts/heldout/trace.jsonl.gz", 5),
]

rows = []
for run, rel, bucket in RUNS:
    path = os.path.join(ROOT, rel)
    acc = {}  # (arm, metric, bucket) -> [sum, n]
    with gzip.open(path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            arm = r.get("arm")
            if arm not in ("A", "C"):
                continue
            for st in r.get("trace", []):
                wm = st.get("word_masses") or []
                before = sum(w.get("before", 0.0) for w in wm)
                removed = sum(item.get("mass", 0.0) for item in (st.get("removed") or []))
                b = min(st.get("position", 0) // bucket, 15)
                for metric, val in (("before", before), ("removed", removed)):
                    if arm == "A" and metric == "removed":
                        continue
                    key = (arm, metric, b)
                    e = acc.setdefault(key, [0.0, 0])
                    e[0] += val
                    e[1] += 1
    print(f"\n== {run} (bucket={bucket} steps) ==")
    print(f"{'pos':>8s} | {'A before%':>9s} | {'C before%':>9s} | {'C removed%':>10s}")
    keys = sorted({k[2] for k in acc})
    for b in keys:
        a_b = acc.get(("A", "before", b), [0, 0])
        c_b = acc.get(("C", "before", b), [0, 0])
        c_r = acc.get(("C", "removed", b), [0, 0])
        a_bp = 100 * a_b[0] / a_b[1] if a_b[1] else float("nan")
        c_bp = 100 * c_b[0] / c_b[1] if c_b[1] else float("nan")
        c_rp = 100 * c_r[0] / c_r[1] if c_r[1] else float("nan")
        print(f"{b*bucket:>3d}-{min((b+1)*bucket-1, 95):>3d} | {a_bp:9.4f} | {c_bp:9.4f} | {c_rp:10.4f}")
        for arm, metric, val, n in (("A", "before", a_bp, a_b[1]), ("C", "before", c_bp, c_b[1]), ("C", "removed", c_rp, c_r[1])):
            rows.append({"run": run, "arm": arm, "metric": metric,
                         "pos_lo": b * bucket, "pos_hi": min((b + 1) * bucket - 1, 95),
                         "mean_mass_pct": val, "n_steps": n})

with open(os.path.join(OUT, "whackamole.csv"), "w") as fh:
    cols = ["run", "arm", "metric", "pos_lo", "pos_hi", "mean_mass_pct", "n_steps"]
    fh.write(",".join(cols) + "\n")
    for row in rows:
        fh.write(",".join(str(row[c]) for c in cols) + "\n")
print("\nwrote analysis/out/whackamole.csv")
