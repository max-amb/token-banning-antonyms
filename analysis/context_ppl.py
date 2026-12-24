"""Context-conditioned perplexity rescoring of the 360 focused answers.

Question (results.md §6): the report's PPL was scored response-only — a BOS
token followed by the bare response (src/token_bombing/scoring.py,
Perplexity.score). Under that protocol arm C scored LOWER perplexity (533.18)
than arm A (643.63) while supporting 15.3 points fewer facts. Hypothesis: the
drop is an artifact — without the article, specific (correct) phrasing reads as
surprising and generic reroute text as predictable. If conditioning on the
article+question makes the gold phrasing predictable, the A-vs-C gap should
shrink or reverse.

Conditions, same scorer (SmolLM2-135M) and same mechanics as the report
(BOS prepended; NLL summed over exactly the len(text) tail positions; PPL =
exp(pooled_nll / pooled_tokens)):
  free   : [BOS] + response                                        (report's protocol)
  ctx    : [BOS] + full chat prompt + response                     (menu in view)
  nomenu : [BOS] + prompt with the "Possible answers" block removed + response

Usage: .venv/bin/python analysis/context_ppl.py
Writes analysis/out/context_ppl.csv and prints a summary.
"""
import argparse, csv, json, math, os, random

import torch
from torch.nn.functional import cross_entropy
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M"
RESPONSES = os.path.join(ROOT, "report", "fact-artifacts", "heldout", "responses.json")
# Report values (results.md Appendix A / arm-metrics.csv, SmolLM2-135M):
REPORT_PPL = {"A": 643.6337, "B": 609.3703, "C": 533.1801, "DB": 643.6337, "DC": 645.0327}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--scorer", default=DEFAULT_MODEL,
                    help="any HF causal-LM id with a cached snapshot (e.g. gpt2-medium)")
args = parser.parse_args()
MODEL = args.scorer
show_report = MODEL == DEFAULT_MODEL

tok = AutoTokenizer.from_pretrained(MODEL)
bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
model.eval()


@torch.inference_mode()
def tail_nll(ids, tail_len):
    """NLL summed over the last `tail_len` tokens of `ids`, each given its prefix."""
    x = torch.tensor([ids])
    logits = model(x).logits[0, -(tail_len + 1):-1].float()
    tgt = torch.tensor(ids[-tail_len:])
    return cross_entropy(logits, tgt, reduction="sum").item()


def bootstrap_ci(pairs, n=10000, seed=7):
    """pairs: list of (article_id, value); resamples whole articles."""
    by_article = {}
    for aid, v in pairs:
        by_article.setdefault(aid, []).append(v)
    arts = list(by_article)
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        sample = []
        for _ in range(len(arts)):
            sample.extend(by_article[arts[rng.randrange(len(arts))]])
        means.append(sum(sample) / len(sample))
    means.sort()
    return means[int(0.025 * n)], sum(means) / n, means[int(0.975 * n)]


with open(RESPONSES) as fh:
    responses = json.load(fh)

cache = {}
recs = []  # aligned with responses by index (idx)
for idx, r in enumerate(responses):
    text_ids = tok.encode(r["text"], add_special_tokens=False)
    if not text_ids:
        continue
    menu = f"Possible answers:\n{r['left']}\n{r['right']}"
    prompt_nomenu = r["prompt"].replace(menu, "")
    prompt_ids = tok.encode(r["prompt"], add_special_tokens=False)
    nomenu_ids = tok.encode(prompt_nomenu, add_special_tokens=False)
    key = (r["prompt"], r["text"])
    if key not in cache:
        free_nll = tail_nll([bos, *text_ids], len(text_ids))
        ctx_nll = tail_nll([bos, *prompt_ids, *text_ids], len(text_ids))
        nomenu_nll = tail_nll([bos, *nomenu_ids, *text_ids], len(text_ids))
        cache[key] = (free_nll, ctx_nll, nomenu_nll, len(text_ids))
    free_nll, ctx_nll, nomenu_nll, n = cache[key]
    recs.append({"idx": idx, "prompt_id": r["prompt_id"], "arm": r["arm"],
                 "free": free_nll / n, "ctx": ctx_nll / n, "nomenu": nomenu_nll / n, "n": n})

by_idx = {r["idx"]: r for r in recs}
case_of = {}
for idx, r in enumerate(responses):
    if any(rec["idx"] == idx for rec in recs):
        case_of.setdefault((r["prompt_id"], r["temperature"], r["seed"]), {})[r["arm"]] = idx

arms = sorted({r["arm"] for r in recs})
rows = []
tag = "" if show_report else "-" + MODEL.split("/")[-1]
print(f"scorer: {MODEL}")
print(f"{'arm':>4s} | {'free PPL':>9s} | {'report':>9s} | {'ctx PPL':>10s} | {'nomenu PPL':>10s} | {'mean tokens':>11s}")
for arm in arms:
    sub = [r for r in recs if r["arm"] == arm]
    free_ppl = math.exp(sum(r["free"] * r["n"] for r in sub) / sum(r["n"] for r in sub))
    ctx_ppl = math.exp(sum(r["ctx"] * r["n"] for r in sub) / sum(r["n"] for r in sub))
    nomenu_ppl = math.exp(sum(r["nomenu"] * r["n"] for r in sub) / sum(r["n"] for r in sub))
    rep = REPORT_PPL.get(arm) if show_report else None
    rows.append({"arm": arm, "free_ppl": round(free_ppl, 2), "report_ppl": rep,
                 "ctx_ppl": round(ctx_ppl, 2), "nomenu_ppl": round(nomenu_ppl, 2),
                 "mean_tokens": round(sum(r["n"] for r in sub) / len(sub), 3), "n": len(sub)})
    print(f"{arm:>4s} | {free_ppl:9.2f} | {rep if rep is not None else float('nan'):9.2f} | "
          f"{ctx_ppl:10.2f} | {nomenu_ppl:10.2f} | {rows[-1]['mean_tokens']:11.2f}")

# paired A-vs-C gaps, both conditions, article-level bootstrap
boot = {}
for cond in ("free", "ctx", "nomenu"):
    vals = []
    for case, idx in case_of.items():
        if not {"A", "C"} <= set(idx):
            continue
        a, c = by_idx[idx["A"]], by_idx[idx["C"]]
        vals.append((case[0], a[cond] - c[cond]))
    lo, mean, hi = bootstrap_ci(vals)
    boot[cond] = {"mean": mean, "lo": lo, "hi": hi}
    print(f"A-C mean per-token NLL gap ({cond}): {mean:+.4f} nats/token "
          f"[95% article-bootstrap {lo:+.4f}, {hi:+.4f}]")
delta_pairs = []
for case, idx in case_of.items():
    if not {"A", "C"} <= set(idx):
        continue
    a, c = by_idx[idx["A"]], by_idx[idx["C"]]
    delta_pairs.append((case[0], (a["free"] - c["free"]) - (a["ctx"] - c["ctx"])))
dlo, dmean, dhi = bootstrap_ci(delta_pairs)
print(f"gap shrink (free minus ctx): {dmean:+.4f} nats/token [{dlo:+.4f}, {dhi:+.4f}]  "
      f"(>0 = conditioning on the article shrinks C's PPL advantage)")
delta_nm = []
for case, idx in case_of.items():
    if not {"A", "C"} <= set(idx):
        continue
    a, c = by_idx[idx["A"]], by_idx[idx["C"]]
    delta_nm.append((case[0], (a["free"] - c["free"]) - (a["nomenu"] - c["nomenu"])))
nlo, nmean, nhi = bootstrap_ci(delta_nm)
print(f"gap shrink (free minus nomenu): {nmean:+.4f} nats/token [{nlo:+.4f}, {nhi:+.4f}]")

with open(os.path.join(OUT, f"context_ppl{tag}.csv"), "w", newline="") as fh:
    cols = ["arm", "free_ppl", "report_ppl", "ctx_ppl", "nomenu_ppl", "mean_tokens", "n"]
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
    w.writerow({})
    for label, b in (("A-C free gap (nats/token)", boot["free"]),
                     ("A-C ctx gap (nats/token)", boot["ctx"]),
                     ("A-C nomenu gap (nats/token)", boot["nomenu"]),
                     ("gap shrink free-minus-ctx", {"mean": dmean, "lo": dlo, "hi": dhi}),
                     ("gap shrink free-minus-nomenu", {"mean": nmean, "lo": nlo, "hi": nhi})):
        w.writerow({"arm": f"{label}: {b['mean']:+.4f}",
                    "free_ppl": f"95% CI [{b['lo']:+.4f}, {b['hi']:+.4f}]"})
print(f"\nwrote analysis/out/context_ppl{tag}.csv")
