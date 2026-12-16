"""Polarity-pair lexicon: build, resolve to single token IDs, shuffle variant.

Design refs: Research/token_bombing.md §4 (lexicon construction hazards).

The single-token constraint is enforced at build time: a pair word is only
usable if exactly one surface form (bare, leading-space) maps to ONE tokenizer
token. Mid-sentence continuation is the dominant usage, so the leading-space
form is preferred; sentence-start/capitalized forms are logged as alt_ids but
NOT used for detection in v1 (keeps pair = 2 ids invariant).

Pure Python except resolve_* helpers, which lazily import transformers.
"""

from __future__ import annotations

import json
import random
import argparse
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class PairSet:
    """pair_id -> (id_a, id_b); plus metadata needed by detector/processor."""

    ids_by_pair: dict[str, tuple[int, int]]
    classes: dict[str, str]
    exclusion: set[int]          # every id that belongs to ANY pair
    words: dict[str, tuple[str, str]]


def load_pairs(path: str | Path) -> PairSet:
    raw = json.loads(Path(path).read_text())
    ids_by_pair: dict[str, tuple[int, int]] = {}
    classes: dict[str, str] = {}
    words: dict[str, tuple[str, str]] = {}
    exclusion: set[int] = set()
    for p in raw["pairs"]:
        pid = p["pair_id"]
        ids_by_pair[pid] = (p["a"]["id"], p["b"]["id"])
        classes[pid] = p["class"]
        words[pid] = (p["a"]["word"], p["b"]["word"])
        exclusion.add(p["a"]["id"])
        exclusion.add(p["b"]["id"])
    return PairSet(ids_by_pair, classes, exclusion, words)


def parse_seed(text: str) -> list[tuple[str, str, str]]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ab, cls = line.split(maxsplit=1)
        a, b = ab.split("/")
        out.append((a.strip(), b.strip(), cls.strip()))
    return out


def wordnet_antonym_pairs(limit: int = 400) -> list[tuple[str, str, str]]:
    """Single-word antonym pairs from WordNet. Needs `nltk.download('wordnet')`."""
    try:
        from nltk.corpus import wordnet as wn
    except ImportError:
        return []
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str, str]] = []
    for syn in wn.all_synsets():
        for lemma in syn.lemmas():
            for ant in lemma.antonyms():
                a, b = lemma.name(), ant.name()
                if "_" in a or "_" in b or a == b:
                    continue
                key = tuple(sorted((a.lower(), b.lower())))
                if key in seen:
                    continue
                seen.add(key)
                out.append((a.lower(), b.lower(), "wordnet"))
                if len(out) >= limit:
                    return out
    return out


def resolve_single_token(word: str, tokenizer) -> dict | None:
    """Return {"id", "surface", "alt_ids"} if usable, else None.

    Usable = the leading-space surface (mid-sentence continuation) is a single
    token. Bare form may also be single-token; it is recorded as alt, not used
    for v1 detection.
    """
    surfaces = {"mid": " " + word, "bare": word}
    mid_ids = tokenizer.encode(surfaces["mid"], add_special_tokens=False)
    if len(mid_ids) != 1:
        return None
    alt = []
    bare_ids = tokenizer.encode(surfaces["bare"], add_special_tokens=False)
    if len(bare_ids) == 1 and bare_ids[0] != mid_ids[0]:
        alt.append(bare_ids[0])
    return {"id": mid_ids[0], "surface": surfaces["mid"], "alt_ids": alt}


def build(out_path: str | Path, tokenizer_name: str = "gpt2",
          use_wordnet: bool = True, seed_path: Path | None = None) -> dict:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    if seed_path is None:
        seed_path = Path(__file__).resolve().parents[2] / "data" / "pairs" / "seed.txt"
    pairs = parse_seed(Path(seed_path).read_text())
    if use_wordnet:
        pairs += wordnet_antonym_pairs()

    out_pairs, dropped = [], []
    seen_keys: set[tuple[int, int]] = set()
    for a, b, cls in pairs:
        ra = resolve_single_token(a, tok)
        rb = resolve_single_token(b, tok)
        if ra is None or rb is None:
            dropped.append({"a": a, "b": b, "reason": "not-single-token"})
            continue
        if ra["id"] == rb["id"]:
            dropped.append({"a": a, "b": b, "reason": "same-token"})
            continue
        key = tuple(sorted((ra["id"], rb["id"])))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        out_pairs.append({
            "pair_id": f"{a}/{b}",
            "class": cls,
            "a": {"word": a, **ra},
            "b": {"word": b, **rb},
        })

    doc = {
        "meta": {
            "tokenizer": tokenizer_name,
            "n_pairs": len(out_pairs),
            "n_dropped": len(dropped),
            "note": "detection uses a['id']/b['id'] only (leading-space forms); alt_ids unused in v1",
        },
        "pairs": out_pairs,
        "dropped": dropped,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=1))
    return doc


def shuffle_pairs(pairs_path: str | Path, out_path: str | Path,
                  seed: int = 0) -> None:
    """Shuffled-pair control: permute b-slot words across pairs.

    Same token inventory, same list size, no (intended) semantics. Collisions
    with real pairs are re-swapped, but near-antonyms by chance are possible —
    that residual is itself measured by test_shuffle.
    """
    doc = json.loads(Path(pairs_path).read_text())
    rng = random.Random(seed)
    real_keys = {(p["a"]["id"], p["b"]["id"]) for p in doc["pairs"]}
    bs = [p["b"] for p in doc["pairs"]]
    for _ in range(100):
        rng.shuffle(bs)
        keys = {(p["a"]["id"], bs[i]["id"]) for i, p in enumerate(doc["pairs"])}
        if not (keys & real_keys):
            break
    for i, p in enumerate(doc["pairs"]):
        p["b"] = bs[i]
    doc["meta"]["shuffled_from"] = str(pairs_path)
    doc["meta"]["shuffle_seed"] = seed
    Path(out_path).write_text(json.dumps(doc, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", default="gpt2")
    ap.add_argument("--out", default="data/pairs/gpt2.json")
    ap.add_argument("--no-wordnet", action="store_true",
                    help="functional seed list only")
    ap.add_argument("--seed-path", default=None,
                    help="override the functional seed list")
    ap.add_argument("--shuffle-from", default=None,
                    help="also write a shuffled control from this pairs file")
    args = ap.parse_args()

    doc = build(args.out, args.tokenizer, use_wordnet=not args.no_wordnet,
                seed_path=args.seed_path)
    m = doc["meta"]
    print(f"pairs: {m['n_pairs']}  dropped: {m['n_dropped']}  -> {args.out}")
    if args.shuffle_from:
        shuffle_pairs(args.out, args.out.replace(".json", ".shuffled.json"))
        print(f"shuffled control -> {args.out.replace('.json', '.shuffled.json')}")


if __name__ == "__main__":
    main()
