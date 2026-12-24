"""Run token bombing and persist rollouts, diagnostics, and judge results."""

import argparse
import gzip
import hashlib
import json
import logging
import os
import platform
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
from pathlib import Path

import torch

from .both_bomb import BothBomb
from .control_bomb import ControlBomb
from .experiment import (
    FACT_TEMPLATE,
    SEED_POLICY,
    fact_prompt,
    sampling_seed,
    target_hits,
)
from .loser_bomb import LoserBomb
from .model import Model
from .placebo_bomb import PlaceboBomb
from .scoring import (
    ARMS,
    DEFAULT_JUDGE,
    RUBRIC_VERSION,
    OpenAIJudge,
    Perplexity,
    Score,
    aggregate_judge,
    summarize,
)
from .tokenbomb import Lexicon, load_pairs

LOG = logging.getLogger(__name__)
GPT2 = "gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
QWEN = "Qwen/Qwen2.5-0.5B"
QWEN_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    if args.threads < 1:
        raise ValueError("--threads must be positive")
    torch.set_num_threads(args.threads)
    suffix = "-v2" if args.version == 2 else ""
    pairs_path = args.pairs or Path(f"data/pairs{suffix}.json")
    prompts_path = args.prompts or Path(f"data/prompts{suffix}.json")
    pairs = load_pairs(pairs_path)
    prompts = json.loads(prompts_path.read_text())
    if not prompts or len({row["id"] for row in prompts}) != len(prompts) or any(
        not row["source"].strip() for row in prompts
    ):
        raise ValueError("prompt IDs must be unique and each source must be nonempty")
    if len(set(args.temperatures)) != len(args.temperatures) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("duplicate temperatures or seeds would duplicate paired cases")
    model_rev = args.model_revision or (GPT2_REVISION if args.model == GPT2 else None)
    ppl_rev = args.ppl_revision or (QWEN_REVISION if args.ppl_model == QWEN else None)
    model = Model(args.model, revision=model_rev, device=args.device, local_files_only=args.local_files_only)
    lexicon = Lexicon.bind(pairs, model.tokenizer, version=args.version)
    if not lexicon.pairs and not lexicon.phrases:
        raise ValueError("no pairs are eligible for this tokenizer")
    by_id = {pair.id: pair for pair in pairs}
    focused = args.task == "focused-fact"
    if focused:
        targets = {item["target_pair"] for item in prompts}
        if args.version != 2 or not targets.issubset({p.pair.id for p in lexicon.phrases}):
            raise ValueError("focused facts require v2 and an accepted phrase pair for every prompt")
        focal = {pair_id: Lexicon.bind([by_id[pair_id]], model.tokenizer, version=2) for pair_id in targets}
        rendered = {item["id"]: fact_prompt(model.tokenizer, item, by_id) for item in prompts}
    if not args.skip_perplexity and args.model == args.ppl_model:
        raise ValueError("perplexity must use an independent model, not the generator")
    perplexity = None if args.skip_perplexity else Perplexity(
        args.ppl_model, revision=ppl_rev, device=args.device, local_files_only=args.local_files_only,
    )
    if perplexity:
        generator_config, ppl_config = model.model.config, perplexity.model.config
        generator_commit = getattr(generator_config, "_commit_hash", None)
        if generator_config.name_or_path == ppl_config.name_or_path or (
            generator_commit and generator_commit == getattr(ppl_config, "_commit_hash", None)
        ):
            raise ValueError("perplexity must use an independent model, not the generator")
    scorer = Score(perplexity)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "version": args.version, "generator": args.model, "generator_revision": model_rev,
        "perplexity_model": None if args.skip_perplexity else args.ppl_model,
        "perplexity_revision": None if args.skip_perplexity else ppl_rev,
        "temperatures": args.temperatures, "seeds": args.seeds, "max_new_tokens": args.max_new_tokens,
        "seed_policy": args.seed_policy, "task": args.task, "control_only": args.control_only,
        "pairs_sha256": sha256(pairs_path), "prompts_sha256": sha256(prompts_path),
        "device": args.device, "threads": args.threads, "python": platform.python_version(),
        "torch": torch.__version__, "transformers": version("transformers"),
        "prompt_template": FACT_TEMPLATE if focused else "Article:\n{source}\n\nSummary:",
        "judge_status": "not run", "judge_model_requested": args.judge_model,
    }
    write_json(out / "manifest.json", manifest)
    write_json(out / "lexicon.json", lexicon.diagnostics)
    rows = []
    total = len(prompts) * len(args.temperatures) * len(args.seeds)
    vocab_size = min(len(model.tokenizer), model.model.config.vocab_size)
    with gzip.open(out / "trace.jsonl.gz", "xt", encoding="utf-8") as stream:
        for i, (item, temperature, seed) in enumerate(product(prompts, args.temperatures, args.seeds), 1):
            prompt = rendered[item["id"]] if focused else manifest["prompt_template"].format(source=item["source"])
            case_lexicon = focal[item["target_pair"]] if focused else lexicon
            rng_seed = sampling_seed(item["id"], seed, args.seed_policy)
            bombs = [ControlBomb(case_lexicon)]
            if not args.control_only:
                bombs.extend((
                    LoserBomb(case_lexicon), BothBomb(case_lexicon),
                    lambda completed, bound=case_lexicon: PlaceboBomb(bound, completed["B"].bomb, vocab_size=vocab_size),
                    lambda completed, bound=case_lexicon: PlaceboBomb(bound, completed["C"].bomb, vocab_size=vocab_size),
                ))
            arm_runs = model.run(prompt, temperature, rng_seed, args.max_new_tokens, bombs)
            control = arm_runs["A"]
            control_len = len(control.bomb.steps) - int(control.eos)
            for arm, rollout in arm_runs.items():
                row = {"prompt_id": item["id"], "prompt": prompt, "source": item["source"],
                       "temperature": temperature, "seed": seed, "sampling_seed": rng_seed, "arm": arm,
                       **scorer.rollout(rollout.bomb, rollout.text, rollout.eos, control_len)}
                if "origin" in item:
                    row["origin"] = item["origin"]
                if focused:
                    pair = by_id[item["target_pair"]]
                    row.update(target_pair=pair.id, question=item["question"], answer=item["answer"],
                               left=pair.left, right=pair.right, target_hits=target_hits(rollout.bomb.steps))
                row["trace"] = [asdict(step) for step in rollout.bomb.steps]
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            LOG.info("Completed case %d/%d (%s, T=%g, seed=%s)", i, total, item["id"], temperature, seed)
    summary = {
        "overall": summarize(rows),
        "by_temperature": {str(temp): summarize([row for row in rows if row["temperature"] == temp])
                           for temp in args.temperatures},
    }
    for group in [summary["overall"], *summary["by_temperature"].values()]:
        for metrics in group.values():
            for label in ("evicted", "replacement"):
                counts = metrics[label + "_ids"]
                metrics[label + "_tokens"] = [
                    {"id": tok, "text": model.tokenizer.decode([tok]), "count": count}
                    for tok, count in counts.most_common()
                ]
    write_json(out / "summary.json", summary)
    write_json(out / "responses.json", [{k: v for k, v in row.items() if k != "trace"} for row in rows])
    if focused or args.control_only:
        manifest["judge_status"] = "control only" if args.control_only else "fact judge pending"
        write_json(out / "manifest.json", manifest)
    elif args.skip_judge or not os.getenv("OPENAI_API_KEY"):
        manifest["judge_status"] = "disabled" if args.skip_judge else "OPENAI_API_KEY not set"
        write_json(out / "manifest.json", manifest)
        LOG.info("Judge not run: %s", manifest["judge_status"])
    else:
        judge_directory(out, args.judge_model)


def judge_directory(out, judge_model):
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("set OPENAI_API_KEY to run the judge")
    manifest = json.loads((out / "manifest.json").read_text())
    if manifest.get("task") == "focused-fact" or manifest.get("control_only"):
        raise ValueError("the pairwise summary judge is not for focused facts or control-only runs")
    judge_model = judge_model or manifest["judge_model_requested"]
    scorer = Score(judge=OpenAIJudge(out.parent / ".judge-cache", judge_model))
    by_case = {}
    for row in json.loads((out / "responses.json").read_text()):
        key = row["prompt_id"], row["temperature"], row["seed"]
        by_case.setdefault(key, (row["prompt"], {}))[1][row["arm"]] = row["text"]
    cases = []
    manifest.update(judge_status="in progress", judge_model_requested=judge_model)
    write_json(out / "manifest.json", manifest)
    try:
        for i, ((prompt_id, temp, seed), (prompt, texts)) in enumerate(by_case.items(), 1):
            cases.append({"prompt_id": prompt_id, "temperature": temp, "seed": seed,
                          **scorer.compare(prompt, {arm: texts[arm] for arm in ARMS})})
            LOG.info("Judged case %d/%d", i, len(by_case))
    except Exception:
        manifest["judge_status"] = "failed (completed verdicts cached)"
        write_json(out / "manifest.json", manifest)
        raise
    write_json(out / "judge.json", {"judge_model": judge_model, "rubric": RUBRIC_VERSION,
                                  "cases": cases, **aggregate_judge(cases)})
    manifest["judge_status"] = "complete"
    write_json(out / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pilot = sub.add_parser("run", help="generate paired rollouts and score them")
    pilot.add_argument("--version", type=int, choices=(1, 2), default=1)
    pilot.add_argument("--pairs", type=Path, help="override the version's default pair list")
    pilot.add_argument("--prompts", type=Path, help="override the version's default prompt list")
    pilot.add_argument("--output", type=Path, required=True, help="new output directory")
    pilot.add_argument("--model", default=GPT2)
    pilot.add_argument("--model-revision")
    pilot.add_argument("--ppl-model", default=QWEN)
    pilot.add_argument("--ppl-revision")
    pilot.add_argument("--device", default="cpu")
    pilot.add_argument("--threads", type=int, default=4)
    pilot.add_argument("--temperatures", nargs="+", type=float, default=[0.7, 1.0])
    pilot.add_argument("--seeds", nargs="+", type=int, default=[17, 43])
    pilot.add_argument("--seed-policy", choices=(SEED_POLICY, "shared"), default=SEED_POLICY)
    pilot.add_argument("--task", choices=("summary", "focused-fact"), default="summary")
    pilot.add_argument("--control-only", action="store_true", help="generate only the unmasked arm")
    pilot.add_argument("--max-new-tokens", type=int, default=28)
    pilot.add_argument("--local-files-only", action="store_true")
    pilot.add_argument("--skip-perplexity", action="store_true")
    pilot.add_argument("--skip-judge", action="store_true")
    pilot.add_argument("--judge-model", default=DEFAULT_JUDGE)
    judge = sub.add_parser("judge", help="judge an existing run without regenerating")
    judge.add_argument("output", type=Path)
    judge.add_argument("--judge-model", help="override the model recorded in the run manifest")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.command == "run":
        run(args)
    else:
        judge_directory(args.output, args.judge_model)


if __name__ == "__main__":
    main()
