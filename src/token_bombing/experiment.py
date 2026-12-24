"""Prompt-scoped sampling seeds and the focused factual-answer protocol."""

import hashlib
import json

SEED_POLICY = "per-prompt"
FACT_PREFIX = "The answer is"
FACT_TEMPLATE = (
    "Use only the article to answer the question. Select the correct phrase and finish the sentence "
    "in plain text. Do not add quotation marks, backticks, or a second sentence.\n\n"
    "Article:\n{source}\n\nQuestion: {question}\nPossible answers:\n{left}\n{right}"
)


def sampling_seed(prompt_id: str, replicate: int, policy: str = SEED_POLICY) -> int:
    if policy == "shared":
        return replicate
    if policy != SEED_POLICY:
        raise ValueError(f"unknown seed policy: {policy}")
    payload = json.dumps(["token-bombing/seed/v1", prompt_id, replicate], ensure_ascii=False).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def fact_prompt(tokenizer, item, pairs):
    pair = pairs[item["target_pair"]]
    if item.get("answer") not in ("left", "right") or not item.get("question", "").strip():
        raise ValueError(f"{item['id']}: need a question and a gold answer side")
    user_text = FACT_TEMPLATE.format(source=item["source"], question=item["question"],
                                     left=pair.left, right=pair.right)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}, {"role": "assistant", "content": FACT_PREFIX}],
        tokenize=False, continue_final_message=True,
    )
    if not prompt.endswith(FACT_PREFIX):
        raise ValueError("the chat template did not preserve the answer prefix")
    return prompt


def target_hits(steps):
    hits = set()
    for step in steps:
        for match in step.phrase_matches:
            for side, candidates in (("left", match.left_ids), ("right", match.right_ids)):
                if step.generated_token in candidates:
                    hits.add((step.position, match.start_position, side))
    return [{"position": pos, "start": start, "side": side} for pos, start, side in sorted(hits)]
