"""Paired, non-concurrent sampling with a local causal language model."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .tokenbomb import TokenBomb


@dataclass(frozen=True)
class Rollout:
    bomb: TokenBomb
    text: str
    eos: bool


def load_model(model_id, revision, device, local_files_only):
    options = {"revision": revision, "local_files_only": local_files_only, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **options)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, use_safetensors=True, dtype=torch.float32, **options,
    ).to(device).eval()
    return tokenizer, model


def sample_pair(reference, modified, generator):
    """An exponential race is categorical sampling, with shared random numbers."""
    clocks = torch.empty_like(reference).exponential_(generator=generator)
    return (reference / clocks).argmax().item(), (modified / clocks).argmax().item()


class Model:
    def __init__(
        self, model_id, *, revision=None, device="cpu", local_files_only=False,
        prompt=None, temperature=1.0, bombs=None,
    ):
        self.device = torch.device(device)
        self.prompt, self.temperature, self.bombs = prompt, temperature, bombs
        self.tokenizer, self.model = load_model(model_id, revision, self.device, local_files_only)
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [] if eos is None else [eos])
        if self.tokenizer.eos_token_id is not None:
            self.eos_ids.add(self.tokenizer.eos_token_id)

    @torch.inference_mode()
    def run(
        self, prompt: str | None = None, temperature: float | None = None,
        seed: int = 0, max_new_tokens: int = 28,
        bombs: list[TokenBomb | Callable[[dict[str, Rollout]], TokenBomb]] | None = None,
    ) -> dict[str, Rollout]:
        prompt = self.prompt if prompt is None else prompt
        temperature = self.temperature if temperature is None else temperature
        bombs = self.bombs if bombs is None else bombs
        if not prompt or not bombs:
            raise ValueError("provide a prompt and at least one instrument")
        if not math.isfinite(temperature) or temperature <= 0 or max_new_tokens < 1:
            raise ValueError("require finite temperature > 0 and max_new_tokens >= 1")
        starter = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        if starter.size(1) == 0:
            raise ValueError("prompt must tokenize to a nonempty input")
        context = getattr(self.model.config, "max_position_embeddings", None)
        if context and starter.size(1) + max_new_tokens > context:
            raise ValueError("prompt and requested continuation exceed model context")
        starter = starter.to(self.device)
        result = {}
        # Arms often share most of their prefix. Keep their unmodified
        # distributions and replay from a rollout's own KV cache only when
        # it reaches a new prefix. Replay uses the same one-token forwards.
        references = {}
        hypothetical = {}
        path_scores = {}

        def probabilities(logits):
            logits = logits.float()
            return ((logits - logits.max()) / temperature).softmax(dim=-1)

        def path_score(start_prefix, path):
            key = start_prefix, path
            if key not in path_scores:
                mass = 1.0
                for i, token in enumerate(path):
                    prefix = start_prefix + path[:i]
                    reference = references.get(prefix)
                    if reference is None:
                        reference = hypothetical.get(prefix)
                    if reference is None:
                        if context and starter.size(1) + len(prefix) > context:
                            mass = 0.0
                            break
                        ids = torch.cat((starter, torch.tensor([prefix], dtype=torch.long, device=self.device)), dim=1)
                        reference = probabilities(self.model(input_ids=ids, use_cache=False).logits[0, -1])
                        hypothetical[prefix] = reference
                    mass *= reference[token].item()
                    if not mass:
                        break
                path_scores[key] = mass
            return path_scores[key]

        for spec in bombs:
            bomb = spec(result) if callable(spec) else spec
            if bomb.steps or bomb.arm in result:
                raise ValueError("expected a fresh instrument and a unique arm per rollout")
            generator = torch.Generator(device=self.device).manual_seed(seed)
            cache = None
            forwarded = -1  # -1 means this rollout has not forwarded the prompt
            generated = []
            if bomb.arm == "B" and bomb.lexicon.phrases:
                bomb.bind_sequence_scorer(lambda start, path, history=generated: path_score(tuple(history[:start]), path))
            eos = False
            for _ in range(max_new_tokens):
                prefix = tuple(generated)
                reference = references.get(prefix)
                if reference is None:
                    if forwarded < 0:
                        output = self.model(input_ids=starter, past_key_values=None, use_cache=True)
                        cache = output.past_key_values
                        forwarded = 0
                    for previous in generated[forwarded:]:
                        input_ids = torch.tensor([[previous]], device=self.device)
                        output = self.model(input_ids=input_ids, past_key_values=cache, use_cache=True)
                        cache = output.past_key_values
                    forwarded = len(generated)
                    reference = probabilities(output.logits[0, -1])
                    references[prefix] = reference
                modified = bomb.modify(reference)
                ref_tok, tok = sample_pair(reference, modified, generator)
                bomb.record(tok, reference_token=ref_tok)
                if tok in self.eos_ids:
                    eos = True
                    break
                generated.append(tok)
            text = self.tokenizer.decode(
                generated, skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )
            bomb.bind_sequence_scorer(None)
            result[bomb.arm] = Rollout(bomb, text, eos)
        return result
