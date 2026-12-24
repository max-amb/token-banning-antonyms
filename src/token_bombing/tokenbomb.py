"""Compile token and phrase lexicons and record probability interventions."""

import json
import logging
import math
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Pair:
    id: str
    left: str
    right: str
    category: str


def load_pairs(path: Path) -> list[Pair]:
    pairs = [Pair(**row) for row in json.loads(path.read_text())]
    if not pairs:
        raise ValueError("the lexicon must contain at least one pair")
    if len({pair.id for pair in pairs}) != len(pairs):
        raise ValueError("pair IDs must be unique")
    if any(
        not word or word != word.strip() or word != word.lower()
        for pair in pairs for word in (pair.left, pair.right)
    ):
        raise ValueError("lexicon terms must be nonempty, trimmed, and lowercase")
    return pairs


@dataclass(frozen=True)
class BoundPair:
    pair: Pair
    left: tuple[int, ...]
    right: tuple[int, ...]


@dataclass(frozen=True)
class BoundPhrasePair:
    pair: Pair
    left: tuple[tuple[int, ...], ...]
    right: tuple[tuple[int, ...], ...]


def _bind_phrases(pair, tokenizer):
    rejects, omitted, sides = [], [], []
    for word in (pair.left, pair.right):
        paths = set()
        for variant in dict.fromkeys((word, word.title(), word.upper())):
            form = " " + variant
            tokens = tuple(tokenizer.encode(form, add_special_tokens=False))
            if tokens and not set(tokens).intersection(tokenizer.all_special_ids) and (
                tokenizer.decode(list(tokens), clean_up_tokenization_spaces=False) == form
            ):
                paths.add(tokens)
            else:
                reason = {"form": form, "ids": tokens, "reason": "not an exact pre-spaced token sequence"}
                (rejects if variant == word else omitted).append(reason)
        sides.append(tuple(sorted(paths)))
    return BoundPhrasePair(pair, *sides), rejects, omitted


@dataclass(frozen=True)
class Lexicon:
    pairs: tuple[BoundPair, ...]
    excluded_ids: frozenset[int]
    diagnostics: tuple[dict, ...]
    phrases: tuple[BoundPhrasePair, ...] = ()

    @classmethod
    def bind(cls, pairs: list[Pair], tokenizer, *, version=1):
        if version not in (1, 2):
            raise ValueError("lexicon version must be 1 or 2")
        accepted, diagnostics, phrases = [], [], []
        excluded = set(tokenizer.all_special_ids)
        used = set()
        used_paths = set()
        for pair in pairs:
            if version == 2 and any(
                len(tokenizer.encode(" " + word, add_special_tokens=False)) > 1
                for word in (pair.left, pair.right)
            ):
                phrase, rejects, omitted = _bind_phrases(pair, tokenizer)
                paths = set(phrase.left + phrase.right)
                if not rejects and (set(phrase.left) & set(phrase.right) or used_paths.intersection(paths)):
                    raise ValueError(f"{pair.id}: duplicate lexicon token sequence")
                diagnostics.append({
                    **asdict(pair), "accepted": not rejects, "left_ids": (), "right_ids": (),
                    "left_sequences": phrase.left, "right_sequences": phrase.right,
                    "rejected_forms": rejects, "omitted_variants": omitted,
                })
                excluded.update(tok for path in paths for tok in path)
                if rejects:
                    LOG.warning("Rejected phrase pair %s: %s", pair.id, rejects)
                else:
                    LOG.info("Bound phrase pair %s (%d/%d variants)", pair.id, len(phrase.left), len(phrase.right))
                    used_paths.update(paths)
                    phrases.append(phrase)
                continue
            sides = []
            rejects, omitted = [], []
            for word in (pair.left, pair.right):
                ids = set()
                for variant in dict.fromkeys((word, word.title(), word.upper())):
                    form = " " + variant
                    tokens = tokenizer.encode(form, add_special_tokens=False)
                    if len(tokens) == 1 and tokens[0] not in tokenizer.all_special_ids and (
                        tokenizer.decode(tokens, clean_up_tokenization_spaces=False) == form
                    ):
                        ids.add(tokens[0])
                    else:
                        reason = {"form": form, "ids": tokens,
                                  "reason": "not an exact single pre-spaced token"}
                        (rejects if variant == word else omitted).append(reason)
                sides.append(tuple(sorted(ids)))
                excluded.update(ids)
            left, right = sides
            if not rejects and (set(left) & set(right) or used.intersection(left + right)
                                or any((tok,) in used_paths for tok in left + right)):
                raise ValueError(f"{pair.id}: overlapping lexicon IDs make the winner mask ambiguous")
            if not rejects:
                accepted.append(BoundPair(pair, left, right))
                used.update(left + right)
                used_paths.update((tok,) for tok in left + right)
            diagnostic = {**asdict(pair), "accepted": not rejects, "left_ids": left,
                          "right_ids": right, "rejected_forms": rejects, "omitted_variants": omitted}
            diagnostics.append(diagnostic)
            if rejects:
                LOG.warning("Rejected pair %s: %s", pair.id, rejects)
            if omitted:
                LOG.info("Omitted capitalization variants for %s: %s", pair.id, omitted)
        return cls(tuple(accepted), frozenset(excluded), tuple(diagnostics), tuple(phrases))


@dataclass(frozen=True)
class PairDecision:
    pair_id: str
    winner_id: int
    winner_word: str
    loser_word: str
    p_winner: float
    p_loser: float


@dataclass(frozen=True)
class Removal:
    token_id: int
    mass: float
    word: str | None


@dataclass(frozen=True)
class WordMass:
    word: str
    before: float
    after: float


@dataclass(frozen=True)
class PhraseMatch:
    pair_id: str
    start_position: int
    left_ids: tuple[int, ...]
    right_ids: tuple[int, ...]


@dataclass(frozen=True)
class PhraseDecision:
    match: PhraseMatch
    masked_ids: tuple[int, ...]
    p_left: float | None = None
    p_right: float | None = None


@dataclass(frozen=True)
class Step:
    position: int
    triggers: tuple[PairDecision, ...]
    removed: tuple[Removal, ...]
    word_masses: tuple[WordMass, ...]
    kl: float
    js: float
    generated_token: int
    reference_token: int | None
    yoke_source: str | None
    yoke_targets: tuple[Removal, ...]
    phrase_matches: tuple[PhraseMatch, ...]
    phrase_decisions: tuple[PhraseDecision, ...]
    yoke_eligible_mass: float | None


class TokenBomb:
    """One instrument instance per rollout; finalized steps are immutable."""

    arm: str

    def __init__(self, lexicon: Lexicon):
        self.lexicon = lexicon
        self.PAIRS = [(p.pair.left, p.pair.right, p.pair.category) for p in lexicon.pairs]
        self.IDS = [(pair.left, pair.right) for pair in lexicon.pairs]
        self._id_to_offset = {tok: offset for offset, tok in enumerate(
            tok for sides in self.IDS for side in sides for tok in side
        )}
        self._indices = torch.tensor(list(self._id_to_offset), dtype=torch.long)
        self._steps: list[Step] = []
        self._pending: dict | None = None
        self._phrase_by_id = {p.pair.id: p for p in lexicon.phrases}
        self._max_phrase_prefix = max(
            (len(path) - 1 for p in lexicon.phrases for path in p.left + p.right), default=0,
        )
        self._sequence_score: Callable[[int, tuple[int, ...]], float] | None = None

    @property
    def steps(self) -> tuple[Step, ...]:
        return tuple(self._steps)

    @property
    def removed_by_word(self) -> dict[str, list[float]]:
        masses = defaultdict(list)
        for step in self._steps:
            per_word = defaultdict(float)
            for entry in step.removed:
                if entry.word is not None:
                    per_word[entry.word] += entry.mass
            for word, mass in per_word.items():
                masses[word].append(mass)
        return dict(masses)

    @property
    def trigger_rate(self) -> float:
        return sum(bool(step.removed) for step in self._steps) / len(self._steps) if self._steps else 0.0

    @property
    def position(self) -> int:
        return len(self._steps)

    def modify(self, tensor: torch.Tensor) -> torch.Tensor:
        """Receive a normalized 1-D distribution, then mask and renormalize."""
        raise NotImplementedError

    def bind_sequence_scorer(self, score: Callable[[int, tuple[int, ...]], float] | None) -> None:
        self._sequence_score = score

    def _phrase_matches(self) -> tuple[PhraseMatch, ...]:
        if not self.lexicon.phrases:
            return ()
        suffix = tuple(step.generated_token for step in self._steps[-self._max_phrase_prefix:])
        matches = []
        for phrase in self.lexicon.phrases:
            starts = defaultdict(lambda: [set(), set()])
            for side, paths in enumerate((phrase.left, phrase.right)):
                for path in paths:
                    size = len(path) - 1
                    if not size or (size <= len(suffix) and suffix[-size:] == path[:-1]):
                        starts[self.position - size][side].add(path[-1])
            matches.extend(
                PhraseMatch(phrase.pair.id, start, tuple(sorted(left)), tuple(sorted(right)))
                for start, (left, right) in sorted(starts.items())
            )
        return tuple(matches)

    def _phrase_masks(self, tensor, matches, *, loser_only):
        removed, decisions = [], []
        for match in matches:
            phrase = self._phrase_by_id[match.pair_id]
            sides = [(phrase.pair.left, match.left_ids), (phrase.pair.right, match.right_ids)]
            pl = pr = None
            if loser_only:
                if self._sequence_score is None:
                    raise RuntimeError("phrase Arm B requires a reference sequence scorer")
                pl = max(self._sequence_score(match.start_position, path) for path in phrase.left)
                pr = max(self._sequence_score(match.start_position, path) for path in phrase.right)
                if min(pl, pr) <= 0:
                    continue
                sides = [sides[1] if pl >= pr else sides[0]]
            masked = tuple(sorted({tok for _, ids in sides for tok in ids}))
            decisions.append(PhraseDecision(match, masked, pl, pr))
            for word, ids in sides:
                removed.extend(Removal(tok, mass, word) for tok, mass in zip(ids, tensor[list(ids)].tolist()))
        return removed, decisions

    def _lexicon_probs(self, tensor: torch.Tensor) -> dict[int, float]:
        values = tensor[self._indices.to(tensor.device)].tolist()
        return {tok: values[offset] for tok, offset in self._id_to_offset.items()}

    def _pair_plans(self, probabilities: dict[int, float]):
        for pair in self.lexicon.pairs:
            left = max(pair.left, key=probabilities.__getitem__)
            right = max(pair.right, key=probabilities.__getitem__)
            pl, pr = probabilities[left], probabilities[right]
            if min(pl, pr) <= 0:
                continue
            # Equal within-side IDs favor the lower ID; equal sides favor the left.
            if pl >= pr:
                decision = PairDecision(pair.pair.id, left, pair.pair.left, pair.pair.right, pl, pr)
                losing_ids = pair.right
            else:
                decision = PairDecision(pair.pair.id, right, pair.pair.right, pair.pair.left, pr, pl)
                losing_ids = pair.left
            yield pair, decision, losing_ids

    def _apply(
        self, tensor, probabilities, removed=(), triggers=(), *, yoke_source=None, yoke_targets=(),
        phrase_matches=None, phrase_decisions=(), yoke_eligible_mass=None,
    ):
        if self._pending is not None:
            raise RuntimeError("record() must follow each modify()")
        # Different lexical paths may share a terminal. Count each removed
        # token's mass once; phrase_decisions retains every attribution.
        unique = {}
        for item in removed:
            unique.setdefault(item.token_id, item)
        removed = tuple(unique.values())
        masked = {item.token_id for item in removed}
        changed, kl, js, scale = tensor, 0.0, 0.0, 1.0
        if masked:
            changed = tensor.clone()
            changed[list(masked)] = 0
            kept = changed.sum()
            kept_value = kept.item()
            if not kept_value > 0:
                raise ValueError("the removal would leave no probability mass to sample")
            changed /= kept
            scale = 1.0 / kept_value
            # Q = P conditioned on surviving the mask. Use removed mass directly
            # for numerical stability when the intervention is small.
            total_mass = tensor.sum().item()
            dropped = math.fsum(item.mass for item in removed) / total_mass
            kept_fraction = 1.0 - dropped if dropped < 0.5 else kept_value / total_mass
            kl = -math.log1p(-dropped) if dropped < 0.5 else -math.log(kept_fraction)
            log_mid = math.log1p(-min(dropped, 1.0) / 2)
            js = max(0.0, (-log_mid - kept_fraction * (kl + log_mid)
                           + min(dropped, 1.0) * math.log(2)) / 2)
        word_masses = [
            WordMass(word, math.fsum(probabilities[tok] for tok in ids),
                     math.fsum(probabilities[tok] * scale for tok in ids if tok not in masked))
            for pair in self.lexicon.pairs
            for word, ids in ((pair.pair.left, pair.left), (pair.pair.right, pair.right))
        ]
        if phrase_matches is None:
            phrase_matches = self._phrase_matches()
        phrase_words = defaultdict(set)
        for match in phrase_matches:
            pair = self._phrase_by_id[match.pair_id].pair
            for word, ids in ((pair.left, match.left_ids), (pair.right, match.right_ids)):
                phrase_words[word].update(ids)
        for word, ids in phrase_words.items():
            ordered = sorted(ids)
            masses = tensor[ordered].tolist()
            word_masses.append(WordMass(word, math.fsum(masses),
                                       math.fsum(m * scale for t, m in zip(ordered, masses) if t not in masked)))
        self._pending = {
            "position": self.position, "triggers": tuple(triggers), "removed": removed,
            "word_masses": tuple(word_masses), "kl": kl, "js": js, "yoke_source": yoke_source,
            "yoke_targets": tuple(yoke_targets), "phrase_matches": phrase_matches,
            "phrase_decisions": tuple(phrase_decisions),
            "yoke_eligible_mass": yoke_eligible_mass,
        }
        return changed

    def record(self, tok: int, *, reference_token: int | None = None) -> None:
        if self._pending is None:
            raise RuntimeError("modify() must precede record()")
        self._steps.append(Step(**self._pending, generated_token=tok, reference_token=reference_token))
        self._pending = None
