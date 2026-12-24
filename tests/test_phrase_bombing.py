import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from token_bombing.both_bomb import BothBomb
from token_bombing.loser_bomb import LoserBomb
from token_bombing.model import Model
from token_bombing.tokenbomb import BoundPhrasePair, Lexicon, Pair


class SequenceTokenizer:
    all_special_ids = (0,)

    def encode(self, form, *, add_special_tokens):
        return {
            " case sensitive": [1, 2], " case insensitive": [1, 3],
            " Case Sensitive": [4, 2], " Case Insensitive": [4, 3],
            " CASE SENSITIVE": [5, 2], " CASE INSENSITIVE": [5, 3],
        }[form]

    def decode(self, ids, *, clean_up_tokenization_spaces):
        return {1: " case", 4: " Case", 5: " CASE"}[ids[0]] + {
            (1, 2): " sensitive", (1, 3): " insensitive",
            (4, 2): " Sensitive", (4, 3): " Insensitive",
            (5, 2): " SENSITIVE", (5, 3): " INSENSITIVE",
        }[tuple(ids)]


class PhraseBombTests(unittest.TestCase):
    def setUp(self):
        self.pair = Pair("case", "case sensitive", "case insensitive", "matching")
        self.lexicon = Lexicon.bind([self.pair], SequenceTokenizer(), version=2)
        self.p = torch.tensor([.04, .10, .27, .18, .05, .06, .30])

    def test_v2_accepts_shared_prefix_variants_and_v1_rejects_them(self):
        with self.assertLogs("token_bombing.tokenbomb", level="WARNING"):
            old = Lexicon.bind([self.pair], SequenceTokenizer())
        self.assertFalse(old.pairs)
        self.assertFalse(old.phrases)
        self.assertEqual(self.lexicon.phrases[0].left, ((1, 2), (4, 2), (5, 2)))
        self.assertEqual(self.lexicon.excluded_ids, frozenset(range(6)))

    def test_c_allows_prefix_and_only_masks_matching_completions(self):
        bomb = BothBomb(self.lexicon)
        self.assertIs(bomb.modify(self.p), self.p)
        bomb.record(1)
        result = bomb.modify(self.p)
        self.assertAlmostEqual(result[1].item(), (self.p[1] / (1 - self.p[2] - self.p[3])).item(), places=6)
        self.assertEqual((result[2].item(), result[3].item()), (0, 0))
        bomb.record(6, reference_token=3)
        self.assertEqual(bomb.steps[-1].phrase_decisions[0].masked_ids, (2, 3))
        self.assertIs(bomb.modify(self.p), self.p)
        bomb.record(2)

    def test_b_scores_whole_alternatives_from_the_phrase_start(self):
        pair = BoundPhrasePair(self.pair, ((1, 4, 2),), ((3, 2),))
        lexicon = Lexicon((), frozenset({0, 1, 2, 3, 4}), (), (pair,))
        bomb = LoserBomb(lexicon)
        calls = []

        def sequence_score(start, path):
            calls.append((start, path))
            # The reachable final token is likely, but the whole alternative
            # beginning with 3 is stronger at the original phrase start.
            return .05 if path[0] == 1 else .2

        bomb.bind_sequence_scorer(sequence_score)
        for tok in (6, 1, 4):
            self.assertIs(bomb.modify(self.p), self.p)
            bomb.record(tok)
        result = bomb.modify(self.p)
        self.assertEqual(result[2], 0)
        self.assertGreater(result[3], 0)
        bomb.record(6, reference_token=2)
        self.assertEqual(calls, [(1, (1, 4, 2)), (1, (3, 2))])
        self.assertEqual(bomb.steps[-1].phrase_decisions[0].p_right, .2)
        self.assertEqual(bomb.steps[-1].phrase_matches[0].start_position, 1)

    def test_model_scores_counterfactual_prefix_without_sampling_from_it(self):
        class Tokenizer:
            eos_token_id = 0

            def __call__(self, *args, **kwargs):
                return {"input_ids": torch.tensor([[9]])}

            def decode(self, ids, **kwargs):
                return ",".join(map(str, ids))

        class CausalModel:
            config = SimpleNamespace(max_position_embeddings=10)
            generation_config = SimpleNamespace(eos_token_id=0)

            def __init__(self):
                self.calls = []

            def __call__(self, *, input_ids, past_key_values=None, use_cache):
                prefix = (past_key_values or ()) + tuple(input_ids[0].tolist())
                self.calls.append((prefix, use_cache))
                p = {(9,): [.0, .9, .0, .1], (9, 1): [.0, .99, .01, .0],
                     (9, 3): [.0, .2, .8, .0]}[prefix]
                return SimpleNamespace(logits=torch.tensor([[p]]).log(), past_key_values=prefix)

        phrase = BoundPhrasePair(self.pair, ((1, 2),), ((3, 2),))
        lexicon = Lexicon((), frozenset({0, 1, 2, 3}), (), (phrase,))
        causal = CausalModel()
        with patch("token_bombing.model.load_model", return_value=(Tokenizer(), causal)):
            model = Model("test", prompt="article")
        with patch("token_bombing.model.sample_pair",
                   side_effect=lambda p, q, generator: (p.argmax().item(), q.argmax().item())):
            rollout = model.run(max_new_tokens=2, bombs=[LoserBomb(lexicon)])["B"]
        self.assertEqual(rollout.text, "1,1")
        self.assertIn(((9, 3), False), causal.calls)
        decision, = rollout.bomb.steps[-1].phrase_decisions
        self.assertEqual(decision.masked_ids, (2,))
        self.assertAlmostEqual(decision.p_left, .009)
        self.assertAlmostEqual(decision.p_right, .08)
