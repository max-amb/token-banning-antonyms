import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

import torch

from token_bombing.both_bomb import BothBomb
from token_bombing.control_bomb import ControlBomb
from token_bombing.loser_bomb import LoserBomb
from token_bombing.model import Model, sample_pair
from token_bombing.placebo_bomb import PlaceboBomb
from token_bombing.scoring import OpenAIJudge, Score, aggregate_judge, summarize
from token_bombing.tokenbomb import Lexicon, Pair


class FakeTokenizer:
    all_special_ids = (0,)
    forms: ClassVar = {
        " true": [1], " True": [2], " TRUE": [3, 1],
        " false": [3], " False": [4], " FALSE": [5],
        " private": [6], " Private": [6, 2], " PRIVATE": [6, 1],
        " case sensitive": [7, 8], " Case Sensitive": [7, 3], " CASE SENSITIVE": [7, 5],
    }

    def encode(self, text, *, add_special_tokens):
        assert text.startswith(" ") and not add_special_tokens
        return self.forms[text]

    def decode(self, ids, *, clean_up_tokenization_spaces):
        assert not clean_up_tokenization_spaces
        return next(form for form, tokens in self.forms.items() if ids == tokens)


class BombTests(unittest.TestCase):
    def setUp(self):
        self.lexicon = Lexicon.bind([Pair("truth", "true", "false", "verdict")], FakeTokenizer())
        self.p = torch.tensor([.05, .06, .07, .05, .05, .05, .09, .08, .09, .11, .30],
                              dtype=torch.float64)

    def test_reject_multitoken_words_and_omit_optional_variant(self):
        with self.assertLogs("token_bombing.tokenbomb", level="WARNING") as warnings:
            lex = Lexicon.bind([
                Pair("truth", "true", "false", "verdict"),
                Pair("matching", "case sensitive", "private", "test"),
            ], FakeTokenizer())
        self.assertIn("Rejected pair matching", warnings.output[0])
        self.assertEqual(lex.pairs[0].left, (1, 2))
        self.assertEqual(lex.pairs[0].right, (3, 4, 5))
        self.assertEqual(lex.excluded_ids, frozenset(range(7)))
        self.assertEqual(lex.diagnostics[0]["omitted_variants"][0]["form"], " TRUE")

    def test_control_is_identity_and_enforces_step_protocol(self):
        bomb = ControlBomb(self.lexicon)
        with self.assertRaises(RuntimeError):
            bomb.record(2)
        self.assertIs(bomb.modify(self.p), self.p)
        with self.assertRaises(RuntimeError):
            bomb.modify(self.p)
        self.assertEqual(bomb.steps, ())
        bomb.record(2, reference_token=2)
        self.assertEqual(bomb.steps[0].position, 0)
        self.assertEqual(bomb.steps[0].generated_token, 2)
        self.assertEqual(bomb.steps[0].kl, 0)
        self.assertEqual(bomb.trigger_rate, 0)

    def test_loser_uses_max_not_sum_and_kl_js_are_correct(self):
        bomb = LoserBomb(self.lexicon)
        q = bomb.modify(self.p)
        bomb.record(8, reference_token=3)
        step = bomb.steps[0]
        # false has more total mass (.15 to .13), but true has the highest ID probability.
        self.assertEqual(step.triggers[0].winner_id, 2)
        self.assertEqual(step.triggers[0].p_loser, .05)
        self.assertEqual([r.token_id for r in step.removed], [3, 4, 5])
        self.assertTrue(torch.equal(q[3:6], torch.zeros(3, dtype=q.dtype)))
        self.assertAlmostEqual(q.sum().item(), 1)
        self.assertAlmostEqual(self.p.sum().item(), 1)
        self.assertAlmostEqual(bomb.removed_by_word["false"][0], .15)
        middle = (q + self.p) / 2
        support = q > 0
        kl = (q[support] * (q[support] / self.p[support]).log()).sum().item()
        js = ((q[support] * (q[support] / middle[support]).log()).sum()
              + (self.p * (self.p / middle).log()).sum()).item() / 2
        self.assertAlmostEqual(step.kl, kl)
        self.assertAlmostEqual(step.js, js)
        self.assertGreater(step.word_masses[0].after, step.word_masses[0].before)
        self.assertEqual(step.word_masses[1].after, 0)

    def test_both_and_placebo_yoke(self):
        donor = BothBomb(self.lexicon)
        self.assertTrue(torch.all(donor.modify(self.p)[1:6] == 0))
        donor.record(10)
        placebo = PlaceboBomb(self.lexicon, donor, vocab_size=len(self.p))
        q = placebo.modify(self.p)
        placebo.record(0)
        step = placebo.steps[0]
        self.assertEqual(placebo.arm, "DC")
        self.assertEqual(step.yoke_targets, donor.steps[0].removed)
        self.assertEqual(step.yoke_source, "C")
        self.assertEqual(len({r.token_id for r in step.removed}), 5)
        self.assertTrue(all(r.token_id not in self.lexicon.excluded_ids for r in step.removed))
        self.assertTrue(torch.all(q[:6] > 0))
        self.assertIs(placebo.modify(self.p), self.p)
        placebo.record(0)
        self.assertFalse(placebo.steps[1].removed)

    def test_placebo_uses_nearest_unused_and_excludes_special(self):
        donor = LoserBomb(self.lexicon)
        donor.modify(self.p)
        donor.record(8)
        placebo = PlaceboBomb(self.lexicon, donor, vocab_size=len(self.p))
        p = torch.tensor([.05, .20, .10, .08, .07, .10, .04, .03, .07, .06, .20],
                         dtype=torch.float64)
        placebo.modify(p)
        placebo.record(1)
        self.assertEqual([r.token_id for r in placebo.steps[0].removed], [9, 6, 7])

    def test_unavailable_pair_leaves_distribution_alone(self):
        p = self.p.clone()
        p[3:6] = 0
        p /= p.sum()
        bomb = BothBomb(self.lexicon)
        self.assertIs(bomb.modify(p), p)
        bomb.record(10)
        self.assertEqual(bomb.steps[0].triggers, ())

    def test_sample_pair_preserves_surviving_counterfactual(self):
        generator = torch.Generator().manual_seed(21)
        q = self.p.clone()
        q[10] = 0
        q /= q.sum()
        changed = 0
        for _ in range(60):
            ref, generated = sample_pair(self.p, q, generator)
            self.assertNotEqual(generated, 10)
            self.assertEqual(ref != generated, ref == 10)
            changed += ref != generated
        self.assertGreater(changed, 0)


class ScoreTests(unittest.TestCase):
    def test_matrices_keep_order_disagreement_distinct_from_tie(self):
        class FakeJudge:
            def verdict(self, source, first, second):
                verdict = {
                    ("a", "b"): "first", ("b", "a"): "second",
                    ("a", "c"): "first", ("c", "a"): "first",
                    ("b", "c"): "tie", ("c", "b"): "tie",
                }[(first, second)]
                return {"verdict": verdict}

        result = Score(judge=FakeJudge()).compare("source", {"A": "a", "B": "b", "C": "c"})
        self.assertEqual(result["ordered"]["C"]["A"], 1)
        self.assertEqual(result["primary"]["B"]["A"], -1)
        self.assertIsNone(result["primary"]["C"]["A"])
        self.assertEqual(result["secondary"]["C"]["A"], "order_disagreement")
        self.assertEqual(result["secondary"]["B"]["C"], "judge_tie")
        self.assertEqual(result["ranking"], [["A"], ["C"], ["B"]])

    def test_judge_cache_depends_on_model_prompt_and_order(self):
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(output_text='{"verdict":"first"}', model=kwargs["model"])

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        with tempfile.TemporaryDirectory() as path:
            first_judge = OpenAIJudge(Path(path), model="test-judge", client=client)
            self.assertEqual(first_judge.verdict("source", "a", "b"),
                             first_judge.verdict("source", "a", "b"))
            first_judge.verdict("source", "b", "a")
            first_judge.verdict("different source", "a", "b")
            OpenAIJudge(Path(path), model="other", client=client).verdict("source", "a", "b")
        self.assertEqual(len(calls), 4)
        self.assertNotIn("arm", calls[0]["input"])

    def test_answer_rubric_does_not_reuse_summary_verdict(self):
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(output_text='{"verdict":"tie"}', model=kwargs["model"])

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        with tempfile.TemporaryDirectory() as path:
            original = OpenAIJudge(Path(path), client=client)
            focused = OpenAIJudge(Path(path), client=client, rubric="Check answers.", rubric_version="answers-v1")
            v1 = original.verdict("source", "a", "b")
            v2 = focused.verdict("source", "a", "b")
            self.assertNotEqual(v1["cache_key"], v2["cache_key"])
            self.assertEqual(focused.verdict("source", "a", "b"), v2)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["instructions"], "Check answers.")

    def test_judge_aggregate(self):
        class TieJudge:
            def verdict(self, *args):
                return {"verdict": "tie"}

        case = Score(judge=TieJudge()).compare("source", dict.fromkeys(("A", "B", "C", "DB", "DC"), "summary"))
        aggregate = aggregate_judge([case, case])
        self.assertEqual(aggregate["ranking"], [["A", "B", "C", "DB", "DC"]])
        self.assertEqual(aggregate["secondary"]["DC"]["A"]["judge_tie"], 2)

    def test_corpus_metrics_do_not_cross_response_boundaries(self):
        rows = [
            {"arm": "A", "text": "One two", "trace": [], "eos": False, "generated_tokens": 3,
             "length_drift": 0, "perplexity": {"tokens": 2, "nll": 5}},
            {"arm": "A", "text": "ONE two three", "trace": [], "eos": True, "generated_tokens": 4,
             "length_drift": 0, "perplexity": {"tokens": 3, "nll": 5}},
        ]
        metrics = summarize(rows)["A"]
        self.assertAlmostEqual(metrics["distinct_1"], 3 / 5)
        self.assertAlmostEqual(metrics["distinct_2"], 2 / 3)
        self.assertEqual(metrics["eos_rate"], .5)
        self.assertEqual(metrics["ppl"], math.exp(2))


class ModelTests(unittest.TestCase):
    def test_run_records_eos_and_does_not_emit_it(self):
        tokenizer = SimpleNamespace(eos_token_id=0)

        class Tokenizer:
            eos_token_id = 0

            def __call__(self, *args, **kwargs):
                return {"input_ids": torch.tensor([[2]])}

            def decode(self, ids, **kwargs):
                return ",".join(map(str, ids))

        class CausalModel:
            config = SimpleNamespace(max_position_embeddings=5)
            generation_config = tokenizer

            def __call__(self, *, input_ids, past_key_values, use_cache):
                logits = torch.full((1, 1, 3), -torch.inf)
                logits[0, 0, 0 if past_key_values else 1] = 0
                return SimpleNamespace(logits=logits, past_key_values="cache")

        bomb = ControlBomb(Lexicon((), frozenset({0}), ()))
        with patch("token_bombing.model.load_model", return_value=(Tokenizer(), CausalModel())):
            model = Model("test", prompt="article", bombs=[bomb])
        rollout = model.run(max_new_tokens=3)["A"]
        self.assertEqual(rollout.text, "1")
        self.assertTrue(rollout.eos)
        self.assertEqual([step.generated_token for step in bomb.steps], [1, 0])

    def test_shared_prefixes_skip_model_calls_and_replay_on_divergence(self):
        class Tokenizer:
            eos_token_id = 0

            def __call__(self, *args, **kwargs):
                return {"input_ids": torch.tensor([[9]])}

            def decode(self, ids, **kwargs):
                return ",".join(map(str, ids))

        class CausalModel:
            config = SimpleNamespace(max_position_embeddings=5)
            generation_config = SimpleNamespace(eos_token_id=0)

            def __init__(self):
                self.calls = []

            def __call__(self, *, input_ids, past_key_values, use_cache):
                prefix = (past_key_values or ()) + tuple(input_ids[0].tolist())
                self.calls.append(prefix)
                winner = {(9,): 1, (9, 1): 1, (9, 1, 1): 0, (9, 1, 2): 2}[prefix]
                logits = torch.full((1, 1, 3), -torch.inf)
                logits[0, 0, winner] = 0
                return SimpleNamespace(logits=logits, past_key_values=prefix)

        class SwitchAtSecondStep(ControlBomb):
            arm = "B"

            def modify(self, tensor):
                probs = super().modify(tensor)
                if self.position == 1:
                    probs = torch.tensor([0., 0., 1.], device=probs.device)
                return probs

        class DuplicateControl(ControlBomb):
            arm = "C"

        lexicon = Lexicon((), frozenset({0}), ())
        causal = CausalModel()
        with patch("token_bombing.model.load_model", return_value=(Tokenizer(), causal)):
            model = Model("test", prompt="article")
        result = model.run(max_new_tokens=3, bombs=[
            ControlBomb(lexicon), SwitchAtSecondStep(lexicon), DuplicateControl(lexicon),
        ])
        self.assertEqual(result["A"].text, "1,1")
        self.assertEqual(result["B"].text, "1,2,2")
        self.assertEqual(result["C"].text, "1,1")
        self.assertEqual(causal.calls, [(9,), (9, 1), (9, 1, 1), (9,), (9, 1), (9, 1, 2)])


if __name__ == "__main__":
    unittest.main()
