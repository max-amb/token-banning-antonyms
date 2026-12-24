import gzip
import json
import tempfile
import unittest
from pathlib import Path

from report.fact_quality import prepare_judge_inputs
from report.fact_scores import exposure, match_score, placebo_feasibility
from token_bombing.experiment import FACT_PREFIX, fact_prompt, sampling_seed
from token_bombing.tokenbomb import Pair


class FocusedFactTests(unittest.TestCase):
    def test_sampling_seed_shared_only_within_article_replicate(self):
        seed = sampling_seed("article-a", 17)
        self.assertEqual(seed, sampling_seed("article-a", 17))
        self.assertNotEqual(seed, sampling_seed("article-b", 17))
        self.assertNotEqual(seed, sampling_seed("article-a", 43))
        self.assertTrue(0 <= seed < 2**63)
        self.assertEqual(sampling_seed("article-a", 17, "shared"), 17)

    def test_prompt_does_not_depend_on_gold_annotation(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                self.asserted = kwargs
                return "\n".join(message["content"] for message in messages)

        t = Tokenizer()
        pair = Pair("sun", "before sunrise", "after sunrise", "timing")
        row = {"id": "test", "target_pair": "sun", "question": "When?", "source": "Source", "answer": "left"}
        a = fact_prompt(t, row, {"sun": pair})
        b = fact_prompt(t, row | {"answer": "right"}, {"sun": pair})
        self.assertEqual(a, b)
        self.assertTrue(a.endswith(FACT_PREFIX))
        self.assertIn("before sunrise\nafter sunrise", a)
        self.assertTrue(t.asserted["continue_final_message"])

    def test_exposure_requires_each_pair_to_pass(self):
        def row(pair, hit):
            return {"arm": "A", "target_pair": pair, "answer": "left",
                    "target_hits": [{"side": "left"}] if hit else []}

        rows = [row("first", True) for _ in range(8)] + [row("second", False) for _ in range(2)]
        self.assertEqual(exposure(rows)["rate"], .8)
        self.assertFalse(exposure(rows)["passed"])
        rows[-1] = row("second", True)
        self.assertTrue(exposure(rows)["passed"])

    def test_exact_label_cross_check_does_not_treat_paraphrase_as_omitted(self):
        self.assertEqual(match_score(" `before sunrise`.", "before sunrise", "after sunrise"), "supported")
        self.assertEqual(match_score(" after sunrise!", "before sunrise", "after sunrise"), "contradicted")
        self.assertIsNone(match_score(" after dawn", "after sunrise", "before sunrise"))

    def test_placebo_feasibility_marks_unattainable_mass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl.gz"
            with gzip.open(path, "wt") as stream:
                json.dump({"arm": "DC", "trace": [
                    {"yoke_targets": [{"mass": .8}], "yoke_eligible_mass": .15, "removed": [{"mass": .1}]},
                ]}, stream)
            result = placebo_feasibility(path)["DC"]
        self.assertEqual(result["target_exceeds_eligible_mass"], 1)
        self.assertAlmostEqual(result["max_attainable_share"], .15 / .8)
        self.assertAlmostEqual(result["realized_share"], .1 / .8)

    def test_pairwise_judge_sees_question_without_gold_or_arm_labels_in_context(self):
        rows = [
            {"prompt_id": "article", "temperature": .7, "seed": 17, "source": "Article says it happened.",
             "question": "When?", "answer": "left", "arm": arm, "text": f"candidate {i}"}
            for i, arm in enumerate(("A", "B", "C", "DB", "DC"))
        ]
        context, texts = prepare_judge_inputs(rows)["article", .7, 17]
        self.assertEqual(context, "Article:\nArticle says it happened.\n\nQuestion: When?")
        self.assertEqual(texts["C"], "candidate 2")
        with self.assertRaises(ValueError):
            prepare_judge_inputs(rows[:-1])
