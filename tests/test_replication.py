import unittest

from report.investigate import sign_flip_p
from report.long_run import compare_caps, response_metrics
from report.replication import summarize_cohort

ARMS = ("A", "B", "C", "DB", "DC")


def case(c_wins, reason="judge_tie"):
    primary = {a: {b: None for b in ARMS} for a in ARMS}
    secondary = {a: dict.fromkeys(ARMS, reason) for a in ARMS}
    net = dict.fromkeys(ARMS, 0)
    if c_wins:
        primary["C"]["A"], primary["A"]["C"] = 1, -1
        secondary["C"]["A"] = secondary["A"]["C"] = None
        net["C"], net["A"] = 1, -1
    return {"primary": primary, "secondary": secondary, "net_wins": net}


class ReplicationTests(unittest.TestCase):
    def test_bootstrap_resamples_prompts_not_individual_cases(self):
        by_prompt = {
            "first": {i: case(True) for i in range(4)},
            "second": {i: case(False, "order_disagreement") for i in range(4)},
        }
        result = summarize_cohort(by_prompt)
        contrast = result["comparisons"]["C vs A"]
        self.assertEqual(result["cases"], 8)
        self.assertEqual(result["ranking"], [["C"], ["B", "DB", "DC"], ["A"]])
        self.assertEqual(contrast["wins"], 4)
        self.assertEqual(contrast["order_disagreement"], 4)
        self.assertEqual(contrast["mean_net_preference"], .5)
        self.assertEqual(contrast["prompt_bootstrap_95pct"], [0, 1])

    def test_long_run_counts_token_cap_and_words_separately(self):
        rows = {
            ("article", .7, 17, arm): {
                "arm": arm, "generated_tokens": 96 if arm == "A" else 10,
                "eos": arm != "A", "text": "Three English words." if arm == "A" else "Short.",
            }
            for arm in ARMS
        }
        metrics = response_metrics(rows, 96)
        self.assertEqual(metrics["overall"]["at_cap"], 1)
        self.assertEqual(metrics["overall"]["eos"], 4)
        self.assertEqual(metrics["by_arm"]["A"]["mean_words"], 3)

    def test_cap_change_is_paired_within_prompt_and_temperature(self):
        short = {"first": {.7: case(True), 1.: case(False)},
                 "second": {.7: case(True), 1.: case(False)}}
        long = {"first": {.7: case(False), 1.: case(True)},
                "second": {.7: case(False), 1.: case(False)}}
        delta = compare_caps(short, long)["C vs A"]
        self.assertEqual(delta["change_in_net_preference"], -.25)
        self.assertEqual(delta["prompt_bootstrap_95pct"], [-.5, 0])

    def test_sign_flip_keeps_article_totals_together(self):
        self.assertEqual(sign_flip_p(iter((2, 1, -1, 0))), .75)
        self.assertEqual(sign_flip_p([0, 0]), 1)


if __name__ == "__main__":
    unittest.main()
