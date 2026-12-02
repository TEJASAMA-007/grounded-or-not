import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grounded import check, check_claim, evaluate, main, split_clauses, split_sentences  # noqa: E402

POLICY = (ROOT / "examples" / "returns_policy.txt").read_text()
CASES = json.loads((ROOT / "examples" / "cases.json").read_text())


def verdict(claim: str) -> str:
    return check_claim(claim, split_sentences(POLICY)).verdict


class ExampleAnswers(unittest.TestCase):
    """The hand-written example answers: supported, unsupported, in between, and stretches."""

    def test_examples(self):
        for case in CASES:
            with self.subTest(case=case["name"]):
                report = check(POLICY, case["answer"], case.get("required_facts"))
                self.assertEqual(report.verdict, case["expected_verdict"])
                self.assertEqual([c.verdict for c in report.claims], case["expected_claims"])
                self.assertEqual(report.missing_facts, case.get("expected_missing", []))


class Rules(unittest.TestCase):
    """One test per rule, so a failure says which rule broke."""

    def test_number_change_is_a_contradiction(self):
        self.assertEqual(verdict("You can return most items within 60 days of delivery."), "contradicted")

    def test_flipped_negation_is_a_contradiction(self):
        self.assertEqual(verdict("Sale items are eligible for a refund."), "contradicted")

    def test_negation_only_counts_in_the_clause_the_claim_is_about(self):
        # The reference sentence contains "not", but in the other clause.
        self.assertEqual(verdict("Sale items can be exchanged."), "supported")

    def test_widening_scope_to_all_is_a_contradiction(self):
        self.assertEqual(verdict("Return shipping is free for all orders."), "contradicted")

    def test_dropping_a_condition_is_only_partial(self):
        self.assertEqual(verdict("Return shipping is free."), "partial")

    def test_invented_number_is_flagged(self):
        self.assertIn(verdict("Refunds take 5 business days and come with a 10% bonus."), ("partial", "unsupported"))

    def test_paraphrase_table(self):
        self.assertEqual(verdict("You can get your money back within a month for most items."), "supported")


class Parsing(unittest.TestCase):
    def test_decimals_do_not_split_sentences(self):
        self.assertEqual(split_sentences("It costs $4.99 today. Done."), ["It costs $4.99 today.", "Done."])

    def test_clauses_split_on_but_and_plus(self):
        self.assertEqual(len(split_clauses("Shipping is free, but returns cost $5, plus a fee.")), 3)

    def test_empty_answer(self):
        self.assertEqual(check(POLICY, "").verdict, "empty")


class Evaluation(unittest.TestCase):
    def test_dev_set_has_no_wrong_claims_passed(self):
        result = evaluate(ROOT / "eval" / "dev_set.json")
        self.assertEqual(result["wrong_claims_passed_as_supported"], 0)
        self.assertGreaterEqual(result["accuracy"], 0.95)

    def test_held_out_set_never_passes_a_wrong_claim(self):
        # Accuracy here is reported, not asserted: asserting it would invite tuning
        # the rules to this set, which would make it no longer held out.
        result = evaluate(ROOT / "eval" / "held_out_set.json")
        self.assertEqual(result["wrong_claims_passed_as_supported"], 0)


class Cli(unittest.TestCase):
    def test_exit_code_fails_on_ungrounded_answer(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            ans = Path(d) / "a.txt"
            ans.write_text("We offer a lifetime warranty.")
            self.assertEqual(main([str(ROOT / "examples" / "returns_policy.txt"), str(ans)]), 1)
            ans.write_text("Gift cards are not refundable.")
            self.assertEqual(main([str(ROOT / "examples" / "returns_policy.txt"), str(ans)]), 0)


if __name__ == "__main__":
    unittest.main()
