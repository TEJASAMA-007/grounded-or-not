import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grounded import check, split_sentences  # noqa: E402

POLICY = (ROOT / "examples" / "policy.txt").read_text()
CASES = json.loads((ROOT / "examples" / "cases.json").read_text())


class ExampleCases(unittest.TestCase):
    def test_each_case_gets_expected_verdicts(self):
        for case in CASES:
            with self.subTest(case=case["name"]):
                report = check(POLICY, case["answer"], case.get("required_facts"))
                verdicts = [c.verdict for c in report.claims]
                self.assertEqual(verdicts, case["expected"], case["name"])
                if "expected_missing" in case:
                    self.assertEqual(report.missing_facts, case["expected_missing"])


class EdgeCases(unittest.TestCase):
    def test_decimal_numbers_do_not_split_sentences(self):
        self.assertEqual(split_sentences("It costs $4.99 today. Done."), ["It costs $4.99 today.", "Done."])

    def test_empty_answer_has_no_claims(self):
        self.assertEqual(check(POLICY, "").claims, [])

    def test_supported_claim_points_to_its_evidence(self):
        claim = check(POLICY, "Return shipping is free for orders over $50.").claims[0]
        self.assertEqual(claim.verdict, "supported")
        self.assertIn("orders over $50", claim.evidence)


if __name__ == "__main__":
    unittest.main()
