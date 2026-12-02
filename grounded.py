"""Grounded or not: check which claims in an AI answer a reference document supports.

Deterministic, no external APIs. Each sentence of the answer is treated as one claim,
matched against the most similar reference sentence, and given one verdict:

  supported     - the reference says this
  partial       - some of it is in the reference, some isn't
  unsupported   - the reference doesn't say this
  contradicted  - the reference says something close to it, but with a different
                  number or the opposite polarity (e.g. "is" vs "is not")
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "for", "by",
    "with", "from", "as", "is", "are", "was", "were", "be", "been", "being", "it",
    "its", "this", "that", "these", "those", "you", "your", "we", "our", "us", "they",
    "their", "them", "will", "can", "may", "must", "should", "would", "could", "do",
    "does", "did", "have", "has", "had", "if", "so", "also", "any", "all", "within",
    "up", "into", "than", "then", "there", "here", "about", "after", "before", "per",
    "i", "me", "my", "just", "only", "please", "yes",
}
NEGATIONS = {
    "not", "no", "never", "cannot", "can't", "won't", "isn't", "aren't", "doesn't",
    "don't", "didn't", "without", "none", "nor",
}
WORD_NUMBERS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
    "twelve": "12", "fourteen": "14", "fifteen": "15", "twenty": "20", "thirty": "30",
    "forty-five": "45", "sixty": "60", "ninety": "90",
}

# Thresholds on "coverage": the share of a claim's content words found in the best
# matching reference sentence.
SUPPORTED_AT = 0.75
PARTIAL_AT = 0.40


@dataclass
class ClaimResult:
    claim: str
    verdict: str
    coverage: float
    evidence: str | None
    reason: str


@dataclass
class Report:
    claims: list[ClaimResult]
    missing_facts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"claims": [asdict(c) for c in self.claims], "missing_facts": self.missing_facts}


def split_sentences(text: str) -> list[str]:
    """Split on . ! ? or newlines. Decimals like 4.99 are kept together."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip(" -*\t") for p in parts if p and p.strip(" -*\t.")]


def _stem(word: str) -> str:
    """Very light stemming so 'refunds'/'refunded'/'refund' match."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9$%]+(?:[.'-][a-z0-9]+)*", text.lower())
    return [WORD_NUMBERS.get(w, w) for w in words]


def content_words(text: str) -> set[str]:
    return {
        _stem(w) for w in tokens(text)
        if w not in STOPWORDS and w not in NEGATIONS and not _is_number(w)
    }


def _is_number(word: str) -> bool:
    return bool(re.fullmatch(r"\$?\d+(?:\.\d+)?%?", word))


def numbers(text: str) -> set[str]:
    """Numbers as written, normalised: '$50' -> '50', '10%' stays '10%'."""
    return {w.lstrip("$") for w in tokens(text) if _is_number(w)}


def is_negated(text: str) -> bool:
    return any(w in NEGATIONS for w in tokens(text))


def _coverage(claim_words: set[str], ref_sentence: str) -> float:
    if not claim_words:
        return 0.0
    return len(claim_words & content_words(ref_sentence)) / len(claim_words)


def check_claim(claim: str, ref_sentences: list[str]) -> ClaimResult:
    claim_words = content_words(claim)
    if not claim_words or not ref_sentences:
        return ClaimResult(claim, "unsupported", 0.0, None, "nothing to match against")

    best = max(ref_sentences, key=lambda s: _coverage(claim_words, s))
    cov = round(_coverage(claim_words, best), 2)
    claim_nums, ref_nums = numbers(claim), numbers(best)

    if cov < PARTIAL_AT:
        return ClaimResult(claim, "unsupported", cov, None, "no reference sentence covers this")

    # Same topic but a different number, or opposite polarity, means the answer
    # disagrees with the reference rather than just adding to it.
    if claim_nums and ref_nums and not (claim_nums & ref_nums) and cov >= SUPPORTED_AT:
        return ClaimResult(
            claim, "contradicted", cov, best,
            f"reference says {sorted(ref_nums)}, answer says {sorted(claim_nums)}",
        )
    if cov >= SUPPORTED_AT and is_negated(claim) != is_negated(best):
        return ClaimResult(claim, "contradicted", cov, best, "opposite polarity (negation)")

    extra_nums = claim_nums - ref_nums
    if cov >= SUPPORTED_AT and not extra_nums:
        return ClaimResult(claim, "supported", cov, best, "matches reference")
    reason = (
        f"numbers not in reference: {sorted(extra_nums)}" if extra_nums
        else "only part of the claim is in the reference"
    )
    return ClaimResult(claim, "partial", cov, best, reason)


def find_missing(answer: str, required_facts: list[str]) -> list[str]:
    """Required facts (short phrases) the answer never mentions."""
    answer_words = content_words(answer) | numbers(answer)
    missing = []
    for fact in required_facts:
        needed = content_words(fact) | numbers(fact)
        if needed and len(needed & answer_words) / len(needed) < SUPPORTED_AT:
            missing.append(fact)
    return missing


def check(reference: str, answer: str, required_facts: list[str] | None = None) -> Report:
    ref_sentences = split_sentences(reference)
    claims = [check_claim(c, ref_sentences) for c in split_sentences(answer)]
    return Report(claims, find_missing(answer, required_facts or []))


def format_report(report: Report) -> str:
    lines = []
    for r in report.claims:
        lines.append(f"[{r.verdict.upper():12}] {r.claim}")
        lines.append(f"    coverage={r.coverage}  {r.reason}")
        if r.evidence:
            lines.append(f"    evidence: {r.evidence}")
    if report.missing_facts:
        lines.append("Missing required facts:")
        lines += [f"  - {f}" for f in report.missing_facts]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Check which claims in an answer a reference supports.")
    p.add_argument("reference", nargs="?", help="path to the reference text file")
    p.add_argument("answer", nargs="?", help="path to the AI answer text file")
    p.add_argument("--require", action="append", default=[], help="a fact the answer must include (repeatable)")
    p.add_argument("--json", action="store_true", help="print JSON instead of text")
    p.add_argument("--examples", action="store_true", help="run the cases in examples/cases.json")
    args = p.parse_args(argv)

    if args.examples:
        cases = json.loads((Path(__file__).parent / "examples" / "cases.json").read_text())
        reference = (Path(__file__).parent / "examples" / "policy.txt").read_text()
        for case in cases:
            print(f"=== {case['name']} ===")
            print(format_report(check(reference, case["answer"], case.get("required_facts"))))
            print()
        return 0

    if not (args.reference and args.answer):
        p.error("give a reference file and an answer file, or use --examples")
    report = check(Path(args.reference).read_text(), Path(args.answer).read_text(), args.require)
    print(json.dumps(report.to_dict(), indent=2) if args.json else format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
