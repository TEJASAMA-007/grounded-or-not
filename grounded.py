"""Grounded or not: which claims in an AI answer does a reference document support?

Deterministic and dependency-free. The pipeline, in order:

  1. split the answer into claims (sentences, then clauses joined by "but", "plus", ";")
  2. for each claim, find the reference sentence that covers most of its content words
  3. run checks against that sentence, worst outcome first:
       contradicted  - same topic, but a different number, flipped negation,
                       or "all/every" where the reference limits the scope
       partial       - mostly matches, but adds a number, drops a condition the
                       reference attaches (e.g. "over $50"), or covers only part
       unsupported   - no reference sentence covers it
       supported     - the reference says this
  4. roll the claims up into one answer-level verdict

Design choice: for a support bot, calling a wrong claim "supported" is much worse than
a false alarm, so every rule errs toward flagging.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- vocabulary
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "for", "by", "with",
    "from", "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "this",
    "that", "these", "those", "you", "your", "we", "our", "us", "they", "their", "them",
    "will", "can", "may", "must", "should", "would", "could", "do", "does", "did", "have",
    "has", "had", "if", "so", "also", "within", "up", "into", "than", "then", "there",
    "here", "about", "after", "before", "per", "i", "me", "my", "just", "please", "yes",
    "get", "gets", "go", "goes", "back", "which", "who", "what", "when", "how", "s",
}
NEGATIONS = {
    "not", "no", "never", "cannot", "can't", "won't", "isn't", "aren't", "doesn't",
    "don't", "didn't", "without", "none", "nor", "non",
}
# Words that limit a statement's scope. If the reference has one and the claim drops it,
# the claim is broader than the reference.
LIMITERS = {
    "most", "some", "only", "over", "under", "above", "below", "least", "except",
    "unless", "excluding", "selected", "certain",
}
# Words that widen a claim to everything. Clash with a limiter -> contradiction.
UNIVERSALS = {"all", "every", "any", "always", "anything", "everything", "everyone"}

WORD_NUMBERS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "twelve": "12",
    "fourteen": "14", "fifteen": "15", "twenty": "20", "thirty": "30", "sixty": "60",
    "ninety": "90",
}
# Small, explicit paraphrase table applied before tokenising. Deliberately tiny and
# visible: it fixes common support-desk paraphrases, and the held-out evaluation
# shows what it does not cover.
SYNONYMS = [
    (r"\bmoney back\b", "refund"),
    (r"\breimburse(?:d|ment)?\b", "refund"),
    (r"\b(?:a|one) month\b", "30 days"),
    (r"\b(?:a|one) week\b", "7 days"),
    (r"\bsend (?:it |them )?back\b", "return"),
    (r"\bfree of charge\b", "free"),
    (r"\bat no cost\b", "free"),
    (r"\bpurchases?\b", "orders"),
    (r"\bbought\b", "ordered"),
]

SUPPORTED_AT = 0.75   # share of claim content words found in the evidence
PARTIAL_AT = 0.40

CLAIM_SPLIT = re.compile(
    r";\s*|,?\s+but\s+|,\s*(?:plus|however|although|while|and also)\s+|\s+plus\s+", re.I
)
LEADING_FILLER = re.compile(r"^(?:and|also|plus|but|however|so|then)\s+", re.I)


# ---------------------------------------------------------------- text helpers
def split_sentences(text: str) -> list[str]:
    """Split on . ! ? or newlines; '$4.99' stays whole."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip(" -*\t") for p in parts if p and p.strip(" -*\t.")]


def split_clauses(sentence: str) -> list[str]:
    parts = [LEADING_FILLER.sub("", p.strip(" ,.")) for p in CLAIM_SPLIT.split(sentence)]
    return [p for p in parts if len(p.split()) >= 2]


def _normalise(text: str) -> str:
    text = text.lower()
    for pattern, repl in SYNONYMS:
        text = re.sub(pattern, repl, text)
    return text


def tokens(text: str) -> list[str]:
    words = re.findall(r"\$?[a-z0-9]+(?:[.'-][a-z0-9]+)*%?", _normalise(text))
    return [WORD_NUMBERS.get(w, w) for w in words]


def _stem(word: str) -> str:
    for suffix in ("able", "ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _is_number(word: str) -> bool:
    return bool(re.fullmatch(r"\$?\d+(?:\.\d+)?%?", word))


def content_words(text: str) -> set[str]:
    return {
        _stem(w) for w in tokens(text)
        if w not in STOPWORDS and w not in NEGATIONS and w not in UNIVERSALS
        and w not in LIMITERS and not _is_number(w)
    }


def numbers(text: str) -> set[str]:
    return {w.lstrip("$") for w in tokens(text) if _is_number(w)}


def negated(text: str) -> bool:
    return any(w in NEGATIONS for w in tokens(text))


def word_set(text: str) -> set[str]:
    return set(tokens(text))


def coverage(claim_words: set[str], text: str) -> float:
    return len(claim_words & content_words(text)) / len(claim_words) if claim_words else 0.0


# ---------------------------------------------------------------- core check
@dataclass
class ClaimResult:
    claim: str
    verdict: str
    coverage: float
    evidence: str | None
    reason: str
    not_in_reference: list[str] = field(default_factory=list)


def _stems(text: str) -> set[str]:
    """All stemmed words, including limiters like 'eligible' (unlike content_words)."""
    return {_stem(w) for w in tokens(text) if w not in STOPWORDS and w not in NEGATIONS}


def _closest_clause(claim: str, sentence: str) -> str:
    """The clause of the evidence sentence the claim actually talks about.
    Ties go to the clause whose polarity differs from the claim: when unsure, flag."""
    clauses = split_clauses(sentence) or [sentence]
    claim_stems = _stems(claim)
    return max(
        clauses,
        key=lambda c: (len(claim_stems & _stems(c)), negated(c) != negated(claim)),
    )


def check_claim(claim: str, ref_sentences: list[str]) -> ClaimResult:
    claim_words = content_words(claim)
    if not claim_words or not ref_sentences:
        return ClaimResult(claim, "unsupported", 0.0, None, "nothing to compare")

    # Best sentence by coverage; ties broken by how much of the sentence the claim uses
    # (prefers the most specific match).
    best = max(
        ref_sentences,
        key=lambda s: (coverage(claim_words, s), coverage(content_words(s), claim)),
    )
    cov = round(coverage(claim_words, best), 2)
    missing_words = sorted(claim_words - content_words(best))
    c_nums, r_nums = numbers(claim), numbers(best)
    extra_nums = sorted(c_nums - r_nums)

    if cov < PARTIAL_AT:
        return ClaimResult(claim, "unsupported", cov, None,
                           "no reference sentence covers this", missing_words + extra_nums)

    if cov >= SUPPORTED_AT:
        if c_nums and r_nums and not (c_nums & r_nums):
            return ClaimResult(claim, "contradicted", cov, best,
                               f"reference says {sorted(r_nums)}, answer says {sorted(c_nums)}")
        clause = _closest_clause(claim, best)
        if negated(claim) != negated(clause):
            return ClaimResult(claim, "contradicted", cov, best, "opposite polarity (negation)")
        ref_limits = word_set(best) & LIMITERS
        if word_set(claim) & UNIVERSALS and ref_limits:
            return ClaimResult(claim, "contradicted", cov, best,
                               f"claims everything; reference limits it ({', '.join(sorted(ref_limits))})")

    if extra_nums:
        return ClaimResult(claim, "partial", cov, best, "adds numbers the reference doesn't have",
                           missing_words + extra_nums)
    if cov < SUPPORTED_AT:
        return ClaimResult(claim, "partial", cov, best, "only part of the claim is in the reference",
                           missing_words)

    dropped = sorted((r_nums - c_nums) | ((word_set(best) & LIMITERS) - word_set(claim)))
    if dropped and _drops_condition(claim, best, dropped):
        return ClaimResult(claim, "partial", cov, best,
                           f"drops a condition the reference attaches: {', '.join(dropped)}")
    return ClaimResult(claim, "supported", cov, best, "matches reference")


def _drops_condition(claim: str, evidence: str, dropped: list[str]) -> bool:
    """A dropped number/limiter only matters if it qualifies the part the claim talks
    about, i.e. it sits in the evidence clause closest to the claim."""
    clause = _closest_clause(claim, evidence)
    clause_tokens = word_set(clause) | numbers(clause)
    return any(d in clause_tokens for d in dropped)


# ---------------------------------------------------------------- answer level
@dataclass
class Report:
    verdict: str
    groundedness: float
    claims: list[ClaimResult]
    missing_facts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["claims"] = [asdict(c) for c in self.claims]
        return d


def find_missing(answer: str, required_facts: list[str]) -> list[str]:
    have = content_words(answer) | numbers(answer)
    missing = []
    for fact in required_facts:
        need = content_words(fact) | numbers(fact)
        if need and len(need & have) / len(need) < SUPPORTED_AT:
            missing.append(fact)
    return missing


def overall(claims: list[ClaimResult]) -> tuple[str, float]:
    if not claims:
        return "empty", 0.0
    verdicts = [c.verdict for c in claims]
    score = round(verdicts.count("supported") / len(verdicts), 2)
    if "contradicted" in verdicts:
        return "contradicts reference", score
    if all(v == "supported" for v in verdicts):
        return "grounded", score
    if any(v in ("supported", "partial") for v in verdicts):
        return "partially grounded", score
    return "ungrounded", score


def check(reference: str, answer: str, required_facts: list[str] | None = None) -> Report:
    ref_sentences = split_sentences(reference)
    claims = [
        check_claim(clause, ref_sentences)
        for sentence in split_sentences(answer)
        for clause in (split_clauses(sentence) or [sentence])
    ]
    verdict, score = overall(claims)
    return Report(verdict, score, claims, find_missing(answer, required_facts or []))


# ---------------------------------------------------------------- evaluation
LABELS = ["supported", "partial", "unsupported", "contradicted"]


def evaluate(path: Path) -> dict:
    """Score claim-level predictions against hand labels in a JSON file."""
    data = json.loads(path.read_text())
    reference = (path.parent / data["reference"]).read_text()
    ref_sentences = split_sentences(reference)
    matrix = {gold: {pred: 0 for pred in LABELS} for gold in LABELS}
    errors = []
    for row in data["claims"]:
        got = check_claim(row["claim"], ref_sentences).verdict
        matrix[row["label"]][got] += 1
        if got != row["label"]:
            errors.append({"claim": row["claim"], "expected": row["label"], "got": got})
    total = len(data["claims"])
    correct = sum(matrix[l][l] for l in LABELS)
    # The costly mistake: something wrong or invented gets a pass.
    bad = sum(1 for r in data["claims"] if r["label"] in ("unsupported", "contradicted"))
    passed_bad = matrix["unsupported"]["supported"] + matrix["contradicted"]["supported"]
    return {
        "name": data["name"], "total": total, "accuracy": round(correct / total, 2),
        "wrong_claims": bad, "wrong_claims_passed_as_supported": passed_bad,
        "matrix": matrix, "errors": errors,
    }


def format_eval(result: dict) -> str:
    lines = [f"{result['name']}: {result['total']} claims, accuracy {result['accuracy']:.0%}, "
             f"wrong claims passed as supported: {result['wrong_claims_passed_as_supported']}"
             f"/{result['wrong_claims']}",
             "  gold \\ predicted  " + "  ".join(f"{l[:5]:>5}" for l in LABELS)]
    for gold in LABELS:
        lines.append(f"  {gold:17}" + "  ".join(f"{result['matrix'][gold][p]:>5}" for p in LABELS))
    for e in result["errors"]:
        lines.append(f"  MISS expected {e['expected']}, got {e['got']}: {e['claim']}")
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI
def format_report(report: Report) -> str:
    lines = [f"ANSWER: {report.verdict}  (groundedness {report.groundedness:.0%})"]
    for r in report.claims:
        lines.append(f"  [{r.verdict.upper():12}] {r.claim}")
        lines.append(f"      {r.reason} (coverage {r.coverage})")
        if r.not_in_reference:
            lines.append(f"      not in reference: {', '.join(r.not_in_reference)}")
        if r.evidence:
            lines.append(f"      evidence: {r.evidence}")
    if report.missing_facts:
        lines.append("  required facts the answer left out:")
        lines += [f"    - {f}" for f in report.missing_facts]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Check which claims in an AI answer a reference supports.")
    p.add_argument("reference", nargs="?", help="reference text file")
    p.add_argument("answer", nargs="?", help="AI answer text file")
    p.add_argument("--require", action="append", default=[], help="fact the answer must include (repeatable)")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.add_argument("--examples", action="store_true", help="run the example answers")
    p.add_argument("--eval", action="store_true", help="score against the labelled claim sets")
    args = p.parse_args(argv)

    if args.examples:
        cases = json.loads((HERE / "examples" / "cases.json").read_text())
        policy = (HERE / "examples" / "returns_policy.txt").read_text()
        for case in cases:
            print(f"=== {case['name']} ===")
            print(format_report(check(policy, case["answer"], case.get("required_facts"))) + "\n")
        return 0
    if args.eval:
        for name in ("dev_set.json", "held_out_set.json"):
            print(format_eval(evaluate(HERE / "eval" / name)) + "\n")
        return 0
    if not (args.reference and args.answer):
        p.error("give a reference file and an answer file, or use --examples / --eval")

    report = check(Path(args.reference).read_text(), Path(args.answer).read_text(), args.require)
    print(json.dumps(report.to_dict(), indent=2) if args.json else format_report(report))
    return 0 if report.verdict == "grounded" and not report.missing_facts else 1


if __name__ == "__main__":
    sys.exit(main())
