# Grounded or not

A support assistant answers customers from a policy document, and sometimes adds things the
policy never says. This tool takes the policy and the answer and says, claim by claim, what
the policy backs up and what it doesn't, with the sentence it used as evidence.

Plain Python 3.10+, standard library only, no API keys.

```bash
python -m unittest -v            # 14 tests
python grounded.py --examples    # the example answers, with verdicts and evidence
python grounded.py --eval        # accuracy on two hand-labelled claim sets
```

Check your own answer:

```bash
python grounded.py examples/returns_policy.txt answer.txt
python grounded.py examples/returns_policy.txt answer.txt --require "items must be unused" --json
```

The CLI exits with code `1` unless the answer is fully grounded and has every `--require`d
fact, so it can block a bad answer in a pipeline.

## What it says

```text
=== in_between ===
ANSWER: partially grounded  (groundedness 67%)
  [SUPPORTED   ] Return shipping is free for orders over $50
      evidence: Return shipping is free for orders over $50.
  [SUPPORTED   ] Refunds are issued to the original payment method within 5 business days
      evidence: Refunds are issued to the original payment method within 5 business days after we receive the item.
  [UNSUPPORTED ] a 10% discount code for your next order
      not in reference: code, discount, next, 10%

=== drops_a_condition ===
ANSWER: contradicts reference  (groundedness 0%)
  [CONTRADICTED] Return shipping is free for all orders
      claims everything; reference limits it (over)
      evidence: Return shipping is free for orders over $50.
```

Each claim gets one of four verdicts:

| Verdict | Meaning | Example against the returns policy |
|---|---|---|
| `supported` | the policy says this | "Gift cards are not refundable." |
| `partial` | mostly there, but drops a condition, adds a detail, or covers only part | "Return shipping is free." (policy: only over $50) |
| `unsupported` | nothing in the policy covers it | "We offer a lifetime warranty." |
| `contradicted` | same topic, but the policy says otherwise | "Gift cards are refundable." / "60 days" vs 30 |

The whole answer is then `grounded`, `partially grounded`, `ungrounded` or
`contradicts reference`, with a groundedness score (share of supported claims).

## How it works

1. **Claims.** Split the answer into sentences, then into clauses at `but`, `plus`, `;`.
   "Refunds take 5 days, plus a 10% code" is two claims, so a true half can't hide a false one.
2. **Evidence.** For each claim, pick the policy sentence that contains the largest share of
   the claim's content words (stop words removed, light stemming, a small paraphrase table
   like "money back" → "refund", "a month" → "30 days"). That share is the **coverage**.
3. **Checks**, in order of how bad the mistake would be:
   - a **different number** on the same topic, a **flipped negation**, or **"all/every"**
     where the policy says "most/only/over" → `contradicted`
   - a number the policy doesn't have, or coverage between 0.40 and 0.75 → `partial`
   - a **condition the policy attaches that the claim drops** ("over $50") → `partial`
   - coverage under 0.40 → `unsupported`

Negation is checked against the *clause* the claim is about, not the whole sentence. The
policy says "Sale items can be exchanged **but are not** eligible for a refund", so
"Sale items can be exchanged" is supported and "Sale items are eligible for a refund" is a
contradiction.

**One deliberate bias:** for a support bot, passing a wrong claim as "supported" is far worse
than a false alarm, because a customer acts on it. So every rule leans toward flagging, and the
number I track is *wrong claims passed as supported*, not just accuracy.

## Did it work? (checking my own work)

Two hand-labelled sets of single claims, in `eval/`:

| Set | Claims | Accuracy | Wrong claims passed as supported |
|---|---|---|---|
| **Dev**: returns policy, used while writing the rules | 24 | 100% | 0 / 11 |
| **Held-out**: a different policy (subscriptions), written *after* the rules were frozen and run once | 18 | **83%** | **0 / 9** |

The dev score is inflated because I tuned the rules on it. The held-out set is the honest
number: a new document, new wording, and no changes made after seeing the result. The tests
assert that neither set ever passes a wrong claim as supported, but they do **not** assert the
held-out accuracy, because fixing rules until that number goes up would turn it into a
second dev set.

The three held-out misses, all on the cautious side:

| Claim | Expected | Got | Why |
|---|---|---|---|
| "...within **two weeks** of buying it, you get a full refund." | supported | partial | "two weeks" ≠ "14 days": the paraphrase table doesn't cover it |
| "Your **data is kept** for 90 days while the account is **paused**." | supported | partial | reworded sentence; word overlap drops below the threshold |
| "Cancelling ends your access **immediately**." | contradicted | partial | the contradiction is in meaning ("immediately" vs "until the end of the period"), with no number or "not" to catch |

## Where it gets it wrong

- **Meaning without shared words.** It matches words, not meaning. Paraphrases outside the small
  synonym table get flagged (false alarms), and contradictions that use no number or negation
  ("immediately" vs "until the period ends") come out as `partial`, not `contradicted`.
- **The paraphrase table is hand-made** and support-desk specific. It helps here and would need
  extending for another domain.
- **Facts spread across sentences.** A claim that combines two policy sentences is compared with
  one of them, so it can be marked partial even when both halves are true.
- **Thresholds** (0.75 / 0.40) were picked on the dev set; 42 labelled claims is too few to
  claim they're optimal.

## What I'd change next

Put a small natural-language-inference model (or an embedding similarity check) *behind* these
rules, not instead of them. The deterministic rules stay as a fast, explainable first pass that
catches number changes, flipped negations and dropped conditions; the model handles only the
claims the rules mark `partial`, which is exactly where the held-out misses are. Then I'd grow
the held-out set with real assistant answers, because the claims I write myself are easier
than what a real model produces.

## Files

```text
grounded.py                  the checker (library + CLI)
examples/returns_policy.txt  reference used by the examples and dev set
examples/subscription_policy.txt  reference for the held-out set
examples/cases.json          example answers with expected verdicts
eval/dev_set.json            24 labelled claims (used for tuning)
eval/held_out_set.json       18 labelled claims (not used for tuning)
tests/test_grounded.py       14 tests: examples, one per rule, parsing, evaluation, CLI
.github/workflows/tests.yml  runs the tests and the evaluation on every push
```
