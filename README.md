# Grounded or not

A small checker that compares an AI answer against a reference document and says,
claim by claim, whether the document backs it up.

No API keys and no dependencies: plain Python 3.10+ standard library.

## Run it

```bash
python -m unittest -v          # run the tests (one command)
python grounded.py --examples  # show the verdicts for every example case
```

Check your own files:

```bash
python grounded.py policy.txt answer.txt
python grounded.py policy.txt answer.txt --require "items must be unused" --json
```

## How it works

1. Split the reference and the answer into sentences. Each answer sentence is one claim.
2. For each claim, find the reference sentence that covers the most of its content words
   (stop words removed, light stemming so `refunds` matches `refund`). That share is the
   **coverage**.
3. Decide a verdict:

| Verdict | Rule |
|---|---|
| `supported` | coverage ≥ 0.75 and every number in the claim is in the evidence |
| `partial` | coverage 0.40–0.75, or the claim adds numbers the evidence doesn't have |
| `unsupported` | coverage < 0.40 |
| `contradicted` | coverage ≥ 0.75 but a different number (30 vs 60 days) or flipped negation |

Each verdict comes with the matching reference sentence as evidence and a short reason,
so a person can check it.

**Stretch:** `--require` takes facts the answer must include and lists the ones it left out.

## Example cases

All in `examples/cases.json`, checked against `examples/policy.txt` (a returns policy):

- **supported** – restates the 30-day window and refund timing
- **unsupported** – invents a lifetime warranty and opening hours
- **in between** – correct refund timing, plus an invented 10% discount code → `partial`
- **contradicts** – says 60 days instead of 30, and that gift cards are refundable
- **off topic** – talks about headphone colours
- **missing fact** – correct, but leaves out "items must be unused"

`tests/test_grounded.py` runs every case and asserts the expected verdicts, plus a few edge
cases (decimals like `$4.99`, empty answers, evidence pointing at the right sentence).

## Where it gets it wrong

I probed it with answers designed to break it:

| Answer | Got | Should be | Why |
|---|---|---|---|
| "You can get your money back within a month." | unsupported | supported | Paraphrase: it matches words, not meaning ("money back" ≠ "refund", "a month" ≠ "30 days"). |
| "Return shipping is free for **all** orders." | supported | contradicted | It checks that the claim's words are in the reference, not that the reference's conditions ("over $50") are kept. Dropping a condition looks like a match. |
| "Return within 30 days, but refunds take 30 business days." | supported | partial | One long sentence holds two claims; the number 30 matches in the first half and hides the wrong second half. |

## What I'd change

The biggest gap is dropped conditions: an answer that says "free for all orders" when the
policy says "over $50" is the most dangerous kind of wrong for a support bot, and this checker
calls it supported. Next I'd add a reverse check: for the matched reference sentence, flag
any condition words or numbers it has that the claim dropped (e.g. `over $50`, `unused`,
`most`). After that, I'd split claims on clauses (`but`, `and`, `plus`) rather than only
sentences, and for paraphrase, swap the word overlap for an NLI or embedding model, keeping
these deterministic checks as a fast first pass.
