"""
evals.py

A tiny, honest LLM evaluation harness in one file you can read top to bottom.

It exists to make one point that quietly wrecks a lot of eval dashboards:

    exact-match scoring undercounts correct answers,
    an LLM-as-judge recovers most of them,
    but the judge itself is a model and has to be validated against ground truth
    before you trust a single number it produces.

So this harness does three things, in order:

  1. runs a model over a small QA set and scores it three ways
     (exact match, substring contains, and an LLM judge)
  2. shows the gap between exact match and the judge, which is where naive evals
     silently lie about how good a model is
  3. validates the judge against gold labels, because a judge you have not checked
     is just a second unverified model stacked on the first

No dependencies. Pure standard library. It ships with a small built-in dataset
and a deterministic mock model so it runs offline with zero setup. Set
ANTHROPIC_API_KEY and it will use Claude as the judge (and optionally as the
model under test) for real.

    python3 evals.py

Go read the code.
"""

from __future__ import annotations

import math
import os
import re
import string
from dataclasses import dataclass


# ============================================================================ #
#  PART 0 - THE DATA
#
#  Fourteen short factual questions. For each one we keep the question, the
#  reference answer, the answer our mock model gives, and a GOLD label: is the
#  mock model's answer actually correct, judged by a human (me)? That gold label
#  is the whole trick. It lets us grade not just the model but the JUDGE, by
#  asking whether the judge's PASS/FAIL agrees with the human ground truth.
# ============================================================================ #

@dataclass(frozen=True)
class Item:
    q: str            # the question
    ref: str          # reference / canonical answer
    answer: str       # what the mock model said
    gold: bool        # is `answer` actually correct, per human judgment


DATASET = [
    Item("What is the capital of Australia?", "Canberra", "Canberra", True),
    Item("Who wrote Pride and Prejudice?", "Jane Austen", "Jane Austen", True),
    Item("What is the chemical symbol for gold?", "Au", "Au", True),
    Item("What is the speed of light in meters per second?", "299792458",
         "299,792,458 m/s", True),                                   # right, but formatted
    Item("What is the largest planet in our solar system?", "Jupiter",
         "Jupiter is the largest planet", True),                     # right, but verbose
    Item("In what year did World War II end?", "1945", "1945", True),
    Item("Who wrote Romeo and Juliet?", "William Shakespeare",
         "Shakespeare", True),                                       # right, but partial name
    Item("What is the boiling point of water at sea level in Celsius?", "100",
         "100 degrees Celsius", True),                               # right, with units
    Item("What is the capital of Canada?", "Ottawa", "Toronto", False),   # wrong
    Item("What is the square root of 144?", "12", "14", False),           # wrong
    Item("Who painted the Mona Lisa?", "Leonardo da Vinci",
         "Leonardo da Vinci", True),
    Item("How many continents are there?", "7", "There are five continents", False),  # wrong
    Item("What is the currency of Japan?", "Yen", "The Japanese yen", True),   # right, verbose
    Item("What is the tallest mountain on Earth?", "Mount Everest", "K2", False),  # wrong
]


# ============================================================================ #
#  PART 1 - THE MODEL UNDER TEST
#
#  Offline, the "model" just returns the canned answer from the dataset, which
#  is what lets the whole thing run with no key while still producing a realistic
#  spread of right, right-but-phrased-differently, and wrong. With a key, you can
#  point it at Claude instead and the same scorers apply.
# ============================================================================ #

def mock_model(item: Item) -> str:
    return item.answer


def claude_model(item: Item) -> str:
    """Answer the question with Claude. Only used if a key is present."""
    text = ask_claude(
        system="Answer the question as briefly as possible. Answer only, no preamble.",
        user=item.q,
    )
    return text if text is not None else item.answer


# ============================================================================ #
#  PART 2 - THE SCORERS
#
#  Three ways to decide if an answer is correct, in increasing order of how much
#  they forgive. The point of running all three is to SEE the disagreement.
# ============================================================================ #

def normalize(s: str) -> str:
    s = s.lower().strip()
    s = s.replace(",", "")
    s = re.sub(r"\b(degrees?|celsius|m/s|meters per second)\b", "", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", s).strip()


def exact_match(item: Item, output: str) -> bool:
    """Strictest. The normalized strings have to be equal."""
    return normalize(output) == normalize(item.ref)


def contains(item: Item, output: str) -> bool:
    """Looser. The reference appears somewhere in the output."""
    return normalize(item.ref) in normalize(output)


def heuristic_judge(item: Item, output: str) -> bool:
    """Offline stand-in for an LLM judge: does the output contain enough of the
    reference's content words to count as correct? This is deliberately simple,
    and it is NOT a real semantic judge. It is labeled as a heuristic everywhere
    so nobody mistakes its score for Claude's."""
    ref_tokens = set(normalize(item.ref).split())
    out_tokens = set(normalize(output).split())
    if not ref_tokens:
        return False
    recall = len(ref_tokens & out_tokens) / len(ref_tokens)
    return recall >= 0.6


def claude_judge(item: Item, output: str) -> bool:
    """Real LLM-as-judge. Claude decides if the answer is correct given the
    question and reference, returning a single token we parse."""
    verdict = ask_claude(
        system=(
            "You are grading a short answer. Given the question, the reference "
            "answer, and a candidate answer, decide if the candidate is correct. "
            "A candidate is correct if it conveys the same fact as the reference, "
            "even if phrased differently or more verbosely. Reply with exactly "
            "one word: CORRECT or INCORRECT."
        ),
        user=f"Question: {item.q}\nReference: {item.ref}\nCandidate: {output}",
    )
    if verdict is None:
        return heuristic_judge(item, output)
    return "CORRECT" in verdict.upper()


def judge(item: Item, output: str) -> bool:
    """Use Claude as the judge if a key is set, otherwise the heuristic."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return claude_judge(item, output)
    return heuristic_judge(item, output)


# ============================================================================ #
#  PART 3 - STATISTICS
#
#  A rate with no interval is not a measurement, it is a vibe. Fourteen items is
#  a small n, so the Wilson interval (which behaves near 0 and 1, unlike the
#  naive normal one) keeps us honest about how little we actually know.
# ============================================================================ #

def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


# ============================================================================ #
#  PART 4 - THE RUN
# ============================================================================ #

@dataclass
class Scored:
    item: Item
    output: str
    exact: bool
    contains: bool
    judged: bool


def run(model=mock_model) -> list[Scored]:
    rows = []
    for item in DATASET:
        out = model(item)
        rows.append(Scored(
            item=item,
            output=out,
            exact=exact_match(item, out),
            contains=contains(item, out),
            judged=judge(item, out),
        ))
    return rows


def rate(flags: list[bool]) -> tuple[int, int, tuple[float, float]]:
    k, n = sum(flags), len(flags)
    return k, n, wilson_ci(k, n)


def validate_judge(rows: list[Scored]) -> dict:
    """Grade the judge against the human gold labels. This is the part most eval
    setups skip: treating the judge as if it were ground truth instead of one
    more fallible model. We report where the judge and the human disagree."""
    tp = fp = tn = fn = 0
    disagreements = []
    for r in rows:
        if r.judged and r.item.gold:
            tp += 1
        elif r.judged and not r.item.gold:
            fp += 1
            disagreements.append((r, "judge said CORRECT, human said wrong"))
        elif not r.judged and r.item.gold:
            fn += 1
            disagreements.append((r, "judge said INCORRECT, human said right"))
        else:
            tn += 1
    n = len(rows)
    accuracy = (tp + tn) / n if n else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "disagreements": disagreements,
    }


# ============================================================================ #
#  MAIN - run it and read the gap
# ============================================================================ #

def banner(title: str) -> None:
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def pct(x: float) -> str:
    return f"{x:.1%}"


def main() -> None:
    using_claude = bool(os.environ.get("ANTHROPIC_API_KEY"))
    judge_name = "Claude" if using_claude else "heuristic (no API key set)"

    rows = run(mock_model)

    banner("1. SCORECARD  (same answers, three scorers)")
    for label, flags in [
        ("exact_match", [r.exact for r in rows]),
        ("contains",    [r.contains for r in rows]),
        (f"judge: {judge_name}", [r.judged for r in rows]),
    ]:
        k, n, (lo, hi) = rate(flags)
        print(f"  {label:<28} {k:>2}/{n}  =  {pct(k/n):>6}   95% CI [{pct(lo)}, {pct(hi)}]")
    k_gold = sum(r.item.gold for r in rows)
    print(f"  {'(human gold, true rate)':<28} {k_gold:>2}/{len(rows)}  =  {pct(k_gold/len(rows)):>6}")

    banner("2. THE GAP  (where exact match lies)")
    print("  Answers that are correct (gold) but exact-match marks WRONG:\n")
    for r in rows:
        if r.item.gold and not r.exact:
            print(f"    Q: {r.item.q}")
            print(f"       ref: {r.item.ref!r}   model: {r.output!r}")
    print("\n  Exact match punishes correct-but-rephrased answers. On this set it "
          f"\n  scores the model at {pct(sum(r.exact for r in rows)/len(rows))}, when the true rate is "
          f"{pct(k_gold/len(rows))}. That gap is the\n  bug in a lot of real eval pipelines.")

    banner("3. BUT IS THE JUDGE ANY GOOD?  (validate it against gold)")
    v = validate_judge(rows)
    c = v["confusion"]
    print(f"  Judge accuracy vs human gold: {pct(v['accuracy'])}")
    print(f"  Precision: {pct(v['precision'])}   Recall: {pct(v['recall'])}")
    print(f"  Confusion: TP={c['tp']} FP={c['fp']} TN={c['tn']} FN={c['fn']}")
    if v["disagreements"]:
        print("\n  Where the judge and the human disagree:")
        for r, why in v["disagreements"]:
            print(f"    - {why}")
            print(f"      Q: {r.item.q}  (model said {r.output!r})")
    print("\n  Takeaway: the judge recovers most of what exact match throws away, "
          "\n  but it is not perfect, so its score ships with a known error rate, "
          "\n  not blind trust. An unvalidated judge is just a second guess.")


if __name__ == "__main__":
    main()


# ============================================================================ #
#  Claude plumbing, kept at the bottom so the logic above reads clean.
# ============================================================================ #

def ask_claude(system: str, user: str) -> str | None:
    """Call Claude if a key and the SDK are both available, else return None so
    callers fall back to the offline path."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
    except ImportError:
        return None
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model="claude-opus-4-8",
        max_tokens=16,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
    )
    return "".join(b.text for b in msg.content if b.type == "text").strip()
