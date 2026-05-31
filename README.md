# evals

A tiny, honest LLM evaluation harness in one file you can read top to bottom.

It exists to make one point that quietly wrecks a lot of eval dashboards: **exact-match scoring undercounts correct answers, an LLM judge recovers most of them, but the judge is itself a model and has to be validated against ground truth before you trust a single number it produces.**

One Python file, `evals.py`, no dependencies. It ships with a small built-in QA set and a deterministic mock model so it runs offline with zero setup. Set `ANTHROPIC_API_KEY` and it uses Claude as the judge (and optionally as the model under test) for real.

```bash
python3 evals.py
```

## what it shows

The harness scores the same set of answers three ways, then grades the judge against human gold labels:

```
1. SCORECARD  (same answers, three scorers)
  exact_match                   7/14  =   50.0%   95% CI [26.8%, 73.2%]
  contains                      9/14  =   64.3%   95% CI [38.8%, 83.7%]
  judge: heuristic              9/14  =   64.3%   95% CI [38.8%, 83.7%]
  (human gold, true rate)      10/14  =   71.4%

3. BUT IS THE JUDGE ANY GOOD?  (validate it against gold)
  Judge accuracy vs human gold: 92.9%
  Precision: 100.0%   Recall: 90.0%
  Where the judge and the human disagree:
    - judge said INCORRECT, human said right
      Q: Who wrote Romeo and Juliet?  (model said 'Shakespeare')
```

Read that top to bottom and the argument is right there in the numbers:

1. **Exact match lies low.** It scores the model at 50% when the true rate is 71%, because it punishes correct-but-rephrased answers ("Jupiter is the largest planet" is marked wrong against the reference "Jupiter").
2. **The judge recovers most of the gap**, pulling the measured rate up to 64%, close to the truth.
3. **But the judge is not perfect.** Validated against human gold it lands at 93% accuracy, missing the "Shakespeare" vs "William Shakespeare" case. So its score ships with a known error rate, not blind trust.

## three opinions in the code, on purpose

- **a rate with no interval is a vibe, not a measurement.** Every score reports a 95% Wilson interval, which behaves sensibly near 0 and 1 where the naive normal interval falls apart. On n=14 the intervals are wide, and that honesty is the point.
- **the judge is a model too.** The most common eval mistake is treating an LLM judge as ground truth. Here the judge gets graded against human labels, with the disagreements printed by name.
- **offline by default, honest about it.** With no API key the judge is a transparent token-overlap heuristic, labeled as a heuristic everywhere so nobody confuses its score for Claude's. With a key, the real `claude-opus-4-8` judge slots in behind the same interface.

## what I would add next

A second model under test and a proper A/B comparison of two systems with a significance test, multi-judge ensembling to measure judge-vs-judge agreement, and a calibration plot for judge confidence. The structure is built to take them.

## who

Ishrak Iltut. Senior Technical PM at AWS Applied AI, where designing eval studies for agentic systems was part of the day job. This is the small, readable version of how I think about measuring a model honestly. Companion project: [Growth-Lab](https://github.com/iltutishrak/Growth-Lab).

MIT.
