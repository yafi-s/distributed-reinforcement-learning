# What if an answer gets another 20 tokens?

**Exploratory follow-up chosen after seeing the results.** Two Race fits produced many answers without a stop token. A strict match needs a complete answer. This raises two separate questions. How often did the losing policy in a disagreement reach the length limit? Would extra time at evaluation convert those misses to hits?

## Fixed analysis

1. Keep all 20 seeds. On each of the six primary comparisons, pair each sampled answer across arms using question, seed and draw index. Exclude the greedy ticket. Count a win as +1 and a loss as −1. Split this signed count by whether the **incorrect** member reached the 20-token limit without a stop. Divide both sums by all paired sampled answers and express them in percentage points. They add to the original difference. This describes the fixed coupling and depends on it. It cannot identify the effect of changing the limit. Report the median paired difference and the range of means from dropping each seed in turn as sensitivity checks.
2. Reuse batches 0, 71 and 142, fixed for [software reproduction](qa-reproduce.md#refit-one-policy-or-the-full-comparison) before the full results were available. These contain 200 questions from the short, middle and long ends of the input ordering. They form a convenience sample. Re-evaluate the three primary arms at both budgets for all seeds, plus the frozen model at temperature one. Decode one greedy and four sampled answers for every question under each of the 121 settings.
3. Preserve the first 20 sampling uniforms exactly. For the next 20 use NumPy’s default generator with seed components `[92801, int(question_uid[:16], 16)]` and shape `(5, 20)`. Share these extra draws across arms and seeds. Check the first 20 tokens against the original action digest for every setting and batch. Require the same labels and lengths. Stop at the first EOS or at 40 tokens and use the same strict scoring rule. Keep all outcomes. Publish only numerical labels, lengths and digests.
4. Show how many sampled answers among the SQuAD questions lacked a stop at 20, how many became strict matches by 40 and how many still lacked a stop. Give sample-level changes and the Race minus Preselect means under both limits on those same questions. Retain the greedy and adversarial outputs for auditing. Use no hypothesis tests or claims of generalization from this small panel. A longer evaluation horizon leaves the training reward and learned model fixed.

## Which mistakes involved unfinished answers?

On the full SQuAD panel, Race trailed Preselect by 3.588 points at 192 updates. In 17,819 paired draws Preselect was correct and Race failed to stop. In 3,110 it was the other way around. Their difference divided by 791,120 paired draws gives −1.859 points. The remaining disagreements contributed −1.728. Ties contribute zero. All 20 training seeds enter the reported estimates.

| Budget | Difference | Mean | Unfinished miss | Other miss | Median | Omit any one seed |
|---|---|---:|---:|---:|---:|---:|
| 192 updates | Race − Preselect | −3.588 | −1.859 | −1.728 | −1.824 | −4.075 to −2.408 |
| 192 updates | Audit − Race | +2.992 | +1.881 | +1.110 | +0.738 | +1.689 to +3.411 |
| 192 updates | Audit − Preselect | −0.596 | +0.009 | −0.605 | −0.932 | −0.932 to −0.392 |
| 23,700 tokens | Race − Preselect | −1.427 | −1.151 | −0.275 | −1.339 | −2.170 to −0.676 |
| 23,700 tokens | Audit − Race | +2.775 | +1.253 | +1.522 | +2.522 | +2.232 to +3.152 |
| 23,700 tokens | Audit − Preselect | +1.348 | +0.162 | +1.186 | +0.632 | +0.975 to +1.648 |

All entries are percentage points. The first two contributions add to the mean before rounding. The median is across the 20 separate paired differences. The final column gives the smallest and largest means among the 20 ways to drop one pair. This range describes sensitivity. Use the [planned intervals](qa.md#results-at-a-glance) for statistical uncertainty.

## What happened when decoding continued?

The 121 settings produced 121,000 answers across the three batches. For each setting and batch we matched the digest of the first 20 actions, or the earlier stop, and checked each answer’s length, grade flags and F1 score. The three batches contributed 68, 72 and 55 eligible SQuAD questions. Below, each trained row pools the same 195 questions over 20 seeds and four sampled answers. The single frozen model contributes four samples per question. All rows use temperature one.

| Budget | Policy | Draws | No stop by 20 | New hits | No stop by 40 | EM at 20 | EM at 40 |
|---|---|---:|---:|---:|---:|---:|---:|
| No training | Frozen | 780 | 5 | 1 | 0 | 49.744% | 49.872% |
| 192 updates | Preselect | 15,600 | 239 | 43 | 46 | 57.833% | 58.109% |
| 192 updates | Race | 15,600 | 901 | 45 | 411 | 55.410% | 55.699% |
| 192 updates | Audit | 15,600 | 257 | 39 | 73 | 57.256% | 57.506% |
| 23,700 tokens | Preselect | 15,600 | 226 | 18 | 34 | 57.186% | 57.301% |
| 23,700 tokens | Race | 15,600 | 621 | 47 | 140 | 56.455% | 56.756% |
| 23,700 tokens | Audit | 15,600 | 169 | 33 | 15 | 58.231% | 58.442% |

A new hit means an answer that had no stop at 20 and later stopped with a strict match. Of 901 unfinished Race samples at 192 updates, 45 became correct. On these questions the Race minus Preselect gap went from −2.423 to −2.410 points at equal updates and from −0.731 to −0.545 at the training token cap.

We selected three batches to cover different input lengths. Its gaps can differ substantially from the full panel. Continuing an answer cannot erase the text already emitted. An unfinished wrong answer may never become correct. The results cannot answer what training with a different reward or limit would have done.

## Reproduce the check

The [evidence](../evidence/qa/tail) contains the original prefix digests, new action digests, per-answer score flags and lengths. The [verifier](../scripts/qa_tail.py) checks the identity of the first 20 actions against the original receipts, tests invariants on every completed answer and rebuilds both tables. Run `python -m scripts.qa_tail` in the [verification environment](qa-reproduce.md#inspect-the-answer-that-arrived-too-late). Regenerating and rescoring the text requires the original model and data.

For fresh generation, follow the [model setup](qa-reproduce.md#run-the-model) and extract the [complete adapter kit](qa-adapters.md#use-the-optional-complete-kit) into `qa-adapters/`. Use a new output directory on a fresh attempt.

~~~sh
for batch in 0 71 142
do
  python -m scripts.qa_tail --generate "$batch" --out runs/qa-tail
done
python -m scripts.qa_tail --write --out runs/qa-tail
python -m scripts.qa_tail --out runs/qa-tail
diff -qr runs/qa-tail evidence/qa/tail
~~~

For checkpoints from your own reproduction, add `--adapters runs/qa/adapters` to the generation command. This check requires the original fitted parameters. A different adapter or changed prefix fails before it can count as a continuation.
