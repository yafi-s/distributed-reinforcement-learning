# Passage question answering

[Working paper](../paper/qa.pdf) · [Interactive examples](https://hedged-rollouts.yafi-s.chatgpt.site/#language) · [Scores by seed](../evidence/qa/scores.csv) · [Analysis plan](qa-protocol.md) · [Execution log](qa-log.md) · [Reproduction](qa-reproduce.md)

A system starts eight independent answers and retains the first four. If this saves time, does it still train the model we intended to train? This study tests the question on FLAN-T5-small with a binary reward for exact answers. The [original experiments](original-study.md) use small Transformers trained on arithmetic and navigation. They also test a separate strategy for reducing tail latency by duplicating the **same** draw.

## Results at a glance

**Training on the fastest four answers removed many groups with a useful reward difference. Its effect on the fitted model was less certain.** At 192 updates, strict sampled exact match averaged 61.54% for Preselect, 57.95% for Race and 60.95% for Audit. The Race minus Preselect difference was negative on 14 of 20 seeds. Under the same 23,700-token cap it was negative on 11. All six simultaneous intervals include zero and extend beyond a one-point change.

We scored 180 adapter checkpoints and four frozen settings on the same 10,280 questions. Each produced one greedy response and four samples per question, for 9,457,600 answers in all. The primary analysis uses the samples on the 9,889 eligible SQuAD questions. The other 391 questions share passages with a subset of SQuAD.

![Differences between fitted policies on the same 20 seeds](images/qa-primary.png)

| Budget | Difference in exact match | Mean (pp) | Simultaneous 95% | Crossed 95% |
|---|---|---:|---:|---:|
| 192 updates | Race − Preselect | −3.59 | [−8.33, +1.16] | [−6.99, −0.75] |
| 192 updates | Audit − Race | +2.99 | [−2.05, +8.03] | [+0.04, +6.65] |
| 192 updates | Audit − Preselect | −0.60 | [−2.42, +1.23] | [−1.79, +0.67] |
| 23,700 tokens | Race − Preselect | −1.43 | [−5.51, +2.66] | [−4.15, +1.21] |
| 23,700 tokens | Audit − Race | +2.77 | [−0.14, +5.69] | [+0.94, +4.77] |
| 23,700 tokens | Audit − Preselect | +1.35 | [−0.93, +3.62] | [−0.10, +2.90] |

The two interval columns answer different questions. The crossed article sensitivity interval for Race minus Preselect at 192 updates excludes zero. It has no adjustment for checking six contrasts. We keep the simultaneous interval as the basis for the main conclusion. The observed ranges are too wide to claim equivalence.

To check any of the 120 paired differences, [select a seed in the viewer](qa-reproduce.md#check-the-same-calculation-in-the-browser). The 20 training seeds are the units of replication. Each score counts matches among 39,556 unscreened answers, four for each of the same 9,889 questions. The six comparisons use paired Student intervals with Bonferroni correction. They condition on the questions and sample tapes. The crossed intervals resample seeds and the 48 whole articles. They are pointwise sensitivity checks, without the simultaneous correction. Neither method makes claims about a different architecture, pretraining distribution or sampling implementation.

## Why a faster finish can cost more

![One recorded eight-answer group and its two scheduling decisions](images/qa-case.png)

In this selected [rehearsal](qa-reproduce.md#inspect-the-answer-that-arrived-too-late), the three correct answers mention both factors. Race finishes at tick five. It spends five tokens on each of four losing tickets, including one that would finish at the next tick. All four retained answers are wrong, so the standardized reward is zero for every ticket. Of the 70 possible preselected sets, 65 mix correct and incorrect answers. This example motivated a breakdown, and it is excluded from the study estimates.

To separate the immediate effect of selection from later effects of training, reuse the exact same eight answers on every Preselect training question. Integrate over the 70 subsets and every possible tie at the cutoff. Across the 30,720 question positions the average retained accuracy hardly moves, while the rate of mixed rewards falls on **all 20 seeds**.

| Per question on a fixed pool | Preselect | Race |
|---|---:|---:|
| Retained answers correct | 54.53% | 54.36% |
| Groups with mixed rewards | 23.53% | 17.55% |
| Ticks until the last required finish | 6.26 | 5.02 |
| Logical decode tokens | 20.99 | 38.46 |

Of all groups, 5.06% went from mixed to all wrong and 5.69% from mixed to all right. A further 4.77% moved from constant to mixed. Both an all-wrong group and an all-right group have zero relative weights. These rates compare independent plan and tie choices conditional on the same draws. They cannot identify the direction of a gradient by themselves.

**The average hides how often the two costs move together.** In [629,958 of 2,150,400 comparisons](architecture.md#when-does-finishing-earlier-save-tokens), Race finished earlier. In 569,976 of those earlier finishes it used more tokens. At full price, 52.17% of Race’s charge went to discarded tickets. The [interactive cost calculation](https://hedged-rollouts.yafi-s.chatgpt.site/#language) holds every answer and finishing time fixed. The two mean charges match when a discarded token costs 12.94% of a retained one. That price is hypothetical. We use 100% in the study.

![Sample accuracy and answer length in fixed blocks of 16 updates](images/qa-training.png)

The full training comparison used 1,228,800 potential responses across 100 fits and 19,200 updates. At every update the current policy generates a fresh batch. Only the selected scores enter the loss. The [five rules](qa-protocol.md#treatment-assignment) share the initial weights, question order and random uniforms within each seed. Their actual answers can differ as soon as the policies change.

## Does masking approximate real cancellation?

In a [three-step live rehearsal](qa-stream.md), each rule saw 24 questions and could launch up to 192 answers. Race canceled 39 and Audit canceled 32. Some ties at the fourth completion finished without a grade. All 311 observed rewards agreed with the corresponding full-pool runs. The first difference in the adapter digests appeared after one update for Preselect and Audit and two for Race. Even Preselect runs different batch shapes in these implementations. Floating-point arithmetic can change with shape. Audit generated 820 tokens against a modeled 818. This engineering check used one rehearsal seed and a different rate. It provides no estimate of long-run accuracy or speedup.

For the main comparison we generate each eight-answer pool to completion. Token charges for Preselect include only its four planned answers. Race pays for all eight prefixes up to the fourth completion and Audit can pay for late continuations. At the 23,700-token cap, Preselect made an average of 140.6 whole updates while Race made 68.0 and Audit made 74.35. This contrast includes different amounts of training data. It is useful when token cost matters and cannot isolate the effect of changing the retained samples.

## What remains open?

Only the three-step rehearsal used actual in-flight cancellation for passage QA. The [full live fit](qa-stream.md), [two-rate comparison](qa-rates.md), [repeated gradient probe](qa-shift.md) and [QA timing experiments](qa-cancellation.md) were planned and implemented separately. We left those longer runs outside the release. The exact correction covers a conditional raw gradient before clipping. It gives no guarantee about learned weights, common-token performance or wall time. The [original process study](latency.md) measures a different worker implementation on the synthetic models.

## What do simpler controls explain?

**Try temperature first.** The frozen checkpoint sampled at temperature one reached 53.01% exact match. At 0.8, 0.5 and 0.25 it reached 58.62%, 63.33% and 65.18% respectively, with the same random uniforms. At the coldest setting that is above every trained rule’s mean sampled at temperature one. We did not tune temperatures on the trained models.

Preselect gained 8.53 points over the frozen temperature-one sampler after 192 updates, with a pointwise interval of [+7.30, +9.76]. Greedy exact match went from 65.70% to 65.30%, a change of −0.40 [−1.46, +0.66]. The fraction of sample pairs with identical tokens rose from 45.29% to 69.27%. Better sampling scores can accompany little change in greedy accuracy. The cold control tests that distinction without identifying the cause of the training gain.

The two training controls also matter. Independently shuffling durations within each question before selecting the fastest four gave 62.48%. Its gap from Preselect was +0.94 [−0.44, +2.32]. Averaging the raw gradient over all 70 choices, Census, gave 63.73%, a gap of +2.19 [+1.05, +3.33]. Census consumed 64,203 modeled tokens per fit on average against Preselect’s 32,231. These pointwise comparisons are secondary.

### Did the 20-token cutoff matter?

After 192 updates, 6.03% of Race samples reached the limit without stopping versus 2.02% for Preselect. Stripping special tokens and scoring text even at the cutoff changed the overall Race gap from −3.59 to −3.57 points. The two largest paired losses, on seeds 701 and 713, were −26.01 and −16.78 points. The median gap was −1.82. Leaving out each seed in turn gave mean gaps from −4.07 to −2.41. Both trajectories [reproduced in a clean checkout](qa-reproduce.md#refit-one-policy-or-the-full-comparison). All seeds remain in the reported comparison. An [exploratory breakdown](qa-tail.md) splits the −3.59 points into −1.86 where the incorrect answer ran out of tokens and −1.73 in other disagreements. We continued those same draws on three batches chosen for reproduction. On the 195 SQuAD questions, raising the limit to 40 tokens added 45 correct samples for Race and 43 for Preselect. The gap on this subset moved from −2.42 to −2.41 points. This limited follow-up changes decoding only. It cannot show how a different training reward would affect learning.

### Same passage, different question

On 391 passages with both SQuAD and AdversarialQA questions, Preselect reached 60.25% on the ordinary questions and 19.60% on the adversarial ones after 192 updates. Race reached 57.06% and 17.94%. Each adversarial question had one reference against 3.19 on average for the matched SQuAD questions. The difference between the two Race gaps was +1.53 [−0.92, +3.98] points. Using only the first reference for each question gave +1.23 [−0.87, +3.33]. Both are exploratory pointwise intervals. The question and annotation procedure can both affect difficulty.

On the full panel the Race minus Preselect gap was −4.14 points for 7,357 questions with a normalized reference of at most two words and −1.99 for the other 2,532 questions. The difference of gaps, long minus short, was +2.14 [−0.27, +4.55] at 192 updates and +4.03 [+1.26, +6.80] at the token cap. These strata use reference lengths. They need not reflect the lengths generated by either policy.

### Same question, different passage

For 410 questions we replaced the target year in the passage with another year that preserved token counts. The edited passage defines the answer for this [reading check](qa-years.md). At 192 updates, Preselect returned the edited year in 84.72% of samples, Race in 79.63% and Audit in 85.44%. The frozen temperature-one model did so in 82.01%. Requiring both the original and the edited answer on matched draws gave 81.47%, 76.09%, 82.58% and 77.87% respectively. All four returned the original year without a passage less than 0.5% of the time. The models can follow these edits even if they encountered some examples before.

On [invented passages](qa-order.md#results), Preselect raised direct lookup accuracy from 57.99% to 67.89% on average. Yet the fraction of facts answered correctly in all six sentence orders fell from 50.00% to 31.25%. Comparison questions scored near a fixed guess under every rule. We excluded the seed and passage that first suggested the issue. The 19 remaining seeds do not resolve the difference between Race and Preselect on these exploratory position metrics. All 33,408 native answers are [available for rescoring](../evidence/qa/order).

## How to audit the work

* **Two files and standard Python.** Use the [small count reader](qa-reproduce.md#check-the-six-estimates-with-two-small-files) to rebuild the six primary intervals.
* **Numeric evidence.** Run `make qa-verify` with NumPy and SciPy. It reconstructs the scheduler weights by enumeration, checks the model and question identities and rebuilds the statistical analyses. The checker cannot independently grade omitted source text.
* **Actual generation.** Run [a local example](qa-adapters.md) with native Transformers. To [rescore one batch directly from the source](qa-reproduce.md#check-actual-evaluation-answers-without-retraining), use the included adapters and the unmerged decoder. To run the learner, [reproduce one seed and three evaluation batches](qa-reproduce.md#refit-one-policy-or-the-full-comparison). The [decoder checks](qa-decoder.md) use Hugging Face teacher forcing as an independent forward path.
* **Actual training.** The [full commands](qa-reproduce.md) include both full-pool generation and training with irrevocable cancellation. See the [experiment log](qa-log.md) for run history, interventions and repeat measurements.

FLAN includes SQuAD tasks. Exposure to particular questions is unknown. The eligible questions are held out by article for these adaptation runs. We cap inputs at 320 tokens and answers at 20 actions. A single learning rate was selected on Preselect. The small-model results do not establish what would happen with larger systems, long reasoning traces, asynchronous policies or continuous GPU batching. Built with the assistance of AI. This working paper covers one CPU workspace and has no external peer review.
