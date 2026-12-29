# Does the instruction itself suggest an answer?

A follow-up to the [100-answer study](numbers.md). We saw its final scores and the training-frequency baselines. In a separate smoke test we asked “Each tray has six apples. There are seven trays. How many apples?” The initial model assigned 43.4% of its constrained probability to 99. It also placed 99 among the five most probable numbers on the first cached test example. Both were shown by the example CLI. The original instruction contains the literal digits 0 and 99. This observation led to the following **post hoc** comparison.

## One change

Replace the literal range `0 to 99` with `zero to ninety-nine`. Make no other change to the [original settings](../configs/numbers.json). The new settings are in [words.json](../configs/words.json). Retain the question order, both training rates, all methods, the constraints, model revision, original weights, 20 training tapes, and test questions. Recompute the frozen states with the altered text at every prefix. Refit all 240 trials independently. The original instruction and its measurements remain the main restricted result. The new trials reuse questions and random tapes. They cannot double the number of independent seeds.

## Recorded before collecting the second version

1. At the original weights, compare the total probability assigned to answers 0 and 99, the probability of 99 alone, and the probability of a correct answer on the identical test questions. The directional expectation is that spelling out the numbers will reduce probability assigned to 99. Estimate pointwise 95% paired Student intervals for changes across the 890 questions. These intervals describe variation over questions, conditional on the one pretrained model.
2. Report all 12 trained conditions. For Race minus Preselect, Audit minus Race and Audit minus Preselect at both rates, retain the original six-comparison procedure as a descriptive sensitivity exercise. Also report how each of those six effects changed, pairing by training tape across the two instructions. Use pointwise 95% Student intervals on the changes, with the prompts fixed. Report the additional mean-gradient and reversed-order controls irrespective of their direction. No selection across rates or wordings.
3. Retain the same uniform, training-frequency, modal and reassigned-question checks. Compare the two instructions' predicted one-digit frequency and probability of emitting the two endpoints of the range. Report the answer distribution conditional on gold length as in the original study. Validate the model readout before and after fitting, and check restored row order on the same 16 positions as in the original version.
4. This change tests sensitivity to this wording pair. It also changes tokenization and the locations of tokens. A difference cannot establish the internal mechanism of copying. It cannot justify looking for a better instruction on the same test questions. No other instruction is planned.

## Results on the paired questions

At the original weights, the probability of answering **99 fell from 5.44% to 0.79%**. That change of −4.65 percentage points has a pointwise 95% interval of [−5.21, −4.09]. Probability on either endpoint (0 or 99) fell from 11.73% to 4.32%, a change of −7.42 points [−8.11, −6.73]. Correct-answer probability went from 2.45% to 2.27%, a change of −0.18 [−0.45, +0.09]. Removing the literal numbers dramatically changed what the model guessed without a clear gain in accuracy.

Below, success is the probability of a correct draw on all 890 eligible questions with the range in words. The two gold columns condition on 252 one-digit and 638 two-digit references. The last two columns compare probabilities of a short answer and of either endpoint. Arrows go from the original instruction to the new one. Entries are percentages. The 20 training tapes give 20 fits per row.

| Rate | Rule | Success | Gold 1 digit | Gold 2 digits | Output 1 digit | Output 0 or 99 |
|---|---|---:|---:|---:|---:|---:|
| — | Initial | 2.27 | 0.49 | 2.97 | 8.70 → 7.68 | 11.73 → 4.32 |
| 0.005 | Preselect | 3.04 | 2.72 | 3.17 | 8.42 → 15.04 | 4.15 → 2.06 |
| | Race | 3.05 | 2.81 | 3.15 | 10.85 → 15.19 | 3.92 → 1.60 |
| | Audit | 2.99 | 2.64 | 3.13 | 8.93 → 15.13 | 4.50 → 2.15 |
| | Reverse | 2.56 | 0.62 | 3.33 | 6.59 → 6.99 | 6.55 → 3.50 |
| | Mean Preselect | 3.70 | 5.48 | 3.00 | 16.57 → 25.55 | 2.30 → 1.27 |
| | Mean Race | 3.52 | 4.75 | 3.04 | 19.84 → 22.05 | 2.31 → 0.95 |
| 0.020 | Preselect | 4.07 | 6.27 | 3.19 | 27.53 → 26.14 | 0.83 → 0.43 |
| | Race | 3.84 | 5.58 | 3.16 | 22.15 → 23.34 | 0.93 → 0.37 |
| | Audit | 4.16 | 7.23 | 2.95 | 26.70 → 30.62 | 0.86 → 0.45 |
| | Reverse | 3.10 | 1.78 | 3.63 | 4.77 → 8.73 | 3.28 → 1.85 |
| | Mean Preselect | 4.51 | 8.48 | 2.94 | 33.27 → 36.83 | 0.31 → 0.20 |
| | Mean Race | 4.11 | 6.61 | 3.12 | 25.97 → 26.89 | 0.35 → 0.19 |

### How much did each comparison move?

The third column shows the six paired differences in points with simultaneous 95% intervals under the new wording. The last column subtracts the [original difference](../evidence/numbers/summary.json) from each new one. Its paired tape intervals are pointwise, conditional on these prompts. Differences use unrounded values.

| Rate | Comparison | New difference [interval] | Change from original [interval] |
|---|---|---:|---:|
| 0.005 | Race − Preselect | +0.010 [−0.103, +0.123] | −0.022 [−0.108, +0.064] |
| | Audit − Race | −0.054 [−0.138, +0.030] | −0.021 [−0.085, +0.044] |
| | Audit − Preselect | −0.044 [−0.115, +0.027] | −0.043 [−0.096, +0.011] |
| 0.020 | Race − Preselect | −0.223 [−0.364, −0.082] | −0.023 [−0.200, +0.154] |
| | Audit − Race | +0.317 [+0.202, +0.433] | +0.219 [+0.073, +0.364] |
| | Audit − Preselect | +0.094 [−0.053, +0.242] | +0.196 [+0.056, +0.336] |

At the higher rate, Audit gained 0.32 points over Race. It gained 1.64 points on one-digit answers and lost 0.21 on two-digit answers. The overall difference remains positive under the separate pointwise resampling of both questions and tapes [+0.079, +0.567]. The Race versus Preselect interval under the same resampling spans zero [−0.466, +0.021]. The paired change in Race versus Preselect is only −0.023 points. Moving across a significance threshold does not by itself demonstrate a change in effect.

Reverse trailed Preselect by 0.476 and 0.962 points. Mean Race trailed Mean Preselect by 0.181 and 0.397 points. Spelling out the range reduced endpoint probability for every method and rate. Guessing 4 still gives 3.93%, above Race at both rates. Uniform guessing and independent draws from the training histogram still give 1% and 2.14%. At 0.020 the expected scores with randomly reassigned labels are 2.51% for Preselect, 2.34% for Race and 2.44% for Audit. The comparison depends on the problem, label and model distribution induced by this very restrictive grammar.

[All fitted results](../evidence/words/summary.json) · [Paired changes](../evidence/words/paired.json) · [Original controls](../evidence/numbers/controls.json) · [New controls](../evidence/words/controls.json) · [Numerical training kit](word-kit.md)


### Numerical checks

* An independent NumPy decoder scored all 241 policies. All greedy decisions matched, with differences below $1.12\times10^{-14}$ for probabilities of success and of emitting one digit.
* The [reserved prefix check](../evidence/words/inputs.json) compared the cached projection to full-model teacher forcing for 40 histories. At initialization both the maximum absolute probability difference and relative probe gradient error were below $1.62\times10^{-6}$. After applying the [high-rate Audit fit for tape 601](../evidence/words/full-model-check.json), these differences were $6.99\times10^{-5}$ and $5.43\times10^{-5}$, respectively. The full model runs the scale and output projection in float32 and the cached learner uses float64 for both. These checks concern a subset of prefixes and one gradient probe.
* With the [original row IDs and unpadded histories](../evidence/words/alignment.json), the maximum absolute discrepancy over 1,600 answer probabilities on 16 questions was below $1.34\times10^{-5}$.
* In a separate installation on the same CPU, we repeated all 240 trials from the ten-file ZIP without the full Qwen checkpoint. Every numerical array matched exactly. These repeats check the implementation and add no independent training seeds.
