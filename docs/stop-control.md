# Is one change to the stop probability enough?

This exploratory follow-up was specified **after** seeing the paired training scores, the [stopping swaps](stopping.md) and the [two test slices](families.md). On the primary arithmetic slice Preselect and Race reached the target on 21.06% and 21.14% of draws respectively. The share of all draws reaching it but ultimately failing was 0.77% and 4.94%. On the additional slice the same ordering appeared. An example of this error on primary test row 66 and the number of available problems per difficulty were inspected before this plan. The [configuration](../configs/stop_control.json) freezes the following tests before reading the new model outputs. These are post hoc diagnostics and do not modify the six original comparisons.

## When the prefix and target agree

Does a lower propensity to stop on correct prefixes also hold on incorrect ones? Use arithmetic validation rows from 20,480 onward, disjoint from the stop-swap window. Group by the five ordered operands and minimum solution size $d\in\{2,3,4\}$. For each stratum with at least two targets, select two uniformly without replacement. Visit groups in lexicographic order and sample from increasing row IDs using NumPy default_rng and seed 628,213. Thus an operand set contributes at most one pair at each depth. Five operands would force termination.

Call the targets A and B, and their stored shortest demonstration prefixes a and b. Apply both prefixes at both targets, giving the four combinations Aa, Ab, Ba and Bb. Every prefix is legal. The diagonal evaluates to the requested value and the off diagonal evaluates to the other target. The decision to stop is still free. Measure the stop logit minus log-sum-exp of all the allowed continuation logits, denoted L. Use the supervised initialization, Preselect, Race and Audit for all 20 seeds. Record the logits as log odds in float32 after a float64 reduction.

* Compare the mean of L over all four cells, called the average log odds. Also compare the match contrast $(L_{Aa}+L_{Bb}-L_{Ab}-L_{Ba})/2$. The latter cancels any additive target or prefix term. Report mean stop probabilities on correct and incorrect prefixes separately.
* Average equally over pairs at each depth. Report paired Race minus Preselect differences across 20 seeds with pointwise 95% Student intervals. Conditions and other policies are descriptive. A match effect can use patterns of the demonstration generator. It does not establish an internal calculation or faithful verification. Forced prefixes may have very low probability under the model.

## Match the average length without using a reward

Fit one constant per Race policy using only the corresponding model pair's **validation** stopping probabilities already saved in the earlier intervention. Change the optional stop probability from $h$ to

$$
 h_c = \frac{h e^c}{1-h+h e^c}.
$$

This leaves the relative probabilities of all continuation actions unchanged. An exact zero or one remains fixed. The compulsory last stop stays fixed. Solve for c by 70 bisections over [−48,48] so the mean number of actions under the adjusted Race model, integrated on its own forced paths, matches the unadjusted Preselect model's mean on its own validation paths. Require the root to be bracketed. Freeze the offsets and the IDs of the input banks before scoring. This is a reference-dependent inference adjustment. No test question, evaluation label or correctness indicator enters it. It requires access to lengths from the trained Preselect reference.

Evaluate on arithmetic **test rows 8,192–11,263**, distinct from the prior two test slices and the wall-clock test. These are new rows from the same generator with overlapping operand families. Use fresh common random numbers from training seed plus 151,000. Sample four forced five-operand paths for each of 3,072 prompts under each content policy. Batch size 256. Use the same conditional continuation sampler and float32 storage of stop probabilities as before. Integrate all four stopping points in float64. Use the original Preselect law, the original Race law and Race with its frozen offset. The two Race evaluations share the entire content path. Use every one of the 20 frozen policy pairs.

The main question for this follow-up is the adjusted minus original Race difference in success. Also compare adjusted Race against Preselect. Report mean actions, correct outcomes, and reaching a solution but stopping wrong, overall and split by minimum operand count (2, 3, 4 or more). Use descriptive pointwise paired 95% Student intervals across the 20 training seeds. Check the changed hazard against direct logit shifts and explicit stopping-time enumeration. This asks what can be changed at inference. It cannot identify why the parameters changed, establish the effect of an unassisted decoding method, or supply new independent training seeds.

## Results

The [frozen offsets](../evidence/stop_control/fit.json) ranged from 5.09 to 6.97, with a mean of 6.02 on the natural log odds scale. On the validation paths, the largest discrepancy after matching was below $5\times10^{-16}$ actions. This is numerical solution accuracy. On the new test prompts, average length differed by 0.006 actions.

| Minimum operands | Preselect | Race | Adjusted Race | Change from Race (pp) | Change from Preselect (pp) |
|---|---:|---:|---:|---:|---:|
| All | 20.64% | 16.63% | 17.65% | +1.02 [+0.66, +1.38] | −2.99 [−3.40, −2.58] |
| 2 | 37.32% | 28.22% | 32.34% | +4.12 [+3.54, +4.70] | −4.98 [−5.83, −4.13] |
| 3 | 13.38% | 11.65% | 11.25% | −0.40 [−0.78, −0.02] | −2.13 [−2.62, −1.64] |
| 4 or 5 | 3.28% | 4.41% | 2.38% | −2.03 [−2.21, −1.85] | −0.90 [−1.13, −0.66] |

All three scores integrate stopping times on sampled arithmetic paths. Adjusted Race averaged 3.818 actions compared with 3.824 for Preselect and 4.688 for Race. Just 0.30% of all adjusted draws passed through a solution and stopped wrong, down from 4.96%. This improvement largely disappeared from final accuracy because continuing past a wrong prefix can also reach a solution. In the hardest group, length matching almost halved Race's success. **Matching mean length fixed only about a quarter of the overall success gap.** This interval analysis conditions on the specific test rows and validation-based construction.

### How often does a model stop at a given demonstration?

There were 1,000 matched pairs for each of depths two and three, and 927 at depth four. The same prefixes were given to all four policies in each seed, yielding 936,640 stop log odds. Correct and wrong columns give the mean probability of stopping on matching and mismatching prefixes respectively. The final columns are paired differences on the natural log odds scale.

| Depth | Preselect correct | Race correct | Preselect wrong | Race wrong | Average, R − P | Match, R − P |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 95.18% | 76.71% | 19.77% | 8.00% | −2.48 [−2.64, −2.32] | −0.52 [−0.74, −0.29] |
| 3 | 94.61% | 58.08% | 36.70% | 11.30% | −4.05 [−4.32, −3.79] | −0.67 [−0.90, −0.43] |
| 4 | 96.12% | 56.19% | 72.52% | 31.83% | −4.72 [−5.10, −4.34] | −0.09 [−0.36, +0.18] |

Race was less likely to stop on both correct and incorrect prefixes. Its stop log odds still responded strongly to the match at every depth. At depth three, for example, the mean matched-minus-mismatched contrast was +6.59 for Race and +7.26 for Preselect. The drop in the average log odds was much larger than this change in sensitivity. The measurements concern forced demonstrations. Their distribution differs from the prefixes a policy visits on its own. The offsets were fitted to sampled paths, independently of these demonstration measurements.

The [complete record](../evidence/stop_control/summary.json) includes each model, seed and outcome. To reconstruct it from the archived probabilities, run `python -m hedge.stop_control evidence`. After the original fitting and both prerequisite analyses, `make stop-control JOBS=4` recreates the new measurements.
