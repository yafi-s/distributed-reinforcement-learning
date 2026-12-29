# How sensitive is the result to the test problems?

The [primary comparison](protocol.md) fixes the test prompts and varies the training seed. A prompt is only one member of a larger family. Arithmetic questions can share the same five numbers with different targets. Grid questions can share walls with different start and goal cells. Resampling individual answers would give a misleading impression of precision.

This sensitivity analysis was specified while the training matrix ran, after seeing validation trajectories and before scoring any of its held-out models. It uses the 120 terminal checkpoints from Preselect, Race and Audit, and all six original contrasts. It does not change the primary estimand or thresholds. See the [settings](../configs/families.json).

## Two evaluations at the identical terminal policies

* Regenerate all four sampled responses per prompt on the primary test rows 64–2,111 inclusive, using the exact original action tapes. Require the same success counts, counts by shortest solution length and mean completion length. Store the full generated action sequences for independent scoring.
* Draw four new responses per prompt on rows 4,160–7,231 inclusive using training seed plus 90,000. Those rows are disjoint from both the primary and physical deadline evaluations. Use the same action uniforms across the three policies within each training seed. Record every action, with no prompt exclusions.

The added slice uses different rows from the same shuffled test split. The families overlap, and the trained policies are identical across slices. This check is not an independent replication. Scores on these new responses remain secondary regardless of direction.

## Crossed resampling

For each slice and contrast separately, let D(s,f) be the difference in total successes between the two policies for training seed s and family f, and let n(f) count the four samples on every prompt of family f. Compare the following descriptions of the same mean across all test responses and seeds.

1. A paired 95% Student interval with training seed as the unit, conditional on the test prompts. The primary family still uses Bonferroni-adjusted intervals elsewhere.
2. A sensitivity interval formed by independently resampling training seeds and test families with replacement. Keep the whole paired response block together within each sampled intersection. Use the number of original seeds and distinct observed families, with equal draw probabilities on each axis. Multiply the two bootstrap frequencies at an intersection. Divide the weighted sum of D(s,f) by the similarly weighted total sample count and multiply by 100 for percentage points. Report the 2.5th and 97.5th percentiles of 10,000 draws.

The second analysis resembles the [pigeonhole bootstrap](https://doi.org/10.1214/07-AOAS122). It preserves the pairing between methods on both axes. Larger observed families retain their greater contribution to this prompt-weighted target. Sampling complete families assumes exchangeability across them. The analysis can be conservative for cell-level variation and cannot model new generators, training recipes or distribution shifts. Treat the intervals as descriptive. In particular, agreement between slices does not create new independent training seeds.

## Checking every answer

The [reader](../hedge/families.py) scores each generated action sequence with a separate verifier. It checks grammar, operand reuse, exact stopping, board boundaries and timeout handling against the test prompts. The compressed archives use int8 actions with −1 after termination, in the order (arm, prompt, draw, time). Each file binds the three policies by SHA-256. The [unit test](../tests/test_families.py) checks the weighted resampling calculation by explicitly expanding repeated cells on an uneven toy table.

Run the verified analysis from the published numerical records with NumPy and SciPy. Running the model sampler again needs the full training output.

~~~sh
python -m hedge.families evidence
make families OUT=runs/main REBUILT=runs/replication JOBS=4
~~~

The second command expects an existing main study archive in the same replication folder. It verifies policy identity and primary outcomes against those records. The implementation uses the original evaluation batch shape of 256 responses throughout.

## Later arithmetic breakdown

After inspecting [the stop-rule intervention](stopping.md), we added an exploratory count to each arithmetic slice. Re-execute the answer at every earlier point where a stop was legal. Count a missed opportunity only when some prefix was correct and the model ultimately returned a wrong value. A successful program which left and then regained the target counts only as a success. Every path that reached the target at least once belongs to exactly one of these two categories. The original six comparisons and both bootstrap calculations stay fixed. A verifier that can check all possible prefixes at inference would have information outside the specified policy.

## Measurements

All 120 original endpoint evaluations matched. The archive contains **2,457,600 complete action sequences** across both slices. An independent interpreter executed each program and route. Of the 900 and 976 arithmetic families in the primary and additional slices, 856 appeared in both. The grid slices had 710 and 747 layouts, sharing 701.

| Sampled success difference (pp) | Arithmetic, primary | Arithmetic, additional | Grid, primary | Grid, additional |
|---|---:|---:|---:|---:|
| Race − Preselect | −4.09 [−4.67, −3.51] | −4.33 [−4.87, −3.81] | −4.87 [−6.48, −3.39] | −5.28 [−6.93, −3.77] |
| Audit − Race | +3.04 [2.47, 3.61] | +3.12 [2.54, 3.69] | +3.76 [2.21, 5.40] | +4.05 [2.52, 5.72] |
| Audit − Preselect | −1.05 [−1.44, −0.67] | −1.21 [−1.58, −0.86] | −1.11 [−2.21, −0.11] | −1.22 [−2.22, −0.36] |

Brackets show the pointwise crossed intervals. They can be narrower than the primary multiplicity-adjusted intervals even after adding another source of variation. The six simultaneous intervals remain the primary ones. See the [complete results](../evidence/families/summary.json) for both sets of pointwise intervals and all paired arithmetic breakdowns.

### At which point does the answer go wrong?

On arithmetic test row 66 the target is **11**. With seed 101 and draw index 3, Preselect computed `14 − 3` and stopped. Race also reached 11, then subtracted 6 to finish at 5. Audit took a different path, `14 − 6`, and finished at 8. This was the first row and draw in that seed where Race matched Preselect through its correct prefix and went on to miss. The [action tape](../evidence/families/arithmetic-101.npz) stores these as `primary[:, 2, 3]`, in Preselect, Race, Audit order. They are samples under the final policies with no scheduler filtering.

| Arithmetic test slice | Policy | Ever at target | Then stopped wrong | Finished correct |
|---|---|---:|---:|---:|
| Primary | Preselect | 21.06% | 0.77% | 20.30% |
| | Race | 21.14% | 4.94% | 16.21% |
| | Audit | 20.24% | 0.99% | 19.25% |
| Additional | Preselect | 21.73% | 0.86% | 20.88% |
| | Race | 21.70% | 5.15% | 16.55% |
| | Audit | 20.69% | 1.02% | 19.67% |

All percentages use every draw in that cell as denominator. Values are rounded independently. Race gets more chances to reach the target because it writes longer programs. Similar arrival rates do not imply the policies have learned the same operations. The [swap experiment](stopping.md) changes one decision at a time. The [length intervention](stop-control.md) uses separate test rows.
