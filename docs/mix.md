# When can a copy meet a deadline?

The [latency benchmark](latency.md) studies two extremes. In one, a second attempt escapes a stall. In the other, it shares the delay. A workload will often contain both. This exploratory test was specified before the full timing measurements. It asks how well the endpoint measurements predict behavior on **new prompts and mixed delays**. Settings are in [configs/mix.json](../configs/mix.json). The learner, the training protocols and the benchmark's p95 analysis stay unchanged.

## Prediction before measurement

Use Preselect and Replica only. They wait for exactly the same logical samples. Keep the four-worker limit, one-copy budget, supervised model, calibration, per-group stall probability of 1/3 and uniformly chosen slot. If a stall is assigned, let z be the probability it affects just the first attempt. With probability 1−z the same delay affects every copy of that slot. Both rules see the same assignment, including on groups where the slow slot lies outside the planned set. Neither controller observes the type of delay before deciding whether to hedge.

Let m be the median time to the last required answer on the original 256 calibration groups for that task. Define a **deadline miss** as elapsed time through drain strictly greater than 3m. We use a design target of at most 5% misses. The target and multiplier are stress-test decisions, without a claim about production service requirements.

For each policy and task, take the empirical mean of a quantity X at each of the two original endpoints. Estimate the expectation on the mixed workload by

$$
\widehat\mu(z)=(1-z)\widehat\mu_{\mathrm{shared}}+z\widehat\mu_{\mathrm{first}}.
$$

Use X equal to the late indicator, elapsed milliseconds, and all generated tokens including discarded work. This equation is the law of total expectation for a mixture of the two conditional experiment laws. An assumption is that under the new ordering those laws stay the same. Clock drift, changes in queue state or prompt variation may invalidate the prediction. Percentile latencies themselves cannot generally be averaged in this way. Evaluating the CDF at a fixed deadline avoids that error.

Find the interval of z for which each policy's predicted miss rate is at most 5%. Separately find where predicted mean elapsed time for Replica is at most that of Preselect. A solution can be empty or the whole unit interval. Use the endpoint point estimates, including their observed sampling noise. Save the numerical predictions and hashes of their input archives before running the new workload. These are plug-in decision boundaries. We do not interpret them as statistical confidence limits.

## Fresh test

Use validation rows 6,144 through 9,215 per task, immediately after the latency study. Assign each consecutive triple in random order to z = 0.25, 0.75 and 0.95. This gives 1,024 prompts at each setting per task. Use new tapes. Randomize the policy order within each pair. Start a fresh four-worker pool per task with 32 untimed groups. Each tested prompt gets exactly one pair. Charge every launched prefix, drain outstanding attempts and reject any difference in logical samples or actions. This is 12,288 additional timed group collections.

Report the predicted and observed miss rates for both rules, mean latency differences and mean extra tokens across all six settings. Preserve every timing trace. For descriptive pointwise 95% intervals, use 2,000 paired block bootstrap resamples. The endpoint blocks each contain 32 consecutive prompts, with both rules at both endpoints. The fresh blocks each contain 32 consecutive triples. Resample the two banks independently. Report actual minus forecast miss rates and raw effects. This resampling addresses some temporal dependence within each run, omitting run-to-run clock drift, estimation of m and machine-to-machine variation.

Do not choose a new multiplier, re-fit the delay or remove a slow cell after measurement. A miss rate above the target when the point forecast was below it is an informative error. It can happen even if the correction is statistically valid and every logical answer transfers exactly.

~~~sh
python -m hedge.mix runs/rebuilt/mix --latency runs/rebuilt/latency --predict
python -m hedge.mix runs/rebuilt/mix --latency runs/rebuilt/latency --root runs/main --measure
python -m hedge.mix evidence/mix --latency evidence/latency
~~~

The first two commands use a fresh output directory and the preceding timing calibration. The third checks the saved predictions, raw treatment assignments, cross-policy equality and complete reductions with NumPy.

## Predictions and observed results

The [forecast file](../evidence/mix/forecast.json) was frozen in local commit `5dbfe39`. At 24.114 ms for arithmetic and 38.4645 ms for grid the model predicted that Preselect would never meet the 5% target over the entire mixture range. For Replica it predicted meeting the target at **98.48%** or more escapable stalls on arithmetic and **75.19%** on grid, rounded. The threshold for improving mean latency is much lower in each case, 6.98% and 0.74% respectively. These are estimates from the original workloads. We only tested three shares on each task.

![Predicted miss rates and fresh measurements on 1,024 paired prompts per point](images/mix.png)

| Task | Escapable | Preselect expected → actual | Replica expected → actual | Replica error in points [95%] | Δ time | Δ tokens |
|---|---:|---:|---:|---:|---:|---:|
| Arithmetic | 25% | 18.33% → 20.70% | 15.37% → 17.58% | +2.21 [−0.56, +5.21] | −1.08 ms | +0.90 |
| | 75% | 18.58% → 19.82% | 8.31% → 10.55% | +2.23 [−0.71, +5.90] | −3.75 ms | +0.88 |
| | 95% | 18.68% → 19.53% | 5.49% → 8.79% | +3.30 [+0.30, +6.39] | −3.68 ms | +0.88 |
| Grid | 25% | 16.59% → 15.53% | 12.65% → 12.30% | −0.34 [−2.69, +1.95] | −2.51 ms | +0.09 |
| | 75% | 16.66% → 19.43% | 5.03% → 6.15% | +1.12 [−0.70, +3.06] | −8.57 ms | +0.08 |
| | 95% | 16.69% → 17.38% | 1.98% → 1.95% | −0.03 [−0.98, +0.94] | −9.88 ms | +0.08 |

Errors subtract the unrounded forecast from the observed rate. The last columns give observed means for Replica minus Preselect on the fresh pairs. All 6,144 pairs matched on logical samples and actions. Both the predicted and the observed rate met the 5% target in just one setting, grid at 95% escapable delays. Its observed interval was [1.17%, 2.83%]. At 75% the point forecast was just above the limit, and the observed interval [4.49%, 8.01%] spans it.

The largest error for Replica was on arithmetic at 95%. It also spent 0.88 more tokens per group than Preselect against a forecast of 0.39. This suggests checking for changes in the distribution of service times relative to the fixed hedge delay. The data cannot identify the cause of drift. [All point estimates and bootstrap intervals](../evidence/mix/summary.json) include the corresponding forecast errors for latency, token work and both policies.
