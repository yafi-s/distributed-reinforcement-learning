# Can the first four predict the full update?

The [additional experiment](extension.md) includes a simple Lottery. After the first four answers, finish the remaining four together with probability 1/4. This page motivates that competitor and specifies a separate exploratory follow-up. This design was written after seeing some training validation trajectories, the initial language batches and some calibration examples. It precedes fitting the controls, computing the held-out frozen banks for seeds 111–120, or obtaining the primary scores. The earlier training plans and six comparisons remain unchanged.

## Time and work at equal per-ticket coverage

Fix one population in the simultaneous model. Let T be the fourth finish time and let the unobserved suffix lengths be $l_i=(L_i-T)_+$. Retain a random subset M of late answers, each with inclusion probability r, conditional on the population. There is no independence requirement between inclusions. All such designs have the same mean additional work $r\sum_i l_i$.

For any $0\le x < \max_i l_i$, the extra barrier exceeds x with probability at least r. Revealing any particular longest answer suffices. With probability r reveal everything, otherwise reveal nothing. This attains equality for every x, so Lottery simultaneously minimizes every quantile of the barrier in this model. But its suffix work has the **largest** possible variability in convex order. For $D=\sum_i l_i>0$ and any convex function $\phi$, the chord on $[0,D]$ gives

$$
\mathbb E\,\phi\!\left(\sum_{i\in M} l_i\right)
\le (1-r)\phi(0)+r\phi(D).
$$

Lottery attains the upper bound. These facts are per prompt. A shared worker queue, bandwidth contention or a batch deadline can change the comparison.

## A conditional benchmark for estimation

Condition on all information H known at the first-four barrier. Assume the remaining ticket marks $X_1,\ldots,X_4$ are independent given H. The marks include everything needed for the target, including scores. For i.i.d. tickets with continuous independent tie keys, knowing the identities and records of the first four, including their keys, leaves one separate threshold constraint on each other ticket. This is one example that satisfies the assumption. Shared delays with latent causes or information about the relative order of unseen marks may violate it.

Choose the reveal set independently of these residual marks given H. Let $g(X)=G_\star$ be the census, assumed square integrable. Require unbiasedness conditional on every full population. Expand g in orthogonal main effects and interactions $g_S$ indexed by subsets of the late tickets. One elementary construction applies the product of centering operators on S and marginal averaging operators elsewhere. These operations commute by conditional independence. Their expansion sums to the identity, and distinct components are orthogonal because one is centered in a coordinate the other omits.

For any fixed tape of scheduler randomness, an estimate Z using only the revealed marks has zero component on S unless $S\subseteq M$. With $\lambda_S=\Pr(S\subseteq M\mid H)$, unbiasedness and the squared-norm inequality for conditional means require $\mathbb E\|Z_S\|^2\ge \mathbb E\|g_S\|^2/\lambda_S$ for each nonzero component. A zero denominator makes unbiasedness impossible. All moments in this paragraph are conditional on H. Subtract the second moment of g, sum the orthogonal components, and use $\lambda_S\le r$ for nonempty S to obtain

$$
\mathbb E\|Z-g\|^2\ \ge\ \sum_{S:g_S\ne 0}(\lambda_S^{-1}-1)\mathbb E\|g_S\|^2
\ \ge\ (r^{-1}-1)\mathbb E\|g-\mathbb E[g\mid H]\|^2.
$$

For a fixed design, revealing S permits adding $g_S/\lambda_S$. Summing these terms over the observed nonzero components attains the first bound if the components are known. Lottery attains both with a single oracle function $C_\star(H)=\mathbb E[g\mid H]$. For a predictor C based on H and an independent continuation indicator J with mean r, use

$$
Z=C+(J/r)(g-C).
$$

Even if the product assumption fails, this expression is unbiased on every fixed pool. Its exact conditional mean squared error at each pool is $(1/r-1)\|g-C\|^2$. Integrating over the unseen marks, the excess risk above oracle Lottery is $(1/r-1)\|C-C_\star\|^2$. This separates the reveal law from the practical difficulty of forecasting a gradient. The optimality comparison assumes a nonadaptive reveal set and fixed individual coverage. A scheduler that learns from one late answer before deciding to finish another is outside this comparison. The [16-population calculation](support.md) is a finite special case.

For a counterexample to extending the estimation benchmark to dependent marks, take two identical fair signs with target their common value, and r=1/2. Revealing a uniform one of the two determines the target perfectly on that support. Lottery misses both half the time and its oracle pays unit squared error on average.

## Practical forecast and measurements

Call the new variant **Forecast**. Keep Lottery's continuation rule and replace its predictor $F/2$ with

$$
C = c_{m0}\sum_{i\in H:r_i=0}s_i+c_{m1}\sum_{i\in H:r_i=1}s_i,
\qquad m=\sum_{i\in H}r_i .
$$

Here H also denotes the set of early IDs. The eight active scalar coefficients permit a nonzero prediction even on an all-failure or all-success head. The two absent classes get coefficient zero. Individual estimates can have coefficients whose sum differs from zero. Their conditional mean still gives the census. No learned prediction is used without the randomized residual.

* Fit the eight coefficients by ridge regression of the census vector on the two early score sums in each count stratum. Sum squared errors over all calibration pools. Add $10^{-4}$ times the sum of squared coefficients multiplied by the design Gram trace divided by eight. Use scale one if this trace vanishes. Use the exact within-pool Gram matrices. Fit a separate table per task and for the strict final-scale language measurement.
* Use exactly the earlier [calibration and held-out units](extension.md). Compare pooled fixed-policy squared error against original Lottery and Preselect. Decompose risk by whether all early rewards agree. Report descriptive paired percentile intervals from 4,000 bootstrap draws of the held-out units with the fitted tables fixed. No language-model update is included.
* For each of the 20 held-out task and seed pairs, train one new policy for 400 updates using this fixed table and the original Lottery's continuation draws. Keep the initial policy, prompt and action uniforms, test rows, decoding and optimizer identical to the earlier extra arms. Compare terminal sampled success against original Lottery, Audit and Preselect with paired, pointwise 95% Student intervals across the ten seeds per task. Report the raw runs. This study is exploratory and has its own output folder.
* Independently check all binary patterns, control fits, unobserved reward masking and the statistical bounds. Report any changes in the [log](run-log.md).

## Results

Changing the control helped most where the ordinary early update carried no signal. On grid, 379 of the 640 held-out pools had four identical early rewards. These pools accounted for **86% of the reduction** in held-out squared gradient error compared with Lottery. This is the drop in the sum of squared errors on those pools divided by the drop across the entire bank. On arithmetic 353 of 640 heads agreed, and they accounted for 40% of the reduction.

| At fixed weights | Forecast error / Lottery | Forecast error / Preselect |
|---|---:|---:|
| Arithmetic | 0.800 [0.755, 0.845] | 1.521 [1.465, 1.585] |
| Grid | 0.688 [0.589, 0.760] | 2.532 [2.257, 2.820] |

Ratios use the sum of conditional squared errors across the bank. The brackets are pointwise 95% bootstrap intervals over the ten held-out models using the same rule table in every draw. See the [full decomposition](../evidence/forecast/summary.json) for the contributions from equal and mixed early rewards.

After 400 updates, sampled test success increased from 18.80% for Lottery to 19.53% for Forecast on arithmetic. The paired gain was **0.73 percentage points** [0.32, 1.14]. On grid, success rose from 62.33% to 63.03%, a change of **0.70 points** [−0.91, 2.31]. Both intervals are pointwise paired 95% Student intervals over ten seeds. The grid result is compatible with either direction. Neither task gave a clear advantage over Audit. [All comparisons](../evidence/forecast/training/summary.json) use the same seeds within each task.

Every new fit used the original Lottery continuation decisions. Since policies evolve separately, the same random uniforms can produce different actions and reveal different late answers. The matched rule controls the chance of continuation. It cannot force identical realized training cost.
