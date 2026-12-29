# Why did training on the fastest programs produce longer answers?

**Post hoc.** We designed this intervention after reading all primary scores and shortest-solution breakdowns. Race produced 4.68 actions on average on arithmetic, versus 3.83 with Preselect. Its largest losses occurred on questions solvable with just two operands. Before measuring the new policies we set the [protocol](../configs/stopping.json) below. The intervention uses a separate window of validation rows. No fitting or selection of a replacement policy is involved.

## Swap one decision at a time

A program uses up to five numbers. At every legal prefix x separate a model's policy into the probability $h(x)$ of stopping and the distribution $c(a\mid x)$ of the next non-stop action conditional on continuing. Stopping is impossible before two operands and compulsory after five. For each of the original 20 arithmetic starts use the terminal Preselect (P) and Race (R) models. Form four policies by taking c from one and h from either. A hybrid at prefix x stops with probability $h_j(x)$, otherwise it samples from $c_i(\cdot\mid x)$. Each model sees exactly the same prefix. This changes the function used at inference. It does not imply a distinct stopping module inside a Transformer.

For each content source i, sample a complete five-operand path under $c_i$, temporarily disallowing stop. At prefix length $t=2,3,4,5$, compute the current number $v_t$ and both models' stop probabilities using the ordinary grammar. For either stopping source j define

$$
w_{jt}=h_j(x_t)\prod_{s=2}^{t-1}(1-h_j(x_s)).
$$

Use $h_j(x_5)=1$. These four weights sum to one. Conditional on the forced path, return $\sum_t w_{jt}\mathbf 1[v_t=y]$ for success and $\sum_t w_{jt}(t+1)$ for length including stop. Prefixes are sampled only from the continuing distribution. Summing over forced suffixes gives one for every stopped prefix. Averaging over forced paths therefore estimates ordinary sampling performance on the diagonal, and the corresponding hybrid's performance off diagonal. Integrating the stopping draws removes one source of sampling noise. Exact reward tests are used for scoring only.

## What we will measure

* Use shuffled arithmetic validation rows 16,384–18,431, four paths per question and content policy, and training seed plus 130,000 for non-stop draws. Share uniform variates across the two paths' sources. Use the same path for both stop rules. Generate at temperature one in batches of 256. Use the 20 original terminal model pairs. Retain all 327,680 forced paths and their conditional stop probabilities, rounded once to float32 for storage. Use float64 for the reduction.
* Report all four cells overall and by shortest solution size (2, 3, 4+). For each outcome Y split $Y_{RR}-Y_{PP}$ into the average of the two stop swaps $[(Y_{PR}-Y_{PP})+(Y_{RR}-Y_{RP})]/2$ and the average of the two content swaps. This weights both paths around the square equally. Report the interaction $Y_{RR}-Y_{RP}-Y_{PR}+Y_{PP}$ too. Use descriptive pointwise paired Student intervals across training seeds for the two components. Also estimate the probability a program reached the target at a legal prefix but eventually stopped with the wrong value.
* Check the reduction against explicit enumeration on toy paths, compare incremental and full-history stop probabilities on a small model, verify every stored action and bind all source policies by SHA-256. Include each seed's values. The hybrids can send one model prefixes that it would rarely visit. They probe the trained policies' decisions. They cannot identify what caused a parameter to change during training.

Run `make stopping OUT=runs/main REBUILT=runs/replication` after archiving the main training experiment, or `python -m hedge.stopping evidence` to check the published records without PyTorch.

## Measurements

The [327,680 paths](../evidence/stopping) and [seed-level results](../evidence/stopping/summary.json) give the following averages.

| Arithmetic source | Stop source | Success | Reached the target but stopped wrong | Actions |
|---|---|---:|---:|---:|
| Preselect | Preselect | 20.36% | 0.74% | 3.81 |
| Preselect | Race | 17.87% | 5.09% | 4.48 |
| Race | Preselect | 18.62% | 0.72% | 4.01 |
| Race | Race | 16.47% | 4.72% | 4.67 |

Using Preselect's stopping rule with Race's arithmetic choices raised success by 2.15 percentage points. The reciprocal swap reduced success by 2.49 points. Averaging the two orders, the stop rule contributed −2.32 points [−2.66, −1.98] and the arithmetic choices contributed −1.57 points [−1.80, −1.34]. The former also contributed 0.67 of the extra 0.86 actions. The direction depends on the problem. On questions needing at least four operands, the Race stop decision contributed **+0.57** points, with a descriptive interval of [+0.33, +0.80].

A further post hoc observation comes from adding the first two outcome columns. Preselect reached the target at a legal prefix on 21.10% of draws and Race on 21.19%. The difference is small, with different paths and different amounts of computation. A policy can reach a previously missed solution by continuing, or move past an existing solution before it stops. Both effects can occur together.
