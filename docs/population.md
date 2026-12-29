# Is the gradient biased after averaging over every possible answer?

The [frozen measurements](measurements.md) first draw eight answers and ask how accurately a rule estimates the census of that pool. Even when duration and reward are unrelated, the fastest four can be atypical by chance. We also want the **population gradient** of each sampling procedure at a trained policy, integrating over all possible answers and ties. This requires a separate calculation.

This is a mechanistic, exploratory analysis planned while the main trial was running. We had seen validation curves, supervised examples including grid row 2,050, the finite counterexample and some frozen-pool statistics. We had not computed full-population gradients on the trained models. Use the two preselected seeds with complete portable comparisons, 101 and 111. For each task evaluate the supervised start and each of the 400-step Preselect, Race and Audit checkpoints. Use every validation prompt at rows 2,048 through 2,111. That gives 1,024 prompt and policy combinations across 16 policies, with considerable overlap in problems and training histories. No test prompt or new optimizer step enters this analysis.

## Integrating an entire race

Let $p_{\ell r}$ be the probability that one response to a fixed prompt has length $\ell$ and reward $r\in\{0,1\}$. Let $d_{\ell r}=\nabla_\theta p_{\ell r}$. This derivative is the sum of the scores of responses in the bin weighted by their probabilities. The action grammar is fixed by the history and environment. Rank n independent responses by length and break ties by an independent uniform variable per response.

Imagine that the kth response to finish has length $\ell$, tie key u and reward r. For $z=0,1$ define

$$
A_z=\sum_{l<\ell}p_{lz}+u p_{\ell z},\qquad
D_z=\sum_{l<\ell}d_{lz}+u d_{\ell z},\qquad B=1-A_0-A_1.
$$

An earlier response with reward z has probability mass $A_z$ and score integral $D_z$. Among the $k-1$ earlier responses write $m_1=m$ and $m_0=k-1-m$. Let $w_{jz}$ be the weight of one response of reward z in a group of k with j successes, as in [the target](math.md). It vanishes when j is zero or k. There are $k\binom nk\binom{k-1}m$ assignments of roles. At fixed $\ell,u,m,r$, each assignment has density $B^{n-k} p_{\ell r}\prod_z A_z^{m_z}$. To find the weighted score integral, replace the probability factor for a winning ticket by the corresponding derivative, one ticket at a time. This gives the contribution per assignment

$$
B^{n-k}\left[
w_{m+r,r}\,d_{\ell r}\prod_z A_z^{m_z}+
p_{\ell r}\sum_{z:m_z>0}
m_z w_{m+r,z}D_z A_z^{m_z-1}A_{1-z}^{m_{1-z}}
\right].
$$

Sum over the assignments, $\ell,m,r$ and integrate u from zero to one. No score of a losing ticket appears. **Do not differentiate the whole event probability.** That would also differentiate the chance of a losing ticket, changing the estimator. The integrand is a polynomial of degree at most $n-1$ in u, so $\lceil n/2\rceil$ Gauss–Legendre nodes suffice, including discrete lengths and tied successes and failures. At eight launches this is a four-point calculation. Accumulating the factors of each $d_{\ell r}$ gives one vector–Jacobian product with the joint probability table. This argument applies to any finite distribution of durations and binary rewards.

For Preselect, write $q=\sum_\ell p_{\ell 1}$ and $M\sim\operatorname{Binomial}(k,q)$. The mean group update is

$$
\frac{\mathbb E\sqrt{M(k-M)}}{k q (1-q)}\,\nabla_\theta q.
$$

Use the expanded polynomial form, canceling a factor of q and $1-q$ in each mixed term. This avoids dividing by tiny probabilities. The scalar is positive, so a negative inner product with this reference is also a negative directional derivative of success for the prompt. The population mean of each conditionally unbiased correction equals the same reference at a given policy.

## Measurements and checks

* Enumerate all terminal trajectories including collisions, timeouts and sampled stop actions. Reuse model computations for shared prefixes. Never combine two histories just because the agent is in the same cell. Use the trained float32 Transformer with float64 probability arithmetic, summing contributions over chunks. Compare the total mass to one. This is exhaustive integration up to numerical roundoff. It does not imply bitwise equivalence for distinct attention kernels or batching orders.
* For each prompt archive length and reward probabilities, the number of legal answers and successes by length, the race and reference contraction weights and the two-by-two Gram matrix of their full-parameter expected gradients. Also keep the Gram matrix of the average gradients across the 64 prompts per policy.
* Report the pooled projection $\sum_x R_x^\top U_x/\sum_x\|U_x\|^2$ and the relative error $\sqrt{\sum_x\|R_x-U_x\|^2/\sum_x\|U_x\|^2}$, where U and R denote Preselect and Race at the **same** weights. Also report the cosine between average gradients, counts of negative per-prompt cosines below $-10^{-6}$ when both norms exceed $10^{-10}$, and the number excluded by that tolerance. Pool by task and starting policy type across the two seeds, retaining per-policy summaries. Every prompt receives the same multiplier inside the sums. Larger reference gradients naturally influence the projection more.
* Verify the contraction on small distributions by exact discrete enumeration with ties, against the closed-form Preselect limit when $n=k$, and with independent checks of the response tree on both tasks. Recompute trajectory counts, all contraction weights and descriptive statistics with NumPy only. The neural gradient pass itself requires the checkpoint and PyTorch.

The diagnostic is about direction at a fixed policy. A gradient comparison at one checkpoint cannot attribute differences in learned policies to that single step. The race uses eight logical token lanes with identical speeds and no stalls. The physical worker pool is a separate experiment.

## Floating-point normalization

Let $v_i$ be the product of conditional probabilities along the ith leaf. The same prefix can be computed in different vectorized batches for two leaves. A small change in the last bits of the logits can perturb the sum $Z=\sum_i v_i$. We keep and check Z before normalizing. With $p_i=v_i/Z$ and frozen contraction coefficient $c_i$, the derivative is

$$
\sum_i c_i\nabla p_i = \sum_i \frac{c_i-\sum_j p_j c_j}{Z}\nabla v_i.
$$

This expression is used for both gradients. We require $|Z-1|<10^{-5}$. The code repeats the forward pass under autograd and checks identical leaf values. It also repeats the complete calculation in float64 on the first three validation problems in each seed-101 supervised bank, comparing the two gradient vectors and joint distributions. This precision check follows a [development observation](run-log.md) on a random model.

## Try the selected example

`make case` reads the bundled [grid checkpoint](../examples/grid-101.npz), recreates row 2,050, differentiates the exhaustive response law and takes four separate, in-memory steps on the recorded group. Of 4,243 legal terminal paths, 71 reach the goal. Summing the model probabilities of the winning paths gives 44.992% success. Four preselected answers all fail with probability 9.16%. The four fastest of eight all fail with probability 56.43%. On this one problem, the population race gradient projects onto the reference at 0.403 times the reference squared norm.

In the observed group, all four early answers are the same one-step mistake. The correction branch here happens to give exactly twice the preselection gradient. With a fresh AdamW state, the first adaptive step largely cancels that scale factor. The two copies both reach 59.756% on this problem. The Race copy remains at 44.992% and Census reaches 57.114%. The example demonstrates the difference between a realized gradient, an expected gradient and an optimizer step. It is selected for illustration. Read [the held-out plan](protocol.md) for the training comparison.

Run `python -m examples.maze --json` for the full calculation. After the other archives have been regenerated, use `make population` to measure all 16 policies. The [portable checkpoint archive](checkpoints.md) includes all of them. The command `python -m hedge.population evidence` checks the exhaustive counts, integration coefficients and reductions on the shipped records.

## Across all validation pairs

The [full reduction](../evidence/population/summary.json) integrates 12,630,824 trajectories. Before normalization the largest deviation of total mass from one was $2.98\times10^{-6}$ or smaller. In the six higher-precision comparisons the largest relative gradient discrepancy was $1.72\times10^{-6}$ or smaller. We found 7 negative cosines in 511 eligible arithmetic comparisons and 15 in 483 grid comparisons. The remaining 30 prompt-policy pairs had one or both norms at or below $10^{-10}$. The 16 pairs of mean directions, each averaged over a complete 64-prompt block, had positive cosines (0.608–0.952). The next check [recomputes the 22 reversals](reversals.md) independently.

![Expected full-gradient cosines versus chance of success under the same model, by source of model weights](images/population.png)
