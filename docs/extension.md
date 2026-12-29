# Can we spend the same tokens more effectively?

This is an exploratory extension. We designed it after the confirmatory matrix started and before running its held-out scoring, fitting these rules or computing the frozen-bank calibration. It cannot replace any primary comparison in [the original plan](protocol.md). The observed development runs, validation curves and four-question language-model pilots informed the decision to explore it. The fixed configuration is [here](../configs/extension.json).

## Three additional training arms

Every policy first obtains the fastest four out of eight. Write H for these four. With the main study's 50% audit, a late ticket is finished with probability 1/4. On average this resolves one extra answer per prompt. We impose this same marginal inclusion probability in each additional arm, conditional on **any** realized population and order. This matches expected decoding work in the simultaneous-launch model. The barrier, realized work, backward cost and physical latency can differ.

* **Lottery.** Finish the entire pool with probability 1/4, and otherwise resolve only H. Take half the fast update as a control, plus four times the residual from that control to the complete four-subset census on continuation. This is an unbiased, simple competitor with no fitted parameters.
* **Nested.** Collect exactly the same data as the original audit at a fixed policy and random tape. Change the coefficients to use every identifiable type of four-subset. Fit a single coefficient table per task on separate frozen models.
* **Allocation.** Fit both a count distribution and the nested coefficients. After the first four arrive, pick a count d in 0 through 4 and then choose d of the four late tickets uniformly. The mean count is one. A late ticket has conditional inclusion probability E[d]/4, regardless of length, score or reward.

For a fixed order and population define the full set of late tickets as L. For a uniform d-subset S of L, compute

$$
M_t(S)=\operatorname{avg}_{B\subseteq H,\,|B|=4-t,\ C\subseteq S,\,|C|=t}G(B\cup C),
\quad 0\le t\le d.
$$

These are scores of groups formed entirely from observed answers. The t=0 entry is the fast update. The t=d entry is the integrated audit update before correcting for continuation. For intermediate t, we also use groups that omit some of the observed late members.

## A constrained second-moment problem

Partition all 70 groups by t, the number of late identities. Their relative frequencies are $w_t=\binom{4}{t}^2/70$. Let $q_d$ denote the probability of drawing count d. For any d at least t, a uniform t-subset of a uniform d-subset is uniform on the t-subsets of L. Thus $\mathbb E[M_t(S)\mid d]$ equals the mean in stratum t, regardless of d. An estimator $Z=\sum_{t\le d} a_{dt}M_t(S)$ has the required mean for every fixed pool if

$$
\sum_{d\ge t} q_d a_{dt} = w_t\quad(t=0,\ldots,4).
$$

These constraints also suffice for an arbitrary vector-valued function of a group. They do not depend on what was observed in calibration. With the original audit reveal rule, $q=(e_0+w)/2$, where $e_0$ puts all mass at zero. The two branches that reveal only H can be merged by conditional expectation. The original audit with those branches merged belongs to this class.

Let $Q_d$ be the matrix of inner products of the $M_t$ vectors, averaged over calibration pools and all uniform d-subsets. Divide all five matrices by a common scale, their combined trace divided by 15. Use scale one for an identically zero bank. Add $10^{-4}I$ to each scaled matrix to obtain $K_d$. This penalty is fixed before calibration and discourages large unstable coefficients. Minimizing the mean squared error is equivalent to minimizing the second moment because the mean is fixed. The penalty changes the optimum, so report unpenalized error on separate pools.

Let $P_d$ extract the first d+1 coordinates from a five-vector. Write $a_d$ for the vector of coefficients for count d. For fixed q minimize $\sum_d q_d a_d^\top K_d a_d$ subject to the five constraints. Setting the derivative of the Lagrangian to zero yields

$$
B(q)=\sum_d q_d P_d^\top K_d^{-1}P_d,\quad
v=B(q)^{-1}w,\quad a_d=K_d^{-1}P_d v.
$$

The objective at the solution is $f(q)=w^\top B(q)^{-1} w$. In code we use linear solves. The matrix B is positive definite when $q_4>0$. For each fixed positive-probability count the objective is strictly convex in the coefficients. A zero-probability row is immaterial.

For Allocation also minimize f over count distributions of mean one, with $4q_4\ge 0.01$ so even the all-late stratum remains observable. The value is convex in q because it is the maximum over v of $2w^\top v-v^\top B(q)v$, affine in q at fixed v. Its derivative in coordinate d is $-a_d^\top K_d a_d$. Parametrize the feasible set by $x_j=j q_j$ for j from 1 to 4. The x coordinates are nonnegative and sum to one. The vertices put 0.01 of the mass on coordinate four and the remaining 0.99 on one coordinate. Recover $q_0=1-\sum_{j>0}q_j$. Check the first-order optimality gap against all four vertices. By convexity, $\nabla f(q)^\top q-\min_{u\ \mathrm{vertex}}\nabla f(q)^\top u$ upper bounds suboptimality. This gives a numerical certificate independent of the solver's exit status.

## Evaluation commitments

* Estimate the matrices using the frozen full-parameter validation banks of supervised seeds 101–110. Report conditional squared error, ideal work and barrier on seeds 111–120. These are independent model initializations on the same validation prompts. For fresh Qwen3 use the first 128 permuted prompts to fit coefficients and the other 128 to evaluate, using the strict verifier and final RMSNorm parameter scores. Bootstrap the held-out units (training seed or prompt) 4,000 times with fixed fitted rules and give descriptive percentile intervals. Report the conditioning and the count probabilities. Do not retrain the language model.
* For **each** new arm run the complete 400-update online study from each supervised seed 111–120 on both synthetic tasks. Use the identical architecture, initialization, prompts, action uniforms, tie breaks, optimizer, batch sizes, evaluation rows and evaluation sampling settings as the original matrix. Freeze each task's fitted rule for the whole run. Randomize the three-arm order within each seed. Score every terminal checkpoint. Report paired sampled-success differences from preselection and from the original audit at fixed updates in percentage points, with pointwise t intervals. Report step-level work, barrier and greedy success descriptively. All comparisons use the same ten paired seeds per task. The six primary intervals still use all twenty seeds.
* The additional training runs generate all potential samples and mask outcomes, like the main training experiment. A change in the learned policy can change the lengths and therefore realized cost. No equal-work claim applies across different policy trajectories.
* Check mean constraints, pooled moment and cost calculations against direct enumeration on small examples. Preserve fitted coefficients and exact input identities. The masked learning path should never inspect the unobserved rewards. Record any numerical issues or changes in [the experiment log](run-log.md).

## Results

On the supervised policies for seeds 111–120, **Allocation reduced squared gradient error by 7.8% relative to Audit on each task** after rounding. The corresponding paired 95% intervals for the reduction were [6.1, 9.8]% for arithmetic and [4.3, 12.2]% for grid. Nested reduced error by 7.5% and 4.6%. These changes left a large gap to Preselect. At fixed weights, Allocation's squared error was still 1.69 and 2.46 times as large. The [held-out bank results](../evidence/extension/summary.json) include all fitted methods and the separate language comparison.

The learning results were less decisive. With 400 updates per arm, the following are changes in sampled test success relative to Audit in percentage points. Intervals are pointwise 95% paired Student intervals over ten seeds. No adjustment is made for the number of exploratory comparisons.

| Method | Arithmetic | Grid |
|---|---:|---:|
| Lottery | −0.44 [−0.82, −0.05] | −1.48 [−2.82, −0.14] |
| Nested | +0.16 [−0.36, +0.67] | +0.21 [−0.83, +1.26] |
| Allocation | +0.25 [−0.18, +0.68] | −0.34 [−1.64, +0.97] |

Both fitted methods produced intervals spanning zero on each task. Their frozen-policy gains give little guidance about the final ordering. Lottery shortened the expected barrier at fixed weights by 3.2% and 4.1% relative to Audit. It also had the lowest mean modeled barrier of these methods during training and the lowest sampled success of the three. Its [predictive variant](forecast.md) holds the reveal law fixed.

The [training archive](../evidence/extension/training/summary.json) includes absolute scores, direct comparisons to Preselect and the per-seed resource totals. The Preselect and Audit references here use only seeds 111–120. Their means differ slightly from those in the 20-seed primary experiment.
