# A direction reversal in a trained policy

Run `make direction` in the [learner environment](reproduce.md). It uses the supplied checkpoint and [checks the measurements](../examples/reversal.py) against the [numerical record](../evidence/reversal.json).

## Why we looked here

The [population study](population.md) had a prespecified count of negative cosines. On the supervised seed-101 grid model, validation row 2,098 gave a cosine near −0.59 and a single-trajectory success rate near 94%. That was the only reversal among 61 eligible rows in this checkpoint. We selected this example **after seeing it**. It uses a different board from the four-collision example on row 2,050.

This follow-up is a diagnostic. We specified [its settings](../configs/reversals.json) after seeing the two seed-101 supervised population tables, before independently computing this case, perturbing the model or examining other complete population tables. All primary scores, stopping budgets and original counts stay fixed.

## What happened on the board

![Board and single-draw success at symmetric perturbations along two directions](images/reversal.png)

The expected Race update and the success gradient have cosine −0.590665. Their norms are about 1.02 and 6.34. Racing fills all four slots within two moves with probability 99.99805%. Here is the result of moving 0.001 in each unit direction and evaluating the entire distribution again. Each number is a probability in percent. The last two columns average over new races.

| Weights | Fail in 1–2 | Fail later | Succeed | Success among first four | Mixed among first four |
|---|---:|---:|---:|---:|---:|
| Original | 0.897 | 5.201 | 93.903 | 98.509 | 5.819 |
| Preselect step | 0.925 | 4.585 | 94.491 | 98.464 | 5.991 |
| Race step | 0.861 | 5.625 | 93.514 | 98.570 | 5.586 |

Race cuts early failures by 0.035 percentage points and adds 0.424 points of later failures. Its own retained success improves by 0.061 points, even as the probability of solving the problem on a single draw falls by 0.389 points. The direction of both changes reverses under Preselect. This is one reason to evaluate a separate stream of unscreened responses.

The directional derivative of success along the unit Race direction is −3.745055. The independent central difference at distance 0.0001 is −3.745054. The corresponding values for the unit Preselect direction are +6.340402 and +6.340597.

## Three checks

1. **Change the integration method.** In the main calculation the kth arrival is marked and we integrate a polynomial over its continuous tie key. Instead partition a draw into a strict prefix of shorter tickets, a tied block at the cutoff, and later tickets. Count assignments with multinomial coefficients. For all original policies compare the resulting law and the contraction coefficients on occupied cells. This needs only the saved joint distribution of length and reward.
2. **Change the precision.** For every negative reported by the population study, repeat the entire neural calculation using float64 weights and activations on that checkpoint, including every path and both expected gradient vectors. Report negative, positive and numerically uncertain cases separately. Do not replace the original statistics. We focus on verification of flagged reversals. This procedure cannot find negatives missed in the original pass.
3. **Change how the neural calculation is done.** For row 2,098 walk a separate tree of legal moves up to termination. Score each complete path by a full teacher-forced pass without sharing cached attention states. Work in float64 on the bundled weights. Compute the direct derivative of success and the expected race update using the discrete calculation. Compare the results to the population table. For each direction take steps in both signs at Euclidean distances $10^{-4}$ and $10^{-3}$ in parameter space and sum the resulting probabilities. Start every step at the original weights. These are normalized raw gradient displacements with no optimizer. They are distinct from the [first AdamW counterexample](adam.md).

## An independent average over cutoff blocks

For one possible cutoff length write $e_r$ for probability mass of shorter answers with reward r, $t_r$ for mass at the cutoff and L for the mass strictly later. Of n draws let a be earlier, b tied, c later, where $a<k\le a+b$. Select $h=k-a$ uniformly from the ties. The h selected marks are i.i.d. from the conditional tie distribution because marks were independent within the block. If the earlier answers have i successes and the selected ties have j, the probability is

$$
\binom{n}{a,b,c}\binom ai\binom hj
L^c(t_0+t_1)^{b-h}e_0^{a-i}e_1^i t_0^{h-j}t_1^j.
$$

Sum these terms by cutoff and number of successes for the group law. For the expected update, in turn replace one of the final four power factors $p^d$ with $d p^{d-1}$ times the coefficient of a single selected score of that reward. Apply that coefficient to each bin in the corresponding block. This is polynomial even at zero cell mass. Neither the lost suffix nor the unselected ties get any score. There is no derivative of their probability factors.

## What this can show

For binary outcomes the expected update on four planned samples is a positive scalar times the gradient of single-draw success. At a negative inner product, a small displacement in the expected Race direction is locally downhill for that prompt. It does not follow that a sampled optimizer step decreases the reward, or that aggregate held-out performance must fall. Reversals can be rare and the gradient on one problem can interfere with others.

## Outcome

All 22 negatives among the 994 prompt-policy pairs above the norm threshold remained negative in float64. The independent multinomial calculation and cutoff quadrature agreed across all 1,024 tables to within $4.0\times10^{-15}$ in the coefficients and $1.2\times10^{-15}$ in the order probabilities. The [recheck summary](../evidence/reversals/summary.json) includes every flagged prompt. The [complete-route perturbation](../evidence/reversal.json) is a stronger, separately coded check on one selected example.
