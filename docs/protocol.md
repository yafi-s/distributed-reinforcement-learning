# Locked protocol for the two training experiments

Recorded in local Git before starting the confirmatory seed matrix. This is a dated analysis plan, without an external registry or a trusted timestamp. The machine-readable specification is [configs/main.json](../configs/main.json). Changes or failures after launch belong in a separate log.

## Question and target

For the same prompt, what happens when we learn from the first four out of eight completions instead of four preselected samples? Can random continuation and a correction tied to the observed fast gradient recover the expected on-policy update? What happens after many nonlinear optimization steps?

The estimand for the correction is the raw gradient of a single on-policy, group-standardized, binary reward surrogate conditional on the current model and all eight potential responses, averaged over every four-subset. We use sums of action log probabilities, mean over four responses, population standard deviation, zero advantages for constant groups, one update per sample collection, no clipping, no KL loss, and no reuse of stale samples. The claim stops before the AdamW step. The learned policies can differ even if expectations match.

## What informed the plan

* A prior length replay on two public Qwen3-0.6B GSM8K shards found that the first eight of sixteen answers produced fewer mixed groups. This motivated testing for bias. There was no gradient update in that replay.
* Development used initialization seed 44, RL seed 551, 512–1,024 validation prompts and periodic teacher-forcing checkpoints. At 1,500 arithmetic warm-up steps the sampled success at RL step 350 was about 19% for preselection vs 14% for the race. Grid results after 100 warm-up steps and 300 updates were both around 54%. These are exploratory. The new starting points use 1,800 and 300 steps to avoid both a near-zero reward and a nearly solved task.
* Software smoke runs exercised the first 20 test rows with tiny networks. The evaluation below skips the first 64 rows. No development seed enters its intervals.

## Design

1. Build both datasets with `python -m hedge.tasks`. They use fixed splits by operand set and wall layout, respectively. The arithmetic model learns to emit a valid left-to-right arithmetic program using at least two of five numbers without replacement. Every solvable target from 1 to 50 is present for each operand set. The grid model sees only a 4 by 4 board and its own move history. Entering the goal earns one. A collision or a timeout earns zero. A goal on step ten counts.
2. Use seeds 101 through 120 separately on both tasks. Each seed trains an independent four-layer causal Transformer from scratch, then shares those exact weights across the seven arms. Supervised learning uses demonstrator actions, AdamW with learning rate 0.0008 after a 50-step linear warm-up, batch 128 and gradient norm clipping at 1. The supervised optimizer state is discarded.
3. Each arm trains for 400 updates of 16 independently sampled prompts. Arithmetic uses learning rate 0.00006 and grid 0.00008. AdamW has no weight decay in RL and betas (0.9, 0.95). Sampling temperature is one. All arms use the same prompt draws and per-token uniforms at the same step, indexed by seed plus 10,000, step and stream. We generate all potential completions during this experiment. Masking controls which gradients reach the optimizer. We count work and delay under a separate idealized schedule.
4. Arm order is shuffled within each seed. Every 100 updates we record 512 validation prompts for learning curves. There is no early stopping or best checkpoint selection. For confirmatory evaluation use rows 64 through 2111 (zero-based, inclusive) of the shuffled test bank. Measure sampled success over four fresh draws per prompt using common uniforms from seed plus 20,000. Measure greedy accuracy separately. Record the warm-up model on the same bank.
5. Collect all 20 paired seeds per task. Rerun any interrupted arm from its initial checkpoint, preserving failed directories. Do not replace poorly performing seeds. Report failures or an incomplete matrix. The analysis unit is the training seed, conditional on these fixed tasks, prompts, recipe and machine.

## Arms

| Arm | Rule |
|---|---|
| uniform | Launch and use a preselected four-subset. |
| race | Launch eight and use the first four. Independent random ordering breaks ties. |
| audit | Flip a fair coin per prompt. If heads, finish any remaining planned tickets. Use half the fast gradient as a control, plus the inverse-probability weighted residual to the conditional average over planned groups with those same late tickets. |
| paired | Same as audit, using the single planned subset in the residual. |
| mixture | Train on the planned four when continued, otherwise on the fast four. No correction. |
| permuted | Before the race, randomly reassign durations among responses to the same prompt. Use only to test the effect of a length–content link at fixed updates. |
| census | Finish all eight and average the gradients of all 70 four-subsets. |

## Primary and secondary outcomes

**Primary.** At 400 updates, report mean paired differences in sampled success, in percentage points. Compare race minus uniform, audit minus race, and audit minus uniform in each task. Use two-sided Student t intervals on the 20 seed differences, Bonferroni-adjusted across these six comparisons for 95% simultaneous coverage under the t assumptions. Show raw paired data. No equivalence claim follows from an interval spanning zero. The expectation is that racing changes learning and correction can reduce the effect. The direction and magnitude in each task are empirical.

**Secondary.** Report the other arms, greedy performance, completion length, initial performance, shortest-solution strata, gradient diagnostics and fixed-budget outcomes descriptively. Where shown, secondary 95% intervals are pointwise. Compare work budgets of 74,000 and 40,000 generated tokens and summed per-prompt barrier budgets of 18,000 and 10,000 steps for arithmetic and grid respectively. At each cap take the last complete update within budget, stopping at the terminal policy if it never crosses. Do not interpolate or rank the permuted control by cost. Count every token from losing attempts up to cancellation. The ideal schedule starts each group's candidates together at one token per active lane per step. Sum the time of the last required response across groups. There is no modeled contention or launch cost. This metric does not measure wall-clock speed or total optimizer FLOPs.

The real worker study, frozen-gradient measurements, robustness probes, natural-language extension and any further analysis are complementary. They cannot silently replace a primary endpoint.
