# Training under a physical deadline

This study asks how many actual updates a learner fits into a short service window, and how much the policy changes. It supplements the longer, fixed-update study and its idealized budget calculations. It is exploratory. It was specified during the main trial after observing development and validation curves.

## Protocol

* Use the first eight supervised seeds per task, each as the starting point for the same four policies as the [latency benchmark](latency.md). Use 8 prompts per batch, 4 CPU workers, one learner, the main task's learning rate, and the same four-of-eight update. Keep all four workers available to every policy.
* Use the first-attempt stall environment. Independently per prompt, with probability one third choose a uniform logical slot from eight. Delay its first physical attempt, if it ever launches. Reuse the frozen benchmark's per-task stall duration and hedge delay. At most one speculative copy can run per group. This deliberately favors redundant work that escapes stalls. Healthy and shared stalls are evaluated separately in the latency experiment.
* Interleave all four runs for each starting model. Within each task and each block of four seeds, use a randomized, balanced order. Each policy appears once in each position and follows each other policy once in adjacent positions. Randomize the order of the 16 task and seed pairs. Keep prompt draws, planned identities, action tapes, stall slots and continuation coins paired by learner step. Use seed offsets 60,000 and 70,000 for training and testing.
* Exclude worker startup, loading, scoring, offline trace verification and durable recording from the timed region. Start a monotonic clock before the first prompt draw. Include prompt sampling, dispatch, draining, learner updates, publication to workers, in-memory tracing, a copy of the parameters and a digest at every step. No other experiments run during this measurement. This is one host. Normal operating system noise and CPU quota enforcement remain.
* Take the last whole update whose in-memory snapshot completes within 30 seconds. Always run the next update through its snapshot to prove the boundary. Log the overrun and its work separately. Score only the earlier model. An overrun changes neither the selected policy nor its reported within-budget token count. A hard deadline could require aborting in-flight tasks. The reported scores are for a checkpoint available by the deadline.
* Evaluate the selected policy on test rows 2,112 through 4,159, disjoint from the main evaluation. Measure mean sampled success over four draws per row and greedy success separately. Report throughput, charged decode tokens, sampled success and paired differences from preselection across the eight seeds, with descriptive two-sided pointwise 95% Student intervals. These effects include order selection, throughput, optimization and timing variation.
* Check every saved group against a separate event and coefficient reader. The preselection and replica runs must match **every** parameter digest through their common step count, including the shorter run's boundary crossing. Check every learning rate, training input, timing calibration and starting model against the other studies.

The checkpoint horizon is short. It is useful for comparing actual mechanics and for exposing how a policy that fits more steps into a window can still train differently. It cannot predict production speed or a converged model's quality. The file [configs/wall.json](../configs/wall.json) records the design.

## Replay the decisions without running a timer

A second host can replay **which answers the learner used** even if it cannot reproduce the measured clock. Start from the supervised weights, reconstruct every minibatch and regenerate every accepted action one ticket at a time. Recompute gradients from verified weights and the changing policy. Compare the gradient norm and parameter digest at each step, including the first update outside the window. Restore the previous model and repeat both evaluations. See the [replayer](../hedge/wall_replay.py), [shared backward pass](../hedge/retrace.py) and [test of the deadline boundary](../tests/test_wall.py).

To check one recorded run, use the extracted [checkpoint archive](checkpoints.md) with the locked learner environment. All 40 supervised models are included. The following commands export the in-budget model, then draw a new group from it.

~~~sh
python -m hedge.wall_replay evidence/wall --root checkpoints --cell grid 101 audit --export runs/at-deadline.npz
python -m examples.inspect_group runs/at-deadline.npz --board 'S..#/.#../...#/.G..' --seed 57
~~~

To replay the full set of published traces you need the supervised checkpoints for seeds 101 through 108 in the original directory layout. Omit `--cell` and `--export` and pass `--root checkpoints --jobs 4`. Each process replays a different trace and uses one CPU thread. No inference service is involved. Results require bitwise-matching initial models and numerical kernels. For the traces from a new timing measurement, use `make wall-replay JOBS=4` to create the comparison records in `runs/rebuilt/wall`.

We replayed **all 64 traces** in a second installation from the extracted supervised checkpoints. We regenerated 351,046 accepted answers and matched all 10,434 model digests, including the overruns. The sampled and greedy summaries matched at all 64 in-budget endpoints, covering 655,360 evaluation draws in total. Each [replay record](../evidence/wall/replay.json) links a trace digest, the digest of the ordered model states and the particular in-budget model that was scored.

The lightweight `make verify` command verifies the archived timing boundary, assignment, coefficients, charged work, score arithmetic and replay receipts. Rerunning the gradients and individual action draws requires the learner environment. Replay conditions on the recorded decisions. It cannot establish what the original clock would have measured under a different completion order.

## Results after thirty seconds

The 64 runs completed **10,370 in-budget updates** with 1,264,334 generated tokens. We excluded the 64 updates crossing the boundary, including 7,743 additional tokens. The latest accepted snapshot on each run finished between 0.149 and 316.921 ms before its deadline. The next finished between 2.266 and 267.583 ms after. The full [per-run records and summaries](../evidence/wall/summary.json) include these margins and separate work counts.

Both difference columns compare with Preselect over the same eight starting policies. Intervals are pointwise, conditional on this host and its injected stalls. A draw is a sample from the policy without any completion filter. Token columns count all in-budget generated actions including discarded ones.

| Task | Rule | Updates | Δ updates [95%] | Tokens | Draw | Greedy | Δ draw in points [95%] |
|---|---|---:|---|---:|---:|---:|---|
| Arithmetic | Preselect | 147.38 | — | 18,453 | 17.30% | 23.76% | — |
| | Replica | 197.88 | +50.50 [+37.77, +63.23] | 25,403 | 17.74% | 23.70% | +0.45 [−0.14, +1.03] |
| | Race | 198.88 | +51.50 [+39.88, +63.12] | 33,684 | 17.60% | 23.86% | +0.30 [−0.01, +0.62] |
| | Audit | 142.38 | −5.00 [−12.32, +2.32] | 27,042 | 16.78% | 23.16% | −0.52 [−0.94, −0.10] |
| Grid | Preselect | 115.25 | — | 8,326 | 59.55% | 63.45% | — |
| | Replica | 183.00 | +67.75 [+59.44, +76.06] | 13,296 | 61.51% | 64.67% | +1.97 [+0.89, +3.04] |
| | Race | 188.00 | +72.75 [+58.40, +87.10] | 18,351 | 60.08% | 62.35% | +0.53 [−0.40, +1.46] |
| | Audit | 123.50 | +8.25 [+1.29, +15.21] | 13,487 | 57.98% | 62.08% | −1.56 [−3.42, +0.30] |

Replica fit more updates in **all 16 pairs**, 34.27% and 58.79% more by ratios of the two tasks' mean counts. It had higher sampled success in 5/8 arithmetic and 7/8 grid pairs. Preselect and Replica matched all 2,117 common parameter digests, including the shorter run's first overrun in every pair. They traversed the same training trajectory where both were observed. This isolates the effect of how far along that trajectory the clock allowed them to go.

Race also completed more updates than Preselect in every pair. Its mean changes in success were positive, with wide intervals spanning zero. Why can it look competitive here after losing all 40 fixed-update pairs? A queued, four-worker race has a different selection law from a simultaneous launch. It can also train longer in update count by bypassing slow slots and gets only eight prompts per step. In this study those changes are bundled. We cannot attribute the contrast with the main result to any single one.

The injected workload favors a backup that escapes the delay. On [healthy workers and shared stalls](latency.md), measuring a frozen policy gives a much less favorable picture. The timed experiment does not establish the same speed benefit under those conditions. Replication also draws more tokens per window, partly because of the additional steps.
