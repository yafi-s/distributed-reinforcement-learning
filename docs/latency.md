# Local latency experiment

This is a separate, frozen-model stress test. No timing numbers from the training matrix or worker recovery runs enter this comparison. All settings are in [configs/latency.json](../configs/latency.json).

**Unit of measurement.** A single prompt group served on four CPU worker processes, with one single-threaded PyTorch decoder per process. The controller uses a monotonic clock around the synchronous `collect` call, including dispatch, verification, weight calculation and draining canceled attempts. Tape creation, gradient computation, disk writes and startup are outside the clock. We hold the worker count fixed. With eight tickets, some requests wait for a free worker. The controller records a separate barrier timestamp when all required results have arrived. This study uses collection latency through drain as its main measure.

**Calibration.** Use the first supervised seed (101) of each task. Use a warm-up of 32 groups and a separate calibration set of 256 preselected groups per task. Take the median controller time to the last required result (barrier) during calibration. Freeze the hedge delay at 1.1 times this median, and the injected stall at six times the median, rounded to integer microseconds. A free worker can spend at most one extra launch per group for a replica. Calibration and warm-up use validation rows immediately preceding the study rows.

**Load.** For each task, use 2,048 validation prompts starting at index 4,096. Run all 12 combinations below for a prompt in random order before moving to the next prompt. Hold the prompt, policy, logical random streams, planned slots, dispatch order, continuation coin and choice of delayed slot fixed within that block. Four policies perform the work.

* Preselect four of eight logical identities and launch those four.
* Preselect the same four and allow one delayed replica with the original random stream.
* Race eight independent identities for four results.
* Use the same race with a 50% probability of continuing the missing planned samples for the integrated estimator.

Three environments distinguish independent delays from common causes.

* **Healthy.** No delay is injected. Normal machine variability remains.
* **First attempt.** With probability 1/3, choose one slot uniformly from all eight and delay its first attempt. An independent replica escapes this delay. The slow slot can be outside the planned set, or a race can finish before it launches.
* **Shared.** Use the same sampled slot and delay on every attempt of that slot. Replication cannot remove the underlying delay.

All delays are interruptible waits, separate from real model decoding. These are controlled stress conditions. The stall frequency and duration are design choices, without a claim about production fleets.

**Analysis.** Report the median, 95th and 99th percentiles of elapsed time and the mean number of generated tokens, including canceled prefixes and late completions. Compute relative p95 changes and changes in mean work against preselection from the same prompts. For descriptive 95% percentile intervals, resample blocks of 32 consecutive prompts, each with all 12 observations, 2,000 times within each task. This preserves pairing and some temporal dependence. These are pointwise intervals on one host. They omit machine-to-machine variation and longer periods of dependence. Treat p99 as descriptive because it concerns about 20 observations per cell. In addition to checking every event, verify agreement of actions whenever two treatments complete the same slot, and exact equality of planned and accepted slots under replication.

Run `python -m hedge.bench evidence/latency` to check the archived timings. To collect a new benchmark with the original warm checkpoints, use `python -m hedge.bench runs/my-latency --measure --root runs/main` on a quiet Linux machine. Wall times will vary.

## What finished sooner?

Both tasks used the same four workers per group. The [arithmetic calibration](../evidence/latency/arithmetic-calibration.json) gave an 8.038 ms median barrier, an 8.842 ms hedge delay and a 48.228 ms stall. The [grid calibration](../evidence/latency/grid-calibration.json) gave 12.8215, 14.104 and 76.929 ms. Replica accepted the same four identities and actions as Preselect in all **12,288** comparisons.

| Task | Delay | Preselect p95 | Replica p95 | Relative change [95%] | Token change [95%] |
|---|---|---:|---:|---:|---:|
| Arithmetic | Healthy | 17.99 ms | 18.44 ms | +2.49% [−5.88, +11.55] | +2.73% [+2.17, +3.40] |
| | First attempt | 58.24 ms | 22.79 ms | −60.86% [−67.12, −52.59] | +2.52% [+2.00, +3.10] |
| | Shared | 58.40 ms | 58.88 ms | +0.83% [−0.06, +1.53] | +2.83% [+2.20, +3.51] |
| Grid | Healthy | 18.43 ms | 20.67 ms | +12.16% [+5.83, +20.87] | +1.75% [+1.26, +2.32] |
| | First attempt | 86.41 ms | 25.59 ms | −70.38% [−71.71, −69.26] | +1.61% [+1.15, +2.10] |
| | Shared | 87.15 ms | 87.04 ms | −0.12% [−0.86, +1.09] | +1.62% [+1.21, +2.04] |

![Changes in p95 by treatment, with intervals from paired resampling of blocks of prompts](images/latency.png)

A copy can escape a delay on the first attempt. With a common delay, both changes in p95 for Replica are close to zero while both token costs rise. There is a downside even without injected stalls. The 95th percentile on healthy grid workers rose by 2.24 ms. The increase in attempts includes copies of healthy but long generations.

Race bypassed shared delays, bringing p95 to 18.22 ms and 20.59 ms respectively. It generated 34% and 36% more tokens on average than Preselect and accepted the exact planned identities only 1.6% and 1.3% of the time. For context, two independent uniform four-subsets of eight coincide with probability 1/70. On a continuation, Audit still has to finish missing planned samples, so a single delayed slot can bring its tail close to that of Preselect. The [full measurements](../evidence/latency/summary.json) include the absolute medians, p99s, canceled work and raw relative intervals.

We used these two endpoints to [predict the fraction of groups missing a deadline](mix.md). The [timed training experiment](wall.md) checks whether lower latency lets a learner finish more updates.
