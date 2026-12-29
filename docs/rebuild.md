# Can a clean checkout reproduce every fit?

The small [single-arm commands](reproduce.md#3-repeat-a-training-cell-from-initialization) are the quickest way to check a training run on your machine. The complete check covers the two synthetic training matrices. It starts from random initialization, rebuilds the supervised policies, computes fresh calibration measurements, fits the four additional rules and compares every recorded outcome with the original. This is a software reproduction using the same seeds.

## Run the entire comparison

Use the [learner installation](reproduce.md#2-install-the-learner) on x86-64 Linux. Choose a new path without spaces. The default is `runs/refit`. Allow several hours on a multicore CPU and at least 5 GiB of free space after installation. Four jobs ran within a 16 GiB memory limit here. Use `JOBS=1` if needed.

~~~sh
make reproduce-matrix JOBS=4 REPEAT=runs/independent
~~~

This one command uses the [Makefile](../Makefile) to run the following stages sequentially.

1. Recreate all six input files, fit every supervised model and branch into seven on-policy learners per starting point. An independent solver checks the task splits, demonstrations and shortest lengths.
2. Score the 800 primary endpoints and archive the raw logs. This includes 40 starts, 280 terminal policies and 480 budget snapshots. A shuffled-duration control writes two more snapshots per seed and task. Those 80 files have no meaningful budget interpretation. They are checked for identical weights and excluded from the score tables and the [880-model download](weights.md).
3. Draw 64 fresh groups at each supervised checkpoint using the original validation rows and random tapes. Measure their score inner products again. Fit the allocation and prediction rules on the first ten seeds per task. Use all 40 regenerated supervised models for the frozen analysis. The same reduction also needs the [fixed Qwen bank](measurements.md), which is copied from the numerical evidence. No Qwen responses enter synthetic training.
4. Train and score 60 additional policies and 20 Forecast policies from the remaining ten starting points per task. Compare all 80 with the originals.
5. Check every saved evaluation, every recorded RL update, supervised measurements, budget decisions and model hashes. The supervised logs summarize intervals of 300 updates. The RL histories have one row per step.

The phased instructions in [the reproduction guide](reproduce.md#4-rebuild-the-full-cpu-training-studies) also cover the trajectory, stopping and sensitivity studies. The matrix check focuses on the fits. It excludes those additional analyses, the language experiments and the timing studies. For the latter, [replay the accepted training trajectories](wall.md#replay-the-decisions-without-running-a-timer).

An interrupted run can reuse completed fits under the same path. A reused run is a consistency check. Use a new path to document another cold start. The check fails if inputs change or archived and regenerated records differ. Close floating-point decisions can depend on hardware or library versions. A disagreement helps locate the first divergence and need not imply a statistically different outcome.

## What constitutes a match?

The [comparison program](../hedge/rebuild.py) takes the first run's records. It replaces **only** their measured elapsed times and environment metadata using the new run. It updates the hashes that depend on those fields. It then requires those revised records to reproduce the full JSON of the second run. Even a single different gradient norm, selected budget step, checkpoint hash or test count prevents a match.

To check your second run again or save its compact record, use a fresh destination.

~~~sh
python -m hedge.rebuild --compare runs/independent/rebuilt --save runs/my-comparison
~~~

The compact record keeps both the new runtime fields and the SHA-256 digest of each uncompressed second archive. It also checks data file digests, frozen measurements, coefficients and summary files. Storing these changes is enough to recover each numerical log in full. See the [round-trip and negative tests](../tests/test_rebuild.py).

This approach checks consistency with a specific collection of files. It cannot prove that the original machine executed the code, establish an independent timestamp or supply additional training seeds.

## Inspect the second run without retraining

From an [analysis environment](reproduce.md#1-verify-without-a-training-environment) with NumPy and SciPy, run the following commands. Pick a directory that does not exist yet.

~~~sh
python -m hedge.rebuild --extract runs/second-run
python -m hedge.report runs/second-run/study
python -m hedge.extension runs/second-run
python -m hedge.extension runs/second-run --config configs/forecast.json
~~~

These recreate the archived training records and tables. The [second-run index](../evidence/rebuild/index.json) and [runtime fields](../evidence/rebuild/runtime.json.gz) together take about one MiB. The large model files themselves are in the [optional weight archives](weights.md) for the 880 scored endpoints.

### What reproduced on this host?

The [experiment log](run-log.md) records a clean checkout at `c0b4a91`. It started with a new virtual environment, the locked package cache and an empty training directory. The 280 primary fits finished before switching the checkout to `cf6f9f7` to run the new comparison command. Only the Makefile changed among existing files. The comparison module, its three tests and this guide were new. The command checked the completed primary files, regenerated the 40 gradient banks and continued through the supplemental arms. This run took about six hours including setup, calibration and evaluation on the same host.

| Check | Matched |
|---|---:|
| Input files rebuilt from the two generators | 6 |
| Starting models after 42,000 supervised updates | 40 |
| Primary and supplemental training histories | 280 + 80 |
| RL updates compared row by row | 144,000 |
| Checkpoint files checked directly by byte comparison | 960 |
| Scored endpoints with greedy and sampled metrics | 880 |
| Per-seed archives recovered from the compact record | 80 |

The original and repeated 800-row primary score tables have the same SHA-256 digest, `c78f60aa63539209def315eea91a84cefb53a552fa054d8284cc2b1ed21efcde`. The second run checks the implementation after changing the [sort for external durations](architecture.md#a-regression-that-selected-the-slowest-four). The original, shorter durations never overflowed.
