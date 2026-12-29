# Inspect a real trained policy

The optional checkpoint archive contains the two synthetic datasets and 60 CPU policies. The repository alone includes enough evidence to verify the numerical analyses. Use this separate archive to generate new samples, independently rescore the selected models or rerun the 24 fault traces and 64 timed trajectories from their original starting policies.

The seed-101 supervised grid model also ships in the repository at `examples/grid-101.npz`. Run `make case` directly from the source tree after installing the learner, even without downloading the larger archive.

## What is in the archive?

We include every supervised model. The selection of trained endpoints uses seed order, independently of the scores. Each task contributes 30 models.

| Seed | Models | Purpose |
|---|---|---|
| 101 | Supervised, Preselect, Race, Audit | Inspect the three main terminal policies from the same start |
| 102–110 and 112–120 | Supervised | Restart any primary training arm or replay the systems experiments |
| 111 | Supervised, Preselect, Race, Audit, Lottery, Nested, Allocation, Forecast | Inspect the first seed held out of calibration |

Each training endpoint is the full 400-update policy. The supervised starting points use 1,800 arithmetic or 300 grid updates. The weights are NumPy arrays with JSON model metadata, loaded with pickle disabled. They contain no optimizer state, generated text, or third-party model weights. Use a local copy of the matching repository revision. Run commands from its root.

## Verify against the evidence

Use Python 3.12 and the repository's locked CPU environment. The first two commands check the archive and extract it under a directory named `checkpoints/`. The third also evaluates all selected models on the exact test rows and random tapes. Bitwise reproduction can depend on the PyTorch version, compiler and CPU.

~~~sh
python -m scripts.checkpoints hedged-rollouts-checkpoints.zip
unzip hedged-rollouts-checkpoints.zip
python -m scripts.checkpoints checkpoints --rescore
~~~

## Repeat a training run

Retrain one policy with the original warm weights, prompt seed, learning rate and validation schedule. This example omits the two budget snapshots. The checkpoint at update 400 can be compared byte for byte to the released one. Use a new output folder each time.

~~~sh
python -m hedge.train audit checkpoints/grid/101/warm/step-300.npz runs/one-audit \
  --data checkpoints/data --seed 10101 --steps 400 --lr 0.00008 --every 100
cmp runs/one-audit/step-400.npz checkpoints/grid/101/audit/step-400.npz
~~~

To inspect a policy trained to the physical deadline, replay its archived decisions and export the in-budget weights. All accepted samples and updates, including the first overrun, are checked before export. Omit `--cell` and `--export` to repeat all 64 runs.

~~~sh
python -m hedge.wall_replay evidence/wall --root checkpoints --cell grid 101 audit --export runs/deadline-audit.npz
~~~

## Inspect one group

~~~sh
python -m examples.inspect_group checkpoints/arithmetic/101/audit/step-400.npz
python -m examples.inspect_group checkpoints/grid/111/allocation/policy.npz --board 'S..#/.#../...#/.G..' --seed 57
~~~

Supply `--numbers 1 3 5 8 9 --target 16` for your own arithmetic prompt. The expression runs left to right. For grid, use a slash between rows and quote the argument so the shell preserves walls. Custom puzzles can be unsolvable. These are demonstrations without a test score.

The checkpoint determines what **generates** the eight answers. The four columns then show how Preselect, Race, Audit and Census would **weight** this same pool for a new update. A dash means that answer is not used. A zero means its group gives it no gradient. Ties are randomized. Simulated barriers are measured in token steps. At the bottom, the script compares the mean Audit coefficient over all 70 plans and both coin outcomes with each Census coefficient. Use `--p 0.75` to vary the continuation probability or `--json` to export the details. No optimization step takes place.

## Replay the live experiments

Make a working copy of the event records first so the new receipts remain separate. The replayer checks actions, optimizer digests and validation values. It follows the recorded physical order.

~~~sh
mkdir -p runs
cp -R evidence/live runs/replay-copy
python -m hedge.live_study runs/replay-copy --root checkpoints --retrace
~~~

## Recompute the full population gradients

This calculation enumerates all legal terminal paths for the 16 supervised and terminal policies of the two paired seeds 101 and 111. Use a new directory so the shipped numerical measurements remain available to compare.

~~~sh
python -m hedge.population runs/independent --root checkpoints --generate
~~~

Each result file contains the full probability law by duration and reward, race coefficients, path counts and inner products. The full analysis command in the reproduction guide also expects the archive of main runs and the regenerated validation examples.

## Rebuild the archive

After completing the full training and analysis pipeline with the matching input data and seeds, run the following command. It checks every digest against the original evidence and refuses to overwrite an existing output file.

~~~sh
python -m scripts.checkpoints runs/selected.zip --pack
~~~
