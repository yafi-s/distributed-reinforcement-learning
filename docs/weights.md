# Every scored policy in the training matrix

The [60-model kit](checkpoints.md) supports quick experiments, replaying the live system and restarting from all 40 supervised policies. This optional release expands it to **every scored endpoint** of the primary and supplemental synthetic training matrix. It allows checking the results without repeating supervised or reinforcement learning. All training logs, per-seed results and weight hashes stay in the source repository. The full weight export stays outside the source repository.

The [public 60-model download](reproduce.md#download-trained-policies) covers all restarts and the main worker experiments. The full 880-model collection exceeds 3 GiB. The source release publishes the catalog, per-model checksums and scripts to [build all parts](#build-from-a-completed-study) locally.

## Contents of a complete export

Use `inputs.zip` plus the parts you need. Within a task and seed a shard holds the supervised model, all seven 400-update policies and both budget snapshots for six of the seven policies. The permuted control has no cost comparison. Its simulated costs are artificial. Each of seeds 111–120 also has the four additional 400-update policies. The two tasks use shapes and steps from [the main configuration](../configs/main.json).

| Files | Seeds | Scored policies per ZIP |
|---|---|---:|
| `inputs.zip` | All six data splits and study settings | 0 |
| `arithmetic-101-105.zip` and `grid-101-105.zip` | 101–105 | 100 |
| `arithmetic-106-110.zip` and `grid-106-110.zip` | 106–110 | 100 |
| `arithmetic-111-115.zip` and `grid-111-115.zip` | 111–115 | 120 |
| `arithmetic-116-120.zip` and `grid-116-120.zip` | 116–120 | 120 |

This is 40 supervised models, 280 primary final models, 480 budget checkpoints and 80 supplemental final models. There are 880 distinct parameter files. Multiple checkpoints of the same run are correlated. Only 20 independent training seeds per task enter the primary estimates. The optional archive concerns the synthetic model matrix. The live scheduler studies use separate replays. The Qwen studies have [their own numerical inputs](reproduce.md#7-train-the-restricted-qwen-decoder).

## Check one part

Place the two ZIPs in `runs/weights/`. From the repository root the first command checks their exact member sets and uncompressed file hashes. The second one reads all 100 models in this part, scores 2,048 test prompts for each and verifies all sampled and greedy reductions. For scoring, use the locked learner environment. Allow about 500 MB of temporary space per active process.

~~~sh
python -m scripts.weights runs/weights --part grid-101-105
python -m scripts.weights runs/weights --part grid-101-105 --rescore
~~~

To inspect a policy interactively, unpack the two archives into the same clean directory. No paths overlap across the eight parts or the inputs. Each model is a NumPy file with the task and model configuration, loaded with pickle disabled. For example, inspect the grid model at the last whole update within its token budget.

~~~sh
unzip -q runs/weights/inputs.zip -d runs/from-weights
unzip -q runs/weights/grid-101-105.zip -d runs/from-weights
python -m examples.inspect_group runs/from-weights/checkpoints/grid/102/audit/cap-work.npz
~~~

## Check everything

The [release receipt](../evidence/weights.json) records compressed SHA-256 digests and numerical file counts. The content index for each part hashes a sorted mapping of the relative filenames to the expected SHA-256 digests. Those expectations come directly from the original per-run evaluation logs. Repacking with another ZIP library can change the compressed digest even with identical numerical files.

~~~sh
# Recompute the expected inventory from Git alone.
python -m scripts.weights --check-catalog

# Check all nine ZIPs. Then recompute every evaluation from the weights.
python -m scripts.weights runs/weights
python -m scripts.weights runs/weights --rescore --jobs 4
~~~

Each model is evaluated using exactly the original temperature, prompt order and action tapes. The check compares correct and total counts, success rates, mean lengths and all difficulty strata on both sampled and greedy decoding. The two passes cover 7,208,960 sampled answers and 1,802,240 greedy answers. They check repeatability under this implementation. They provide no additional independent evidence about generalization. Numerical kernel differences can change sampled outputs.

## Build from a completed study

After reproducing `runs/main`, `runs/extension` and `runs/forecast`, use `python -m scripts.weights runs/weights --pack`. The builder checks each file against the matching archived result and checks any pre-existing complete shard before reusing it. Supply a different parent with `--runs`. With all archives present, `--rescore --jobs 4 --receipt runs/my-receipt.json` creates a separate receipt. The file is written only after all scores match. The [implementation](../scripts/weights.py) and [corruption tests](../tests/test_portable.py) are included.
