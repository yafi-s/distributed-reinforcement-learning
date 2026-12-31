# Reproducing Hedged Rollouts

Run commands from the repository root. Start with the cheapest check that answers your question. All inference and optimization run locally. No service credentials, accelerator or paid API are required.

| Goal | Entry point | What it checks |
|---|---|---|
| Run the grid policy without installing Python | [Download and open the HTML](index.html) | [Edit an actual maze](editor.md), inspect fresh routes and bound the chance of four failures |
| Inspect a worker outage | `make trace` | One recorded disconnect, the replacement and 32 comparisons against the clean run |
| Understand the claim | `make demo` and `python -m hedge.support` | Exhaustive finite examples, [limits of reward logs](field.md) and a sharp observation bound |
| Check the optimizer counterexample | `python -m hedge.optimizer_example --check evidence/optimizer.json` | [Exact convolution through batch size 16](adam.md) |
| Recreate the opening maze | `make case` | Eight sampled routes, every legal terminal path and four independent one-step updates |
| Replicate the [downhill direction](reversals.md) | `make direction` | All 6,553 routes in double precision and eight signed displacements of the original policy |
| Estimate the shift from 32 fresh groups at one prompt | `python -m examples.shift` | [Replays 256 saved answers](distortion.md) using the bundled policy |
| Recalculate the numbers | `make verify` | Local evidence, including scored actions, gradient moments, training logs and event traces |
| Replay a missed QA answer | `make qa-case` | Eight answers, revealed score weights and canceled prefixes, with no downloads |
| Try a trained QA policy | [FLAN-T5 adapters](qa-adapters.md) | Native Transformers generation over a new passage |
| Refit FLAN-T5 with online rewards | [Question answering](qa-reproduce.md) | Full-pool selection, actual cancellation, paired training, evaluation and CPU checks |
| Repeat the restricted Qwen3 training | [Numerical kit](number-kit.md) | 240 online fits, all trained parameter changes and test probabilities |
| Run a small online experiment | `make quick` | A new supervised grid model and three short RL runs |
| Check a reported training cell | `make reproduce` | Seed 101 arithmetic, including warm-up, all Audit updates, checkpoint bytes and held-out scores |
| Repeat all 360 synthetic fits | [`make reproduce-matrix JOBS=4`](rebuild.md) | All 40 supervised starts, all recorded updates, 960 checkpoint files and 880 scored endpoints |
| Inspect or rescore selected policies | [Portable checkpoints](checkpoints.md) | All 40 starting models, 20 trained endpoints and six synthetic splits |
| Recompute all 880 synthetic model evaluations | [Complete weights](weights.md) | 40 initial, 360 terminal and 480 budget checkpoints split by task and seed |
| Run the CPU systems experiments | [Worker protocol](live.md), [DDP](distributed.md), [timing](latency.md) | Actual cancellation, retry, recovery, training, replay and physical measurements |
| Reproduce the plots and site | `make paper site` | Regenerate from the shipped numerical evidence |

### Download trained policies

The [60-model ZIP](https://github.com/yafi-s/distributed-reinforcement-learning/archive/refs/tags/checkpoints-v0.1.1.zip) is a separate GitHub tag. It has its own history so these files stay outside the source tree. It includes all 40 supervised starts, 20 trained endpoints chosen by seed number, the six synthetic splits and the study settings. For a single example use the [grid checkpoint](../examples/grid-101.npz) already in the source tree.

GitHub gives its archives an extra top-level directory. To avoid moving or overwriting an existing experiment, extract it under a fresh path and verify the **extracted** files. From the source directory, in the verification environment, run

~~~sh
mkdir -p runs/downloaded
curl -fL https://github.com/yafi-s/distributed-reinforcement-learning/archive/refs/tags/checkpoints-v0.1.1.zip -o runs/downloaded/models.zip
unzip -q runs/downloaded/models.zip -d runs/downloaded
python -m scripts.checkpoints runs/downloaded/*/checkpoints
~~~

Use the resulting folder wherever the [checkpoint guide](checkpoints.md) specifies `checkpoints/`. Its original ZIP command expects the archive made by `scripts.checkpoints --pack`. Use the directory form above for GitHub archives.

For all 880 scored policy identities, see [the complete catalog](weights.md). The additional 880-model archive and two Qwen feature archives are optional local exports. Use the instructions below to regenerate them from the training runs and pinned inputs. No external weight kit is needed for `make verify`.

### Plan a run

Here is what the training jobs produced on the original four-CPU quota. Times are **elapsed time on a shared host**, rounded to the minute. Several jobs shared the CPUs with the free-form Qwen collection. These timings help plan a reproduction. The isolated [latency](latency.md) and [deadline](wall.md) experiments address speed comparisons.

| Workload | Optimizer steps | Potential answers drawn | Approximate elapsed time |
|---|---:|---:|---:|
| 40 supervised starts and 280 primary RL fits | 42,000 + 112,000 | 14,336,000 | 9 h 7 min |
| Evaluation of 800 policy endpoints | 0 | Separate evaluation | 1 h 12 min |
| 60 [supplemental fits](extension.md) including scoring | 24,000 | 3,072,000 | 1 h 25 min |
| 20 [Forecast fits](forecast.md) including scoring | 8,000 | 1,024,000 | 26 min |

Each RL step in this table samples 16 groups of eight under the current policy before masking. The 360 fits drew 57,265,487 actions. These are actual generated actions, including those later hidden from the learner. The table excludes validation samples, development runs, the separate language studies and physical measurements. Repeated budget endpoints and the extra controls share starting policies. They do not increase the number of independent primary seeds.

A later [clean rebuild](rebuild.md) on the same CPU quota took about six hours for all these fits, calibration, checks and scoring. The earlier jobs had shared the machine with other workloads. These two timings measure different resource conditions.

The primary run directory occupied about 3.4 GiB. The two supplemental directories added 328 MiB. The optional portable checkpoint archive unpacks to about 237 MiB. A full build also needs Python packages, intermediate runs and the upstream Qwen checkpoint. Plan for at least 15 GiB of free space for the full workflow. To avoid regenerating all policies, start with `make case`, `make quick` or `make reproduce`.

## 1. Verify without a training environment

Python 3.12, NumPy, SciPy and the repository suffice. Use a virtual environment outside the source tree or under the ignored `runs/` folder.

~~~sh
python3.12 -m venv runs/check
source runs/check/bin/activate
python -m pip install -r requirements-verify.txt
make demo
python -m hedge.support
make verify
deactivate
~~~

The fast integrity-only check is `python -m hedge.verify evidence --hashes-only`. The full verifier first checks the exact file list and SHA-256 digests, then recomputes analyses. It reads no network data, launches no training worker and loads no PyTorch checkpoints. Use `python -m scripts.site --check` to compare the local HTML with the data and source template.

**Scope.** A digest checks consistency with a specific set of bytes. Neither a digest nor a local Git timestamp authenticates the original data collection. The lightweight checker recomputes results from archived measurements. Where full test actions are available it also executes the answers. It cannot recover an unrecorded answer, prove that a model generated a given response or rerun a physical event. Commands below exercise the actual training and generation paths.

## 2. Install the learner

The tested platform is x86-64 Linux, CPython 3.12, GCC with C++20, PyTorch 2.8.0 CPU and one intra-op thread per process. The solver and optimizer use double and single precision respectively. The lockfile pins the Python packages. CPU build sources for PyTorch are configured in [pyproject.toml](../pyproject.toml). On Debian the native build needs `build-essential` and the Python development headers when using system Python.

~~~sh
python3.12 -m pip install uv==0.13.9
uv sync --locked --python 3.12 --extra test --extra analysis --extra qwen --extra trl
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
make lint test sanitize smoke
make case
make quick
~~~

If uv is already installed, skip the first command. Run that installation inside a virtual environment on distributions with externally managed Python. Use `uv sync --locked --python 3.12 --extra test` for just the learner and tests. Full setup includes optional integration tests on tiny random models. These tests use no remote weights. A C++ sanitizer run needs GCC's AddressSanitizer and UndefinedBehaviorSanitizer support. Node is optional for the cross-language tests. The code expects a local POSIX filesystem for durable worker recovery.

`make smoke` runs a deliberately tiny seven-arm experiment on both tasks and independently reads back the archived records. `make quick` uses one independent grid initialization, 150 supervised steps, 80 updates each of Preselect, Race and Audit, and a smaller evaluation. Both are engineering checks. Use a new `RUN=runs/another` to force a new run.

The [maze demo](../examples/maze.py) uses a 3.9 MiB supervised grid model in the repository. It is also possible to change the board and seed with [the single-group tool](checkpoints.md). To repeat the opening example, run the following commands.

~~~sh
python -m examples.maze --json > runs/maze.json
python -m examples.inspect_group examples/grid-101.npz --board '..../S##G/..../.##.' --seed 24
~~~

The second command samples a fresh group on that board. The first reproduces the recorded example. Each demo operates on a copy of the model.

For a different prompt at the same weights run `make direction`. This [independent calculation](../examples/reversal.py) checks complete histories with full attention in float64. It compares two gradient directions and then scores every path again at each perturbed copy of the model. This is more expensive than `make case`. To see the measurements immediately, read the [numerical record](../evidence/reversal.json) or open the first section of the [offline explorer](index.html).

To exercise real TRL callback writing and Parquet reading after full setup, use a new destination.

~~~sh
python -m examples.trl_smoke runs/trl-example
python -m hedge.trl_log runs/trl-example/completions/*.parquet --expected 8 --keep 4
~~~

## 3. Repeat a training cell from initialization

~~~sh
make reproduce
~~~

This creates `runs/repro`, using the [locked design](protocol.md) for the warm-up and one RL arm. The [comparator](../hedge/reproduce.py) ignores elapsed times and machine identity. It checks the numeric learning histories, resource stopping points, byte-level policy digests and full held-out metrics. A fresh result goes to `runs/reproduction.json`. It does not change the published receipt. Use a new `RUN` prefix for an independent repeat.

A second command, `make reproduce-grid`, repeats grid seed 111 Race in the same directory. Both cells were retrained with the released duration ordering on the original CPU host. The [arithmetic receipt](../evidence/reproduction.json) and [grid receipt](../evidence/reproduction-grid.json) record exact matches on all eight checkpoint digests, including work and barrier stops. All numerical log series and test metrics agreed. Together the two repeats took 10 minutes 35 seconds while another job used three CPU threads. These are local implementation checks. They add no independent statistical evidence.

Bitwise comparisons are strongest on matching Python, numerical libraries and CPU kernels. A different reduction order or an action close to an inverse-CDF boundary can change the trajectory. If a comparison fails, identify the first mismatching update before interpreting the final score.

## 4. Rebuild the full CPU training studies

This is a sustained multicore workload with several GB of intermediate checkpoints. The original host exposed five virtual CPUs, a quota of four CPUs and 16 GiB RAM. Its long experiments overlapped except for the physical timing studies. Set `JOBS=1` on a memory-constrained machine. The default root is `runs/main`. The analysis output goes to `runs/rebuilt`. Avoid `make -j` because some stages depend on previous outputs and all timing jobs must be isolated.

~~~sh
make fit JOBS=4
python -m hedge.check_data runs/main/data
make score JOBS=4
make archive
make frozen
python -m scripts.pools --generate --data runs/rebuilt --root runs/main
make population
make precision
make distortion
python -m hedge.calibration runs/rebuilt --fit-only arithmetic grid --write
make extension JOBS=4
make families JOBS=4
make stopping JOBS=4       # Stop-rule swap on validation rows
make stop-control JOBS=4   # Fit a length offset and evaluate on fresh test rows
~~~

The fitting and scoring phases resume completed runs after checking their manifests. An interrupted primary fit is preserved with a timestamp and restarted from its initial state. The first full training run used commit `35fda2f` in a detached checkout. The primary model, task, training and scoring sources are unchanged in the release. We subsequently changed how the estimator orders durations. The original packed integer key and the released lexicographic sort give identical order for the small integer token counts used here. The release also checks finite lengths and handles larger external duration types. See the [ordering regressions](../tests/test_estimator.py). [The experiment log](run-log.md) identifies the separate research extensions.

`make archive` preserves the original JSON logs, score tables and checkpoint hashes. `make frozen` computes score Gram matrices for all 40 supervised checkpoints. The [population measurement](population.md) enumerates every trajectory at 16 policies. It takes additional CPU time and one learner process. `make precision` recomputes the selected grid experiment from the new checkpoint and checks every negative case at higher precision. `make distortion` draws 32 new groups for each prompt at each model and compares a [streaming estimate](distortion.md) of the gradient shift with the exhaustive reference. The two task-specific fits suffice for the three extra training arms. To include the fixed-policy language comparison, either recreate its bank as described below or use a copy of the published numerical bank.

~~~sh
cp -R evidence/qwen runs/rebuilt/qwen
make calibration
make forecast JOBS=4
~~~

The calibration command verifies the two fitted task rules, fits or verifies the language rule and scores all three on held-out banks. The [Forecast](forecast.md) command fits a separate predictor, evaluates it on the same held-out banks and runs the final 20 online training trials. It expects the Lottery results from the extension command. Do not copy a reference bank over a bank you regenerated.

## 5. Worker recovery and physical time

From the full supervised checkpoints, use fresh output paths for each collection. Run these sequentially. Leave the machine otherwise idle for the four measurement commands from `make latency` through `make handoff`.

~~~sh
make live
make ddp
make latency
make mix
make wall
make handoff
make wall-replay JOBS=4
~~~

On the original host, `make latency` took about 13 minutes, `make mix` 5 minutes, `make wall` 44 minutes and `make handoff` less than a minute. Only the training window in `make wall` is fixed in physical time. The 64 windows alone require 32 minutes, plus startup, scoring and the step crossing each deadline.

The live replay follows the recorded arrival order. The DDP test reconstructs rank ownership from the worker that returned each accepted answer. The benchmark calibrates per-task delays for the [mixed-delay test](mix.md) and the 30-second training windows. The mixed-delay test saves its prediction before collecting new traces. The handoff experiment uses a separate receiving process. A new scheduler run can change the order of independent responses. Its latency measurements, order-dependent scores and file hashes can legitimately differ. To verify the recorded policies on slower hardware, replay an archived run [off the clock](wall.md#replay-the-decisions-without-running-a-timer). Replaying all 64 with four processes took about 19 minutes here.

## 6. Recreate the language banks from public inputs

The precomputed numerical records are sufficient for all published analysis. These optional commands need a network connection to fetch pinned public source files. [Provenance](../NOTICE.md) lists the datasets, licenses and revisions.

**Released bank.** The shard reader uses a different tokenizer release from the model sampler. Give it its own virtual environment. It processes one Parquet shard at a time. Only the numerical lengths, rewards and identifiers persist.

~~~sh
UV_PROJECT_ENVIRONMENT=runs/source-env uv sync --locked --python 3.12 --extra source
runs/source-env/bin/python -m scripts.measure_lengths runs/public
for split in train test
do
  cmp runs/public/$split.npz evidence/replay/$split.npz
  python -m hedge.audit runs/public/$split.npz --launch 16 --keep 8
done
~~~

`cmp` checks the compressed bytes. A different compressor can change the archive bytes while preserving every array, so inspect numerical arrays if that comparison fails. `python -m hedge.language evidence --only replay` recomputes the full test launch-width sweep on the included arrays.

**Fresh answers.** Return to the full environment with the `qwen` extra. This is the most expensive inference stage. The initialized model and reserved KV cache require several GB per process. No model upload or external inference is involved.

~~~sh
python -m scripts.sample_language runs/qwen-model runs/fresh-qwen --fetch
python -m hedge.geometry runs/fresh-qwen --qwen --write
~~~

The sampler loads a pinned model and tokenizer, uses the stored permutation and seeds, and checks each input digest. It writes independent batches, skips completed ones, and combines all 64 when present. To exercise one batch use `--first 0 --last 0`. Add `--check-cache` to regenerate that batch with the stock cache. Batch numbers 0 through 63 correspond to filenames indexed by the first prompt offset, 0 through 252 in steps of four. Compare the final bank digest with `evidence/manifest.json`. The shipped reference includes both original cache comparisons. `python -m hedge.language evidence --only qwen` verifies the measured batches and cutoff sensitivity against those receipts.

## 7. Train the restricted Qwen decoder

The [100-answer experiment](numbers.md) updates the final normalization scales on fresh on-policy draws. With a copy of the optional [numerical training kit](number-kit.md) extracted under `runs/`, use `make numbers JOBS=2` to repeat all 240 fits. The kit is separate from the Git repository. It includes the original final scale and 11 output rows, with the upstream license. The repository contains each of the 240 trained scale **differences** and the corresponding training records. The separate [wording kit](word-kit.md) repeats the same design using a second instruction. Extract it under `runs/` as well, run `make words JOBS=2`, then `make wording` to pair the two sets of trials. Each training target also verifies the final readouts with NumPy. The input kits suffice for these steps.

Starting instead with the original model and GSM8K files, run the following commands from the learner environment with the Qwen extra. The first command can download missing files. If these were already fetched for the earlier experiment, it checks their hashes before reusing them.

~~~sh
python -m hedge.number_cache runs/qwen-model runs/number-cache --fetch --batch 2 --threads 3
make numbers JOBS=2
python -m hedge.number_cache runs/qwen-model runs/number-cache --validate-fit runs/rebuilt/numbers
python -m hedge.number_controls runs/rebuilt/numbers --cache runs/number-cache --align runs/qwen-model

python -m hedge.number_cache runs/qwen-model runs/word-cache --config configs/words.json --batch 2 --threads 3
make words JOBS=2
python -m hedge.number_cache runs/qwen-model runs/word-cache --config configs/words.json --validate-fit runs/rebuilt/words
python -m hedge.number_controls runs/rebuilt/words --cache runs/word-cache --align runs/qwen-model
make wording
~~~

Each instruction uses a 115 MiB cache of 29,380 decision prefixes plus the scale vector, output rows and metadata. Regenerating the first cache took about 66 minutes here. For the second it took about 104 minutes with CPU contention during a separate scoring run. Starting with the caches, each 240-fit experiment and initial reduction took about two minutes with four learner processes. This works because the 1,024 trained scales are downstream of the cached activations. Changing an earlier layer would invalidate the cache.

The original prefix collection used two questions per batch with three PyTorch intra-op threads. An eight-question timing check on reserved training rows measured 10.55, 11.47 and 13.78 seconds for batch sizes 2, 4 and 8 respectively. Use `--pilot` for this small engineering check, which also compares gradients and probabilities against a full forward pass. The cache is sensitive to changes in batch shape and numerical kernels. The fit validation uses the output of `make numbers`. Its directory is `$(REBUILT)/numbers`. For a new question, use `python -m examples.answer --model runs/qwen-model --question "Each tray has six apples. There are seven trays. How many apples?"`. This command compares the base and tuned distributions under the restricted grammar. Only use questions with a nonnegative integer answer below 100.

The two commands with `--align` start from original Parquet rows at 16 fixed positions and repeat every decision with separate unpadded histories. They complement `--validate-fit`, which uses reserved questions to test downstream probabilities and a score gradient at one fitted parameter vector. To score a new question under the alternate instruction, pass `--records evidence/words` to the example as well.

The [original](../evidence/numbers) and [spelled-out](../evidence/words) trial directories contain the numerical policies used for verification. A cheap way to check a different machine is to use `--seeds 601 --compare` as shown in each kit. To verify all the trials without new model calls and without writing into the reference evidence, use the following.

~~~sh
python -m hedge.number_train runs/number-cache evidence/numbers --compare --jobs 2
python -m hedge.number_train runs/word-cache evidence/words --config configs/words.json --compare --jobs 2
python -m hedge.number_controls evidence/numbers
python -m hedge.number_controls evidence/words
~~~

## 8. Build the report

The `analysis` extra supplies the numerical and plotting stack. PDF generation also uses pdfLaTeX, latexmk, Poppler, Latin Modern, Charter and common LaTeX packages. On Debian install `latexmk poppler-utils lmodern texlive-latex-extra texlive-fonts-recommended`.

~~~sh
make paper site
python -m scripts.site --check
~~~

These commands target the published `evidence/` tree. The original technical report is [paper/main.pdf](../paper/main.pdf) and the two-page research brief is [paper/brief.pdf](../paper/brief.pdf). The passage QA companion is [paper/qa.pdf](../paper/qa.pdf). Use `make qa-paper` to rebuild only the companion and its figures with the analysis extra and Poppler. The single file `docs/index.html` works without a server. It embeds the grid policy in its original float32 precision, about 5.4 MB as Base64. Its [editable grid](editor.md) reuses the original random streams. Run `python -m pytest tests/test_explorer.py` with Node 18 or later for cross-language inference checks. Optional browser integration tests use Playwright for Node and Chromium. With `playwright` available on Node's module path, set `CHROMIUM` to a system executable or use the Playwright-installed build, then run `make site-check`. The test renders the HTML in memory and verifies that it makes no external requests.

Tables and figures read the original numeric files through [one loader](../scripts/results.py). The surrounding report text interprets the particular archived experiment. Replacing the data requires reviewing that prose as well.
