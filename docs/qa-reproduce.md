# Reproduce the question answering study

The [plan](qa-protocol.md) explains what the comparisons measure. These commands run from the repository root on Linux. Use separate directories for different rosters or configurations. No credentials, GPU or paid API are required.

## Check the six estimates with two small files

With only Python’s standard library, download [qa_pairs.py](../examples/qa_pairs.py) and [scores.csv](../evidence/qa/scores.csv) into the same folder. Run `python qa_pairs.py scores.csv`. In the repository use `python examples/qa_pairs.py`. The calculation uses 39,556 unscreened sample outcomes per endpoint, written as integer hits and attempts. It subtracts the two counts **within each training seed** before computing the mean and standard error over 20 differences. It uses the t critical value fixed by the [six-comparison plan](qa-protocol.md#inference). An interval crossing zero does not demonstrate equality.

This checks the arithmetic from the CSV. The verifier below also reconstructs each count from the individual numeric outcomes. A [separate test](../tests/test_qa_stats.py) excludes the adversarial questions by ID, reads the exact-match bit on all 143 batches and checks each of the 184 CSV rows. It counts the greedy ticket separately. Actual text generation needs the model and original passages.

### Check the same calculation in the browser

Open the [explorer](https://hedged-rollouts.yafi-s.chatgpt.site/#language) or its [offline copy](index.html#language). Under **Language**, expand **How do 20 pairs of models produce one interval?** Choose a contrast and a seed. The browser reads integer matches and trial costs embedded from the CSV. It subtracts within seed and recomputes the standard error and the simultaneous interval in [JavaScript](../web/metrics.js). Changing the budget changes the two checkpoints. The seed panel always uses sampled strict exact match on all 9,889 eligible SQuAD questions.

With Node.js installed, run `node web/check.cjs docs/index.html --counts-only`. That checks all 120 seed differences and all six means and bounds against the Python analysis, including a check that reversing input order preserves the pairing. This check needs no browser or JavaScript packages.

## Audit training without evaluation outcomes

Run `make qa-traces` with the [verification dependencies](../requirements-verify.txt). It replays every training decision, checks the enrolled endpoint and question lists, then takes the eight answers actually sampled during each Preselect update. It averages over every four-answer plan and tie at the Race cutoff on those same draws. The last column counts the seeds where a metric fell. The command also compares six included adapter files to the receipts. It never loads a validation prediction. These within-pool results describe selection at training time. Assessing a trained model requires fresh questions and new draws.

For the time and work comparison, `python -m scripts.qa_cost` needs only NumPy. It counts [all 2,150,400 plans](architecture.md#when-does-finishing-earlier-save-tokens) on the 30,720 Preselect groups and prints the relative price of discarded work at which mean charges match.

## Inspect the answer that arrived too late

With Python 3.12, NumPy and SciPy only, install the [verification dependencies](../requirements-verify.txt) and run

~~~sh
make qa-case
make qa-verify
python -m examples.qa
~~~

The first command shows a selected example from a three-update software rehearsal. The [five practice fits](../evidence/qa/check/train) used separate training and tuning articles. They never contribute to a reported effect. The next command recomputes the main QA analysis, the [live rehearsal](qa-stream.md) and [sentence-order study](qa-order.md). It checks the six included adapters. The third scans the **first** collection in every main seed, before the weights diverge, and chooses a visible example where Preselect had mixed outcomes and Race had constant ones. It prefers four failures, then the lowest seed and row. Supply `--seed 701 --row 0` to choose a different group.

The verifier [independently enumerates](../hedge/qa/validate.py) all 70 four-subsets to check the count-based implementation. For every update it replays the duration permutations, random ties, plans and coins. It checks visible masks, coefficients, losing-prefix charges, barriers, log-probability losses and the last affordable whole update. It verifies digests, question pairing and recorded score identities before rebuilding the CSV, paired intervals and article bootstrap.

The lightweight checks start from numeric outcomes. Digests can identify a changed file. They cannot authenticate a model run or rescore an answer whose text is absent. The next sections exercise the model itself.

## Run the model

Install the locked CPU dependencies. The optional `qwen` extra supplies Transformers, fast tokenizers and DuckDB for the two language-model families.

~~~sh
uv sync --locked --python 3.12 --extra qwen --extra test --extra analysis
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
make qa-fetch
python -m hedge.qa.enrollment runs/qa-source
make qa-quick
make qa-stream-quick
~~~

The first target fetches about 313 MiB of [pinned upstream files](../configs/qa-sources.json) and prepares a local question bank in `runs/qa-source/`. It checks SHA-256 before using any file. Retain the data under its [source terms](../NOTICE.md). After this step all model and data loading uses local files. Use `QA_SOURCE=/path/to/bank-root` to change the location for Make targets.

The quick check trains five policies for three updates each, reloads nine adapters, scores them and the original model on 32 tuning questions, and compares all 1,600 outcomes with the archived run. The live check runs three arms, cancels unfinished tickets and repeats the second evaluation batch. It checks 560 additional answers. To read the source question and actual decoded answers for the opening rehearsal, run

~~~sh
python -m examples.qa --folder evidence/qa/check --config configs/qa-check.json \
  --seed 671 --row 1 --source runs/qa-source
~~~

The command checks the tokens and labels for the entire 64-answer batch. To use a trained endpoint on your own passage, follow [the adapter instructions](qa-adapters.md). No dataset is needed for custom questions.

## Evaluate all checkpoints without retraining

To test the released weights on the original questions, use the [model environment](#run-the-model) through `make qa-fetch` and the enrollment check. The short training rehearsals are optional. Download the [180-adapter kit](qa-adapters.md#use-the-optional-complete-kit) and place the inner `qa-adapters/` directory in the repository root.

Start in a fresh directory under `runs/`. Copy the training traces, pilot decisions, cohort and model identities, and year-edit assignments. The following setup copies **no evaluation predictions**. This lets a second machine start from the public files alone. We tested this setup in a fresh checkout with the downloaded archive, a separate environment and the independently prepared bank in the same workspace. We repeated **batch zero** from the kit. The full run used the original fitted files. The two sets of 180 adapters have identical digests.

~~~sh
(
  set -eu
  out=runs/qa-rescore
  python -m scripts.qa_kit --kit qa-adapters
  mkdir "$out"
  cp -R evidence/qa/train evidence/qa/pilot evidence/qa/enrollment.json "$out/"
  mkdir "$out/eval" "$out/years" "$out/adapters"
  cp evidence/qa/eval/index.json evidence/qa/eval/panel.npz "$out/eval/"
  cp evidence/qa/years/enrollment.npz "$out/years/"
  cp qa-adapters/*.npz "$out/adapters/"
  python -m hedge.qa.report "$out" --training-only --with-weights
)
~~~

After the training audit succeeds, score a single batch as an initial check. This runs every checkpoint and the four frozen controls, so a single batch can still take several minutes. The full command checks completed batch receipts and continues with the missing batches. Use one process if memory is limited.

~~~sh
python -m hedge.qa.evaluate runs/qa-source runs/qa-rescore --shards 0
python -m hedge.qa.compare runs/qa-rescore --shards 0
make qa-score QA_OUT=runs/qa-rescore JOBS=4
make qa-years QA_OUT=runs/qa-rescore
make qa-order QA_OUT=runs/qa-rescore
python -m hedge.qa.report runs/qa-rescore --write --with-weights
python -m hedge.qa.report runs/qa-rescore --with-weights
python -IS examples/qa_pairs.py runs/qa-rescore/scores.csv
~~~

The first two commands check 66,240 new answers, 72 questions × 184 settings × five responses, against [the first batch](../evidence/qa/eval/0000.json). The numerical archive and receipt matched byte for byte here. The first batch contains short prompts. For long prompts substitute `142` in both commands. The full run can take many CPU hours.

If scoring stops, keep the output directory and restart at `make qa-score`. Each completed batch binds the question panel, ordered model list and numerical data to its receipt. Keep one writer per directory. A truncated run cannot produce the planned six comparisons. The [year edits](qa-years.md) enter the summary. The [order study](qa-order.md) writes a separate report. This reproduces evaluation conditional on the supplied weights. To test the training process too, use the refit procedure below.

## Check actual evaluation answers without retraining

After `make qa-fetch`, you can start from raw passages and six small adapters already in the repository. Pick a batch by number, then a row to print. The other rows are still generated and checked. This preserves the model’s original batch shape. Both numbers start at zero.

~~~sh
python -m examples.qa_replay
python -m examples.qa_replay --shard 71 --row 12 --budget work
python -m examples.qa_replay --shard 142 --row 0 --arms base base-t0.25 race
~~~

The [replay](../examples/qa_replay.py) joins the published question identifiers directly to the pinned Parquet files, tokenizes the original passages and generates the answers again from the same uniforms. It uses the study's unmerged decoder. For each chosen model it must match a digest over **all** actions, including end tokens and padding. It independently grades the text against the raw references and checks every label bit, token count, word F1, first identical ticket and distinct prefix count. It bypasses the prepared question bank and the study scorer. Questions and answers are printed locally. They are absent from the repository.

The printed row gets a second check. A regular Hugging Face T5 forward sees each saved prefix and the original, unpadded question. The replay reports how often its highest-scoring action or inverse-CDF sample disagrees with the recorded action. It stays on the original prefix even after a disagreement. This diagnostic is sensitive to floating-point differences and does not regenerate a new trajectory. It is separate from the required batch digest match.

We ran the three commands above against the release records. They reproduced and independently graded 3,720 answers, including greedy outputs. On the three selected rows, a standard T5 forward agreed with all 487 next actions checked at saved prefixes. Those action checks apply only to the printed rows.

There are 143 batches, each containing 72 questions except the last, with 56. Inputs are ordered by token count. Each batch can contain both SQuAD and AdversarialQA questions. The default checks the frozen model and Preselect, Race and Audit from the first main seed. For others, pass `--adapters qa-adapters --seed 706` after extracting the [full kit](qa-adapters.md). An individual example cannot estimate the difference between training methods.

## Refit one policy or the full comparison

~~~sh
make qa-reproduce
~~~

This trains Preselect from seed 701 for 192 updates, saves both checkpoints and recomputes evaluation shards 0, 71 and 142. Input length determines shard membership. The check spans short, medium and long inputs. It compares all training receipts, weight-file digests, action digests and assessment arrays against the release. You can set `QA_SUBSET="--seeds 708 --arms audit"` and a new `QA_REFIT=runs/repeat-708` for a different trial.

We repeated this fit in a fresh checkout of the [public training snapshot](https://github.com/yafi-s/distributed-reinforcement-learning/tree/2ea8d6d523bbe5a7accdd34e49a9c2593705f232) with a new locked environment and the separately prepared question bank. All 192 updates, both adapter digests and 6,000 answers across the three batches matched. Those answers cover six settings, the two checkpoints and the original model under four temperatures. This same-workspace check does not establish reproducibility on different hardware.

After seeing the [largest paired losses](qa-tail.md), we also repeated Race on seeds 701 and 713 in the clean checkout. Both traces, four adapter files and 8,000 answers matched. That is a focused reproducibility check on the same machine. The 8,000 include the same 4,000 frozen controls checked in the earlier refit. To repeat the check, run

~~~sh
make qa-reproduce QA_SUBSET="--seeds 701 713 --arms race" QA_REFIT=runs/race-repeat
~~~

The full experiment uses four one-thread processes. Run these targets in order. A single worker is sufficient if memory is tight.

~~~sh
make qa-pilot
make qa-fit JOBS=4
make qa-score JOBS=4
make qa-years
make qa-order
python -m hedge.qa.compare runs/qa
python -m hedge.qa.report runs/qa --write --with-weights
python -m hedge.qa.report runs/qa --with-weights
~~~

The pilot selects a rate and work cap with the [recorded rule](qa-pilot.md). The target checks that they match the study configuration. To use the original selection without retuning, copy `evidence/qa/pilot/` to `runs/qa/pilot/` and `evidence/qa/enrollment.json` to `runs/qa/enrollment.json` instead. The year-edit check uses the [specified local intervention](qa-years.md). It can run as soon as the fits finish. All control and main scores are required for the final analysis. The main study generates more than nine million evaluation answers. Allow many hours on a CPU.

The [length-limit follow-up](qa-tail.md) explains how to continue a fixed set of sampled answers using either the main run or the public adapter kit. It is exploratory. The original scoring run stops at 20 tokens.

### Optional follow-ups

We wrote separate protocols and runners for [full live fits](qa-stream.md), [two common learning rates](qa-rates.md), [a gradient probe](qa-shift.md), [prefix timing](qa-decoder.md) and [cancellation timing](qa-cancellation.md). These additional runs are outside the release. The plans document how to run them and analyze the resulting measurements. No estimated effect assumes that they were completed.

## Recover an interrupted experiment

The main, live and rate Make targets now commit progress every 16 updates. Rerun the same target in the same output directory after a process interruption. The original main fits used complete-policy restarts. To use those semantics again, set `QA_CHECKPOINT_EVERY=0` from the start. Direct invocations of `hedge.qa.train` enable the journal with `--checkpoint-every 16`. Always use a fresh directory for a new recipe, study or independent repetition.

Each worker owns the policies for one seed. The [recovery adapter](../hedge/qa/recovery.py) reuses the [two-slot journal](../hedge/journal.py) to store only the changing parameters, AdamW state and training records. It binds these to the question sequence, original weights, optimizer configuration, rule, seed and numeric software versions. A checkpoint includes the identity of the last affordable model if a policy has crossed the work cap. Tapes use a seed and update number, so the remaining draws have no dependence on how many other policies still need work. Committing one policy before a crash does not advance its neighbors.

On recovery the reader takes a per-policy writer lock and follows the committed head. It verifies the slot digest and the chain of block records, restores the optimizer, replays the scheduler and checks any saved work endpoint. It ignores a later slot without a committed head. This covers process failure on a local filesystem with POSIX locking and atomic rename. It cannot recover a lost disk or guarantee bitwise results after a change in CPU kernels. Checksums provide no authentication. Retain `recovery/` inside the local training directory if a run may need to resume. The journal is unnecessary for verifying completed fits.

To reproduce an interruption with the actual model, use

~~~sh
python -m examples.qa_recover
~~~

The [example](../examples/qa_recover.py) runs a small live rehearsal in a fresh temporary directory. A child process exits after writing the second Race checkpoint but before publishing its head. Preselect has two committed updates. Race and Audit each have one. The parent process resumes them from those positions and compares all three traces and six endpoint files with the uninterrupted reference.

Evaluation writes one numeric file and a final JSON receipt per batch, with all policy identities and the cohort pinned. A rerun verifies committed batches before skipping them. A partial batch is regenerated. The reader rejects incomplete or inconsistent records.

## Data layout and implementation

| Path under `evidence/qa/` | Contents |
|---|---|
| `pilot/` | Partition counts and digests, two Transformers parity checks, all nine development fits |
| `enrollment.json` | Per-seed training question digests, training overlap, validation order and subgroup digests |
| `check/` | Short end-to-end software rehearsal used in the example |
| `train/` | One NPZ trace plus a JSON receipt per main fit, including both budget hashes where applicable |
| `eval/` | Question and article index, outcome arrays and model roster for each shard |
| `years/` | Pinned calendar edits, numeric predictions and their receipts |
| `scores.csv`, `cohorts.csv` | Per-policy results on the primary panel and the four secondary subsets |
| `summary.json` | Paired differences, subgroup means, uncertainty and diagnostics |
| `stream-check/` | Live rehearsal with censored rewards, paired with its full-pool rehearsal |
| `rates/` | Question rosters only for a [proposed comparison](qa-rates.md) on 20 new seeds |
| `order/` | [Sentence permutations](qa-order.md), with decoded names and per-model diagnostics on invented passages |

Training and evaluation both use all decoder logits. The [decoder](../hedge/qa/policy.py) evaluates each distinct live prefix once per question. Branches share cached keys, values and differentiable scores until they diverge. Each ticket retains its own uniform and contribution to the loss. Evaluation column zero is greedy and the other four columns are separate samples. The representative index identifies the first identical **token sequence** on that question. Flags use bit values 1 for strict EM, 2 for text EM, 4 for no EOS, 8 for a special or unmapped ID, 16 for empty normalized text and 32 for a strict match to the first reference.

Both generation and score accumulation use the current float32 model. Sampling uses a float64 cumulative sum of float32 probabilities. The reference check compares the same draws with teacher forcing through Hugging Face T5, one unpadded source at a time. The model runs in evaluation mode with gradients enabled for training. Frozen cross-attention keys and values are shared by the five arms. Adapter tensors and optimizer states are separate.

The reference machine uses single-threaded PyTorch workers on x86-64 Linux, deterministic algorithms and flush-to-zero for subnormal floating-point values. Exact replay is sensitive to kernel choices. A small numerical difference near a categorical boundary can change one token and all later updates. If a different host diverges, record the first mismatching update, CPU and package versions and the measured effect sizes. Avoid silently replacing the reference files.
