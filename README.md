# Distributed Reinforcement Learning

**Hedged Rollouts: When the fastest answers change the gradient** (December 2026)

[**Try the interactive model**](https://hedged-rollouts.yafi-s.chatgpt.site) · [Two-page brief](paper/brief.pdf) · [43-page report](Hedged-Rollouts-Technical-Report.pdf) · [60 models](https://github.com/yafi-s/distributed-reinforcement-learning/archive/refs/tags/checkpoints-v0.1.1.zip) · [Replication](docs/reproduce.md) · [CPU checks](https://github.com/yafi-s/distributed-reinforcement-learning/actions/workflows/ci.yml)

What happens to reinforcement learning when a scheduler keeps the first four answers to finish?

On this maze, a trained Transformer finds the goal in three of eight attempts. The first four answers all run into the same wall. Standardize those four rewards and the gradient vanishes. Keep the four samples planned before launch and the same model has something to learn.

**Training on the first four answers lost to preselection in all 40 paired trials.** A randomized correction recovered about three quarters of the average gap. It cost extra tokens.

There’s a second way to handle a slow worker. [Retry the same draw](#what-changes-on-actual-workers) with its original random stream. On four CPU workers this cut p95 collection time by 61–70% when the retry could escape the delay. The speedup disappeared when both attempts shared it.

![Recorded maze with four early collisions, three later successes, response weights under four rules and charged decode tokens](docs/images/example.png)

### New · Online training on passage questions

We trained **100 FLAN-T5-small adapters** across five sampling rules and 20 paired seeds. At each of 19,200 updates the current model drew answers from its full vocabulary. We compared two ways to choose four answers from each eight-answer group that the Preselect policy generated. Taking the first four to finish reduced the mean wait from 6.26 to 5.02 decoding ticks. It raised logical work from 20.99 to 38.46 tokens per question and reduced the share of groups with mixed rewards from 23.53% to 17.55%. Only a mixed group can give a learning signal here.

**How often is faster also cheaper?** Across [all 2,150,400 choices of four answers](docs/architecture.md#when-does-finishing-earlier-save-tokens), Race finished earlier in 629,958 cases. In 569,976 of those cases (90.48%), it spent more tokens. The replay counts discarded prefixes through cancellation. The underlying training run completed all eight answers and masked the unused rewards.

This release reports the training results. The planned evaluation covers 9,889 SQuAD and 391 AdversarialQA questions. We require all 143 evaluation batches for the comparison and exclude partial scores. The [analysis plan](docs/qa-protocol.md), [training records](evidence/qa/train), [model roster](evidence/qa/eval/index.json) and [scorer](hedge/qa/report.py) are available for replication. See the [experiment log](docs/qa-log.md) for timing and limitations.

* **Try an adapter.** [Ask a question](docs/qa-adapters.md) with one of six included checkpoints or [download all 180 checkpoints](https://github.com/yafi-s/distributed-reinforcement-learning/archive/refs/tags/flan-t5-v0.2.0.zip) at two training budgets.
* **Audit the training.** With [NumPy and SciPy](requirements-verify.txt) run `make qa-case qa-traces` in the repository root. It shows one group, then replays the scheduling decisions without using any validation predictions.
* **Run an update.** Follow the [CPU instructions](docs/qa-reproduce.md#run-the-model) to train five policies and run the [live cancellation rehearsal](docs/qa-stream.md).

### Try it with the trained policy

**In your browser** · [Open the explorer](https://hedged-rollouts.yafi-s.chatgpt.site) or save [the standalone HTML](https://raw.githubusercontent.com/yafi-s/distributed-reinforcement-learning/main/docs/index.html) and open it locally. Choose **Edit this maze and run the model**, remove the wall east of the start and compare the new routes. The page runs the actual trained Transformer and [bounds the chance of four failures](docs/editor.md) as it evaluates more paths. All 128 recorded examples are included. The model runs locally. The saved page also works offline.

**In Python** · On x86-64 Linux with [uv](https://docs.astral.sh/uv/) and a C++20 compiler, run this command from the repository root.

~~~sh
uv run --locked python -m examples.maze
~~~

This loads the included [3.9 MiB checkpoint](examples/grid-101.npz), regenerates the eight answers, enumerates all 4,243 legal terminal paths and takes four separate optimizer steps in memory. No model download, API key or GPU is needed. The first invocation installs the Python environment.

| On this board | Preselect four | Fastest four of eight |
|---|---:|---:|
| Probability all four fail, over every possible draw | 9.16% | 56.43% |
| Tokens charged on the illustrated draw | 12 | 8 |
| Success before the step | 44.99% | 44.99% |
| Success after one AdamW step on that draw | 59.76% | 44.99% |

This is a [selected validation example](docs/population.md). For the generalization test we used unseen problems and a fixed training budget.

### When the training metric goes up and the model gets worse

On a [different board](docs/reversals.md) the race almost always ends by move two. Following its expected gradient makes early failures less likely and later failures more likely. **Success among the fastest four rises from 98.51% to 98.57%, while success on a single draw falls from 93.90% to 93.51%.** The same distance in the preselected direction raises single-draw success to 94.49%.

![Model success on a second grid after moving the weights along either expected gradient, measured over all 6,553 routes](docs/images/reversal.png)

Run `uv run --locked python -m examples.reversal` to check all 6,553 routes in double precision. We chose this prompt after observing a negative gradient cosine. These are small displacements in the weights with no optimizer. The next experiment measures the effect of hundreds of actual training updates.

## From scheduling to held-out success

For each of 20 seeds per task we trained a four-layer Transformer from scratch on shortest solutions. We copied each supervised model into seven arms and ran 400 fresh on-policy updates per arm. The tasks are [arithmetic program synthesis and grid navigation](hedge/tasks.py). A [local analysis plan](docs/protocol.md) fixed six comparisons before fitting.

At step 400 the preselected policies solved **20.30%** of arithmetic samples and **64.62%** of grid samples. Racing reached **16.21%** and **59.75%**. Audit, which resolves one more answer per prompt on average, reached **19.25%** and **63.51%**. It beat Race on 38 of the 40 pairs.

![All seed differences with simultaneous 95% intervals. Racing reduced success by 4.09 points on arithmetic and 4.87 on grid. Audit recovered 3.04 and 3.76 points.](docs/images/primary.png)

Each dot is one paired training seed. The intervals adjust for all six comparisons. Audit remained behind on arithmetic. On grid, the compatible range runs from a 2.62 point loss to a 0.40 point gain versus Preselect. A simple control that shuffled response times within each group finished 0.14 and 0.40 points behind Preselect.

**Which policy would I run?** Under a token cap I would preselect. Audit finished roughly half as many updates and lost 1.96 and 3.16 points on the two tasks. With enough parallel capacity to charge only for the last finish, completing all eight and averaging all 70 groups of four gave the highest mean scores. [See both budgets](docs/images/caps.png).

The primary study generates all eight potential answers before masking. This keeps the random draws comparable. Work and barriers in that study use a simultaneous-launch model and charge every losing prefix. [Physical measurements](docs/latency.md) use four actual worker processes, queued dispatches, interruptible decoding and cancellation through drain.

### Racing trained a policy that wrote longer programs

The target was **11**. Preselect computed `14 − 3` and stopped. Race computed `14 − 3 − 6` and returned 5. Both programs came from [the same test question and random draws](docs/families.md#at-which-point-does-the-answer-go-wrong) after training.

Across the primary test, Race and Preselect reached the target on **21.14% and 21.06%** of draws. But 4.94% of all Race programs passed through a correct answer and finished wrong, compared with 0.77% for Preselect. The pattern held on 3,072 additional questions. Race wrote longer programs, averaging 4.68 actions versus 3.83.

In a [post hoc intervention](docs/stopping.md), we kept Race's arithmetic choices and substituted Preselect's probability of stopping at each prefix. Success on separate validation problems rose from **16.47% to 18.62%**. The share reaching the target and finishing wrong fell from **4.72% to 0.72%**.

Could a single length adjustment fix this? We [changed only Race’s stop logit](docs/stop-control.md), using validation lengths and no rewards to set the adjustment. On 3,072 fresh questions, both policies then averaged 3.82 actions. **Adjusted Race gained 1.02 points but still trailed Preselect by 2.99.** Shortening helped on problems solvable with two numbers and hurt on those needing four or five.

## Two ways to handle a slow answer

**Preserve the sample.** Give every logical answer a policy version, prompt, slot and random tape. A delayed replica replays that exact request. The [C++ scheduler](native/group.hpp) accepts at most one result per ticket. A [Python trace reader](hedge/trace.py) reconstructs each decision independently. In six paired fault tests with worker loss and interrupted publication, all **192 committed model and optimizer states** matched the clean runs. [Recovery protocol](docs/live.md) · [Partial generation transfer](docs/handoff.md)

**Preserve the expected raw update.** If the workers generate distinct samples, preselect four independent tickets U. Let H be the first four to return, F their group-relative gradient, and D the planned tickets still missing. With probability p finish D. On that branch, R averages the ordinary four-answer gradient over all choices of early answers compatible with D. Return

$$
\widehat G =
\begin{cases}
bF & \text{without continuation},\\
bF+(R-bF)/p & \text{on continuation}.
\end{cases}
$$

Averaging over plans and the coin recovers the mean over all 70 four-subsets **at fixed potential answers and order**. The early race must be independent of the plan and coin. The implementation needs [four score coefficients](hedge/estimator.py) for binary rewards. The training experiment sets $p=b=1/2$. [Use the loss in another trainer](docs/architecture.md#use-the-loss-in-another-trainer) with just the answers that finished.

On [2,560 frozen pools](docs/measurements.md), averaging over compatible plans reduced squared error by 31.8% on arithmetic and 17.7% on grid versus correcting a single plan at identical cost. **Preselect was cheaper and less noisy than either correction.** Audit used 84–89% more decode tokens for an 8.8–11.9% shorter idealized wait.

Three small examples clarify what we can infer.

* [Completion order](docs/math.md) changes the expected gradient from $+1/9$ to $-10/81$ on a three-action policy.
* [Identical length and reward logs](docs/field.md) can hide opposite gradients. For every launch count larger than the group size, a four-action policy gives a Race update that no scalar objective can explain even up to smooth positive rescaling.
* [AdamW](docs/adam.md) can reverse the expected step even when the raw mean is exactly correct. The integer calculation covers a full batch of 16 prompts.

## What changes on actual workers?

On four workers we [timed 49,152 collections](docs/latency.md) through cancellation and drain. If only the first attempt could stall, retrying the **same sample** cut p95 from **58.24 to 22.79 ms** on arithmetic and **86.41 to 25.59 ms** on grid for 2.52% and 1.61% more tokens. The benefit disappeared when the copy shared the delay. On healthy grid workers the copy raised p95 by 12.16%.

![Paired changes in 95th percentile latency with healthy workers, delays a copy escapes, and shared delays](docs/images/latency.png)

We [saved predictions](docs/mix.md) before testing 6,144 fresh pairs with a mixture of both delays. Every pair returned the same logical samples. Just one of six retry settings met our 5% deadline-miss target. At 95% escapable delays we predicted 5.49% misses for arithmetic and observed 8.79%.

In [64 timed training runs](docs/wall.md) with first-attempt stalls, Replica fit **34% and 59% more updates** into 30 seconds than Preselect. Every one of 2,117 shared parameter digests matched. Grid success rose by 1.97 points [0.89, 3.04]. The arithmetic change was +0.45 [−0.14, +1.03]. Race also fit more updates. Its two intervals for success versus Preselect included zero.

If a snapshot survives, a replacement worker can also [resume a partial answer](docs/handoff.md). All 494 local key-value transfers preserved the final action sequence. Resuming was faster than restarting in 475, including the time to construct the packet.

The [two-rank test](docs/distributed.md) repeats all 768 backward passes at the exact policies from the [worker recovery study](docs/live.md). Averaging local means on the 473 uneven, nonzero batches gave a median relative gradient error of 9.42%. Preserving the global prompt denominator kept the maximum relative error below $3.2\times10^{-7}$ over all nonzero batches.

## Does it matter for language models?

On [879,200 published Qwen3-0.6B responses](docs/measurements.md), the test split shows why accuracy alone can miss the issue. Keeping the eight shortest of sixteen raised retained accuracy by 0.42 percentage points. The expected number of groups with both outcomes per million generated tokens fell from **38.88 to 25.26**. These numbers integrate over all draws and cutoff ties. Re-tokenized length is a proxy for time.

We also [generated 2,048 fresh Qwen3 answers](docs/measurements.md#what-changed-with-the-verifier) to 256 GSM8K questions. With the requested final-line format, keeping the shortest four of eight raised credited accuracy by **1.95 points**. Accepting the last number anywhere in the same answers reversed the result to **−2.55 points**. This is a post hoc check with ties averaged exactly. Both the public replay and this free-form experiment used fixed weights.

We then [fine-tuned Qwen3’s final 1,024 normalization scales](docs/numbers.md) on a restricted task. The model must answer with one integer from 0 to 99. Across 240 runs, all six adjusted comparisons included zero and **always guessing 4 beat every sampled method’s mean**. We repeated all 240 runs [spelling the range out in words](docs/wording.md). Initial probability on 99 fell from 5.44% to 0.79%. At the higher learning rate, Audit beat Race by 0.32 points. This follow-up shares the questions and random seeds. Neither wording tests free-form reasoning.

## Check the work

~~~sh
# From a Python 3.12 virtual environment
python -m pip install -r requirements-verify.txt
make trace                # Inspect a real disconnect and compare all learner state hashes
make demo                 # Three exact examples, including 65,536 ordered pools
python -m hedge.audit evidence/replay/test.npz --launch 16 --keep 8 --format text
make verify               # Recompute the analyses from archived records

# With uv and a C++20 compiler
uv sync --locked --extra test
source .venv/bin/activate
make quick                # Train a fresh grid model and three short RL runs
make test sanitize        # Python checks and 50,000 randomized native schedules
make reproduce            # Refit the full arithmetic seed-101 Audit run
~~~

**We retrained the full synthetic study from a clean checkout.** All 40 supervised models, 360 RL fits and 144,000 RL update records matched. The [comparison](docs/rebuild.md) covers 960 checkpoint files, including 80 unscored snapshots of the shuffled-time control. The 880 evaluated policies reproduced every held-out score. This checks the software on the same CPU host and seeds.

Use `make reproduce` for [arithmetic seed 101](evidence/reproduction.json), `make reproduce-grid` for [grid seed 111](evidence/reproduction-grid.json) or `make reproduce-matrix JOBS=4` to repeat the full synthetic training matrix. You can also [restore the second run’s logs](docs/rebuild.md#inspect-the-second-run-without-retraining) from a 1 MiB record without installing PyTorch.

| To inspect | Start here |
|---|---|
| Training design, per-seed scores and departures | [Plan](docs/protocol.md) · [CSV](evidence/study/scores.csv) · [Run log](docs/run-log.md) |
| How the entire output distribution changes the gradient | [Derivation](docs/population.md) · [Prefix tree](hedge/tree.py) · [Order statistics](hedge/race.py) |
| How to spend one additional answer in expectation | [Allocation](docs/extension.md) · [Predictive control](docs/forecast.md) · [Joint observation](docs/support.md) |
| Estimate the gradient shift with repeated groups | [One backward pass per group](docs/distortion.md) · [Runnable example](examples/shift.py) |
| API and practical checks | [TRL log adapter](docs/trl.md) · [DDP loss](hedge/distributed.py) · [60-model kit](docs/checkpoints.md) · [All 880 scored checkpoints](docs/weights.md) |
| Full replication and source provenance | [Commands](docs/reproduce.md) · [Manifest](evidence/manifest.json) · [Data licenses](NOTICE.md) |

Built with the assistance of AI. The work has no external peer review. The measurements cover a single CPU host, synthetic-task training, frozen language-model measurements, a constrained fine-tune of the final Qwen3 normalization layer and online FLAN-T5-small training. Accelerator scaling and long reasoning traces remain open questions.

[Report a replication](CONTRIBUTING.md) · [MIT license](LICENSE) · [Citation](CITATION.cff)
