# Distributed Reinforcement Learning

**Hedged Rollouts · When the fastest answers change the gradient** (December 2026)

[**Interactive demo**](https://hedged-rollouts.yafi-s.chatgpt.site) · [Offline review ZIP](https://github.com/yafi-s/distributed-reinforcement-learning/archive/refs/tags/review-v0.2.0.zip) · [QA paper](paper/qa.pdf) · [Two-page brief](paper/brief.pdf) · [43-page report](Hedged-Rollouts-Technical-Report.pdf) · [CPU checks](https://github.com/yafi-s/distributed-reinforcement-learning/actions/workflows/ci.yml)

**When a rollout worker stalls, should you retry its exact draw or accept the next answer to finish?** A [C++20 scheduler](native/group.hpp) and [fault-injection tests](docs/live.md) check what retries preserve. Separate [PyTorch experiments](docs/qa.md) measure what happens when completion order decides which answers train the model.

In the example below, a model gets eight tries at one question. Three answers are correct. Take the first four to finish and every one misses. The learner compares each reward with the group average, so all four weights become zero. It has also spent 20 tokens on answers it throws away.

![A recorded FLAN-T5 group. Race finishes in five ticks, spending 35 tokens. The four preselected answers finish in ten ticks and cost 20 tokens.](docs/images/qa-case.png)

[Replay this example](https://hedged-rollouts.yafi-s.chatgpt.site/#language) under **Why can five ticks cost more than ten?** Try all 70 plans on the same [rehearsal question](docs/qa-reproduce.md#inspect-the-answer-that-arrived-too-late). Under **One group**, edit a maze and run a trained Transformer in your browser. The [offline ZIP](https://github.com/yafi-s/distributed-reinforcement-learning/archive/refs/tags/review-v0.2.0.zip) includes the demo, both studies, per-seed scores and a Python check.

**How often does finishing earlier cost more?** In a [replay of 2,150,400 choices of four answers](docs/architecture.md#when-does-finishing-earlier-save-tokens) on the training draws, Race finished earlier 629,958 times. In **90.48%** of those cases it used more tokens. The replay charges for discarded prefixes through cancellation. The main training runs completed all eight answers and masked the unused rewards.

## Which policy would you train?

**Preselect** chooses four independent draws before launch. **Race** starts eight and uses the first four. **Audit** races and flips a coin to decide whether to finish the remaining planned answers. A [correction](docs/math.md) recovers the mean preselected gradient in expectation, before clipping and AdamW.

| Task | Preselect | Race | Audit | Race minus Preselect |
|---|---:|---:|---:|---:|
| Arithmetic programs | 20.30% | 16.21% | 19.25% | −4.09 pp |
| Maze navigation | 64.62% | 59.75% | 63.51% | −4.87 pp |
| Passage questions | 61.54% | 57.95% | 60.95% | −3.59 pp |

Each row gives mean success on a single unscreened sample, over **20 paired training seeds** at fixed update counts. The first two tasks use [four-layer Transformers](docs/original-study.md) with 400 RL steps after supervised training. The third uses [online LoRA updates to FLAN-T5-small](docs/qa.md), 192 steps and strict exact match on 9,889 SQuAD questions. The generator can use its entire vocabulary. SQuAD was held out from these fitting runs by article. The model has prior exposure to the task.

**Race lost to Preselect on all 40 paired arithmetic and maze trials.** The QA results were less decisive. Race trailed on 14 of 20 seeds at 192 updates. Its average gap of −3.59 percentage points has a simultaneous 95% interval of [−8.33, +1.16]. All six planned QA intervals include zero. The study leaves room for meaningful differences in either direction.

**A simpler baseline matters.** Lowering the frozen model’s sampling temperature from 1 to 0.25 raised exact match from 53.01% to **65.18%** on this panel. That exceeded the mean of every trained rule sampled at temperature 1. The model, questions and scoring rule stayed fixed. [Compare the greedy answers and repeated draws](docs/qa.md#what-do-simpler-controls-explain).

![Paired training-seed differences and simultaneous intervals at equal updates and at a 23,700-token cap](docs/images/qa-primary.png)

At the 23,700-token cap, Preselect made **140.6 updates** on average and Race **68.0**. The main comparison models token cost. A [separate live check](docs/qa.md#does-masking-approximate-real-cancellation) stopped unfinished generations. All 311 visible rewards agreed with the masked calculation, yet the learned weights differed. See the [paired scores](evidence/qa/scores.csv) and [follow-up on unfinished answers](docs/qa-tail.md).

## What changes on real workers?

A backup that **replays the same sample** preserves the prompt, policy version, slot and random tape. A new sample can also change the weights on the other answers. The [C++20 controller](native/group.hpp) commits at most one result per logical slot.

On four CPU workers, [same-draw retries](docs/latency.md) cut p95 collection time by 61–70% when a backup could escape an injected stall. The benefit disappeared with shared stalls. Under [30-second deadlines](docs/wall.md) with first-attempt stalls, all 2,117 common parameter digests matched. [Recovery tests](docs/live.md) inject worker loss and [two-rank tests](docs/distributed.md) check gradient reduction.

## Check a claim

From the repository root with Python 3.12, check the six intervals without installing a package. The other checks use NumPy and SciPy.

~~~sh
python -IS examples/qa_pairs.py   # Rebuild the six intervals with standard Python
python -m pip install -r requirements-verify.txt
python -m scripts.qa_cost         # Count earlier finishes and discarded tokens
make qa-case        # Reconstruct the opening example
make qa-traces      # Replay 19,200 training updates without validation outcomes
make trace          # Inspect a worker disconnect and the resulting learner states
make verify         # Recompute the analyses from numerical records
~~~

To run an existing policy, download [60 small Transformers and their data splits](https://github.com/yafi-s/distributed-reinforcement-learning/archive/refs/tags/checkpoints-v0.1.1.zip) or [180 FLAN-T5 adapters](docs/qa-adapters.md). Six QA adapters ship with the source.

For actual training on x86-64 Linux, install [uv](https://docs.astral.sh/uv/) and a C++20 compiler. The learner uses PyTorch. The first download fetches about 313 MiB of public model and data files in addition to the Python environment. No paid API or GPU is required.

~~~sh
uv sync --locked --python 3.12 --extra qwen --extra test
source .venv/bin/activate
make qa-fetch
make qa-quick           # Five short full-pool fits
make qa-stream-quick    # Three fits with actual cancellation
python -m examples.qa_generate
python -m examples.qa_replay   # Redraw an evaluation batch from raw text
python -m examples.qa_recover  # Stop the learner mid-write, restart and check six adapters
~~~

The [batch replay](docs/qa-reproduce.md#check-actual-evaluation-answers-without-retraining) checks the saved token digests and grades the predictions with a separate scoring function. In a [fresh checkout](docs/qa-reproduce.md#refit-one-policy-or-the-full-comparison), we repeated three full fits, including the two largest Race losses at 192 updates. All 576 updates and six adapter files matched. The [downloadable kit](docs/qa-reproduce.md#evaluate-all-checkpoints-without-retraining) reproduced all 66,240 answers on the first evaluation batch. These checks used the same CPU workspace. The original [clean rebuild](docs/rebuild.md) reproduced 40 supervised models, 360 RL fits and every scored synthetic checkpoint on the same host.

| To investigate | Start here |
|---|---|
| How can a better training metric hide a worse policy? | [Exact reversal](docs/reversals.md) · [Identical logs with opposite gradients](docs/field.md) |
| Can I check my own GRPO runs? | [TRL log reader](docs/trl.md) · [Direct gradient diagnostic](docs/distortion.md) |
| Where are the language-model records? | [Main CSV](evidence/qa/scores.csv) · [Cancellation rehearsal](evidence/qa/stream-check/summary.json) · [Adapters](docs/qa-adapters.md) |
| What was decided before training? | [Synthetic plan](docs/protocol.md) · [QA plan](docs/qa-protocol.md) · [Execution log](docs/qa-log.md) |
| How can I repeat or challenge a result? | [Code tour](docs/architecture.md) · [Full QA commands](docs/qa-reproduce.md) · [Replication form](CONTRIBUTING.md) |

Built with the assistance of AI. This work has no external peer review. The measurements concern one CPU workspace and short answers. They leave accelerator throughput, large reasoning models and multi-node training open.

[Source license](LICENSE) · [Model and dataset terms](NOTICE.md) · [Citation](CITATION.cff)
