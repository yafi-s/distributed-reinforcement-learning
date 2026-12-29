# Inspect your own GRPO logs

Use a complete log from one collection policy to estimate what retaining shorter siblings would change. The reader needs four numeric columns and DuckDB. It never needs a model, a tokenizer, an inference API or permission to write to your trainer. A small [working example](../examples/trl_smoke.py) exercises Hugging Face TRL 1.20.0 with two CPU updates of an in-memory random model. The training studies in this repository use our own learner.

**Limits of this check.** Lengths and rewards alone cannot identify the gradient direction. In [two policies with identical logs](field.md), the expected change to the raw update has opposite signs. This audit measures retention, mixed rewards and modeled decode costs. To assess training direction, collect scores at a frozen policy or run a paired training experiment.

With differentiable sequence scores and independent repeats, [estimate the gradient shift](distortion.md) directly. This requires a new backward pass and complete groups at a fixed policy. TRL's numeric logs alone lack these scores.

## Instrument one reward function

Follow the [reward hook](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py#L1779-L1846) and [Parquet writer](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py#L3644-L3662) in TRL 1.20.0. Give each prompt a stable, nonnegative integer `prompt_id` in the dataset. For this example collect one group of eight per ID per collection step. Keep every response. Turn on `log_completions=True` with `logging_steps=1`. Use the reward hook exactly once per generated batch.

```python
from hedge.trl_log import log_batch

def reward(completion_ids, prompt_id, trainer_state, log_extra, **kwargs):
    scores = my_binary_verifier(completion_ids, prompt_id)
    log_batch(log_extra, trainer_state.global_step, prompt_id, completion_ids, scores)
    return scores
```

The hook records the generation step, ID, action count and binary reward. The logged action count is the length of the ID list TRL passes to the verifier. Check EOS and cap handling in your own pipeline. Use simple single-turn completions without inserted tool results. The standard TRL logger itself writes prompts and completions. Keep its directory private. The adapter reads only the added columns. Treat numeric IDs as potentially identifying too.

## Run an offline audit

With NumPy and DuckDB installed, run from the repository root.

```sh
python -m hedge.trl_log output/completions/*.parquet --expected 8 --keep 4 --out groups.jsonl
python -m hedge.audit groups.jsonl --launch 8 --keep 4 --format text
```

The first command verifies group counts and writes a new file. Use `--roster roster.json` to require the exact set of expected groups. Build that roster independently before collection, as a JSON array of pairs such as `[[0,17],[0,43],[1,17]]`. The second command reproduces the same summary from just the numeric groups. It can also simulate smaller launches from each complete group. The [analysis](measurements.md) integrates over all cutoff ties and resamples entire prompt IDs.

**What a check can miss.** An absent group leaves no rows and requires an independent roster. An extra copy that replaces a missing sibling while preserving the count is also invisible. Establish unique sample identity at generation time, as in the [live worker protocol](live.md). A row count is insufficient for that guarantee. If you reuse a prompt twice within the same collection step, use separate collection IDs or group outside the adapter. Treat mixed policies or evaluation logs separately. Never fill missing replies with zero reward. The contrast uses length as a timing proxy and says nothing about outcomes already removed by your serving system.

## Test it without a training setup

With Python 3.12, a C++20 compiler and uv installed on Linux, use a new output path.

```sh
uv run --locked --extra trl python -m examples.trl_smoke runs/trl-example
uv run --locked --extra trl python -m hedge.trl_log runs/trl-example/completions/*.parquet --expected 8 --keep 4
```

The example creates its own tokenizer, model, and four prompts. It checks that parameters changed and that both files contain the expected groups. It performs no downloads after package installation. Its tiny sample verifies integration only. It cannot support claims about model quality or scheduling.
