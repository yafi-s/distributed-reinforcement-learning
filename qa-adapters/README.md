# FLAN-T5 adapters for Hedged Rollouts

These files contain low-rank decoder updates only. The optional complete kit has all 180 endpoints from seeds 701–720, trained with full pools and masked rewards. The repository itself contains the six primary full-pool endpoints for seed 701, the first numbered seed. There is no selection by measured accuracy.

## Ask a question in the repository

From the project root with Python 3.12, uv and a C++20 compiler, run

~~~sh
uv run --locked --extra qwen python -m examples.qa_generate --download
~~~

The first run fetches Google’s public FLAN-T5-small checkpoint and tokenizer into `runs/qa-source/flan` (about 297 MiB, plus the Python environment). The `qwen` extra contains the shared Transformers dependencies. The command never downloads a Qwen model. Omit `--download` to stay offline once you have the files.

The default passage is a new example about three railway stations. Birch had the fewest delays on Friday. The frozen model and each of the six example adapters picked Alder or Alder station instead. After seeing that failure, we added a second question that asks directly for the station with two delays. Both questions expect Birch. Every example model picked Alder or Alder station on the lookup too. Neither question enters a study estimate. Supply a new question and passage together to experiment.

~~~sh
uv run --locked --offline --extra qwen python -m examples.qa_generate \
  --question "When did the library reopen?" \
  --context "The library closed for repairs in 2012. It reopened in 2014." \
  --budget work
~~~

The loader verifies the file digest and every adapter parameter against the recorded step. It folds the low-rank update into each frozen projection as `W + 2 BA`. The result is an ordinary Transformers T5 model. The example uses its native greedy generator, without the research decoder. Merging can introduce roundoff. Use `python -m hedge.qa.evaluate` for the unmerged study path and common sampling tapes.

### An order check on the invented passage

After observing both failures, we added `--order`. It restates the three Friday facts using the same sentence pattern for each station. It removes the Saturday detail, then runs both questions on all six permutations, with the same facts in each. Each station appears first, second and last exactly twice. Read the raw answers. A change across the six rows for a fixed model and question shows sensitivity to sentence order. The original and restated passages also differ in wording. These related examples cannot measure population accuracy.

~~~sh
python -m examples.qa_generate --order
python -m examples.qa_generate --order --budget work
~~~

## Use the optional complete kit

Download the [180-adapter archive](https://github.com/yafi-s/distributed-reinforcement-learning/archive/refs/tags/qa-adapters-v0.2.0.zip) and extract it. GitHub inserts an outer directory. Move its `qa-adapters/` folder into the repository root. Choose a model by filename, for example `706-census-work.npz`. Filenames encode the seed, rule and budget.

* `steps` follows update 192. In the full-pool study each seed has Preselect (`uniform`), Race, Audit, Permuted and Census.
* `work` is the last complete update under 23,700 decode tokens. The primary comparison uses modeled costs. There is no cost claim for shuffled durations, so Permuted has no such checkpoint.

~~~sh
python -m scripts.qa_kit --kit qa-adapters
python -m examples.qa_generate --adapters qa-adapters --seed 706 --arms base census --budget work
~~~

After training the main study, rebuild the kit from `runs/qa/adapters/` with

~~~sh
python -m scripts.qa_kit --source runs/qa/adapters --kit runs/hedged-rollouts-qa-adapters.zip
~~~

The ZIP includes numeric NumPy arrays without pickle objects. Each update has 163,840 float32 entries in 40 matrices. The QA fits change the decoder’s last four blocks at the self-attention query and value, cross-attention query and output, and feedforward output. All other parameters come from Google.

## Terms and intended use

For research on English passage question answering. These adapters have no external safety or factuality evaluation. Google’s [FLAN-T5-small](https://huggingface.co/google/flan-t5-small/tree/0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab) and these modified decoder updates use Apache License 2.0. The kit includes the license and source notices. Training uses SQuAD by Rajpurkar et al. (CC BY-SA 4.0). The archive excludes the base weights, tokenizer and source datasets.
