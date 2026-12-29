# Training kit for the alternate 100-answer instruction

This kit uses the instruction with the range written as `zero to ninety-nine`. See `docs/wording.md` for the comparison with the original instruction.

Extract the optional `hedged-rollouts-word-cache.zip` from the project root, then use the project's locked CPU learner environment. There is no inference service. All model and dataset inputs needed for this **restricted** training computation are in the kit. It uses about 121 MB of disk uncompressed.

~~~sh
python -m scripts.numbers --words hedged-rollouts-word-cache.zip
unzip hedged-rollouts-word-cache.zip
python -m examples.answer --records evidence/words --cache word-cache --row 0
python -m hedge.number_train --config configs/words.json word-cache evidence/words --seeds 601 --compare
~~~

This checks the files against the tracked evidence, prints direct-answer distributions on one held-out question, then repeats 12 trials (two rates, six methods, one tape) and compares all recorded arrays exactly, including scale updates and per-question probabilities. Omit `--seeds 601` for all trials. Floating-point behavior can vary by platform. To make an independent training run without comparing against the reference, provide a fresh output path and omit `--compare`.

~~~sh
python -m hedge.number_train --config configs/words.json word-cache runs/my-words --jobs 2
python -m hedge.numbers --config configs/words.json runs/my-words --write
python -m hedge.number_controls runs/my-words --cache word-cache
~~~

To regenerate the tensors starting with the public checkpoint, use the commands in `docs/reproduce.md` of the matching repository. The exact computation and its limitations are in `docs/numbers.md`. The kit permits learning a policy on the **fixed set of cached questions**. To run a new question the original language model is needed.

## Inputs and terms

* `train.npy` and `test.npy` are measured float32 normalized activations before the final learned scale. Shape is (questions, 10, 1024). The first position represents the question before any output. Positions 1–9 represent the corresponding first digit. The kit includes no questions or written reasoning.
* `gamma.npy` and `head.npy` are extracted float32 copies of Qwen3-0.6B's final scale and 11 output rows (digits 0 to 9, then end). The files convert the original bfloat16 representation and select these tensors from the upstream model. No original parameter is fine-tuned in these four input files. Changes from training are recorded separately in the repository. The Qwen portions are from the Qwen Team, copyright 2024 Alibaba Cloud, under the Apache License 2.0. The archive includes the upstream license in `licenses/Qwen3.txt`.
* `inputs.json` holds the selected row IDs, numerical answer keys, configuration and source digests. The questions and keys come from OpenAI's GSM8K, copyright 2021 OpenAI. The MIT terms are in `licenses/GSM8K.txt`. `NOTICE.md` identifies source revisions. The repository's own documentation and code use its MIT license.
