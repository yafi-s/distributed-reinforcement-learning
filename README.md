# Hedged Rollouts · FLAN-T5-small adapter weights

This tag contains 180 decoder adapters from 100 online reinforcement learning runs. The original FLAN-T5-small checkpoint must be obtained separately. No text from the training and evaluation datasets is included. See the [main source repository](https://github.com/yafi-s/distributed-reinforcement-learning), [loading example](https://github.com/yafi-s/distributed-reinforcement-learning/blob/main/docs/qa-adapters.md) and [study design](https://github.com/yafi-s/distributed-reinforcement-learning/blob/main/docs/qa-protocol.md).

From the root of the matching source release, using the verification environment, run

~~~sh
python -m scripts.qa_kit --kit /path/to/qa-adapters
~~~

The command matches all 7,200 matrices against the training receipts. The adapter files contain float32 NumPy arrays. They do not use pickle. Modified model weights are released under Apache License 2.0. See the accompanying [notice](NOTICE.md). OpenAI Codex implemented the training system and ran these experiments on CPUs. The weights are intended for research on short English questions and have no external safety or factuality evaluation.
