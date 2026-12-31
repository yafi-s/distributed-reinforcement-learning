# Hedged Rollouts · Offline review

Can finishing a rollout sooner change what a model learns? This archive contains the working papers, interactive model and score files from [the public project](https://github.com/yafi-s/distributed-reinforcement-learning). You can read it without a server, network connection or model download.

## Five minutes with the project

1. Open `index.html` in a browser. In **One group**, change the selected tickets or edit the maze and run the embedded Transformer. The four fastest draws can all fail even though three of eight routes succeed.
2. Open **Language**. Under **How do 20 pairs of models produce one interval?**, select a training seed. The browser computes the six paired comparisons from the counts. At 192 updates, Race trailed Preselect by 3.59 points. The simultaneous 95% interval extends from −8.33 to +1.16, so these results leave the ranking uncertain. Under **Can changing the decoder help without more training?**, inspect the frozen model and the length-limit check.
3. Open **Recovery** to inspect worker events. Retrying a draw preserves its logical identity. Racing new samples changes which answers can contribute to the gradient. Under **Timing**, compare worker-specific and shared stalls.

## Read or reproduce

* [Two-page overview](paper/brief.pdf) of the original systems study.
* [Passage QA paper](paper/qa.pdf) covering 100 online LoRA fits, 9,457,600 evaluation answers and a separate follow-up on incomplete generations.
* [Technical report](Hedged-Rollouts-Technical-Report.pdf) covering synthetic training, worker failures, gradient analysis and Qwen measurements.
* [Per-seed scores](evidence/qa/scores.csv) and [grouped results](evidence/qa/cohorts.csv).

From the extracted directory, run the following with Python 3.12. It uses only the standard library.

~~~sh
python -IS examples/qa_pairs.py
~~~

The script subtracts integer hit counts within training seed and reconstructs all six planned QA intervals. It checks the arithmetic. The [source release](https://github.com/yafi-s/distributed-reinforcement-learning/releases/tag/v0.2.0) has the actual trainer, C++ controller, individual outcome records, data checks and commands to regenerate answers. The interactive page works offline. Its external links open the online repository.

Built with the assistance of AI. The working papers have no external peer review. See [provenance and reuse](NOTICE.md), [license](LICENSE) and [citation metadata](CITATION.cff).
