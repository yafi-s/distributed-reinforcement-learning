# Hedged Rollouts · Synthetic model checkpoints

This tag contains all 40 supervised starting models, 20 selected reinforcement-learning endpoints and six generated dataset splits. It is separate from the [source code and experiment logs](https://github.com/yafi-s/distributed-reinforcement-learning/tree/main). The selection follows the training seed numbers, without using measured accuracy. The full 880-policy inventory and its hashes are in the source release.

From the source directory, install the [verification dependencies](https://github.com/yafi-s/distributed-reinforcement-learning/blob/main/requirements-verify.txt) and point the checker to the extracted folder.

~~~sh
python -m scripts.checkpoints /path/to/checkpoints
~~~

For model sampling, numerical rescoring and training, see [the checkpoint guide](https://github.com/yafi-s/distributed-reinforcement-learning/blob/main/docs/checkpoints.md). These NumPy files use no pickle objects and contain no optimizer state, external datasets or third-party model weights.

The [MIT license](LICENSE) covers the synthetic models and data. Built with the assistance of AI. This research software has no external peer review.
