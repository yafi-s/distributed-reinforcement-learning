# Sharing a token prefix without sharing a draw

**Scope of this release.** Both [teacher-forcing checks](../evidence/qa/pilot/parity.json) ran on actual FLAN-T5 weights. The paired CPU timing study proposed below was not run.

A prompt launches eight logical tickets. All eight decoder inputs begin with the same start token. A single evaluation of that prefix gives a vector of next-token probabilities. Use **eight independent uniforms** to sample from it. Two tickets which chose the same action still have identical inputs on the next step. Their future uniforms remain separate.

## Implementation

The [CPU decoder](../hedge/qa/policy.py) operates on a forest with one root per question. A node is identified by the pair of its parent and last token. Sorting that pair after each step assigns the next node IDs. An EOS action contributes a score and retires that ticket. At the next depth, select parent key-value states by the ancestry vector. Different questions never coalesce.

* Frozen encoder states and cross-attention keys and values live once per question. For a query we use one ticket slot per distinct node and group the queries by question for unscaled T5 attention. The full cross-attention memory is never tiled eight times.
* A prefix node owns one logit vector. Search a categorical CDF with independent action uniforms, indexed by question, ticket and depth. Gather the log probability of each ticket's chosen token from that same forward pass. Add the result to the ticket's score, including EOS. The graph remains live until the observed rewards determine the weights.
* When two tickets take different actions, each obtains its own next-node state. Gradients through shared prefixes add by the chain rule. This requires a deterministic conditional distribution. A decoder drawing a different dropout mask per ticket would violate the condition.
* A replica from the [worker study](live.md) preserves **one ticket and its entire tape**. Here two distinct tickets can share computation up to a branch while continuing to represent distinct statistical draws. The work budget counts logical token positions, including repeated prefixes and cancellation charges.

## Validation and timing design

The [reference check](../hedge/qa/parity.py) passes full generated answers through Hugging Face T5, processing each unpadded source separately. It compares logits, sums of log probabilities, inverse-CDF actions and the full trainable gradient with arbitrary centered upstream weights. Run once with zero residuals and once with random nonzero residuals. The release includes both numeric results and [a download-free test](../tests/test_qa_policy.py) with a small random T5.

The [paired microbenchmark](../hedge/qa/benchmark.py) compares shared-prefix decoding with a second loop that keeps a distinct decoder state per live ticket. Both use the same per-question cross-attention cache, retire EOS, compute the same Preselect surrogate and differentiate it. Time from the first decoder input through grading, group selection and the raw backward pass. Do not include an optimizer step. Report the common encoder and cross-attention projection cost separately in the per-batch records.

For each of the frozen checkpoint and the step-192 Preselect model from seed 701, use two warm-up batches and 48 measured batches on the reserved pilot articles. The order is randomized and balanced within each model. Use one thread with no other study process running. Leave all batches in the timing summary. Count changed tickets, report the gradient difference only on matched-action batches with reference norm over 0.00001, and show both engines' node counts. The median paired reduction is the median of one minus the shared time divided by the independent time for each pair. For the inclusive version add the same measured encoder and projection time to both arms of each pair.

To run on a CPU allowed by your system's affinity mask, choose its ID with `--core`. Omit that flag to let the OS choose.

~~~sh
python -m hedge.qa.benchmark runs/qa-source runs/qa-benchmark.json --core 0
~~~

These times describe a CPU implementation on short answers. Memory traffic, different kernel shapes and indexing overhead can dominate the saved projections. Do not use this comparison as a serving throughput or GPU speed prediction.
