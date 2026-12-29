# Can the decoder actually stop work?

**Proposed timing study.** The release includes real [cancellation and recovery checks](qa-stream.md#replay-the-two-implementations) and separate [process-level CPU timings](latency.md) on the synthetic models. The following FLAN-T5 benchmark was not run.

The [training experiment](qa-protocol.md) generates a complete eight-answer pool before it selects rewards. That design makes it possible to replay a different selection rule on the same answers. It also raises a systems question. If we never compute the discarded suffixes, will we get the same raw gradient and save time?

This is an additional implementation test specified while training was running. It uses the reserved pilot articles only. The [prefix benchmark](qa-decoder.md) varies cache sharing with all answers generated. This test keeps prefix sharing on and varies which answers finish.

## Comparison

Use two fixed policies, the initial FLAN-T5-small model with zero low-rank residuals and the first Preselect fit (seed 701, step 192). Draw 50 batches of eight pilot questions without replacement using tape 81239. Reserve the first two batches for warm-up. At every measured batch run all three collection rules on the same model, questions and token uniforms. Randomize order using eight repetitions of the six possible orders. Use a single pinned CPU thread on an otherwise idle study host.

* **Preselect** starts the four planned tickets. The other four uniforms are unused.
* **Race** starts all eight tickets. After processing all completions of a tick, break ties and stop unfinished draws at the fourth completion on that question.
* **Audit** uses exactly the same cutoff as Race. On a positive coin, continue only the planned tickets that have yet to finish. A planned ticket that ties at the cutoff but loses the tie break already has an answer and incurs no extra charge.

No future duration or reward may enter the cancellation decision. EOS and the horizon both count as a finish. Grade only the visible complete answers. Different questions in a batch can reach their cutoffs at different ticks. Track every token, including the losing prefixes. Track distinct decoder states separately. The cross-attention kernel can still process padded queries.

## Measurements

For an independent reference, generate each eight-ticket pool to completion and mask it with the training implementation. For each live rule, compare its per-ticket token counts, action sequence through the charged prefix, observation mask, binary rewards, surrogate coefficients and raw adapter gradient with that rule's masked reference. Compare all batches. For relative gradient error require matching actions and visibility, with reference norm above 0.00001. Count excluded and mismatching batches. Smaller matrix shapes can change floating-point reductions and shift a draw across a categorical boundary.

Time each live decode from initialization of the scheduling decision through sample generation, reward, weighting and autograd on the unscaled loss. Include all 48 measured batches. Report median time and paired percentage change relative to live Preselect. Also add the common measured encoder and cross-attention projection time once to each alternative. The reference uses several backward passes on one graph and is outside the timing comparison. There is no optimizer step. Report the aggregate number of actions and distinct prefix evaluations.

This is synchronous CPU batching on short answers. A reduction in a question's last completion tick may have little effect on a batch. The comparison cannot predict the timing of a serving engine, a GPU, or the full training trajectories. The clock in the main paper remains a model of work.


## Run and verify

After fetching the [pinned source files](qa-reproduce.md), choose a CPU within your process's affinity mask. For example, if CPU 0 is available, use

~~~sh
make qa-timings QA_CORE="--core 0"
python -m hedge.qa.timings runs/qa-timings
~~~

The first target times both experiments in sequence on the supplied policies. The second reconstructs the summaries on the resulting files.

The [timer](../hedge/qa/cancellation.py) saves charged lengths, visibility-coded rewards and the full reference outcomes. The checker reconstructs the selection with a second algorithm and tests counts, label changes, action digests, coefficient digests and gradient-norm consistency. Arrays of sampled token IDs and gradients are discarded after comparison. A repeat measurement is needed to independently check their numerical values. Here the signed percentage is live time divided by Preselect time, minus one, expressed in percent. A positive number means more time. The [sharing comparison](qa-decoder.md) instead reports time saved as a positive number.
