# Training with real cancellation

**Scope of this release.** We ran the three-update cancellation and restart checks under [Replay](#replay-the-two-implementations). The longer 20-seed live training comparison below is a proposed follow-up. Only the full-pool implementation contributes to the main 20-seed QA estimates.

This is an implementation check specified while the main QA study was training, before the first completed main fit or validation score. It uses the existing [live decoder](../hedge/qa/stream.py). It cannot replace the six outcomes in the [analysis plan](qa-protocol.md).

## Why train twice?

The main experiment finishes all eight draws. This makes it possible to hold the completions fixed while changing the selection rule. A real collector can stop unfinished draws and never learn their rewards. Changing the size and order of the float32 matrix products can also perturb the gradients. In an adaptive training loop a small numerical difference can move a sample across a categorical boundary and change subsequent weights. A one-step [cancellation check](qa-cancellation.md) cannot tell us what happens after 192 steps.

## Protocol

Train Preselect, Race and Audit again with [the same settings](../configs/qa-stream.json) and all 20 original random tapes. Use the same initial weights, prompts, update schedule, AdamW settings, cap and exact match reward.

* Launch only four preselected tickets for Preselect. Launch eight for Race and Audit. Feed the scheduler only simultaneous finish events, resolve ties before canceling and let Audit finish planned draws on a positive coin. At the horizon every live draw finishes, including those without an EOS.
* Compute the gradient from the probabilities of the observed draws. Never grade a hidden draw. Record its reward as missing, even if the draw ties at the cutoff. Log zero actions for unlaunched slots. Charge actions actually sampled through cancellation and sum those counts to choose the work endpoint. Shared prefix evaluations are a separate count.
* Use a fresh optimizer for every fit. Retain the final and last affordable checkpoints even when any weight, outcome or cost differs from the main trial. Compare per-update weight digests, the set of visible tickets and their rewards with the paired main fit. Report the first difference of each kind or no difference. Only differences in equal-step receipts are meaningful here. The two work endpoints can have different update counts.
* Match the main evaluation's exact input batches and sample uniforms. To bound compute, use shards with zero-based index congruent to one modulo four, from 1 through 141. The 36 batches sample the input-length range because questions were sorted by length. Evaluate both endpoints for all 60 fits and re-evaluate the frozen checkpoint at temperature one. Check equality of the frozen answer digests across the two implementations.
* Compare sampled strict exact match on the SQuAD questions in these batches only. Report mean scores for the two implementations, paired differences between implementations for each arm and the three scheduler contrasts at each budget. Use descriptive pointwise 95% paired t intervals over the same 20 training seeds. Make no equivalence claim. Retain the greedy, F1 and other numeric records so others can check the result. Do not tune on this subset.

This checks whether a live implementation leads to a similar empirical conclusion. Both runs share the training seeds, data, model, scoring code and cloud workspace. This design cannot supply an independent replication. The wall time of a multi-process training run includes other jobs on the host. Isolated timings come from the separate CPU comparisons.

## Replay the two implementations

For a lightweight audit of the published rehearsal use `make qa-stream-verify` with [NumPy and SciPy](../requirements-verify.txt). For an actual training run, complete [the source setup](qa-reproduce.md#run-the-model) and try

~~~sh
make qa-stream-quick
~~~

This uses seed 671 on the reserved pilot articles for three updates of each live rule. It also reloads all six resulting adapters and compares the 560 evaluation answers with the rehearsal. You can inspect the short comparison in [the numeric summary](../evidence/qa/stream-check/summary.json). The three policies agree with the masked runs on all visible rewards. The first weight digest differs on step one for Preselect and Audit, and on step two for Race. Audit spends two additional tokens on step two. A match on binary labels cannot ensure identical logits or gradients.

To run the proposed full path in a separate directory and compare it with the supplied full-pool evidence, run

~~~sh
make qa-stream-fit JOBS=4
make qa-stream-score JOBS=4
python -m hedge.qa.stream_report runs/qa/stream --write --with-weights
python -m hedge.qa.stream_report runs/qa/stream --with-weights
~~~

The first analysis accepts `--reference runs/qa` if you also regenerated the full-pool study and pilot there. The last command recomputes the results from the new live trajectories. A different hardware or library configuration can perturb an individual draw. Keep its results separate and report discrepancies.

## What a canceled trace can prove

Each update saves the charged token count for every ticket and a bit per ticket for completion by EOS or horizon. A tie loser can have finished and still be absent from the graded group. The [offline verifier](../hedge/qa/validate.py) substitutes a finish later than the horizon for every unknown duration. This preserves the rank order through the cutoff. It rebuilds the selection, recomputes the coefficients by enumerating compatible plans and confirms every consumed prefix, including zero for unlaunched tickets. A reward of −1 means the grader never received that ticket.

The verifier detects internal inconsistencies. It cannot prove that arbitrary software refrained from generating an unreported suffix. The [decoder tests](../tests/test_qa_policy.py) intercept grading calls and compare gradients with a complete pool, and the [proposed CPU measurements](qa-cancellation.md) test the actual collection loop.
