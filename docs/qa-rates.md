# Does the learning rate change the comparison?

**Proposed extension.** We saved question rosters and verified the two-rate learner on a separate three-step rehearsal. We did not run the 80-fit sweep. No result or model in the release comes from this plan.

The [pilot](qa-pilot.md) tried three rates on Preselect alone. Applying its winner to every scheduler keeps the optimization recipe fixed but could favor Preselect. This follow-up compares two common learning rates in new trials with real cancellation. We specified it during the main evaluation, after inspecting training statistics and [the sentence-order test](qa-order.md), before inspecting the main evaluation scores and before training any new policy here. It has its own comparison family. It cannot change the primary analysis.

## Design

* Use 20 new training seeds, 721 through 740. Use [the chosen pilot rate](../configs/qa-rate-chosen.json) 0.003 and [its runner-up](../configs/qa-rate-lower.json) 0.001. Train Preselect and Race at each rate on every seed. Use the live implementation, initial model, adapter initialization law and optimization recipe from [the cancellation study](qa-stream.md). Share all tapes within seed across rates and arms. Check the entire training question roster, starting parameter digest and the first update’s sampled actions within each arm across rates.
* Retain the complete 192-step model and the last complete update at or below 23,700 actual sampled tokens. No exception for a poorly performing seed. There are 80 fits and 160 trained endpoints. The cap can select different steps at different rates. The budget is fixed in advance.
* Use the same length-sorted batches as the main evaluation. To sample the length range and avoid the live check’s subset, use whole batches at zero-based indices congruent to two modulo four. The 36 batches cover 2,576 questions. Compare only the 2,483 SQuAD questions, which span all 48 articles. Run the frozen model at temperature one again in each study and require its tokens and outcomes to match the original batch digests and numeric records. Each model has four unscreened samples and a separate greedy response per question.
* At each budget, calculate three contrasts within each seed. First take Race minus Preselect at 0.003, then Race minus Preselect at 0.001. Finally subtract the second gap from the first to test rate sensitivity directly. For each contrast average within a seed over the fixed questions and four samples using sampled strict exact match. Use the same two-sided paired Student intervals with the Bonferroni correction for these **six** comparisons, separately from the main study. Publish all seed-level differences in percentage points. An interval covering zero is insufficient to demonstrate invariance.
* Keep the original 20-seed full-pool comparison on these exact questions as descriptive context. It changes the training tapes and implementation at once. Never pool the two sets of seeds into the primary analysis. The new training tapes can overlap the old ones in training questions. They also share the underlying model, environment, software and evaluation data. They provide a check with independent training seeds, without independent validation by another lab.

This design tests sensitivity to a plausible lower rate. It cannot identify the best rate for either scheduler. We do not retune on evaluation, choose the more favorable rate for each rule or use this panel to adjust any other experiment.

## Reproduction

After [preparing the sources](qa-reproduce.md#run-the-model), run the following from the repository root.

~~~sh
make qa-rates JOBS=4
python -m hedge.qa.rates runs/qa/rates --with-weights
~~~

For the training phase alone, run `make qa-rate-fit JOBS=4`. One worker owns all four trajectories for a seed. They share only frozen parameters, the source encoding and projected cross-attention keys and values. Each trajectory decodes separately and has its own low-rank parameters and optimizer. A rerun verifies finished trajectories before recomputing missing ones. The optional [paired training path](../hedge/qa/train.py) rejects two configurations that differ in anything besides the learning rate. To test without this optimization, use the following commands from the same checkout after completing the paired fits.

~~~sh
for rate in chosen lower
do
    python -m hedge.qa.train runs/qa-source runs/solo/$rate \
        --config configs/qa-rate-$rate.json --seeds 721
    python -m hedge.qa.compare runs/solo/$rate --fit-only \
        --config configs/qa-rate-$rate.json --seeds 721 \
        --reference runs/qa/rates/$rate
done
~~~

The Make target checks the question rosters and uses the public main evaluation to check the frozen answers. To use a regenerated main study, pass `--reference runs/qa` to the analysis instead. The [reader](../hedge/qa/rates.py) also checks exact first-update agreement across rates up to the optimizer step and independently reconstructs the interval table. The new table in `runs/qa/rates/scores.csv` gives the integer counts, actual token charges and steps behind each result.
