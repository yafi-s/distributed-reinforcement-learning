# What a frozen policy can tell us

These complementary studies hold the model fixed. The [training experiment](protocol.md) asks a different question about what happens as the model learns.

The [four-action example](field.md) proves a limit on what a replay can establish. At one parameter value even identical length and reward logs can correspond to opposite gradient directions. Replaying the logs answers questions about selection and cost. Measuring scores supplies additional information about training.

## A public answer bank

The [RLHF Book release](https://huggingface.co/datasets/RLHF-Book/gsm8k-qwen3-0.6B-rollouts/tree/00ae8aad1285028de1cad8ff7df4789923c3eafd) contains 100 scored Qwen3-0.6B responses per GSM8K prompt. Two training shards informed the original pilot. The expanded analysis uses all 7,473 train and all 1,319 test prompts separately. The 18 source shards and the [tokenizer](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) are pinned by revision and SHA-256. We keep numeric measurements only.

* Re-tokenize decoded responses without adding special tokens. Use the publisher's correctness labels. Count an empty response as one step to terminate. There are 33 train and 2 test empty responses, all labeled incorrect. Re-tokenization is a proxy for original generation time. We have no serving timestamps.
* For each prompt, draw 16 distinct response IDs uniformly without replacement and keep the eight shortest. The reference uses a uniform eight-subset. Break ties randomly. A mixed group has both a correct and an incorrect answer. Each prompt gets equal weight.
* Integrate over every draw and tie exactly up to floating-point rounding. For a length block with B earlier, T tied and L later answers, the event of selecting u earlier and v tied has mass C(B,u) C(T,v) C(L,n−u−v) / C(N,n). It defines the cutoff when u < k ≤ u+v. Winners in each of the first two blocks are then independent uniform subsets of sizes u and k−u. The probability of a mixed group is one minus the probabilities of all successes and all failures. Work adds the expected total length of earlier answers and (n−u) times the cutoff.
* Report two-sided pointwise 95% percentile intervals from 4,000 paired bootstrap resamples of prompt clusters per split (seed 43). These intervals describe variation across prompts under an independence assumption. They do not include variation across models, dataset releases or timing mechanisms. Shuffling durations independently within a prompt gives exactly the uniform distribution over retained IDs, by exchangeability.

Run the measurement on the included reduced data with NumPy only.

```sh
python -m hedge.audit evidence/replay/test.npz --launch 16 --keep 8 --format text
python -m hedge.audit evidence/replay/train.npz --launch 16 --keep 8
```

To score your own uncensored samples, use a JSONL file with a row per group. Use nonempty strings or integer prompt IDs. A numeric ID and the same digits in a string are distinct. Repeated prompt IDs move together during resampling. Lengths must be positive integers and rewards binary. An already censored log cannot tell you what the missing rewards were.

```json
{"prompt_id":"example","lengths":[1,2,3,4,4,5,7,9],"rewards":[0,0,1,0,1,1,0,1]}
```

Run `python -m hedge.audit groups.jsonl --launch 8 --keep 4 --format text` to print a readable comparison. Omit `--format text` for JSON. The installed package also provides `hedge-audit`. Each row needs at least as many candidates as the requested launch width. A single prompt can demonstrate selection, but resampling one ID cannot estimate uncertainty across prompts.

## Fresh Qwen3 generation

The goal is to measure gradients for a real language model in a tractable parameter subspace. This study uses new random draws and its own stopping and verification rules. Its accuracy cannot be compared directly with the public answer bank.

A development batch used four training problems, eight candidates each and a 192-token cap. A bfloat16 pilot yielded 7/32 correct with the format-aware verifier and 18/32 with a permissive parser. A second pilot on the same four problems checks the float32 runtime and final-layer gradient path. Neither pilot enters the reported test bank.

For the single test bank, take the first 256 rows of a seeded NumPy permutation of the original 1,319 GSM8K test problems (seed 74115, preserved file order). Use four prompts per batch, eight independent draws per prompt, 256 tokens maximum, temperature 0.8, full softmax and no thinking block. Stop at the first end-of-turn or end-of-text token. Count that token in the score and length. Score the available text at the cap as well, marking censored endings. The only instruction appended to each problem is `Show your work briefly. Finish with a line containing #### followed by just the numeric answer.`

Use a final line with the requested marker for the main comparison. Accept an optional dollar sign, thousands separators, sign and decimal, comparing exactly to the reference parsed as a decimal. The secondary check compares the last numeric span anywhere in the response. This can accidentally reward the denominator of a fraction or a number copied from the question. We make no independent assertion that the reasoning is valid. The same prompt corpus also appears in the public answer bank.

For Qwen, use the 1,024 actual parameters of the last RMSNorm scale. Let z be the normalized hidden state before multiplying by that scale, W the output matrix, π the full softmax after temperature division and y the sampled token. The per-token score is z ⊙ Wᵀ(e_y−π)/temperature. Sum across generated actions, since the final scale lies after the last KV update. Keep the Gram matrix for the auxiliary score e_y−π as well. This is a hypothetical vocabulary offset after temperature division. Sampling uses float32 model arithmetic, float64 softmax and inverse CDF, with sequence scores accumulated in float64. The optional integration test compares the cached batched sampler against ordinary backpropagation on unpadded prefixes in a random, small Qwen3 with no downloads.

## Exact conditional error

Use 64 validation prompts (rows 2,048 through 2,111) in each task at each of 20 independently trained supervised checkpoints. For these models, differentiate the sequence log likelihood with respect to **every** parameter. Collect eight fresh responses for each prompt and checkpoint. Use the same four-of-eight rule and coefficients in the frozen Qwen and task measurements.

For each bank of eight, hold scores, rewards, lengths and the realized tie break fixed. Enumerate all 70 planned four-subsets and both coin outcomes with their probabilities. The reference is the average of the ordinary four-subset updates. A score matrix S with one row per sequence is reduced to the 8 × 8 matrix K = S Sᵀ. Every squared discrepancy equals dᵀ K d for the corresponding difference d in score coefficients. We also save inner products of the two across-prompt mean directions (census and race) for each checkpoint.

Report ratios of pooled sums of squared errors. Include constant-reward pools with their zero contributions. The main variance comparison is the integrated estimator versus the single planned-group correction at identical continuation cost. Use the uniform subset as a separate variance reference. Conditional race error can be positive even if a timing mechanism induces zero *marginal* bias. The exact three-action example establishes that a sign change in expectation is possible.

These measurements are descriptive. The confirmatory family of six contrasts remains as specified in the [locked protocol](protocol.md).

## Descriptive checks for gradient direction and efficiency

The following statistics were specified during the training run. They are exploratory. They use the same banks as the conditional error analysis.

**Direction.** For each bank, compare the inner product of the fast update and the census update with the squared norm of the census update. Sum the numerator and denominator separately over prompts and checkpoints before dividing. A value of one is the conditional expectation under independent assignment of the first four slots. A value below one means a smaller projection onto the reference, even when the error also has a large perpendicular component. Compare the realized value to the middle 95% of 9,999 draws of independent uniform four-subsets within the same pools. This randomization reference is conditional on the scores and rewards and requires an exchangeable timing null. It is separate from the seed intervals in the main study. Also report the cosine between across-prompt mean directions for each checkpoint. We cannot infer the angle between population gradients from a single batch cosine.

**Cost.** For each observed vector of eight lengths, the reference barrier is the mean over planned sets of the longest planned completion. The race barrier is the fourth order statistic. Expected audit barrier interpolates linearly in the audit probability. Racing costs the sum of lengths truncated at the fourth finish. On average auditing adds p × (4/8) of the remaining suffix tokens. Preselection costs 4/8 of total generated tokens. These costs refer to a simultaneous launch at equal speeds, independent of our CPU timing measurements.

**Calibration exercise.** Fit a scalar control coefficient and a constant continuation rate on seeds 101–110. Score the fixed rule on seeds 111–120. For Qwen, split the random order after 128 test prompts. This is a post hoc division for a design exercise, distinct from the fixed 0.5 settings used throughout training. Let V be the conditional variance of the uniform subset estimate, D the corresponding variance after averaging over early members, C(b) the squared distance from b times the fast update to the census. These quantities are summed across calibration examples. Minimize C by least squares, then set p to (D+C)/(V+C), with a 5% floor. This is the smallest continuation probability matching uniform conditional error for those calibration banks up to the floor. Report the held-out cost and error ratios, including any misses. No guarantees transfer from one bank to another.

## What happened in the synthetic score banks

We measured all parameters in 2,560 complete eight-answer pools. At the training setting of a half-probability continuation and half-weight control, averaging over the possible planned early members lowered mean squared error versus the single-plan correction. Both methods observe the same tickets on every draw. A direct comparison with preselecting four samples shows the cost of the extra randomness.

| Frozen policy bank | Arithmetic | Grid |
|---|---:|---:|
| Mixed pools of eight, out of 1,280 | 804 | 905 |
| Race projection on the census | 0.946 | 0.533 |
| Central 95% from randomly assigned early IDs | [0.922, 1.077] | [0.920, 1.079] |
| Reduction in squared error from Paired to Audit | 31.8% | 17.7% |
| Paired 95% bootstrap interval for reduction | [28.9%, 34.6%] | [15.0%, 20.8%] |
| Audit squared error / Preselect | 1.79 | 2.71 |
| Audit token work / Preselect | 1.89 | 1.84 |
| Audit barrier / Preselect | 0.912 | 0.881 |

The intervals for reduction resample training seeds. The random-order range instead holds all pools fixed and reassigns the early tickets. Arithmetic falls within that range for the projection, which does not establish that its gradients agree. A large vector error can be nearly perpendicular to the reference. The [population analysis](population.md) averages over the response distribution to address that question.

Fitting the two scalar controls on seeds 101–110 brought held-out error closer to Preselect. It still exceeded the reference on both banks, by 4.9% on arithmetic and 1.3% on grid. The fitted continuation rates were 73.1% and 86.8%. On the later ten seeds, expected token work was still 1.90 and 1.88 times the baseline. See the [numerical summary](../evidence/frozen/summary.json) for unrounded estimates and intervals.

## Sensitivity checks and verification

The exploratory [public sweep](../evidence/replay/sweep.json) holds the retained group at eight and varies the number launched from eight to 32 on the test split. It uses the same paired resamples. We also report fresh Qwen results with every capped answer assigned zero, and on the subset of pools with no capped answers. The latter conditions on realized stopping times, so it changes the prompt and response distribution. These checks were added during generation after the first stock batch had completed. The strict all-prompt result remains the reference.

The [bounded CPU sampler](../hedge/qwen_cpu.py) appends one KV position per decode step. For a padded single query it reads each shared KV head twice via two attention calls, avoiding expansion of the key and value tensors. The full prefix is still visible. The first token follows the ordinary prefill path. Neither the weights nor the arithmetic precision change. Batch files contain only prompt indices, masks, scalar outcomes, lengths, inner products and two accumulated score directions. The [reader](../hedge/language.py) checks all raw batches against the combined bank and recomputes the mean-direction Gram matrix. The numerical results are conditional on this model implementation and sampled bank.

## What changed with the verifier?

The [fresh frozen bank](../evidence/qwen/summary.json) covers 256 GSM8K test questions, 2,048 answers and 298,395 generated tokens. Exactly 202 answers reached the token cap without an end token, affecting 73 questions. Of these answers, zero passed the strict final-line check and 22 passed the last-number check. The full strict analysis is invariant to treating all capped answers as failures. Restricting to the 183 pools where every answer ended reduces the projection from 1.001 to 0.864 and changes which prompts and draws are represented.

The fastest four have higher retained accuracy under the requested format and lower retained accuracy under the last-number check. We saw this first on the recorded tie draws. We then integrated all ties at the cutoff. For each prompt, include every strictly faster answer. Each answer tied at the fourth time gets probability equal to the remaining slots divided by the tied count. Equalize the contribution of every question. The projection and gradient tables keep their original random tie breaks.

| Rule | All eight | Fastest four, recorded ties | Fastest four, ties integrated | Integrated change (pp) |
|---|---:|---:|---:|---:|
| Required final line | 18.02% | 20.02% | 19.97% | +1.95 [+0.54, +3.47] |
| Last numeric span | 44.48% | 41.70% | 41.94% | −2.55 [−4.25, −0.86] |

There were 30 cutoff ties with more eligible answers than free slots. The change in the first row minus that in the second was **+4.50 points** [+2.79, +6.22]. These are paired pointwise percentile intervals from 4,000 common resamples of the 256 prompts with seed 49,154. For each prompt both verifiers scored the same completions. This [post hoc sensitivity check](../evidence/qwen/sensitivity.json) measures a change in credited outcomes. It cannot establish that the reasoning is valid or that filtering would improve training.

Under strict scoring, the projection of the fast update on the full mean fell inside the random-head reference range [0.861, 1.142]. Last-number scoring gave 0.752, below its reference range [0.866, 1.134]. Even a projection of one leaves the orthogonal component unconstrained. In the strict comparison, the cosine of the two average updates was 0.946. These quantities use the final RMSNorm scale, a small part of the model.

Averaging over the compatible early members reduced Audit's squared error by 37.6% [33.5, 41.6] relative to the single-plan correction on the strict bank. At half continuation, Audit still had 1.51 times the squared error of Preselect, with a 10.8% shorter modeled barrier and 85.2% more token work. Fitting the simple control and rate on the first 128 prompts gave 1.12 times Preselect's squared error on the remaining 128. The calibration target of one did not hold on these new prompts.
