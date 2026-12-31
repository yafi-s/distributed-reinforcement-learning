# Measuring the gradient shift with repeated groups

Lengths and rewards have a [blind spot](field.md). Suppose we can also evaluate the model that produced the samples. A single comparison between the fastest four and the census of one eight-answer pool still mixes two effects. Different subsets give different gradients even if the scheduling rule is unbiased. To separate a change in the **mean** from sampling noise, repeat the collection at the same prompt and policy.

## One vector per group

For each fresh complete pool $b$ let $C_b$ be the ordinary four-subset census and $V_b$ the gradient from the four fastest answers. Write $D_b=V_b-C_b$. These are raw ascent directions with fixed within-pool weights. The expectation of $C_b$ equals that of Preselect. Our target is $\|\delta\|^2$ for $\delta=\mathbb E D_b$.

Using $B\ge2$ independent pools, the obvious plug-in estimate is $\|\bar D\|^2$. Its mean is $\|\delta\|^2+\mathrm{tr}(\mathrm{Cov}(D_b))/B$. Removing the self-products gives an order-two [U-statistic](https://doi.org/10.1214/aoms/1177730196)

$$
\widehat T_B=\frac{\left\|\sum_b D_b\right\|^2-\sum_b\|D_b\|^2}{B(B-1)}.
$$

Each remaining cross-product has expectation $\|\delta\|^2$ by independence. A running vector sum and a scalar suffice. Each $D_b$ needs one weighted backward pass. The same identity with a cross-product estimates $\mathbb E[C_b]^\top\delta$, and with $C_b$ alone it estimates $\|\mathbb E C_b\|^2$. These are unbiased for fixed projections of the parameters too, with the target restricted to that subspace. Taking ratios or choosing a projection on the same data need not preserve this property.

A negative estimate is allowed. Clipping at zero reintroduces bias. Near zero the statistic can be noisy even with many samples. Reusing random streams across the repeated pools, censoring long answers, or changing the policy or prompt between pools can invalidate the identity. Compute a separate statistic per prompt. Averaging gradients across different prompts first would allow their errors to cancel.

## Try it on a saved grid policy

~~~sh
python -m examples.shift
python -m examples.shift --row 2098
~~~

The [example](../examples/shift.py) replays each recorded trajectory through the task verifier and computes its sequence log probability from the saved weights. Each group needs one backward pass. For comparison only, the output shows the exhaustive answer for that prompt. The example uses the original unscaled squared norm. The paper compares policies on a common relative scale.

For the opening grid example the all-path reference is 607.16. At four groups the cross-product estimate is −92.53. With 32 groups it is 596.66. On grid 2098 the reference is 131.00 and the 32-group estimate is 105.11. These selected examples illustrate both the possibility of a negative estimate and the residual sampling error. The comparison across all prompts uses every model in the specified design below.

For your own frozen model, start with new complete groups of eight at the same prompt. Score each trajectory under the sampling policy with the original temperature and masks. Use one differentiable sum of action log probabilities per ticket, excluding padding. Pass scores, binary marks and positive durations in the same order.

~~~python
import numpy as np
import torch
from hedge.cross import RunningProducts, weights

stream = RunningProducts()
rng = np.random.default_rng(93)
parameters = tuple(p for p in model.parameters() if p.requires_grad)
for logp, rewards, durations in complete_groups:
    w, _ = weights(rewards, durations, k=4, rng=rng)
    delta = torch.as_tensor(w[1], dtype=logp.dtype, device=logp.device) @ logp
    grad = torch.autograd.grad(delta, parameters)
    stream.add(torch.cat([g.flatten() for g in grad]).detach().float().cpu().numpy())

plugin, corrected = stream.estimate()
print(plugin.item(), corrected.item())
~~~

Here `rewards` and `durations` are one-dimensional NumPy arrays. The definition of `complete_groups` depends on the sampling stack. Use a fresh graph each time or retain the graph explicitly for a shared forward pass. Keep homogeneous groups, including those with zero weights. Iterator values from a logging callback without an autograd graph cannot be used as `logp`. The library stores the running sum in float64, so allocate eight bytes per scored parameter plus space for the backward pass and temporary buffers. Restricting the parameters to one layer or a prespecified frozen projection reduces the cost and changes the target accordingly. A one-dimensional projection can miss shifts orthogonal to it.

## Validation plan

This is a supplementary diagnostic specified while the training study and exhaustive analysis were running. We had seen validation trajectories, exact results for the two seed-101 supervised policies and the selected negative direction. At the time of the plan we had yet to run the repeated-pool calculation. The aim is to test a scalable estimate against a reference that is only available on small models. The primary training comparisons stay fixed.

* Use all 16 policies and the 64 prompts per policy in the [exhaustive analysis](population.md) without dropping small gradients. At each prompt draw 32 fresh independent groups of eight at temperature one. For the pilot and tests use other prompts or untrained policies. Evaluate nested prefixes of 2, 4, 8, 16 and 32 groups. The [configuration](../configs/distortion.json) specifies an independent stream family. Seed draws from the tuple (root seed, task index, training seed, policy index, validation row, group index, stream). Use stream 0 for action tapes and 1 for ties and plans. Indices start at zero, and the validation row is the absolute row in the split.
* Compute the directional statistics above with every parameter. Also include $P_b-C_b$ for a uniform preselected group $P_b$ of four drawn independently of responses. That difference has **exactly zero** conditional mean over plans. This control has real gradient noise and zero population shift. Save actions, measured outcomes and the two small Gram matrices at each prefix. Use float32 decoding and backward passes with float64 summation and dot products. The analytical reference has its own finite precision, measured [separately](reversals.md).
* Within each policy sum over the 64 prompts. For validation only, divide by $A=\sum_i\|\mathbb E C_{ib}\|^2$ from the exhaustive reference. Compare the plug-in and cross-product estimates of $\sum_i\|\delta_i\|^2/A$ against the exact target. For the control use the same normalization and target zero. Also record the error of the reference projection $1+\sum_i\mathbb E[C_{ib}]^\top\delta_i/A$. This tries to recover the projection in the population table. These normalizations are held fixed, without fitting to the repeated-pool estimates.
* Summarize signed error by the mean over all 16 policies, and typical absolute error by the median of absolute errors. Report individual policy values, including negative estimates. No interval across policies is justified here. They share prompts and some training histories, and the nested prefixes share draws. This single realization can expose severe sampling noise. The unbiasedness statement follows from independence, regardless of the observed errors.

This plan does not use test outcomes. No new optimization steps are taken. The added collection requires $16\times64\times32\times8=262{,}144$ complete samples. An audit like this consumes extra compute, including work the live scheduler might usually cancel.

## Measurement

The [32,768 recorded groups](../evidence/distortion) contain 262,144 answers from 16 fixed policies. At two groups per prompt the plug-in estimate overstated normalized squared shift by 0.604 on average. Excluding self-products gave a mean error of −0.026 but a median absolute error of 0.192. With 32 groups those mean errors were +0.0415 and +0.0007, and the median absolute errors were 0.0306 and 0.0257. Six of 16 zero-control cross estimates were negative even at 32 groups. For projection, the cross estimate had *higher* median absolute error at 32 groups (0.044 versus 0.040). The [breakdown](../evidence/distortion/summary.json) gives all five sample counts and the per-policy estimates.
