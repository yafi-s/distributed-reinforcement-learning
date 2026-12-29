# Does the mean gradient move on passage QA?

**Proposed extension.** The numerical method and gradients were checked on small test models. The full FLAN-T5 measurement below was not run. No results from it enter the paper.

This is a mechanistic follow-up. We specified it after training the main comparison and inspecting training statistics, during evaluation and before inspecting evaluation scores or running this diagnostic. On the Preselect training pools, racing reduced the expected fraction of groups with mixed rewards from 23.53% to 17.55%. The learner also clipped 73% of the Preselect updates and 64% of the Race updates. The [mean identity for Audit](math.md) concerns the raw gradient. How large a change can we measure on either side of clipping?

## Repeated collections at fixed weights

Use [the same two policies as the CPU comparison](qa-decoder.md). The first is the starting model with the initial adapter of seed 701. Its B matrices are zero, so only B receives a gradient. The second is the Preselect fit of that seed after 192 updates. Freeze each policy for this measurement. Do not compare norms across parameterizations or draw conclusions about other training seeds.

* Draw 64 independent batches of eight questions from the fixed pilot pool, uniformly without replacement within each batch. Different batches may overlap. Keep the questions fixed within a batch for 24 independent collections of eight answers per question. Keep every batch, including zero gradients. The two policies use the same questions, uniforms, plans, tie ranks and coins. See [configuration](../configs/qa-shift.json).
* Use the training decoder, sampling temperature, reward and weights. At each collection differentiate all four surrogates on the same graph. Use Preselect, Race, Audit and the average over all 70 four-subsets (Census). Average over the eight questions before measuring the shift. Save dot products over all 163,840 adapter entries. Use float32 for gradients and float64 for products.
* Evaluate the raw gradient and a second vector computed by scaling each whole gradient by $\min(1,1/(\|g\|+10^{-6}))$. This models global clipping to one, using float64 norms from the dot products. It omits roundoff in the optimizer's actual float32 clipping path. No moments, optimizer step or further training enter this test.
* For batch $x$, let $P_i$ be the reference Preselect vector and $D_i$ another rule's vector minus $P_i$ in collection $i$. Apply any clipping **before** differencing. Use the [cross-product method](distortion.md) for the conditional target $\|\mathbb E[D_i\mid x]\|^2$. With $m=24$ collections, compute

$$
T(x)=\frac{\sum_{i\ne j}D_i^\top D_j}{m(m-1)}.
$$

Independence across collections removes the noise contribution from self-products. A negative estimate is possible. Report the ordinary squared sample mean too, to expose the discrepancy. For scale report the analogous cross-products of $P_i$ with $P_j$ and of $D_i$ with $P_j$. A negative cross-term indicates a reduction in the component along the reference mean. It need not imply a sign reversal.

Average within each policy over the 64 batches. Show descriptive pointwise 95% Student intervals across batches and leave-one-batch-out ranges for the squared shift. These measure sampling over new draws from the **same** finite pilot bank and the same weights. Raw Audit and Census have zero population shift in exact arithmetic. They provide noise controls. Their clipped shifts have no such guarantee. Inspect the clipping frequency in every arm. Do not truncate negative estimates, infer equality from an interval covering zero or treat the two policies as independent replications.

This estimate concerns eight-question batches. Opposite shifts can cancel within a batch. The earlier [small model check](distortion.md) used one prompt at a time. Changes in an expected direction at fixed weights cannot explain a full learning curve on their own.

## Reproduce

For a full measurement, [prepare the local model and data](qa-reproduce.md#run-the-model) then use

~~~sh
make qa-shift JOBS=4
python -m hedge.qa.shift --output runs/qa/shift
~~~

A small end-to-end check uses batch zero of both fixed policies. It fits in a single process and needs only the seed-701 adapter already in the repository.

~~~sh
python -m hedge.qa.shift --generate runs/qa-source --output runs/shift-0 --batches 0
~~~

Each batch has its own tape. The question indices come from NumPy's default generator seeded with `[83923, batch, 0]`. Within a batch, use the [training tape construction](../hedge/qa/design.py) with seed `83923 + batch` and a zero-based collection number in place of the step. A receipt pins the source, policy, row numbers, study settings and numeric file. Completed batches can be reused on restart.

A file stores the lower triangle of the 96 × 96 matrix of gradient dot products in collection-major order. Within a collection use Preselect, Race, Audit, then Census. The recorded weights correspond to the positive ascent direction. There is a further common factor of 1/8 for averaging over questions. The [reader](../hedge/qa/shift.py) reconstructs the symmetric matrix, checks positive semidefiniteness to numerical tolerance, independently recomputes the coefficients by enumerating subsets and checks that zero coefficients imply a zero gradient. The [tests](../tests/test_qa_shift.py) also compare the calculation with explicit pairs of vectors.

The offline checks establish consistency of the saved numbers. Verifying that the model actually generated the answers and gradients requires collecting them again. The individual weight gradients and raw source text are omitted. Comparing files exactly is useful on the same CPU and software configuration. Small changes in numerical kernels can produce a different trajectory elsewhere.
