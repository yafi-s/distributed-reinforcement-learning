# When the surviving answers land on different ranks

A scheduler can send two completions of one prompt to different learners. The number of retained answers per learner varies after cancellation. This creates a second way to change the gradient, even if every logical decision was correct.

## What to divide by

Suppose the full batch contains B prompts and W ranks. Let each coefficient already include the within-group normalization. If rank r owns accepted responses in a set R, its local loss for the default gradient average in PyTorch DistributedDataParallel (DDP) is

$$
L_r=-\frac{W}{B}\sum_{(j,i)\in R}w_{ji}\log\pi_\theta(y_{ji}\mid x_j).
$$

After averaging ranks this is the gradient of a mean over prompts. Neither the number of local answers nor the number of winning answers belongs in the denominator. A rank with zero accepted answers still joins backward with a graph-connected zero. For example, run one real placeholder sequence through the model and take the empty slice of its output. This assumes independent examples, no dropout and no batch-dependent state.

## Scope and design of the check

The application uses one CPU host, two PyTorch DDP ranks and a local Gloo process group. Use **all 768 recorded batches** from the four-worker recovery study. Assign each accepted sample to the rank given by the accepting worker's index modulo two. Replay the serial learner and verify its digest after each update. At every recorded step, synchronize DDP to that exact pre-update policy, compute the distributed gradient from rank-local accepted answers, and compare it with the serialized learner gradient before advancing. Never use a different checkpoint to generate another estimate of the same step. This isolates a single backward pass. It does not measure long-horizon agreement under floating-point drift.

Report the L2 norm of each gradient difference across all parameters, the serial norm, and both rank counts. Require absolute error at most 0.00001 times (one plus the serial norm). Rank-local matrix multiplications can differ in floating-point rounding. The original [single-process replay](live.md) checks bitwise training states separately.

As a negative control, let n be the total accepted count and n_r the local count. Multiply every correct local term by n/(W n_r). This has the right scale for a balanced partition but gives equal total weight to both ranks independent of load. Compute this control in one process at the same parameters, using the same individual log probabilities, so any change is attributable to the normalization up to rounding. Skip this control when one rank is empty. Report ratios of pooled sums of squared errors to pooled squared gradient norm and descriptive per-batch error quantiles. Zero-norm gradients are included in pooled sums and omitted from per-batch relative quantiles.

This is an implementation test specified after inspecting some worker traces. The partition comes from a recorded single-host execution. It cannot establish scaling, numerical reproducibility across different devices, or an effect on a converged policy. No distributed outcome substitutes for a primary training contrast.

## Applying it to a learner

The [loss adapter](../hedge/distributed.py) expects the current batch manifest on every rank. Each rank can hold its own sequence log probabilities and local ticket records in any order. The global prompt IDs must be unique within the batch. A repeated prompt draw gets a new ID. The policy version must be the version that generated the actions. The batch ID should name the run and collection uniquely.

~~~python
from hedge.distributed import distributed_loss

# One differentiable sum of action log probabilities per locally accepted ticket.
logp = ddp_model(**local_inputs)
loss = distributed_loss(
    logp,                       # floating tensor [local_count]
    local_tickets,              # integer NumPy rows [version, prompt ID, slot, reward]
    batch_id="trial-221/step-7",
    version=6,
    prompts=prompt_ids,         # ordered global tuple, one ID per group
    selection=selection,        # global hedge.estimator.Selection
    rule=rule,                  # global hedge.estimator.Rule
)
loss.backward()
optimizer.step()
optimizer.zero_grad(set_to_none=True)
~~~

The loss exchanges a 33-byte envelope per rank containing a validity flag and a digest of the shared settings, IDs and selection. An all-reduce sums two integer arrays of shape B × n, one for acceptance counts and one for rewards. For the recorded batches this second payload has 1,024 bytes before collective protocol overhead. The adapter never gathers sequence logits, raw tokens or parameter gradients itself. Standard DDP handles the parameter reduction. Every expected ticket must occur exactly once. A rejected local shard signals its peers before the variable-size exchange.

The implementation assumes cooperative, live ranks, a Gloo metadata group, ordinary DDP averaging over those same ranks, one backward per step and a correctly frozen sampling policy. It cannot detect falsely labeled versions, altered text under a valid ID or inconsistent model weights. Do not let a collective hang indefinitely if a rank fails. A production job needs a timeout and restart protocol. PyTorch communication hooks, gradient accumulation, DDP join semantics, rank-specific clipping and policy reuse each require a new normalization check.

## Reproducing the test

~~~sh
python -m pytest tests/test_distributed.py
python -m hedge.ddp evidence
python -m hedge.ddp evidence --measure --out runs/my-ddp --root runs/main
~~~

The [two-rank test](../tests/test_distributed.py) compares gradients of a small linear model for six estimators with uneven and empty shards. It also injects stale versions, duplicate tickets, missing tickets, nonfinite inputs, invalid IDs and inconsistent plans. The first replay command reads receipts with NumPy. The measurement command uses the six supervised checkpoints, available in the [portable archive](checkpoints.md), and starts two local Gloo processes. The first rank recomputes the serial trajectory and checks each optimizer-state digest. DDP backward uses the accepted worker's rank, with the original action sums and recomputed weights. No inference API or network cluster is required.

## Measured result

The [768 receipts](../evidence/distributed/gradients.json.gz) include 476 uneven partitions. Every DDP gradient passed the predeclared norm tolerance. Of the 765 batches with a nonzero serial gradient, the largest relative error was 3.18 × 10⁻⁷. The [summary](../evidence/distributed/summary.json) reports pooled squared error divided by pooled squared gradient norm of 3.88 × 10⁻¹⁴ for the adapter and 0.0163 for the control.

A particularly useful pair is the clean and replicated execution. These have identical serial updates. Each clean batch gives both ranks exactly 16 answers. Under replication, 123 of 192 batches split unevenly. A local mean can therefore break the guarantee even after the controller has perfectly reproduced the intended logical samples. In all 473 uneven, nonzero-gradient batches across the four policies, the control's median relative error was 9.42% and its 95th percentile was 40.15%. The control here changes the normalization for one gradient at a time. It does not establish the magnitude of any final policy difference.
