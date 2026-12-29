# Reading the implementation

Start with one of two execution paths. The first controls which samples the learner can see. The second runs physical workers and can stop generation in flight. Both produce a vector of coefficients for the same policy loss.

| Question | Entry point | Independent check |
|---|---|---|
| How does the editable maze work? | [Offline decoder](../web/model.js), [weight export](../scripts/browser_model.py) | [Cross-language tests](../tests/test_explorer.py), [probability bounds](editor.md) |
| What changes after training? | [Study runner](../hedge/study.py), [online update](../hedge/train.py) | [Archive reader](../hedge/report.py), [action verifier](../hedge/families.py) |
| Can I safely reissue a request? | [C++ scheduler](../native/group.hpp), [process pool](../hedge/runtime.py) | [Event checker](../hedge/trace.py), [model replay](../hedge/retrace.py) |
| Which gradients can a scheduler change? | [Coefficient kernel](../hedge/estimator.py), [prefix tree](../hedge/tree.py) | [Scalar subset sums](../tests/test_estimator.py), [independent path enumeration](../examples/reversal.py) |
| How do you train Qwen3 on a CPU? | [Prefix cache](../hedge/number_cache.py), [scale trainer](../hedge/number_train.py) | [Full-model checks](../tests/test_numbers.py), [test analysis](../hedge/numbers.py) |
| How can I measure this on my model? | [Numeric rollout logs](trl.md), [score products](distortion.md) | [All ordered pools](field.md), [all paths on small models](population.md) |

## Follow one learner update

1. [Load the policy](../hedge/records.py) at a committed version. A group consists of independent action streams for a single prompt. A **slot** names one such stream. A **physical attempt** runs a slot. Several attempts can be in flight for the same slot.
2. In [the full-pool trainer](../hedge/train.py), `proposals` derives fresh prompt draws and candidate action tapes from the seed and update index. [Decoding](../hedge/decode.py) advances a cached causal Transformer and a deterministic [task verifier](../hedge/tasks.py) together. Every arm samples under its own weights. Only the uniforms are shared across arms.
3. [Selection](../hedge/estimator.py) uses a separate stream for tie ranks, the plan and the audit coin. `decide` marks unobserved rewards as missing before computing weights. It charges every token through the modeled point of cancellation. All eight responses were physically generated in this path.
4. In [the live trainer](../hedge/live.py) the scheduler decides which slots to dispatch, copy and cancel on four worker pipes. The coordinator waits for attempted cancellations to drain. It verifies each result before using it. The measured end of a collection can be later than the point when all required results have arrived.
5. For each available answer, sum log probabilities along the generated actions. Hold the [group weights](math.md) fixed, take the weighted sum and divide by **prompts**. The [distributed adapter](distributed.md) must preserve that denominator even if an entire rank gets no tickets.
6. The learner steps AdamW once. A [two-slot journal](../hedge/journal.py) protects recovery in the live worker study. The [fixed-deadline study](wall.md) instead snapshots to memory and includes the cost of doing so in the timer.

## Use the loss in another trainer

The live path needs the identities of the first finishers, even when nobody knows the final lengths of the canceled answers. Here is a complete two-prompt example. Run `python -m doctest docs/architecture.md` in the learner environment to check it.

**Before launch.** Use a stream independent of generation, tie breaking and dispatch. Sample one hidden plan and one continuation coin per prompt. Use fresh randomness across batches. This example seeds a stream once for repeatability.

~~~pycon
>>> import numpy as np
>>> from hedge.estimator import Rule, Selection, required, coefficients
>>> rule = Rule("audit", n=8, k=4, p=0.5, beta=0.5)
>>> rng = np.random.default_rng(1)
>>> ranks = rng.permuted(np.tile(np.arange(rule.n), (2, 1)), axis=1)
>>> planned = ranks < rule.k
>>> coin = rng.random(2) < rule.p
>>> coin.tolist()
[True, False]

~~~

**After four distinct tickets arrive per prompt.** The controller has already checked version and ticket identity. The order below is an illustrative event trace. The scheduler has had no access to the plan or coin. Use `required` to determine exactly which late slots to wait for.

~~~pycon
>>> early = np.zeros_like(planned)
>>> early[0, [3, 2, 0, 1]] = True
>>> early[1, [2, 6, 4, 0]] = True
>>> seen = Selection(early, planned, coin)
>>> keep = required(seen, rule)
>>> np.argwhere(keep & ~early).tolist()
[[0, 4], [0, 6]]

~~~

**After those two return.** Align rewards and differentiable log probabilities in `np.argwhere(keep)` order, first by prompt row, then by logical slot. Sum action log probabilities under the sampling policy, including sampled stops. The log probabilities here are stand-ins for those sums. The policy version stays fixed through this backward pass.

~~~pycon
>>> import torch
>>> rewards = np.full(keep.shape, -1)
>>> rewards[keep] = [0, 0, 0, 0, 1, 1,  1, 0, 1, 0]
>>> weight = coefficients(rewards, seen, rule)[keep]
>>> weight.tolist()
[-0.25, -0.25, -0.25, -0.25, 0.5, 0.5, 0.125, -0.125, 0.125, -0.125]
>>> logp = torch.tensor([-2., -1., -3., -1., -4., -4., -2., -1., -3., -1.], requires_grad=True)
>>> loss = -(logp * logp.new_tensor(weight)).sum() / len(keep)
>>> loss.backward()
>>> torch.testing.assert_close(logp.grad, -logp.new_tensor(weight) / 2)

~~~

The first four rewards on prompt zero were all failures. Its two late successes supply the signal. Prompt one uses half the ordinary fast update. The denominator is two prompts, including any that contribute zero. Dividing by ten responses, whitening again or dropping failures changes the estimator. Keep the `-1` sentinel off every required ticket. If a required answer is lost, recover its original identity before committing the step. For uneven multi-rank batches use the [distributed adapter](distributed.md). The [proof](math.md) applies to the raw on-policy gradient with these binary rewards.

## Inspect a real process failure

![Real worker timeline with a delayed slot, worker death, completed copy and learner barrier](images/transfer-trace.png)

The figure comes from [this compressed trace](../evidence/live/grid-101-replica.json.gz), step seven, first prompt. The coordinator dispatched a copy of slot zero at 18.797 ms. The original worker disconnected at 48.945 ms. The copy returned at 51.566 ms. The deliberately delayed slot six was still running. Saving one sample need not shorten the whole group's latency.

Run the following in the [verification environment](reproduce.md) from the repository root. It checks the trace, changes one attempt's policy version in memory and runs just the event checker again. This demonstrates that the checker examines ownership without relying on a changed file digest.

~~~python
import json
from pathlib import Path
from hedge.trace import verify, check_events
from hedge.wire import unpack

trace = unpack(Path("evidence/live/grid-101-replica.json.gz"))
print(verify(trace)["counts"])
cfg = json.loads(trace["settings"])
group = json.loads(trace["steps"][6])["groups"][0]
reply = next(e for e in group["events"] if e["event"] == "complete")
reply["id"][0] -= 1
try:
    check_events(group, cfg["workers"], cfg["delay_us"])
except ValueError as err:
    assert str(err) == "Stale event"
    print(err)
else:
    raise AssertionError("A stale completion was accepted")
~~~

Run `make trace` with NumPy to inspect the timeline and compare this entire trial against a clean partner. The corresponding command is

~~~sh
python -m hedge.trace evidence/live/grid-101-replica.json.gz --group 7 0 \
    --compare evidence/live/grid-101-uniform.json.gz
~~~

The step number starts at one and the prompt index at zero. The reader validates both traces independently, compares the prompt data, plans, accepted identities, actions, verifier results and learning coefficients, then checks the model and optimizer digest after each step. It exits with an error on the first difference. A digest comparison assumes honest records. The more expensive [model replay](../hedge/retrace.py) independently regenerates the states. The installed entry point is `hedge-trace`. Run [the worker tests](../tests/test_runtime.py) to exercise the live connections. The [native stress test](../native/stress.cpp) varies event order without paying for inference.

## When changing the code

* **Scheduling.** Keep the plan hidden until the first four arrivals. Keep the active-worker limit and replica credit separate. A new event type needs a matching transition in both the [scheduler](../native/group.hpp) and the [Python checker](../hedge/trace.py).
* **Losses.** First work out the target on a tiny population. Check the marginal distribution, the conditional expectation given a full pool and the resulting optimizer step separately. See [the AdamW example](adam.md) for a failure that survives averaging over complete minibatches.
* **Measurements.** Keep generated runs under `runs/`. The normal reproduction targets write newly computed evidence under `runs/rebuilt/`. The shipped `evidence/` is a reference. Use [the analysis commands](reproduce.md) to check it, and [the experiment log](run-log.md) to distinguish prespecified questions from later diagnostics.

## A regression that selected the slowest four

Consider a client that stores token lengths in one byte. An earlier version packed duration and a random rank into a single sort key. For eight candidates it multiplied duration by eight. In NumPy that multiplication happened in the narrow type, before the addition could promote the result. In this example, all four slow tickets land on the far side of the wrap.

~~~pycon
>>> import numpy as np
>>> from hedge.estimator import Rule, choose
>>> x = np.arange(35, 27, -1, dtype=np.uint8)[None, :]
>>> (x * 8).tolist()
[[24, 16, 8, 0, 248, 240, 232, 224]]
>>> tie = np.random.default_rng(810).permuted(np.arange(8)[None, :], axis=1)
>>> x[(x * 8 + tie).argsort(axis=1).argsort(axis=1) < 4].tolist()
[35, 34, 33, 32]
>>> first = choose(x, Rule("race"), np.random.default_rng(810)).early
>>> x[first].tolist()
[31, 30, 29, 28]

~~~

A wider integer would still fail on very large clock ticks. Packing close fractional durations could even reverse distinct times without overflow. The [current comparison](../hedge/estimator.py) uses a lexicographic sort with time as the primary key. The [regression tests](../tests/test_estimator.py) also check that this change preserved the original random streams. The trials used bounded integer lengths in a wide type. We repeated two full [training cells](reproduce.md) and checked all 256 fresh Qwen groups after the change. See the [run log](run-log.md) for the order of events.
