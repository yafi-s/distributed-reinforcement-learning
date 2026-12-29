# Following a sample through the live trainer

There are two uses of redundant compute here. **A race** starts independent random samples and learns from the first k to return. **A replica** runs the same intended sample twice and takes the first copy to finish. Only a replica preserves that sample by construction. The audited race recovers a conditional mean under assumptions spelled out in [the analysis plan](protocol.md).

## One actor, one writer per group

The local training process owns the policy, optimizer, journal and a [C++20 state machine](../native/group.hpp). Each child process has one dedicated duplex pipe and reads the same CPU tensors. The number of active requests is bounded by the worker count. The implementation handles one prompt at a time so that resource accounting is unambiguous.

1. Pick the planned logical slots, a random dispatch order, a continuation coin and per-slot streams of token uniforms. Draws depend on seed, policy version and prompt index. A retry uses the same tape and prompt. It does not get another chance to draw a correct answer.
2. Dispatch originals in order. In replica mode, a free worker can copy the oldest outstanding eligible sample after the delay. A spare credit is spent at launch. At most one copy of each original can be launched speculatively. A failed physical attempt can be retried within the three-attempt limit.
3. Bind each attempt to (version, prompt index, slot, attempt index, worker). A stale or tombstoned attempt cannot complete a new request. Two completed copies that disagree cause the group to fail. If an attempt disappears, explicitly retire the worker before reusing its index. A lost process can be replaced. A worker computation error aborts the group.
4. For a race, the first k distinct results received by the controller define the fast set. The audit mode dispatches in the same order up to that point, independent of the plan. Only selected late slots continue if the coin succeeds. With a limited worker pool, some candidates may never start. This differs from the ideal simultaneous-launch model. Queueing and the OS influence order.
5. A cancellation request is advisory. The worker checks before each token, acknowledges with the length of the generated prefix, or returns a completed answer. The parent drains all attempts before the next group. Reported token counts include prefixes and late completions. Work lost with a dead process is unknowable from the surviving messages.
6. Verify accepted answers, compute coefficients in slot order, recompute their log probabilities and call backward once per prompt batch. Publish a new in-memory version only after the optimizer has stepped. No worker decodes against a moving policy. Publication to idle workers is distinct from a durable commit.

## Commit and replay

On a local POSIX filesystem a nonblocking file lock excludes a second writer. Durability is per learner step. Write and fsync a portable model-plus-optimizer snapshot in the alternate slot. Publish the step trace including the state digest and previous trace digest. Only then atomically replace the head. Each rename is followed by a directory fsync. On restart, load the slot the head names, check the settings and trace chain, and ignore any later files. Corruption stops recovery. This tests a local commit protocol. There is no coordinator failover or distributed consensus.

In a time-dependent race, a fresh run can have a different completion order even with the same action tapes. Two checks answer different questions.

* [The trace reader](../hedge/trace.py) replays physical message ownership in a separate Python implementation. It checks accepted identities, grammar, rewards and coefficients using a scalar verifier and explicit subset enumeration. It needs NumPy only.
* [The model replayer](../hedge/retrace.py) loads the original warm checkpoint. It regenerates every accepted action on its own random tape, follows the logged selection, and checks each model-plus-optimizer digest, final weights and validation scores. Bitwise identity is tested within the original software and CPU environment. Different kernels can legitimately change sampling near a CDF boundary.

Digest checks detect inconsistent files. They do not authenticate the experiment or prove that logs were honestly collected.

## Worker experiment

The design is recorded in [configs/live.json](../configs/live.json). Use the first three supervised seeds of each task. For each, train four separate policies for 32 steps of eight prompts on four worker processes. Compare preselection, same-ticket replication, an independent race and the audited race. Use the main study's learning rates. Worker timing during these runs shares resources with other work. The separate latency experiment uses an idle machine apart from the job and system services.

The uniform run is clean. In the replica run, add a 160 ms delay to the first attempt of the first planned slot of prompt zero at every update. At step seven, kill the worker serving a different planned slot in prompt zero. At step 13, raise an exception after publishing the optimizer snapshot and trace, before replacing the head. Save the orphan record, reload the committed step 12 and run the update again. Compare **all** states in each uniform/replica pair, including optimizer moments and the interrupted recomputation. This artificial fault targets correctness under stress. The delays depend on the plan in this pair, so the pair is excluded from any estimate of normal latency or race bias. The independent and audited races receive no injected faults.

To train on the resulting local checkpoints and check every captured action and update, run

```sh
python -m hedge.live_study runs/my-live-records --produce --retrace --root runs/main --raw runs/my-workers
python -m hedge.live_study evidence/live
```

The first command is the long experiment. The second verifies the published records without starting workers. For a single trace, use `python -m hedge.trace PATH.json.gz`. To repeat its updates from the corresponding checkpoint, use `python -m hedge.retrace PATH.json.gz WARM.npz --data runs/main/data`. All commands read local files.

## When must a group abort?

A controller can have used the last retry and still have a live copy that could succeed. Counting launches as failures in that situation can prematurely end a batch. Under the [native randomized test](../native/stress.cpp), every successful copy returns its slot ID. This excludes conflicting results. A slot is exhausted only after three attempts actually fail. In a race there must be at least k nonexhausted slots. Under Preselect, Replica and a continuing Audit every planned slot must also be nonexhausted.

The test maintains its own counts from launches and delivered events. At each step it compares the expected early order, accepted slot, cancellation set, viability, completion and drain status to the C++ state machine. It acknowledges every outstanding cancellation after abort and sends late duplicates. The stress workload can use a group of one for testing the scheduler alone.

Run `make sanitize` to compile with AddressSanitizer and UndefinedBehaviorSanitizer. On this host, 49,217 of 50,000 schedules completed, 783 exhausted the allowed attempts, and 594 outstanding attempts were retired during abort. Both terminal paths drained fully. These counts depend on the C++ standard library's shuffle implementation. The injected failure rate is arbitrary. Tests of conflicting payloads are in [the Python suite](../tests/test_group.py).
