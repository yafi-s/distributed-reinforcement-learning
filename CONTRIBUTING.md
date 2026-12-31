# Replicating or extending Hedged Rollouts

Independent replications are useful even when they match. Start with one claim you can check, read the [reproduction guide](docs/reproduce.md) for setup, and report the revision, command and outcome. A different machine or numeric backend is especially informative.

## Choose a check

| Claim | Command from the repository root | Expected observation |
|---|---|---|
| The recorded backup preserved the learner | `make trace` | One disconnect and all 32 learner states matching a clean run |
| The earliest four can erase a useful signal | `make case` | 4,243 terminal paths. At the displayed precision, a first AdamW step leaves Race at 44.99% and takes Preselect to 59.76% on this maze |
| The finite example can reverse the expected update | `make demo` | The three-action example gives opposite signs, and the four-action example checks every one of 65,536 pools |
| One learned policy can be recreated from scratch | `make reproduce RUN=runs/independent` | 1,800 supervised steps, 400 Audit steps and a receipt in `runs/independent/reproduction.json` |
| Published numerical records support the tables | `make verify` | File digests followed by independent reductions and consistency checks |

For the [QA extension](docs/qa-reproduce.md), `make qa-case` replays a group using numeric evidence. `make qa-quick` and `make qa-stream-quick` retrain the short software checks after the pinned downloads. To repeat the full Preselect fit for one seed use `make qa-reproduce QA_REFIT=runs/my-refit` with a new folder. Report any first mismatch in training actions, coefficients or model digests, even if the final scores agree.

In the table above, the first and third checks require only NumPy. The verifier also uses SciPy. The second and fourth use the full learner. Use a fresh run directory for a new experiment. A cached run can be a useful integrity check but is easy to mistake for retraining.

## Reporting a mismatch

* Identify the first unexpected event, metric or recorded checkpoint. The [history comparator](hedge/reproduce.py) checks the update stream before the validation curve and checkpoint bytes. Supervised training has checkpoints at intervals, so the earliest observed difference can be later than its cause. Wall-clock fields are excluded.
* Report the OS and CPU architecture, Python and library versions, thread settings, command and revision. A small failing assertion, seed or synthetic trace is usually enough. Omit paths, credentials, identifying host details, private prompts and response text. The [replication form](.github/ISSUE_TEMPLATE/replication.yml) suggests a compact format.
* Indicate whether you checked a record, reran collection, or trained from scratch. For a latency comparison include the worker count and the delay model. Timing distributions can legitimately differ on a different host.

## Extending a result

Read the [architecture tour](docs/architecture.md) to locate the production implementation and its independent check. For example, a new selection rule needs an explicit target and a check over small populations. A new scheduler event benefits from a trace that the previous checker would have rejected. The exact conditions behind a result belong beside its measurement.

Use `make lint test` for Python and `make sanitize` for native changes. The [smoke configuration](configs/smoke.json) exercises both tasks and all primary methods. It has too little data to support a learning comparison. For an experimental change, keep the original reference under `evidence/` intact, write into a new run directory, and record what outcomes were already known before choosing the new design. See the [experiment log](docs/run-log.md) for the original sequence.
