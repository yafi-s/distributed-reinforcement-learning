# Moving a partial answer

Suppose a worker can hand off a live request, or its most recent snapshot survived. A replacement can run the same logical sample from the beginning. It can also resume with the saved attention keys and values. The [decoder](../hedge/handoff.py) implements both options. This is a separate transfer experiment. The fault-injection trainer uses whole-request retries.

## What a safe resume needs

* Bind the packet to the exact policy weights, action mask, head count, version, group and sample slot, prompt, and per-token stream. The receiving process loads its own copy of the checkpoint. It rejects a mismatched request and checks that the local policy has stayed frozen.
* A token at position j is chosen **after** computing the logits at position j−1. After h generated tokens, store the prompt's keys and values and the first h−1 generated positions. Send the last sampled token as part of the prefix. Feed it once at the destination. Replaying the verifier on the saved actions reconstructs the state of the environment.
* The fixed header identifies format, logical request and prefix length. There is one byte per action, followed by float32 keys and values in layer order, and a checksum. For d model width, L layers, q prompt tokens and h actions, the packet has 69 + h + 8Ld(q + h − 1) bytes. This excludes the common RPC envelope. A checksum detects transfer damage. Both endpoints have to be trusted.

## Paired experiment

The [configuration](../configs/handoff.json) uses validation rows 3,072 through 3,455 on each supervised model of seed 101. Randomly assign exactly 128 prompts per task to each pause after one, two or three sampled actions. Record terminal episodes even when they finish too early for a pause. On every unfinished stream, send the following two jobs in random order through a process pool with one warm receiver.

1. Start over, using the same model, prompt and random tape.
2. Resume using the transferred KV packet and finish that same tape.

Demand identical full actions and a matching prefix. Check the terminal action independently. Time each round trip with a monotonic clock on the sender, including submission, serialization, transfer to the child, validation, inference and return. Add the measured packet construction time to the resume round trip. The work generating the original prefix precedes both options. Count it once and exclude it from the remaining-time comparison. Twelve warm-up requests per task are outside the analysis.

Report per-stratum payload bytes, paired median time differences, and how often the resume finishes first. Timing depends on the particular multiprocessing transport, hardware, load and sequence lengths. A dead worker without a surviving snapshot must restart. Real deployments also have to price proactive snapshot creation, storage, contention and transfers between machines. These short local trajectories cannot determine the tradeoff for large language models.

Run the [measurement and independent checker](../hedge/transfer.py) with the following commands.

~~~sh
python -m hedge.transfer runs/my-transfer --measure --root runs/main
python -m hedge.transfer evidence/handoff
~~~

## Measured local transfers

Of 768 scheduled pauses, 274 tickets had already terminated. On the remaining **494 pairs**, both paths returned the identical action sequence. Resuming was faster on 475. The transferred prefixes saved 866 action draws across those pairs. The partial state was supplied at the pause. The benchmark does not pay to have such a packet ready before an unannounced worker loss.

| Task | Pause after | Eligible pairs | Bytes | Restart (ms) | Resume (ms) | Paired change (ms) | Resume faster |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arithmetic | 1 | 128 | 27,718 | 4.86 | 4.03 | −0.89 | 125 |
| | 2 | 128 | 32,327 | 5.27 | 3.29 | −1.84 | 125 |
| | 3 | 87 | 36,936 | 5.62 | 2.60 | −2.83 | 85 |
| Grid | 1 | 99 | 73,798 | 4.33 | 3.24 | −1.07 | 90 |
| | 2 | 34 | 78,407 | 5.06 | 3.32 | −2.04 | 32 |
| | 3 | 18 | 83,016 | 6.13 | 3.34 | −2.65 | 18 |

Times are medians and include encoding for the resume arm. Paired change takes the median after subtracting the two times on each prompt. Restart and resume share their action tape. The task composition changes across pause lengths. In particular, most grid attempts have already finished by the third action. The [full measurements](../evidence/handoff/summary.json) include packet construction times and saved actions.
