# Run a trained model inside the offline report

Open [the explorer](index.html) locally. Choose **Edit this maze and run the model**. Pick **Walls**, **Start** or **Goal** and select a cell. A second click removes a wall. Moving one marker onto the other swaps them. Keyboard users can tab to each cell and use Space. All inference runs on your device. No data leaves the page.

### A quick experiment

1. Start at validation row 2050. The eight tickets reproduce the recorded routes. Tickets 2, 3, 5 and 7 try to go east and collide immediately. Compare Race and Preselect without changing the draw.
2. Toggle the wall immediately east of S. The prompt changes. Even the probability of the first move can change. The same random numbers drive all eight new routes.
3. Put the wall back. Change **Random draw** to vary the action streams, tie order, group plan and continuation coin. The search ranges below the ticket list stay fixed because they describe the policy on that maze. Use **Evaluate more routes** to narrow the ranges.
4. Try removing every wall or isolating the goal. The network will still make predictions. The supervised data used three to six walls and reachable start–goal pairs with a shortest path from two through ten steps. The editor flags departures from those conditions.

Your maze and samples do not enter any archived result. The editor never changes the weights.

## What runs in the browser?

[The exporter](../scripts/browser_model.py) verifies the included [grid policy](../examples/grid-101.npz) against the frozen measurement and embeds all 1,006,272 parameters in the HTML as little-endian float32 values. [The JavaScript decoder](../web/model.js) computes four causal attention layers, four heads per layer, learned positional embeddings, layer normalization, GELU, residual connections and the final action softmax. It reuses the attention cache of each shared prefix. The model sees only the initial board and the sequence of moves.

The 64 sets of random draws come from the original NumPy generator for the seed-101 validation examples. Each set includes eight streams of ten uniforms and separate randomness for the schedule. Draw 3 gives the tapes for row 2050. Arithmetic examples remain fixed. Inference uses JavaScript double-precision arithmetic on the original float32 weights. Close probability boundaries can yield a different action under another kernel.

## Bounding failures before every path is evaluated

Write each terminal route's contribution to a table indexed by completion time and binary reward. Keep a separate set of unresolved, mutually exclusive prefixes. At each step, expand the prefix with highest probability, distributing its mass among four children with the model's conditional probabilities. Selection by mass is a search heuristic. The following bounds hold for any expansion order.

Consider an unfinished prefix of length $d$ and mass $p$. The shortest possible continuation finishes at step $d+1$. Create two versions of the completion table.

* In the pessimistic version, put all $p$ on a failure at $d+1$.
* In the optimistic version, put all $p$ on a success at $d+1$.

Couple the true and two modified draws by using the same prefixes and tie ranks. Moving a failure earlier can only preserve or decrease the number of retained successes. Replacing a success with an earlier failure also cannot increase that count. The same argument with success and failure exchanged applies to the optimistic table. Apply this to one unfinished ticket at a time. If $S$ counts successes among the first four, this gives $S_\mathrm{pess}\le S\le S_\mathrm{opt}$ under the coupling. In particular,

$$
\Pr(S_\mathrm{opt}=0) \le \Pr(S=0) \le \Pr(S_\mathrm{pess}=0).
$$

[The cutoff calculation](../web/metrics.js) integrates each extreme table over all draws and ties. For preselection the corresponding probability is $(1-q)^4$ where $q$ is the probability of success on one draw. Expanding a prefix cannot widen these bounds in exact arithmetic. They bound unexamined paths, with no statistical confidence level. They do not account for numerical roundoff. The page rounds endpoints outward to 0.01 percentage points and stops after 1,024 expansions or when less than one millionth of the probability remains.

## Verification

With the learner environment and Node 18 or later, run `python -m pytest tests/test_explorer.py`. The cross-language tests reproduce all 512 archived grid answers, including cutoff assignment and selected plans. Four extra grids include unreachable and adjacent goals. The tests compare four next-action probabilities after a sampled prefix on all 68 boards with double-precision PyTorch. On the 64 recorded boards they also compare the partial bounds to complete Python trajectory sums for every cumulative success threshold, allowing for numerical precision. A two-cell loop exhausts the 31 terminal paths exactly. See [the full study](population.md) for how we compute complete distributions and gradient directions on the original prompts.
