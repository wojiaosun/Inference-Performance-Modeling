# Measuring MoE dispatch

[Overview](../README.md) · [Roadmap](../ROADMAP.md) · [Fixture](../examples/two-ranks.json)

## What can a routing trace tell us?

Start with one layer in one step. Each token has a source rank and a list of logical expert IDs. Placement maps each expert to one rank. A separate table maps each rank to a node. The first experiment holds token ownership and routing fixed while varying placement. Replicas, capacity drops and expert tensor parallelism are out of scope until the trace also describes their execution semantics.

The [example checker](../examples/check_example.py) uses a deliberately simple contract. Each source sends the token's activation once to each distinct remote rank that owns at least one selected expert. Multiple selected experts on the same rank share that activation. The reverse combine path is excluded.

For token `t`, define `D(t)` as the set of destination ranks after removing its source. For each rank pair `(i, j)`:

```text
M[i,j] = number of tokens from i for which j is in D(t)
remote copies    = sum of all entries of M
cross-node copies = sum of M[i,j] where node(i) differs from node(j)
```

Rows are senders. Columns are receivers. The diagonal is zero. Count local expert assignments for compute even though they contribute zero remote copies. Report the busiest sender and receiver alongside totals. A single congested link can be hidden by an average.

For an uncompressed fixed-width activation, multiply copies by hidden width and bytes per element to estimate logical activation payload. Metadata, alignment, padding, quantization scales, forwarding and backend-specific deduplication can change wire traffic. A backend that sends one copy per expert would give **four** remote copies in all four example cases. A node-level deduplication rule needs its own model.

## Trace contract proposed for v0.1

| Field | Meaning |
| --- | --- |
| `step_id`, `layer_id` | Group tokens belonging to one dispatch |
| `source_rank` | Owner of the token before dispatch |
| `tokens` | Ordered list of selected expert IDs per token, including co-activation |
| `placement` | Logical expert ID to owner rank |
| `rank_to_node` | Node ID for each rank |

The fixture encodes a single implicit step and layer. It compares two placements with the same per-rank capacity. Reject duplicate expert IDs within a token, unknown experts, invalid ranks and inconsistent top-k. Accept empty ranks. An expert histogram alone cannot reconstruct this matrix.

## Experiments that could disprove the model

1. **Placement.** Compare contiguous, seeded random and co-activation-aware placement with equal expert capacity. Fit on earlier windows and evaluate on later windows. Include a workload shift. A policy that wins only on the trace used to build it has limited practical value.
2. **Latency.** Replay fixed shapes and routing with the real dispatch backend. Record device, topology, backend revision, precision, warm-up, repetitions and per-rank timing. Compare the measured slowest rank with the predictions. Test whether copy counts still rank configurations correctly after changing message size or topology.
3. **Selection.** Compare predicted top-k configurations with an exhaustive measured sweep on a small held-out grid. Report median and tail absolute percentage error for positive latencies, rank correlation and selection regret. Define regret as `best measured latency in shortlist / best measured latency in grid - 1`. Keep failed and infeasible configurations visible.

Changing EP size also changes token ownership and sometimes batching. Declare a remapping policy or collect a new trace. Changing top-k or expert count needs new routing assumptions. Neither experiment can establish model quality from a fixed trace.

## Data boundary

The example is synthetic. For shared traces, document collection rights and provenance, use local numeric identifiers, and omit prompts, generated text, user IDs, hostnames and credentials. Include the dispatch semantics so another reader can reproduce the counts.
