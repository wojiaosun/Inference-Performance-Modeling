# Inference-Performance-Modeling

[简体中文](README.zh-CN.md) · [Roadmap](ROADMAP.md) · [Measurement notes](docs/methodology.md)

A project for modeling compute, memory traffic and communication in dense and mixture-of-experts inference. We start with one small experiment that can expose a blind spot in average-load models.

**Would a different expert placement move fewer activations across GPUs?** Inference-Performance-Modeling investigates this question using token-level routing traces and a cluster topology. The first goal is to help inference engineers narrow down which placements to benchmark on a real cluster.

**Project status** — Design stage. The two-rank example below runs today with Python 3 and no dependencies. Trace import, placement search and latency prediction are planned.

## Same expert load, opposite placement decisions

Consider a top-2 mixture-of-experts layer with four experts and two ranks on separate nodes. Each rank starts with two tokens. Both ranks see the same two routing choices within a trace.

| Routing choices on each rank | Rank 0 owns A, B • Rank 1 owns C, D | Rank 0 owns A, C • Rank 1 owns B, D |
| --- | ---: | ---: |
| Paired — {A, B} then {C, D} | **2** remote copies | 4 remote copies |
| Split — {A, C} then {B, D} | 4 remote copies | **2** remote copies |

Every expert receives two tokens. Every rank processes four expert assignments. **The better placement flips** because different experts are selected together. An expert histogram loses that information.

For the top-left cell, rank 0 processes its first token locally and sends its second token once to rank 1, where both C and D can use it. Rank 1 does the reverse. That gives two remote activation copies across the entire step.

### Reproduce the table

From the repository root, run:

```sh
python3 examples/check_example.py
```

```text
paired  AB_CD  2 remote copies  [[0, 1], [1, 0]]
paired  AC_BD  4 remote copies  [[0, 2], [2, 0]]
split   AB_CD  4 remote copies  [[0, 2], [2, 0]]
split   AC_BD  2 remote copies  [[0, 1], [1, 0]]
```

The [fixture](examples/two-ranks.json) counts one activation per token per distinct remote rank during dispatch. Rows are senders and columns are receivers. This is a logical traffic model. Actual wire bytes and latency depend on the backend, message sizes and overlap. See [what changes under other dispatch rules](docs/methodology.md).

## What comes next?

| Question | Planned evidence |
| --- | --- |
| Which rank sends or receives the most data? | Per-layer traffic matrices and node-level summaries from a trace |
| Will a placement still help when traffic changes? | Rankings on held-out routing windows under equal capacity constraints |
| Which candidates deserve GPU time? | Measured latency of the predicted shortlist against an exhaustive sweep |
| When does a dense layer become bandwidth-bound? | Arithmetic intensity, measured effective throughput and a calibrated roofline |

The [roadmap](ROADMAP.md) defines the release gates. We will start with placement at fixed routing, then add dense kernel baselines and a versioned cost interface for other tools.

## Reproduce or challenge an assumption

The most useful early contributions are small counterexamples. Include the rank topology, routing choices, placement and dispatch rule, then describe the expected matrix or observed discrepancy. Use synthetic or explicitly shareable data. Avoid raw production traces.

## Related projects

- [Agent-Inference-Scheduling](https://github.com/wojiaosun/Agent-Inference-Scheduling) — schedule multi-turn agent inference
- [Model-System-CoDesign](https://github.com/wojiaosun/Model-System-CoDesign) — explore model architecture and deployment trade-offs

Each project has its own release cycle. This example runs independently of the other repositories.
