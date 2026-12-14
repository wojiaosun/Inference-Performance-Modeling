# Inference-Performance-Modeling

[简体中文](README.zh-CN.md) · [Roadmap](ROADMAP.md) · [Measurement notes](docs/methodology.md) · [Design notes in Chinese](docs/design.zh-CN.md)

**Which deployment plans deserve a real benchmark, and why did a measured run miss its prediction?**

This project aims to model dense and MoE inference from one operator to a serving cluster. It will compare feasible plans under memory, latency and cost constraints, then use traces to check the predicted gains.

**Available today** — Two CPU-only Python examples cover dense sharding and MoE routing. General model import, calibrated latency, execution simulation and configuration search are [planned](ROADMAP.md).

## Separate the inputs before predicting time

| Component | Inputs | Responsibility |
| --- | --- | --- |
| [Model](examples/dense/model.json) | Layers, attention heads, GQA/MLA, dense or routed FFN, top-k, precision | Derive logical tensors, FLOPs and storage |
| [Hardware](examples/dense/hardware.json) | GPU/NPU SKU, compute by dtype, HBM, local and inter-node fabric | Supply capacity limits and physical paths |
| [Parallel plan](examples/dense/parallel.json) | TP, PP, DP, EP, attention DP, rank groups, expert placement | Derive per-rank work and collective requests |
| [Communication](examples/dense/communication.json) | Payloads, algorithms, paths, startup, effective bandwidth and contention | Price each transfer independently of the placement policy |
| [Workload](examples/dense/workload.json) | Prompt and output lengths, active sequences, arrivals, routing traces | Establish shapes for prefill and decode |
| Execution and serving | Kernel backends, dependencies, overlap, continuous batching, prefill/decode pools | Compute a critical path, queues, TTFT, TPOT and goodput |

## Experiment 1 · Eight GPUs, two layouts

Run the [dense example](examples/dense/compare.py) from the repository root. It models one decode step for 64 sequences with 4,096 cached tokens each, 32 GQA/SwiGLU blocks and eight H100 SXM GPUs on one hypothetical host.

```sh
python3 examples/dense/compare.py
```

| Per rank | TP8 × DP1 | TP4 × DP2 |
| --- | ---: | ---: |
| Block projection weights | 1.625 GiB | 3.250 GiB |
| Existing KV cache | 4 GiB | 4 GiB |
| One weight read at peak HBM bandwidth | 0.521 ms | 1.042 ms |
| Bytes sent in 64 ring all-reduces | 56 MiB | 24 MiB |
| Illustrative serial collective time | 1.190 ms | 0.510 ms |

Halving TP doubles local weight storage. Doubling DP halves the local batch, offsetting the extra KV heads per rank. Both the reduction group and its payload shrink. The [NVIDIA H100 specification](https://www.nvidia.com/en-us/data-center/h100/) supplies peak HBM bandwidth. Ring parameters are hypothetical. Neither estimate establishes end-to-end latency.

## Experiment 2 · Fixed expert load, different routes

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

## From estimates to deployment decisions

1. **Static analysis and prediction.** Derive per-rank weights, KV, workspace and roofline bounds. Calibrate GEMM, attention and collective times against microbenchmarks.
2. **Execution and serving.** Account for overlap, pipeline bubbles and queues. Compare colocated and disaggregated prefill/decode using tail latency and SLO-qualified goodput.
3. **Validation and optimization.** Align predicted events with Torch Profiler, explain exposed waits and test counterfactual changes to bandwidth, EP and batching. Measure how close the best shortlisted plan comes to the exhaustive winner.

[Release criteria](ROADMAP.md) · [MoE measurement contract](docs/methodology.md)

## Related projects

- [Agent-Inference-Scheduling](https://github.com/wojiaosun/Agent-Inference-Scheduling) — schedule multi-turn agent inference
- [Model-System-CoDesign](https://github.com/wojiaosun/Model-System-CoDesign) — explore model architecture and deployment trade-offs

Each project has its own release cycle. This example runs independently of the other repositories.
